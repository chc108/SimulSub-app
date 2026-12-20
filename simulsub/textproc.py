"""純文字處理：簡繁轉換、詞彙表、辨識幻覺過濾、譯文清洗、切句判斷。"""

import os
import re
import json
import difflib
import unicodedata

from . import config


import opencc
_converter = opencc.OpenCC('s2twp')


_ONLY_FIX = re.compile(r'是隻(?=[有是要能會剩好在想])')

def to_target(text: str) -> str:
    """簡轉繁（台灣用詞），只在目標語言是中文時做。

    s2twp 會改掉日文新字體漢字，還會做詞彙替換。目標語言選日文或英文時無條件
    套用等於在改壞譯文。
    """
    if config.tgt_lang["code"] != "zh":
        return text
    converted = "余".join(_converter.convert(part) for part in text.split("余"))
    return _ONLY_FIX.sub("是只", converted)

# ── 詞彙對照表（原文 → 譯文） ──
GLOSSARY: dict[str, str] = {

}



def glossary_path(root: str, src: str, tgt: str, name: str = "") -> str:
    """預設詞彙表是 glossary_ja_zh.json，另外建的叫 glossary_ja_zh-名稱.json。"""
    return os.path.join(root, f"glossary_{src}_{tgt}{'-' + name if name else ''}.json")


def glossary_names(root: str, src: str, tgt: str) -> list[str]:
    """這個語言對另外建的詞彙表名稱，不含預設。"""
    prefix = f"glossary_{src}_{tgt}-"
    return sorted(f[len(prefix):-5] for f in os.listdir(root)
                  if f.startswith(prefix) and f.endswith(".json"))


_LOG_ENTRY = re.compile(r"^\[\d{2}:\d{2}:\d{2}\] (?:\+ )?(.+)$")


def log_pairs(text: str, pair: str) -> list[tuple[str, str]]:
    """從一場 log 取出（原文, 譯文）；開頭標了別的語言對就回空的，沒標的舊 log 照收。"""
    lang = re.search(r"^# lang=(\S+)", text, re.M)
    if lang and lang.group(1) != pair:
        return []
    pairs, src = [], None
    for line in text.splitlines():
        m = _LOG_ENTRY.match(line)
        if m:
            src = m.group(1).strip()
        elif src and line.startswith(" " * 8) and line.strip():
            pairs.append((src, line.strip()))
            src = None
        else:
            src = None
    return pairs


def parse_glossary_suggestions(raw: str, glossary: dict) -> list[tuple[str, str]]:
    """模型回的「原文 => 譯文」清單；已在詞彙表、格式不對的跳過。"""
    out = {}
    for line in raw.splitlines():
        if "=>" not in line:
            continue
        k, v = (x.strip() for x in line.split("=>", 1))
        k = re.sub(r"^(?:[-*•]|\d+[.、)])\s*", "", k).strip("「」\"' ")
        v = re.sub(r"\s*[（(].*$", "", v).strip("「」\"' ")   # 模型自己加的括號註解
        if k and v and len(v) <= 30 and k not in glossary:
            out.setdefault(k, v)
    return list(out.items())


def load_glossary():
    """從 glossary.json 載入並合併進 GLOSSARY"""
    if not os.path.exists(config.GLOSSARY_FILE):
        return
    try:
        with open(config.GLOSSARY_FILE, "r", encoding="utf-8") as f:
            saved = json.load(f)
        GLOSSARY.update(saved)
    except Exception as e:
        print(f"[警告] 載入 glossary.json 失敗：{e}")


def apply_glossary_with_hits(text: str) -> tuple[str, list[str]]:
    """由長到短替換，避免短詞先替換破壞長詞，並回傳實際命中的目標詞清單（去重、保序）。

    單次掃描、不回頭重掃已替換的區段：多輪 str.replace 會讓短 key 再吃一次
    長 key 的結果，identity 條目也保護不了。每次重建——實測 37µs，
    相對一次 API 呼叫可以忽略。
    """
    if not GLOSSARY:
        return text, []
    hits = []
    rx = re.compile("|".join(re.escape(k)
                             for k in sorted(GLOSSARY, key=len, reverse=True)))

    def _sub(m):
        v = GLOSSARY[m.group(0)]
        if v not in hits:
            hits.append(v)
        return v

    return rx.sub(_sub, text), hits


def apply_glossary(text: str) -> str:
    return apply_glossary_with_hits(text)[0]


HALLUCINATION_PHRASES = {
    "ご視聴ありがとうございました",
    "ありがとうございました",
    "チャンネル登録よろしくお願いします",
    "高評価よろしくお願いします",
    "字幕は自動生成です",
    "おやすみなさい",
    "エンディング",
}

# 單一短詞連續重複 ≥7 次且佔滿整句（Live 在背景音樂下常吐出「うん。×16」「おい。×16」）
_REPETITION_LOOP = re.compile(r'\s*(.{1,6}?)\1{6,}[。．.、,，!！?？\s]*')


def is_hallucination(text: str) -> bool:
    return (text.strip().rstrip("。．.、,，!！?？ ") in HALLUCINATION_PHRASES
            or bool(_REPETITION_LOOP.fullmatch(text)))


def split_prompt_phrases(prompt: str) -> list[str]:
    """把 whisper_prompt 用標點/空白切成片段，用來偵測 Whisper 把 prompt 回吐的幻覺。
    保留 ≥3 字的所有片段（含短詞），長句相似度比對時會自行過濾掉太短的。
    """
    if not prompt:
        return []
    parts = re.split(r"[、。．，,\.\n\r\s]+", prompt)
    return [p.strip() for p in parts if len(p.strip()) >= 3]


def is_prompt_echo(source: str, prompt: str, phrases: list[str], no_speech_prob: float = 0.0) -> bool:
    """偵測 Whisper 把 prompt 內容當辨識結果回吐的幻覺。
    - 短句（3~14 字）：完全等於 prompt 的某個 phrase 才算（避免說話者真的喊到 prompt 詞被誤殺）
    - 長句（≥8 字）：跟切好的 phrases 做相似度比對
    - 多片段拼接：source 同時包含 ≥2 個 prompt phrase 子字串
    為避免說話者真的喊到 prompt 詞被誤殺，只在 no_speech_prob > 0.2 時才視為幻覺。
    例外：多片段拼接時直接攔截（無視 no_speech_prob），條件為 (hits ≥ 2 且 len < 50) 或 hits ≥ 3，
    因為說話者同時喊到多個 prompt 詞極罕見。
    """
    s = source.strip().rstrip("。．.、,，!！?？ ")
    if not s or not prompt:
        return False
    matched = False
    multi_hit_short = False
    if 3 <= len(s) <= 14 and s in phrases:
        matched = True
    elif len(s) >= 8:
        for p in phrases:
            if len(p) < 8:
                continue
            if abs(len(s) - len(p)) / max(len(s), len(p)) > 0.3:
                continue
            if difflib.SequenceMatcher(None, s, p).ratio() > 0.9:
                matched = True
                break
    if not matched:
        hits = sum(1 for p in phrases if p in s)
        if hits >= 2:
            matched = True
            if len(s) < 50 or hits >= 3:
                multi_hit_short = True
    if multi_hit_short:
        return True
    return matched and no_speech_prob > 0.2


def deduplicate_repetition(text: str) -> str:
    # 單字元規則要先跑。反過來的話，長串同字（同一個字 ×6）會先被多字元
    # 規則當成「兩字一組 ×3」壓成兩個字，剩下的長度就不到單字元規則的門檻，
    # 結果 6~10 個同字只會被壓成 2~4 個而不是 1 個。
    text = re.sub(r'(.)\1{4,}', r'\1', text)
    text = re.sub(r'(.{2,}?)\1{2,}', r'\1', text)
    return text.strip()


# 模型洩漏的思考區塊（成對）與落單標籤。
_THINKING_BLOCK = re.compile(r'<\s*(think|thought|reasoning)\b[^>]*>.*?</\s*\1\s*>',
                             re.IGNORECASE | re.DOTALL)
_STRAY_TAG = re.compile(r'</?\s*[a-zA-Z][a-zA-Z0-9_-]*\s*/?>?')

# 從這裡開始的內容整段丟掉（說明段落、反問、列舉候選）
_STOP_MARKERS = (
    "說明：", "說明:", "我需要更多上下文", "根據音訊內容推測",
    "如果您能提供", "若有更清晰", "幾種可能", "可更精準",
)
# 這幾種只是標題行，跳過該行但要繼續往下讀——真正的譯文就在下一行
_HEADER_MARKERS = ("譯文：", "譯文:")

# 修正注音簡寫，避免進 history 後污染後續 few-shot。
_BOPOMOFO_FIX = {"ㄉ": "的", "ㄌ": "了"}
_BOPOMOFO = re.compile(r'[\u3105-\u312f]')

# 清理模型多加的註解與 LaTeX 符號：括號內為羅馬拼音或英數直接移除；中文括號只擋進 history。
_PAREN_ASCII = re.compile(r'\s*[（(][\sA-Za-z0-9.,!?\'-]+[）)]')
_PAREN_NOISE = re.compile(r'\s*[（(]笑[）)]')
_PAREN_ANY = re.compile(r'[（(][^）)]*[）)]')
_LATEX_MATH = re.compile(r'\$([^$]+)\$')

# 句尾語助詞：同注音修正，改完再進 history，否則進了 few-shot 之後每句都帶。
_TAIL_END = r'(?=[\s、，。！？!?…～ー—]|$)'
_NIE = re.compile(r'捏' + _TAIL_END)
_KANA_TAIL = re.compile(r'にぇ|(?<=[\u4e00-\u9fff])(?:みたいな|ねぇ|ね|なぁ|よ)' + _TAIL_END)


def clean_translation(raw: str) -> tuple[str, bool]:
    """把模型偶爾吐出的「說明體」壓回單行字幕。

    順便修正模型偶爾吐出的注音簡寫（見 _BOPOMOFO_FIX）。

    回傳 (譯文, is_clean)。is_clean=False 表示原始輸出是說明體 ——
    這種結果可以拿來顯示，但**絕對不能進 history**：它會變成 few-shot 範例，
    讓後續每一句都跟著變說明體，而且壞結果又進 history，自我增強停不下來。
    """
    if not raw:
        return "", False

    # 模型偶爾會洩漏思考區塊或 markup 標籤。成對的整段丟掉，落單的標籤剝掉。
    # 只比對「< + 英文字母」開頭，才不會誤傷數學符號與顏文字。
    text = _THINKING_BLOCK.sub("", raw)
    text = _STRAY_TAG.sub("", text)
    text = text.replace("**", "").replace("##", "").strip()
    lines = [ln.strip() for ln in text.split("\n")]
    lines = [ln for ln in lines if ln]

    kept = []
    for ln in lines:
        if any(mk in ln for mk in _STOP_MARKERS):
            break                      # 說明段落開始了，後面整段不要
        if any(mk in ln for mk in _HEADER_MARKERS):
            continue                   # 只是標題行
        if ln in ("或", "或是", "-", "1.", "2."):
            continue                   # 模型列舉多個候選譯法
        kept.append(ln)

    if not kept:
        return "", False

    out = kept[0].strip("「」\"'' 　")
    for bopo, zh in _BOPOMOFO_FIX.items():
        out = out.replace(bopo, zh)
    out = _LATEX_MATH.sub(r'\1', out)
    out = _PAREN_NOISE.sub("", _PAREN_ASCII.sub("", out)).strip()
    if config.tgt_lang["code"] == "zh":
        # 目標語言是日文時，這些語尾是正常的譯文
        out = _KANA_TAIL.sub("", _NIE.sub("呢", out))
    is_clean = (len(lines) == 1
                and not any(mk in raw for mk in _STOP_MARKERS + _HEADER_MARKERS)
                and "**" not in raw
                # 修正表外的注音照樣顯示，但不准進 history：對映不確定的不要亂猜，
                # 擋住傳播就夠了。砍不掉的中文括號註解同理。
                and not _BOPOMOFO.search(out)
                and not _PAREN_ANY.search(out))
    return out, is_clean


# 只列「幾乎確定沒說完」的結尾。寧可漏判也不要誤判：
# 漏了就是維持現狀（照原樣送出），誤判則會把兩句黏成一句。
_INCOMPLETE_TAILS = ("けども", "けど", "から", "ので", "のに", "たら", "れば",
                     "を", "に", "は", "も", "さ", "が", "と", "、", "…", "っ")


_TRIVIAL_STRIP = re.compile(r'[\s、，。！？!?…・ー～〜.,]')
_KANA = re.compile(r'[\u3040-\u30ff]')


def is_trivial(text: str) -> bool:
    """去掉標點後只剩一個假名：單獨一個字沒有可翻的意思，不送 LLM。"""
    core = _TRIVIAL_STRIP.sub("", text)
    return len(core) == 1 and bool(_KANA.match(core))


def looks_incomplete(text: str) -> bool:
    """這段定稿看起來是不是斷在句子中間。

    日文的句界標在詞尾形態上，所以結尾字串就足以判斷，不需要問模型。
    """
    t = text.rstrip("　 ")
    return bool(t) and t.endswith(_INCOMPLETE_TAILS)


_SENTENCE_END = re.compile(r'(?<=[。？！?!])(?![。？！?!])')


def split_sentences(text: str, max_len: int = 60, min_len: int = 20) -> list[str]:
    """太長的定稿依句末標點切成幾段，各自送翻譯；不到 min_len 的碎句併進鄰段。"""
    if len(text) <= max_len:
        return [text]
    pieces = [p for p in _SENTENCE_END.split(text) if p.strip()]
    if len(pieces) < 2:
        return [text]
    chunks = [pieces[0]]
    for p in pieces[1:]:
        cur = chunks[-1].strip()
        if len(cur) < min_len or len(cur) + len(p.strip()) <= max_len:
            chunks[-1] += p
        else:
            chunks.append(p)
    if len(chunks) > 1 and len(chunks[-1].strip()) < min_len \
            and len(chunks[-2].strip()) + len(chunks[-1].strip()) <= max_len + 15:
        tail = chunks.pop()
        chunks[-1] += tail
    return [c.strip() for c in chunks]


_LEAD = "。、？！?! "


def _emitted_cut(text: str, emitted: str) -> int | None:
    """emitted（已提前送翻的前段）在 text 裡結束的位置；Live 定稿常改掉前面一兩個字，
    所以不完全相同時對齊前段最後對得上的字，對上的不到七成五或結尾差超過兩字回 None。"""
    if not emitted or text.startswith(emitted):
        return len(emitted)
    ops = [op for op in difflib.SequenceMatcher(None, emitted, text[:len(emitted) + 3], autojunk=False)
           .get_opcodes() if op[1] < op[2]]     # 純插入是 text 多出來的字，不算前段
    equal = [op for op in ops if op[0] == "equal"]
    if not equal or sum(i2 - i1 for _, i1, i2, _, _ in equal) < 0.75 * len(emitted):
        return None
    if len(emitted) - equal[-1][2] > 2:
        return None
    tag, i1, i2, j1, j2 = ops[-1]
    if tag == "equal":
        return j2
    if tag == "delete":
        return j1
    # replace：比對範圍多取了 3 字，換掉的部分常含下一句開頭；只吃掉對應位置上的標點，
    # 前段句尾被拿掉時才不會把下一句的字一起切掉
    n = 0
    while n < min(i2 - i1, j2 - j1) and text[j1 + n] in _LEAD:
        n += 1
    return j1 + n


def strip_emitted_prefix(text: str, emitted_prefix: str) -> str:
    """扣掉已提前送翻的前段，免得同一句翻兩次；對不上就整段保留。"""
    cut = _emitted_cut(text, emitted_prefix)
    return text if cut is None else text[cut:].lstrip(_LEAD)


def pop_completed_prefix(confirmed: str, emitted_prefix: str, min_len: int = 8) -> tuple[str, str]:
    """Live 多人連續講話時遲遲不給定稿：已確認的暫時結果裡，句尾標點後面已經有下一句的字，
    就把那之前還沒送過的句子切出來提前送翻。回傳 (要送的句子, 新的已送前段)，不切時句子是空字串。
    已送前段一律取 confirmed 的原字串，下次比對才對得上。"""
    cut = _emitted_cut(confirmed, emitted_prefix)
    if cut is None:     # 前段被 Live 改得認不出來，等定稿再說
        return "", emitted_prefix
    rest = confirmed[cut:]
    ends = [i for i, ch in enumerate(rest) if ch in "。？！?!" and rest[i + 1:].strip(_LEAD)]
    if not ends:
        return "", emitted_prefix
    head = rest[:ends[-1] + 1]
    if len(head.strip(_LEAD)) < min_len:
        return "", emitted_prefix
    return head.lstrip(_LEAD).strip(), confirmed[:cut] + head


def common_prefix(a: str, b: str) -> str:
    """兩次辨識結果的最長共同前綴 —— 也就是「兩次都這麼認為」的部分。

    Whisper 對成長中的緩衝重複辨識時，尾端常常先猜錯再修正——同一句話在
    下一輪辨識裡尾巴會被改寫。錯的那版已經顯示出去了，
    使用者就會看到字幕跳動。只採信連續兩次一致的前綴，已顯示的文字就不會再變，
    抖動範圍從「整句」縮到「最後幾個字」。零成本：純字串比對，不多花辨識或 API。
    """
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return a[:n]


def should_retranslate(confirmed: str, last_translated: str) -> bool:
    """已確認的部分原文值不值得再送一次翻譯。

    成長量只算 confirmed 本身，不含合併暫存的前綴——把前綴算進去的話，
    每次合併後的第一次部分辨識都會「突然長一大截」而必定觸發翻譯，
    等於每合併一次就多一次請求。
    """
    if not confirmed:
        return False
    if confirmed[-1] in "。？！?!":
        return True
    return (len(confirmed) >= config.PARTIAL_MIN_CHARS
            and len(confirmed) - len(last_translated) >= config.PARTIAL_GROWTH)


def srt_time(seconds: float) -> str:
    ms = round(max(seconds, 0) * 1000)
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def srt_entry(index: int, start: float, end: float, source: str, translated: str) -> str:
    """一段雙語 SRT：譯文在上、原文在下；沒有譯文就只放原文。時間是從開始算起的秒數。"""
    text = f"{translated}\n{source}" if translated else source
    return f"{index}\n{srt_time(start)} --> {srt_time(end)}\n{text}\n\n"


def _same_chat_line(a: str, b: str) -> bool:
    """同一行聊天室文字兩次辨識的結果；文字辨識每次會有小差異。"""
    a, b = (re.sub(r"\s", "", unicodedata.normalize("NFKC", x)).lower() for x in (a, b))
    return a == b or difflib.SequenceMatcher(None, a, b).ratio() >= 0.8


def _at_name(row: str) -> tuple[str, str] | None:
    """「@名稱 留言」（YouTube 的帳號代碼），前面的頭像字樣丟掉；不是名稱列回 None。"""
    at = row.find("@")
    if at < 0 or len(row[:at].replace(" ", "")) > 3:
        return None
    # 名稱到空白為止；緊接在名稱後的會員徽章常被認成②、（ 之類的符號，也當分界
    end = at + 1
    while end < len(row) and not row[end].isspace() and unicodedata.category(row[end]) not in ("So", "No", "Ps"):
        end += 1
    rest = row[end + 1:] if end < len(row) and unicodedata.category(row[end]) in ("So", "No") else row[end:]
    text = re.sub(r"^[(\[]\w{0,3}[)\]]?", "", unicodedata.normalize("NFKC", rest).strip())
    return unicodedata.normalize("NFKC", row[at:end]), text.strip()


def _colon_name(row: str) -> tuple[str, str] | None:
    """「名稱: 留言」（Twitch 等），開頭的時間戳記和 3 字以內的徽章字樣丟掉；
    名稱不能有空白、不能全是數字（時間）、冒號後不能接 //（網址）。"""
    row = re.sub(r"^\d{1,2}:\d{2}(:\d{2})?\s*", "", unicodedata.normalize("NFKC", row))
    m = re.match(r"(?:\S{1,3}\s+)?([^\s:]{1,25}):\s*(.*)", row)
    if not m or m.group(2).startswith("//") or m.group(1).isdigit():
        return None
    return m.group(1), m.group(2).strip()


def chat_messages(rows: list[str]) -> list[str]:
    """把辨識出的每一列整理成「名稱\t留言」一則一行。名稱列有 @ 的照 YouTube 解析，
    整塊都沒有 @ 才看「名稱: 留言」；不是名稱列的是上一則換行的續行。兩種都沒有就照原樣回傳。
    最上面被截掉名稱的續行、只有貼圖沒有文字的留言都略過。"""
    rows = [r.replace("＠", "@").strip() for r in rows]
    if any("@" in r for r in rows):
        head = _at_name
    elif any(_colon_name(r) for r in rows):
        head = _colon_name
    else:
        return [unicodedata.normalize("NFKC", r) for r in rows]
    msgs = []
    for row in rows:
        h = head(row)
        if h:
            msgs.append(list(h))
        elif msgs:
            last = msgs[-1]
            gap = " " if last[1][-1:].isascii() and row[:1].isascii() else ""
            last[1] = (last[1] + gap + unicodedata.normalize("NFKC", row)).strip()
    return [f"{name}\t{text}" for name, text in msgs if text]


def new_chat_lines(prev: list[str], cur: list[str]) -> list[str]:
    """聊天室往上捲：找上一輪結尾跟這一輪開頭重疊最多的位置，重疊之後的才是新行。
    拍到畫面正在重繪時會有幾行認得亂七八糟，所以重疊四行以上容許四分之一對不上。
    怎樣都對不上（捲太快或畫面整個換掉）就只留上一輪沒有的行。"""
    for shift in range(len(prev)):
        overlap = prev[shift:]
        n = min(len(overlap), len(cur))
        if sum(_same_chat_line(overlap[i], cur[i]) for i in range(n)) >= n - n // 4:
            return cur[len(overlap):]
    return [line for line in cur if not any(_same_chat_line(line, p) for p in prev)]
