"""翻譯：LLM 後端、system prompt、翻譯呼叫、自動背景總結。"""

import os
import re
import sys
import threading
from datetime import datetime

from . import config
from .i18n import t
from .config import ROOT, CLAUDE_MODEL, DEFAULT_BACKEND, _recent, _stats, _session_stats, load_config
from .textproc import GLOSSARY, apply_glossary, apply_glossary_with_hits, to_target, parse_glossary_suggestions


# ── 翻譯後端 ─────────────────────────────────────────
class LLMBackend:
    """翻譯後端介面。

    chat() 收標準的 system prompt + messages（user/assistant 交替），
    回傳 (譯文, input_tokens, output_tokens)。
    price_in / price_out 為每 MTok 單價（美元），0 表示免費層。
    """
    name = "base"
    model = ""
    price_in = 0.0
    price_out = 0.0

    def chat(self, system: str, messages: list) -> tuple[str, int, int]:
        raise NotImplementedError


class AnthropicBackend(LLMBackend):
    name = "anthropic"
    # 每 MTok 單價（美元）；不在表內的模型照 Haiku 4.5 估
    PRICES = {
        "claude-haiku-4-5":          (1.00, 5.00),
        "claude-haiku-5-5":          (0.10, 0.50),
        "claude-sonnet-5-5":         (2.00, 10.00),
    }

    def __init__(self, api_key: str, model: str = CLAUDE_MODEL):
        from anthropic import Anthropic
        # SDK 預設讀取逾時 600s、重試 2 次，是給批次任務的；即時字幕要短逾時
        self.client = Anthropic(api_key=api_key, timeout=8.0, max_retries=1)
        self.model = model
        self.price_in, self.price_out = self.PRICES.get(model, (1.00, 5.00))

    def chat(self, system, messages):
        r = self.client.messages.create(
            model=self.model,
            max_tokens=512,
            system=system,
            messages=messages
        )
        u = r.usage
        # 5.x 預設會思考，content 開頭可能是 thinking 區塊，只取文字
        text = next((b.text for b in r.content if b.type == "text"), "")
        return text.strip(), u.input_tokens, u.output_tokens


class GeminiBackend(LLMBackend):
    """Gemini，走官方的 OpenAI 相容端點。

    同一套 messages 格式，只是 system 從獨立參數變成 messages[0]。
    ⚠️ 官方文件註明此端點仍在 beta，且「不支援的參數會被靜默忽略」——
    所以不要假設傳了某個參數就一定生效，要用延遲實測驗證。
    """
    name = "gemini"
    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

    # 每 MTok 的 (input, output) 美元單價，取自官方 pricing 頁（付費層）
    PRICES = {
        "gemini-2.5-flash-lite": (0.10, 0.40),
        "gemini-3.1-flash-lite": (0.25, 1.50),
        "gemini-3.5-flash-lite": (0.30, 2.50),
        "gemini-3.5-flash":      (1.50, 9.00),
        "gemini-3.8-flash":      (0.75, 3.75),   # 2026 年底前優惠價，2027 起翻倍
    }
    # 預設用 3.5-flash-lite 而非更便宜的 2.5：10 句實測 2.5 會出語意錯誤，3.5 沒有。
    # 3.5 貴約 3.8 倍、慢約 0.18s，但語意錯誤沒辦法用詞彙表補救。
    DEFAULT_MODEL = "gemini-3.5-flash-lite"

    def __init__(self, api_key: str, model: str = ""):
        from openai import OpenAI
        # SDK 預設讀取逾時 600s、重試 2 次，是給批次任務的；即時字幕要短逾時
        self.client = OpenAI(api_key=api_key, base_url=self.BASE_URL,
                             timeout=8.0, max_retries=1)
        self.model = model or self.DEFAULT_MODEL
        self.price_in, self.price_out = self.PRICES.get(self.model, (0.30, 2.50))

    def chat(self, system, messages):
        # 偶發 finish_reason='stop' 但一個 token 都沒產生的空生成。同一輸入重跑
        # 27/27 正常，所以不是過濾也不是截斷，重試一次就夠。token 累計以免低估成本。
        payload = [{"role": "system", "content": system}] + messages
        n_in = n_out = 0
        for _ in range(2):
            r = self.client.chat.completions.create(
                model=self.model,
                messages=payload,
                max_tokens=512,
            )
            u = r.usage
            n_in += getattr(u, "prompt_tokens", 0)
            n_out += getattr(u, "completion_tokens", 0)
            if not r.choices:
                print("[空回應] choices 為空")
                continue
            text = (r.choices[0].message.content or "").strip()
            if text:
                return text, n_in, n_out
            reason = r.choices[0].finish_reason
            print(f"[空回應] finish_reason={reason!r}")
        return "", n_in, n_out


class OllamaBackend(LLMBackend):
    """本機 Ollama，走它的 OpenAI 相容端點；不用 key、不收費，模型由使用者自己下載。"""
    name = "ollama"
    BASE_URL = "http://localhost:11434/v1/"

    def __init__(self, model: str):
        from openai import OpenAI
        # 本機大模型第一句要載入權重，逾時放寬
        self.client = OpenAI(api_key="ollama", base_url=self.BASE_URL, timeout=60.0, max_retries=0)
        self.model = model

    def chat(self, system, messages):
        kwargs = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}] + messages,
            "max_tokens": 512,
        }
        # Sakura SFT 非思考模型，送 reasoning_effort="none" 會被 Ollama 塞 <think></think> 導致輸出異常
        if "sakura" not in self.model.lower():
            kwargs["reasoning_effort"] = "none"    # Qwen 預設會先思考，字幕等不起
        r = self.client.chat.completions.create(**kwargs)
        u = r.usage
        text = (r.choices[0].message.content or "").strip() if r.choices else ""
        return text, getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0


class OpenAICompatBackend(LLMBackend):
    """任何 OpenAI 相容 API；網址、key、模型都由使用者填。
    各家單價不同，預設記 0，config.json 的 price_in / price_out（每 MTok 美元）可自訂。"""
    name = "openai"

    def __init__(self, base_url: str, api_key: str, model: str, price_in: float = 0.0, price_out: float = 0.0):
        from openai import OpenAI
        # 本機服務常不需要 key，但 SDK 不收空字串
        self.client = OpenAI(api_key=api_key or "none", base_url=base_url, timeout=30.0, max_retries=1)
        self.model = model
        self.price_in, self.price_out = float(price_in), float(price_out)
        # 思考型模型會把字數上限花在思考、譯文是空的，所以要求關掉；各家支援的值不同，
        # 被拒就依序退一階，最後不送。OpenAI 新模型不收 max_tokens，被拒就改用新名稱。
        self.reasoning = ["none", "minimal", None]
        self.limit_param = "max_tokens"
        self._lock = threading.Lock()

    def chat(self, system, messages):
        from openai import BadRequestError
        while True:
            with self._lock:
                limit_param = self.limit_param
                reasoning = self.reasoning[0]
            kwargs = {limit_param: 512}
            if reasoning:
                kwargs["reasoning_effort"] = reasoning
            try:
                r = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "system", "content": system}] + messages, **kwargs)
                break
            except BadRequestError as e:
                msg = str(e).lower()
                with self._lock:
                    if "'max_tokens'" in msg:
                        if self.limit_param == "max_tokens":
                            self.limit_param = "max_completion_tokens"
                        elif limit_param == "max_tokens":
                            continue    # 另一條執行緒已切換參數，改用新參數重試
                        else:
                            raise
                    elif "reasoning" in msg:
                        if self.reasoning[0] == reasoning and len(self.reasoning) > 1:
                            self.reasoning.pop(0)
                        elif self.reasoning[0] != reasoning:
                            continue    # 另一條執行緒已退階，改用新設定重試
                        else:
                            raise
                    else:
                        raise
        u = r.usage
        text = (r.choices[0].message.content or "").strip() if r.choices else ""
        return text, getattr(u, "prompt_tokens", 0), getattr(u, "completion_tokens", 0)


def ollama_models() -> list[str] | None:
    """Ollama 裡已下載的模型；Ollama 沒開時回 None。"""
    import json
    import urllib.request
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2) as r:
            return sorted(m["name"] for m in json.load(r)["models"])
    except OSError:
        return None


def create_backend() -> LLMBackend:
    """依 config.json 的 llm_backend 建立翻譯後端（預設 gemini）。"""
    cfg = load_config()
    name = cfg.get("llm_backend") or DEFAULT_BACKEND
    model = cfg.get("llm_model") or ""

    if name == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            print("錯誤：請在 .env 檔案中設定 ANTHROPIC_API_KEY")
            sys.exit(1)
        return AnthropicBackend(api_key, model or CLAUDE_MODEL)

    if name == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            print("錯誤：請在 .env 檔案中設定 GEMINI_API_KEY")
            sys.exit(1)
        return GeminiBackend(api_key, model)

    if name == "ollama":
        return OllamaBackend(model)

    if name == "openai":
        base_url = os.getenv("OPENAI_COMPAT_BASE_URL", "")
        if not base_url:
            print("錯誤：請在 .env 檔案中設定 OPENAI_COMPAT_BASE_URL")
            sys.exit(1)
        return OpenAICompatBackend(base_url, os.getenv("OPENAI_COMPAT_API_KEY", ""), model,
                                   cfg.get("price_in", 0), cfg.get("price_out", 0))

    print(f"錯誤：未知的 llm_backend「{name}」")
    sys.exit(1)


GLOSSARY_SUGGEST_PROMPT = (
    "你在幫字幕翻譯整理詞彙表。使用者會給你{src}語音辨識結果與{tgt}譯文的配對，以及現有的詞彙表。\n"
    "找出值得加進詞彙表的詞：人名、角色名、作品名、地名、專有名詞與術語，"
    "特別是同一個詞譯法前後不一致的。一般詞彙不要列。\n"
    "每行一條，格式「原文 => 譯文」：原文照配對裡的{src}寫法、取最短的核心形式；"
    "譯文寫成{tgt}，優先沿用配對裡的譯法，前後不一致時挑最好的一個。\n"
    "最多 20 條，現有詞彙表裡的不要重複；沒有就輸出「無」。只輸出清單，不要編號、註解或說明。"
)


def suggest_glossary(backend: LLMBackend, pairs: list, glossary: dict, src: str, tgt: str) -> list[tuple[str, str]]:
    """請目前的翻譯模型從字幕紀錄找值得加進詞彙表的詞。"""
    have = "\n".join(f"{k} => {v}" for k, v in glossary.items()) or "（空的）"
    lines = "\n".join(f"{a} → {b}" for a, b in pairs)
    text, _, _ = backend.chat(GLOSSARY_SUGGEST_PROMPT.format(src=src, tgt=tgt),
                              [{"role": "user", "content": f"現有詞彙表：\n{have}\n\n配對：\n{lines}"}])
    return parse_glossary_suggestions(text, glossary)


SESSION_REVIEW_PROMPT = (
    "你在幫即時字幕做場後檢查。使用者會給你{src}語音辨識結果與{tgt}譯文的配對、現有的詞彙表與內容背景。\n"
    "依序輸出三個區塊，區塊標題照抄：\n"
    "[詞彙]\n值得加進詞彙表的詞：人名、作品名、地名、專有名詞與術語，特別是同一個詞譯法前後不一致的。"
    "每行「原文 => 譯文」，原文照配對裡的{src}寫法、取最短的核心形式，譯文寫成{tgt}；最多 20 條，現有詞彙表裡的不要重複。\n"
    "[問題]\n疑似誤譯、漏翻或前後不一致的地方，每行一條、一句話講清楚，最多 5 條。\n"
    "[背景]\n用{tgt}寫一兩句、50 字以內，補充下次翻譯同類內容前值得知道的話題與人物；現有內容背景已經有的不要重複。\n"
    "某個區塊沒有內容就寫「無」。只輸出這三個區塊，不要其他說明。"
)
_REVIEW_SECTIONS = {"詞彙": "glossary", "問題": "issues", "背景": "context_summary"}
REVIEW_MAX_ISSUES = 5
_BULLET = r"^(?:[-*•]|\d+[.、)])\s*"


def _parse_sections(text: str, sections: dict) -> dict:
    """模型輸出的「[標題]」區塊，回傳 {鍵: [各行]}；標題也認【】、**、#、冒號的寫法。
    第一個標題前的行、寫「無」的行都丟掉，缺的區塊是空清單。"""
    parts = {v: [] for v in sections.values()}
    current = None
    names = "|".join(map(re.escape, sections))
    for line in text.splitlines():
        m = re.fullmatch(rf"\s*[\[【#*]*\s*({names})\s*[\]】*:：]*\s*", line)
        if m:
            current = sections[m.group(1)]
        elif current and line.strip() and line.strip() not in ("無", "無。"):
            parts[current].append(line.strip())
    return parts


def parse_session_review(text: str, glossary: dict) -> dict:
    """場後審查的三個區塊；缺的區塊、寫「無」的區塊是空的，已在詞彙表的詞濾掉。"""
    parts = _parse_sections(text, _REVIEW_SECTIONS)
    issues = [re.sub(_BULLET, "", x).strip() for x in parts["issues"]]
    return {"glossary": parse_glossary_suggestions("\n".join(parts["glossary"]), glossary),
            "issues": [x for x in issues if x and x not in ("無", "無。")][:REVIEW_MAX_ISSUES],
            "context_summary": " ".join(parts["context_summary"])}


def review_session_logs(backend: LLMBackend, pairs: list, glossary: dict, context: str, src: str, tgt: str) -> dict:
    """請目前的翻譯模型看最近的字幕紀錄：建議詞彙、疑似問題、可補進內容背景的摘要。"""
    have = "\n".join(f"{k} => {v}" for k, v in glossary.items()) or "（空的）"
    lines = "\n".join(f"{a} → {b}" for a, b in pairs)
    text, _, _ = backend.chat(SESSION_REVIEW_PROMPT.format(src=src, tgt=tgt),
                              [{"role": "user", "content": f"內容背景：{context or '（空的）'}\n\n"
                                                           f"現有詞彙表：\n{have}\n\n配對：\n{lines}"}])
    return parse_session_review(text or "", glossary)


SCENE_FIELDS_PROMPT = (
    "使用者會給你一段影片、直播或課程的標題，請幫即時字幕填三個設定欄位。依序輸出三個區塊，區塊標題照抄：\n"
    "即使標題是{src}，[背景]和[語氣]也一律用{tgt}寫。\n"
    "[背景]\n用{tgt}寫一句、30 字以內：主題、領域或講者是誰。只寫標題看得出或你確定知道的，不確定的不要編。\n"
    "[語氣]\n用{tgt}寫 2~4 個以頓號分隔的特徵，只寫情緒傾向、個性與說話態度；"
    "不要寫聲線、發音、語速，也不要寫口頭禪或語尾。\n"
    "[提示]\n用{src}列出 6~12 個可能出現的專有名詞或術語，例如人名、作品名、專業用語，以頓號「、」分隔，不要寫成句子，也不要列一般常見的泛用詞。\n"
    "某個區塊沒把握就寫「無」。只輸出這三個區塊，不要其他說明。"
)
_SCENE_SECTIONS = {"背景": "context", "語氣": "tone", "提示": "whisper_prompt"}


def parse_scene_fields(text: str) -> dict:
    """依標題建議的三欄；缺的、寫「無」的是空字串。辨識提示整理成頓號分隔、不重複的詞。"""
    parts = _parse_sections(text, _SCENE_SECTIONS)
    tone = [re.sub(_BULLET, "", x) for x in parts["tone"]]
    terms = []
    for line in parts["whisper_prompt"]:
        for w in re.split(r"[、,，､;；]", re.sub(_BULLET, "", line)):
            w = w.strip().strip("「」\"'。")
            if w and w not in terms:
                terms.append(w)
    return {"context": " ".join(parts["context"]),
            "tone": "、".join(x for x in tone if x),
            "whisper_prompt": "、".join(terms)}


def suggest_scene_fields(backend: LLMBackend, title: str, src: str, tgt: str) -> dict:
    """請目前的翻譯模型依影片或課程標題建議內容背景、語氣描述、辨識提示。"""
    text, _, _ = backend.chat(SCENE_FIELDS_PROMPT.format(src=src, tgt=tgt),
                              [{"role": "user", "content": f"標題：{title}"}])
    return parse_scene_fields(text or "")


SCREEN_PROMPT = (
    "把使用者從畫面框選、經文字辨識讀出的{src}文字譯成{tgt}。文字可能是對話、招牌、選單或聊天訊息，"
    "辨識時可能斷行錯位或認錯字，依上下文判斷。只輸出譯文，保留原本的分行。"
)


def translate_screen_text(backend: LLMBackend, text: str) -> str:
    prompt = SCREEN_PROMPT.format(src=config.src_lang["name"], tgt=config.tgt_lang["name"])
    out, in_tokens, out_tokens = backend.chat(prompt, [{"role": "user", "content": f"翻譯：\n{apply_glossary(text)}"}])
    _record_session(backend, in_tokens, out_tokens)
    return to_target(out)


CHAT_PROMPT = (
    "把直播聊天室的留言逐則譯成{tgt}，原文可能是任何語言。每則開頭有編號；原文是文字辨識結果，錯字依上下文推回，"
    "貼圖造成的亂碼刪掉，整則亂碼就只輸出編號。每則輸出一行「編號. {tgt}譯文」，不可照抄原文，不加其他內容。"
)


def translate_chat_text(backend: LLMBackend, text: str, context: str = "") -> str:
    """text 一行一則「名稱\t留言」：名稱不送給模型，留言加上編號送出，翻完依編號接回名稱，省輸出 token。"""
    lines = text.splitlines()
    if not lines:
        return ""
    names, msgs = zip(*(line.split("\t", 1) if "\t" in line else ("", line) for line in lines))
    numbered = "\n".join(f"{i}. {m}" for i, m in enumerate(msgs, 1))
    prompt = build_bg_note(context, config._auto_context) + CHAT_PROMPT.format(tgt=config.tgt_lang["name"])
    out, in_tokens, out_tokens = backend.chat(prompt, [{"role": "user", "content": "翻譯：\n" + apply_glossary(numbered)}])
    _record_session(backend, in_tokens, out_tokens)
    shown = []
    for line in to_target(out).splitlines():
        m = re.match(r"\s*(\d+)\s*[.、:：)]\s*(.*)", line)
        if not m:     # 沒照編號格式的行沒辦法對回名稱，照樣顯示
            if line.strip():
                shown.append(line.strip())
            continue
        k, tr = int(m.group(1)), m.group(2).strip()
        if tr:
            name = names[k - 1] if 1 <= k <= len(names) else ""
            shown.append(f"{name}\t{tr}" if name else tr)
    return "\n".join(shown)


# 通用版翻譯 prompt；同目錄有 system_prompt.txt 時改用它（同樣的 {佔位符}），場景專用的版本放那裡
SYSTEM_PROMPT_FILE = os.path.join(ROOT, "system_prompt.txt")
DEFAULT_SYSTEM_PROMPT = (
    "{bg_note}{tone_note}"
    "把{src}譯成{tgt}字幕。原文是語音辨識結果，常把同音詞、人名聽錯；看起來是辨識錯誤的字，依上下文推回說話者實際想說的話。\n"
    "1. 角色還原：先聽懂整句意思與情緒，再用說話者本人會用的{tgt}口語重述，保留原文有的停頓、修正。\n"
    "2. 拒絕腦補：原文沒有的語助詞不加，未說完的句子維持斷句、不補完整；語氣強弱照原文，原文非粗口時不用粗俗俚語。\n"
    "3. 口語意譯：填充音、擬態詞、語氣修正詞等需參考整句意譯。\n"
    "4. 禁止輸出：不用第一人稱代答、不加情境註解，不解釋、不反問、不說明。"
)


def _friendly_error(e: Exception) -> str:
    """把 SDK 的錯誤翻成使用者看得懂、知道怎麼處理的話；認不出來就照原文。"""
    status = getattr(e, "status_code", None)
    if status == 401 or (status == 400 and "key" in str(e).lower()):
        return t("API key 無效，請到設定視窗的「API key」分頁檢查")
    if status == 403:
        return t("API key 沒有使用權限（Gemini 需要開通付費）")
    if status == 429:
        return t("超過 API 用量上限，或請求太頻繁")
    if "Connection" in type(e).__name__ or "Timeout" in type(e).__name__:
        return t("網路連線失敗")
    return str(e)


_prompt_cache: tuple[float | None, str] = (None, "")


MULTI_SPEAKER_NOTE = "本場為多人對話，說話者會頻繁交替，請依每句語氣與人稱切換各自口吻，不要沿用前一句的語氣。"


def build_system_prompt(bg_note: str, tone_note: str) -> str:
    global _prompt_cache
    template = DEFAULT_SYSTEM_PROMPT
    if os.path.exists(SYSTEM_PROMPT_FILE):
        mtime = os.path.getmtime(SYSTEM_PROMPT_FILE)
        if _prompt_cache[0] == mtime:
            template = _prompt_cache[1]
        else:
            with open(SYSTEM_PROMPT_FILE, encoding="utf-8") as f:
                template = f.read().strip()
            _prompt_cache = (mtime, template)
    src, tgt = config.src_lang["name"], config.tgt_lang["name"]
    spoken = "中文" if config.tgt_lang["code"] == "zh" else tgt
    if config.MULTI_SPEAKER:     # 接在背景後面，本機的 system_prompt.txt 也吃得到
        bg_note += MULTI_SPEAKER_NOTE
    return template.format(src=src, tgt=tgt, spoken=spoken, bg_note=bg_note, tone_note=tone_note)


def _record_session(backend, in_tokens: int, out_tokens: int):
    """累加進本場總用量（含主翻譯、螢幕文字、聊天室）。"""
    with config._stats_lock:
        _session_stats["calls"] += 1
        _session_stats["input"] += in_tokens
        _session_stats["output"] += out_tokens
        _session_stats["cost"] += (in_tokens * backend.price_in + out_tokens * backend.price_out) / 1_000_000


def format_session_stats(backend) -> str:
    """本場累計的精簡統計，選單列和字幕紀錄共用。"""
    with config._stats_lock:
        calls, cost = _session_stats["calls"], _session_stats["cost"]
    if backend.price_in == 0 and backend.price_out == 0:
        if backend.name in ("ollama", "openai"):
            return t("本場：{n} 次呼叫（未計價）").format(n=calls)
        return t("本場：{n} 次呼叫（免費層）").format(n=calls)
    return t("本場：{n} 次呼叫｜${cost}").format(n=calls, cost=f"{cost:.4f}")


def translate(backend, source_text: str, context: str = "", history: list = None, tone: str = "") -> str:
    source_text, hits = apply_glossary_with_hits(source_text)  # 先替換人名，避免模型自行翻譯
    bg_note   = build_bg_note(context, config._auto_context)
    tone_note = f"說話者特徵：{tone}。" if tone else ""

    system_prompt = build_system_prompt(bg_note, tone_note)
    messages = []
    if history:
        for src, tgt in history:
            messages.append({"role": "user",      "content": f"翻譯：{src}"})
            messages.append({"role": "assistant", "content": tgt})
    hint = f"（保留{'、'.join(f'「{h}」' for h in hits)}）" if hits else ""
    messages.append({"role": "user", "content": f"翻譯{hint}：{source_text}"})

    try:
        text, in_tokens, out_tokens = backend.chat(system_prompt, messages)
        # 空回應也要計費：Gemini 偶發空生成會重送一次完整 prompt，兩次的 token
        # 都付了。在這之前 return 會讓 [統計] 的 $/hr 低估。
        report = None
        with config._stats_lock:
            _stats["calls"] += 1
            _stats["input"] += in_tokens
            _stats["output"] += out_tokens
            _session_stats["calls"] += 1
            _session_stats["input"] += in_tokens
            _session_stats["output"] += out_tokens
            _session_stats["cost"] += (in_tokens * backend.price_in + out_tokens * backend.price_out) / 1_000_000
            if _stats["since"] is None:
                _stats["since"] = datetime.now()
            elapsed = (datetime.now() - _stats["since"]).total_seconds()
            if elapsed >= 60:
                # 單價由 backend 提供，免費層為 0
                cost = (_stats["input"] * backend.price_in + _stats["output"] * backend.price_out) / 1_000_000
                if backend.price_in == 0 and backend.price_out == 0:
                    report = (f"[統計] 過去{elapsed:.0f}秒：{_stats['calls']}次呼叫"
                              f"（其中部分譯文 {_stats['partial']} 次；{backend.name}，免費層）")
                else:
                    report = (f"[統計] 過去{elapsed:.0f}秒：{_stats['calls']}次呼叫"
                              f"（其中部分譯文 {_stats['partial']} 次），"
                              f"${cost:.4f}（/hr ≈ ${cost * 3600 / elapsed:.3f}）")
                _stats.update({"calls": 0, "partial": 0, "input": 0, "output": 0, "since": datetime.now()})
        if not text:
            if report:
                print(report)
            return ""
        if report:
            print(report)
        return text
    except Exception as e:
        config.notify(f"[翻譯錯誤] {e}", t("翻譯失敗：{e}").format(e=_friendly_error(e)))
        return ""


def build_bg_note(context: str, auto: str) -> str:
    """組「內容背景：…。」這段。

    自動總結接在使用者手打的那段後面。手打的是錨點、永遠不被覆寫——總結錯了
    還有個底。兩段都空的時候整段省掉。
    """
    parts = [p for p in (context, auto) if p]
    return f"內容背景：{'。'.join(parts)}。" if parts else ""


def should_summarize(count: int, seen: int) -> bool:
    """這輪該不該重算背景總結。

    進度一定要用「累計定稿數」而不是 len(_recent)：_recent 是有上限的 deque，
    塞滿之後長度恆為 maxlen，差值永遠是 0，總結會在幾分鐘後永久停止更新。
    """
    return count - seen >= config.AUTO_CONTEXT_MIN_LINES


def auto_context_worker(backend, stop_event):
    """每 AUTO_CONTEXT_MINUTES 分鐘把最近的定稿總結成一句，寫進 _auto_context。

    刻意限制「專有名詞只能用詞彙表裡已有的」。總結若提到詞彙表外的名字，模型遇到
    辨識亂碼就會從那些名字裡挑一個填進去，而不帶總結的版本是老實保留原文的。等於
    總結放大了模型「願意猜」的傾向，直接牴觸 prompt 第 2 條拒絕腦補。反過來，詞彙表
    內的詞是正確歸一，因為那是已確認的對應。
    所以總結的作用限縮成「提醒模型這場會用到詞彙表的哪幾條」，不給新的猜測材料。

    曾經再加一道驗證：總結提到的譯名，其來源詞必須字面出現在那個視窗的原文裡，
    否則剔除。實測後移除——需要總結幫忙的情況正是「那個詞被聽錯了」，此時字面
    當然對不上，所以驗證專門砍掉最該留的詞。
    代價是模型偶爾會把沒出現過的詞彙表名字寫進總結；那種錯誤下一次刷新就會被蓋掉，
    而被誤剔的關鍵詞是每一次都少。
    """
    seen = 0
    while not stop_event.wait(config.AUTO_CONTEXT_MINUTES * 60):
        if not should_summarize(config._final_count, seen):
            continue            # 安靜時段沒內容可總結，保留舊的
        seen = config._final_count
        rows = list(_recent)
        # 不按長度排序：長的譯名是全名，而全名是 Whisper 不會寫出來的形式，
        # 照長度取前 60 等於系統性地優先餵給模型不會出現的名字，短的真名反而被擠掉
        vocab = "、".join(sorted(set(GLOSSARY.values()))[:60])
        tgt = config.tgt_lang["name"]
        system = (
            "你在維護即時字幕系統的「內容背景」欄位，它會被放進翻譯 prompt 當上下文。\n"
            "讀這段字幕，寫出現在在聊什麼。\n"
            f"1. 只寫一句、{config.AUTO_CONTEXT_MAXLEN}字以內、用{tgt}寫。\n"
            "2. 專有名詞只能用「可用詞彙」裡的。不在清單裡的人名、作品名一律不要寫。\n"
            "3. 原文是語音辨識結果、含錯誤，不要照抄明顯錯誤的詞。\n"
            "4. 直接輸出那一句，不要前綴、不要說明、不要引號。"
        )
        body = "可用詞彙：" + vocab + "\n\n" + "\n".join(f"{s}\n→{t}" for s, t in rows[-60:])
        try:
            text, n_in, n_out = backend.chat(system, [{"role": "user", "content": body}])
        except Exception as e:
            print(f"[警告] 背景總結失敗（保留舊的）：{e}")
            continue
        text = to_target(text).replace("\n", "").strip("「」\"'' 　。")
        if not text:
            continue
        config._auto_context = text[:config.AUTO_CONTEXT_MAXLEN]
        ts = datetime.now().strftime("%H:%M:%S")
        print(f"[背景] {config._auto_context}  (in={n_in} out={n_out})")
        # 也寫進 log：事後要追「當時餵了什麼背景」時，只印在終端是追不到的。
        # `#` 開頭不符合 `[時間] 原文 / 譯文` 的格式，既有解析會跳過。
        if config.log_file:
            with open(config.log_file, "a", encoding="utf-8") as f:
                f.write(f"# 背景 {ts} {config._auto_context}\n\n")
