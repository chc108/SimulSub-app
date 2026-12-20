"""把辨識、翻譯、字幕視窗串成整條流程，main() 在這裡。"""

import os
import re
import sys
import glob
import time
import wave
import queue
import signal
import threading
import subprocess
import numpy as np
from collections import deque
from datetime import datetime

from . import asr, config
from .config import (ROOT, SAMPLE_RATE, subtitle_queue, status_queue,
                     partial_queue, partial_trans_queue, _recent, _stats, _session_stats, load_config)
from .textproc import (srt_entry, load_glossary, glossary_path, glossary_names, is_hallucination, is_trivial, split_prompt_phrases, deduplicate_repetition,
                       clean_translation, to_target, looks_incomplete, split_sentences, common_prefix, should_retranslate,
                       pop_completed_prefix, strip_emitted_prefix, _emitted_cut)
from .asr import (SystemAudio, AudioPreprocessor, _init_vad, VadTracker, vad_worker, Segmenter,
                  transcribe_final, LiveTranscriber, AppleSpeechTranscriber, apple_speech_available, resample_poly)
from .llm import (create_backend, translate, auto_context_worker, translate_screen_text, translate_chat_text,
                  format_session_stats)
from .ui import SubtitleWindow, _startup_dialog
from .i18n import t


_speech_start = None    # 這句第一次上螢幕的時刻，給 SRT 當開始時間


def show_partial(source: str, tail: str):
    global _speech_start
    if _speech_start is None:
        _speech_start = time.time()
    partial_queue.put((source, tail))


def take_speech_start() -> float:
    global _speech_start
    start, _speech_start = _speech_start or time.time(), None
    return start


def print_result(source: str, translated: str, merged: bool = False, start: float = 0.0):
    ts = datetime.now().strftime("%H:%M:%S")
    indent = " " * (len(ts) + 2)
    print(f"[{ts}] {source}")
    print(f"{indent}{translated}")
    print()
    subtitle_queue.put((source, translated))
    if config.transcript_file:
        if not os.path.exists(config.transcript_file):
            os.makedirs(config.TRANSCRIPT_DIR, exist_ok=True)
            with open(config.transcript_file, "w", encoding="utf-8") as f:
                f.write(config.transcript_header)
        with open(config.transcript_file, "a", encoding="utf-8") as f:
            f.write(f"[{ts}] {source}\n" + (f"{indent}{translated}\n" if translated else "") + "\n")
        # 同名 .srt：時間從按開始算起，至少顯示 1 秒
        config.srt_count += 1
        begin = (start or time.time()) - config.transcript_start
        end = max(time.time() - config.transcript_start, begin + 1.0)
        with open(config.transcript_file[:-4] + ".srt", "a", encoding="utf-8") as f:
            f.write(srt_entry(config.srt_count, begin, end, source, translated))
    if config.log_file:
        # 合併來的定稿標 +：事後分析時長句與黏起來的句子在 log 裡長得一樣，分不出來
        mark = "+ " if merged else ""
        with open(config.log_file, "a", encoding="utf-8") as f:
            f.write(f"[{ts}] {mark}{source}\n{indent}{translated}\n\n")


class LatestOnly:
    """單槽信箱：只保留最新的一筆，舊的直接被蓋掉。

    部分譯文用不著排隊——講者已經講到下一句了，前一版的翻譯就沒有價值。
    `bump()` 遞增世代編號：定稿一出來，所有還在途的部分譯文就作廢，
    避免慢一步的部分結果蓋掉已經顯示的完整句（字幕往回跳）。
    """
    def __init__(self):
        self._lock = threading.Lock()
        self._value = None
        self._gen = 0
        self._event = threading.Event()

    def put(self, value):
        with self._lock:
            self._value = value
        self._event.set()

    def take(self, timeout):
        """回傳 (世代編號, 內容)；沒東西就回 (gen, None)。"""
        if not self._event.wait(timeout):
            with self._lock:
                return self._gen, None
        with self._lock:
            self._event.clear()
            v, self._value = self._value, None
            return self._gen, v

    def bump(self):
        with self._lock:
            self._gen += 1
            self._value = None

    def gen(self):
        with self._lock:
            return self._gen


def partial_translate_worker(backend, mailbox, stop_event, context="", tone=""):
    """背景執行緒：翻譯「講到一半」的部分原文。

    不帶也不寫回 history，避免暫時譯文污染 few-shot；
    同時最多只處理一個請求，期間若有更新的原文則直接丟棄過期結果。
    """
    while not stop_event.is_set():
        try:
            _translate_one_partial(backend, mailbox, context, tone)
        except Exception as e:
            # 不讓單次失敗殺掉整條執行緒——否則部分辨識還在跑、部分翻譯卻
            # 永遠停了，畫面上看起來像模型變慢，很難察覺。
            print(f"[警告] 部分翻譯失敗（略過這次）：{e}")


def _translate_one_partial(backend, mailbox, context, tone):
    """取一筆待翻的部分原文，翻完丟進 partial_trans_queue。"""
    gen, text = mailbox.take(timeout=0.2)
    if not text or config.paused.is_set():
        return
    with config._stats_lock:
        _stats["partial"] += 1
        _session_stats["partial"] += 1
    # 帶上最後一句定稿當上下文，讓同一段話的幾次部分譯文用詞一致。
    # 只用定稿是刻意的——它經過 clean_translation 閘門，不會帶進說明體。
    out = translate(backend, text, context, [config._last_final] if config._last_final else None, tone)
    if not out:
        return
    out, _ = clean_translation(to_target(out))
    # 只有「定稿已經出來了」才作廢；單純有更新的部分原文不必丟——
    # 內容是單調成長的，先顯示舊的一版仍然是往前走，而且更即時。
    if out and mailbox.gen() == gen:
        partial_trans_queue.put(out)


def make_emitter(backend, context, tone, partial_mailbox):
    """回傳 emit(source)：翻譯一句定稿並顯示。history 只活在這個閉包裡，Whisper 與 Gemini Live 共用。"""
    history = deque(maxlen=config.HISTORY_SIZE)

    def emit(source: str, merged: bool = False):
        """翻譯一句定稿並顯示。從兩個地方呼叫：拿到新段落、以及等待逾時。"""
        start = take_speech_start()
        if is_trivial(source) or config.paused.is_set():
            # 只顯示原文，不進 history
            if partial_mailbox is not None:
                partial_mailbox.bump()
            print_result(source, "", merged, start)
            return
        _t0 = time.time()
        translated = translate(backend, source, context, list(history), tone)
        _dt = time.time() - _t0
        if _dt > 3.0:
            print(f"[慢] 翻譯 {_dt:.1f}s：{source[:20]}")
        raw_translated = to_target(translated)
        translated, is_clean = clean_translation(raw_translated)
        if not translated:
            # 印出模型的原始輸出，不然只看到原文完全無從判斷為什麼被丟掉
            print(f"[過濾] 譯文清洗後無有效內容：{source[:30]} → {raw_translated[:50]!r}")
            return
        if not is_clean:
            # 顯示得出來就顯示，但不讓它污染 few-shot
            print(f"[警告] 譯文已清洗，未進 history：{raw_translated[:60]!r}")
        else:
            history.append((source, translated))
            config._last_final = (source, translated)
            _recent.append((source, translated))   # 給自動背景總結用
            config._final_count += 1
        if partial_mailbox is not None:
            # 等到定稿真的要上螢幕才作廢：放在音訊抵達處會丟掉句末最完整的那版部分譯文
            partial_mailbox.bump()
        print_result(source, translated, merged, start)

    return emit


def worker(audio_queue: queue.Queue, backend, context: str = "", whisper_prompt: str = "",
           tone: str = "", get_buffer=None, partial_mailbox=None):
    """背景執行緒：辨識 + 翻譯。

    ⚠️ MLX/Metal 不是 thread-safe，兩條執行緒同時呼叫 transcribe 會讓 Metal
    command buffer 崩潰（failed assertion _status < MTLCommandBufferStatusCommitted）。
    所以定稿辨識和部分辨識都收在這一條執行緒裡：定稿優先，沒有待辦時才做部分辨識。
    """
    import mlx_whisper

    # app 沒有終端機：載入（第一次要下載 1.5 GB）期間字幕視窗持續顯示狀態
    from huggingface_hub import try_to_load_from_cache
    cached = any(isinstance(try_to_load_from_cache(config.MODEL, f), str)
                 for f in ("weights.safetensors", "weights.npz"))     # 舊的 mlx 模型用 npz
    msg = t("載入 Whisper 模型中…") if cached else t("下載 Whisper 模型中（約 1.5 GB，只有第一次）…")
    config.notify(f"載入 Whisper 模型中（首次需下載，約需 1~2 分鐘）...\n  {config.MODEL}", msg)
    loaded = threading.Event()
    threading.Thread(target=lambda: [status_queue.put(msg) for _ in iter(lambda: loaded.wait(8), True)],
                     daemon=True).start()
    try:
        _ = mlx_whisper.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32),
                                    language=config.src_lang["code"],
                                    path_or_hf_repo=config.MODEL)
    except Exception as e:
        loaded.set()
        status_queue.put(t("Whisper 模型載入失敗，請檢查網路連線"))
        # 這條執行緒死掉的話，GUI 還開著但永遠不會有字幕，使用者只會看到
        # 「載入中」卡住而不知道為什麼。所以要明講。
        print(f"\n[致命] Whisper 模型載入失敗：{e}")
        print(f"[致命] 模型名稱：{config.MODEL}")
        print("[致命] 請檢查網路連線，或 config.json 的 whisper_model 是否拼錯。")
        return
    loaded.set()
    print("模型載入完成，開始監聽音訊...\n")

    prompt_phrases = split_prompt_phrases(whisper_prompt)
    partial_min = int(config.PARTIAL_MIN_SECONDS * SAMPLE_RATE)
    last_partial = ""
    last_confirmed = ""
    last_translated = ""
    next_partial_at = 0.0
    pending = None          # (原文, 暫存時刻)：判定沒說完，等下一段接上

    emit = make_emitter(backend, context, tone, partial_mailbox)

    while True:
        try:
            audio_chunk = audio_queue.get(timeout=0.05)
        except queue.Empty:
            # 暫存的等不到下一段就單獨送出，不能無限等
            if pending is not None and time.time() - pending[1] >= config.MERGE_WAIT_SECONDS:
                held, pending = pending[0], None
                try:
                    emit(held)
                except Exception as e:
                    # 這裡不接住的話例外會穿出 while，worker 執行緒無聲死亡
                    config.notify(f"[錯誤] {e}", t("錯誤：{e}").format(e=e))
                continue
            # 沒有定稿待辦 → 利用空檔對「成長中」的緩衝做一次部分辨識。
            # 只顯示原文、不送翻譯，所以零 API 成本。
            if get_buffer is None or time.time() < next_partial_at:
                continue
            next_partial_at = time.time() + config.PARTIAL_INTERVAL
            chunks = get_buffer()
            if sum(len(c) for c in chunks) < partial_min:
                last_partial = ""       # 緩衝已清空（語句定稿），重置比對基準
                last_confirmed = ""
                last_translated = ""
                continue
            try:
                p16k = resample_poly(np.concatenate(chunks), up=1, down=3).astype(np.float32)
                ppeak = np.max(np.abs(p16k))
                if ppeak > 1.0:
                    p16k /= ppeak
                # 刻意不帶 initial_prompt：部分結果反正會被覆蓋，不值得冒 prompt 回吐幻覺的風險
                presult = mlx_whisper.transcribe(
                    p16k, language=config.src_lang["code"], path_or_hf_repo=config.MODEL
                )
                ptext = presult["text"].strip()
                psegs = presult.get("segments", [])
            except Exception:
                continue
            # 跟定稿同一道垃圾過濾。少了它，重複性幻覺會整段閃在螢幕上
            if psegs and (psegs[0].get("no_speech_prob", 0.0) > 0.6
                          or psegs[0].get("compression_ratio", 1) > 2.0
                          or psegs[0].get("avg_logprob", 0.0) < -1.2):
                continue
            ptext = deduplicate_repetition(re.sub('[w\uff57]{2,}', '', ptext).strip())
            if ptext and not is_hallucination(ptext):
                # 只有連續兩次一致的前綴算「已確認」，尾巴還可能被下一輪推翻。
                # 兩次完全一致是最強的確認訊號，整段都算已確認——原本在這裡
                # 整輪跳過，說話者在句中停頓時（約佔 22%）最後幾個字要等定稿
                # 才補上，句末那版部分譯文也不會被請求。
                same = ptext == last_partial
                confirmed = ptext if same else common_prefix(last_partial, ptext)
                if same and confirmed == last_confirmed:
                    continue        # 這一輪完全沒有新資訊
                last_partial = ptext
                last_confirmed = confirmed
                # 有暫存的前半句就接在前面，否則這段期間的部分字幕是一句沒有頭的話
                held = pending[0] if pending is not None else ""
                show_partial(held + confirmed, ptext[len(confirmed):])
                # 只翻譯已確認的部分——翻了未確認的尾巴，下一輪被推翻就白花錢
                if partial_mailbox is not None and should_retranslate(confirmed, last_translated):
                    last_translated = confirmed
                    partial_mailbox.put(held + confirmed)
            continue

        if audio_chunk is None:
            if pending is not None:     # 結束前還在等下一句的半句，照樣送出
                try:
                    emit(pending[0])
                except Exception as e:
                    config.notify(f"[錯誤] {e}", t("錯誤：{e}").format(e=e))
            break
        last_partial = ""
        last_confirmed = ""
        last_translated = ""

        try:
            source = transcribe_final(audio_chunk, whisper_prompt, prompt_phrases)
            if not source:
                if pending is None:
                    take_speech_start()     # 被濾掉的雜音不能把開始時間留給下一句
                continue

            was_merged = pending is not None
            if was_merged:
                source = pending[0] + source
                pending = None
            # 只合併一次：合過之後即使還是沒說完也照樣送出，否則會一直等下去
            if not was_merged and config.MERGE_WAIT_SECONDS > 0 and looks_incomplete(source):
                pending = (source, time.time())
                continue
            show_partial(source, "")   # 原文先上螢幕，不等 LLM
            emit(source, merged=was_merged)

        except Exception as e:
            config.notify(f"[錯誤] {e}", t("錯誤：{e}").format(e=e))


def live_worker(live: LiveTranscriber, backend, context: str = "", tone: str = "",
                partial_mailbox=None):
    """背景執行緒：把 Gemini Live 的暫時結果當部分字幕、定稿送翻譯。"""
    emit = make_emitter(backend, context, tone, partial_mailbox)
    last_partial = last_confirmed = last_translated = ""
    pending = None          # (原文, 暫存時刻)：判定沒說完，等下一句接上；跟 Whisper 路線同一套
    emitted_prefix = ""     # 這段話裡已經從暫時結果提前送翻的前段，定稿來時要扣掉
    old_emitted = ""        # 換線前舊連線還沒收到定稿時暫存它的已送前段
    while True:
        try:
            ev = live.events.get(timeout=0.2)
        except queue.Empty:
            if pending is not None and time.time() - pending[1] >= config.MERGE_WAIT_SECONDS:
                held, pending = pending[0], None
                try:
                    emit(held)
                except Exception as e:
                    config.notify(f"[錯誤] {e}", t("錯誤：{e}").format(e=e))
            continue
        if ev is None:
            if pending is not None:     # 結束前還在等下一句的半句，照樣送出
                try:
                    emit(pending[0])
                except Exception as e:
                    config.notify(f"[錯誤] {e}", t("錯誤：{e}").format(e=e))
            break
        kind, text = ev
        if kind == "rotate":
            old_emitted, emitted_prefix = emitted_prefix, ""
            last_partial = last_confirmed = last_translated = ""
            continue
        # 暫時結果每次更新的接縫會留空格，日文裡的空格拿掉
        # 上一句的句點偶爾會落到下一句開頭，也拿掉
        text = re.sub(r" (?=[^\x00-\x7f])|(?<=[^\x00-\x7f]) ", "", text).strip().lstrip("。、？！")
        if kind in ("final", "stale_final"):
            if kind == "final":
                last_partial = last_confirmed = last_translated = ""
                text, emitted_prefix = strip_emitted_prefix(text, emitted_prefix), ""
            else:
                text, old_emitted = strip_emitted_prefix(text, old_emitted), ""
            clean = "" if not text or is_hallucination(text) else deduplicate_repetition(text)
            if not clean or is_hallucination(clean):
                if pending is None:
                    take_speech_start()     # 被濾掉的雜音不能把開始時間留給下一句
                continue
            text = clean
            was_merged = pending is not None
            if was_merged:
                text, pending = pending[0] + text, None
            # 只合併一次：合過之後即使還是沒說完也照樣送出
            elif config.MERGE_WAIT_SECONDS > 0 and looks_incomplete(text):
                pending = (text, time.time())
                continue
            parts = split_sentences(text)
            shown_at = 0.0
            for i, part in enumerate(parts):
                if i > 0:
                    # 字幕框只有兩行：上一段至少停留一下再換，但有新語音進來就不等
                    dwell = min(2.2, max(1.2, len(parts[i - 1]) * 0.06))
                    while time.time() - shown_at < dwell and live.events.empty():
                        time.sleep(0.1)
                show_partial(part, "")   # 原文先上螢幕，不等 LLM
                try:
                    emit(part, merged=was_merged and i == 0)
                except Exception as e:
                    config.notify(f"[錯誤] {e}", t("錯誤：{e}").format(e=e))
                shown_at = time.time()
            continue
        # 跟 Whisper 的部分辨識同一套：連續兩次一致的前綴才算已確認
        same = text == last_partial
        confirmed = text if same else common_prefix(last_partial, text)
        if same and confirmed == last_confirmed:
            continue
        last_partial, last_confirmed = text, confirmed
        # 多人連續講話時 Live 可能二三十秒都不給定稿：句尾後面已經接著下一句，就先把說完的送翻
        head, emitted_prefix = pop_completed_prefix(confirmed, emitted_prefix)
        head = "" if not head or is_hallucination(head) else deduplicate_repetition(head)
        if head and not is_hallucination(head):
            was_merged = pending is not None
            if was_merged:
                head, pending = pending[0] + head, None
            for i, part in enumerate(split_sentences(head)):
                show_partial(part, "")
                try:
                    emit(part, merged=was_merged and i == 0)
                except Exception as e:
                    config.notify(f"[錯誤] {e}", t("錯誤：{e}").format(e=e))
            last_translated = ""
        if _emitted_cut(confirmed, emitted_prefix) is None:
            continue    # 已送前段被 Live 改寫得認不出來：不更新部分字幕、不送部分翻譯，等定稿
        rest = strip_emitted_prefix(confirmed, emitted_prefix)
        if not is_hallucination(rest):
            rest_disp = deduplicate_repetition(rest)
            held = pending[0] if pending is not None else ""
            show_partial(held + rest_disp, text[len(confirmed):])
            if partial_mailbox is not None and should_retranslate(rest_disp, last_translated):
                last_translated = rest_disp
                partial_mailbox.put(held + rest_disp)


_REOPEN = 75    # 子程式要求重開設定視窗時的結束碼


def main():
    if not config.FROZEN and not os.environ.get("SIMULSUB_CHILD"):
        # 終端機執行：這層只負責開子程式、重開設定。用過收音的程式再開的子程式收不到聲音，
        # 所以每次都由這個沒碰過收音的程式來開；Ctrl+C 交給子程式處理
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        while True:
            code = subprocess.call([sys.executable] + sys.argv, env={**os.environ, "SIMULSUB_CHILD": "1"})
            if code != _REOPEN:
                sys.exit(code)
    session_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    config.log_file = os.path.join(ROOT, f"log_{session_ts}.txt")

    # 清理舊 log，只保留最新 10 個
    log_dir = os.path.dirname(config.log_file) or "."
    old_logs = sorted(glob.glob(os.path.join(log_dir, "log_*.txt")))
    for old in old_logs[:-10]:
        try:
            os.remove(old)
        except OSError:
            pass
    # 錄音也只留最新 10 個；只比對程式取的檔名，改過名的（rec_test_*）和正在重播的不動
    digits = "[0-9]" * 8 + "_" + "[0-9]" * 6
    replaying = os.path.abspath(load_config().get("replay_audio", ""))
    for old in sorted(glob.glob(os.path.join(log_dir, f"rec_{digits}.wav")))[:-10]:
        if os.path.abspath(old) != replaying:
            try:
                os.remove(old)
            except OSError:
                pass
    # 字幕紀錄只留 14 天；只比對程式自己取的檔名，不動使用者放進去的其他檔案
    for old in glob.glob(os.path.join(config.TRANSCRIPT_DIR, "????-??-?? ??????.txt")) + \
            glob.glob(os.path.join(config.TRANSCRIPT_DIR, "????-??-?? ??????.srt")):
        try:
            if time.time() - os.path.getmtime(old) > 14 * 86400:
                os.remove(old)
        except OSError:
            pass

    startup = _startup_dialog()
    if startup is None:
        sys.exit(0)
    config.src_lang, config.tgt_lang, context, whisper_prompt, tone = startup

    _cfg = load_config()
    config.MODEL = _cfg.get("whisper_model") or config.MODEL
    chosen_asr = _cfg.get("asr_backend", config.ASR_BACKEND)
    if chosen_asr == "whisper" and not config.HAS_WHISPER:
        chosen_asr = "gemini_live"
    elif chosen_asr == "apple_speech" and not apple_speech_available():
        chosen_asr = "gemini_live"
    config.ASR_BACKEND = chosen_asr
    config.apply_overrides(_cfg)
    config.apply_multi_speaker(_cfg)
    print(f"串流設定：首次辨識 {config.PARTIAL_MIN_SECONDS}s / 更新間隔 {config.PARTIAL_INTERVAL}s / "
          f"重翻門檻 {config.PARTIAL_GROWTH}字 / 定稿停留 {config.FINAL_HOLD}s")

    src, tgt = config.src_lang["code"], config.tgt_lang["code"]
    name = _cfg.get("glossary", {}).get(f"{src}_{tgt}", "")
    if name not in glossary_names(ROOT, src, tgt):
        name = ""
    config.GLOSSARY_FILE = glossary_path(ROOT, src, tgt, name)
    print(f"詞彙表：{name or '預設'}")
    print(f"\n語言設定：{config.src_lang['name']} → {config.tgt_lang['name']}\n")

    load_glossary()

    backend = create_backend()
    print(f"翻譯後端：{backend.name}（{backend.model}）")

    # 錄音／重播：同一段音訊可以換模型、換 prompt 重跑完整流程，比離線抽句更接近實際觀看
    record_path = os.path.join(ROOT, f"rec_{session_ts}.wav") if _cfg.get("record_audio") else ""
    replay_path = _cfg.get("replay_audio", "")
    if not replay_path:     # 重播是測試，不留字幕紀錄
        now = datetime.now()
        config.transcript_file = os.path.join(config.TRANSCRIPT_DIR, f"{now:%Y-%m-%d %H%M%S}.txt")
        config.transcript_start = now.timestamp()
        config.srt_count = 0
        config.transcript_header = (f"SimulSub 字幕紀錄　{now:%Y-%m-%d %H:%M}　"
                                    f"{config.src_lang['name']} → {config.tgt_lang['name']}\n"
                                    + (f"內容背景：{context}\n" if context else "") + "\n")

    # 把後端寫進 log 開頭，之後任何 log 都自我標識（分析舊 log 時才知道是哪個
    # 模型譯的）。這行不符合 `[時間] 原文 / 譯文` 的格式，解析時會被跳過。
    with open(config.log_file, "a", encoding="utf-8") as f:
        f.write(f"# llm={backend.name}/{backend.model}\n\n")
        f.write(f"# lang={config.src_lang['code']}_{config.tgt_lang['code']}\n\n")
        if replay_path:
            f.write(f"# replay={replay_path}\n\n")
        if config.ASR_BACKEND != "whisper":
            f.write(f"# asr={config.ASR_BACKEND}\n\n")

    audio_queue = queue.Queue(maxsize=10)
    segmenter = Segmenter()

    live = None
    if config.ASR_BACKEND == "gemini_live":
        api_key = os.getenv("FREE_TIER_GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            print("錯誤：請在設定視窗的「API key」分頁填入 Gemini API key")
            sys.exit(1)
        # Whisper prompt 欄位本來就是頓號分隔的詞表，直接當自訂詞彙
        vocab = [v.strip() for v in re.split(r"[、，,\n]+", whisper_prompt) if v.strip()]
        live = LiveTranscriber(api_key, config.src_lang["code"], vocab)
        print(f"辨識後端：gemini-transcribe-live-1（自訂詞彙 {len(vocab)} 個）")
    elif config.ASR_BACKEND == "apple_speech":
        live = AppleSpeechTranscriber(config.src_lang["code"])
        print("辨識後端：Apple SpeechAnalyzer（本機串流）")
    else:
        _init_vad()
    vad = VadTracker() if asr._vad_available and live is None else None
    vad_queue = queue.Queue(maxsize=4)
    if vad is not None:
        threading.Thread(target=vad_worker, args=(vad_queue, vad), daemon=True).start()

    stop_event = threading.Event()
    if config.AUTO_CONTEXT:
        print(f"自動背景：每 {config.AUTO_CONTEXT_MINUTES} 分鐘更新一次（需累積 ≥{config.AUTO_CONTEXT_MIN_LINES} 句）")
        threading.Thread(target=auto_context_worker, args=(backend, stop_event),
                         daemon=True).start()
    partial_mailbox = LatestOnly() if config.PARTIAL_TRANSLATE else None
    if partial_mailbox is not None:
        threading.Thread(
            target=partial_translate_worker,
            args=(backend, partial_mailbox, stop_event, context, tone),
            daemon=True
        ).start()

    if live is not None:
        threading.Thread(target=live_worker, args=(live, backend, context, tone, partial_mailbox),
                         daemon=True).start()
    else:
        threading.Thread(
            target=worker,
            args=(audio_queue, backend, context, whisper_prompt, tone,
                  segmenter.snapshot, partial_mailbox),
            daemon=True
        ).start()

    preprocessor = AudioPreprocessor(SAMPLE_RATE)
    rec_queue = queue.Queue() if record_path else None

    def rec_writer():
        with wave.open(record_path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SAMPLE_RATE)
            while (c := rec_queue.get()) is not None:
                w.writeframes((np.clip(c, -1, 1) * 32767).astype(np.int16).tobytes())

    def callback(indata, frames, time_info, status):
        raw_chunk = indata[:, 0].copy()
        if rec_queue is not None:
            rec_queue.put_nowait(raw_chunk)
        chunk = preprocessor.process(raw_chunk)
        if live is not None:
            live.push(chunk)
            return
        if vad is not None:
            try:
                vad_queue.put_nowait(chunk)
            except queue.Full:
                pass
        all_audio = segmenter.push(chunk, vad)
        if all_audio is not None:
            if audio_queue.full():
                try:
                    audio_queue.get_nowait()
                except queue.Empty:
                    pass
            audio_queue.put(all_audio)

    def _put_sentinel(q):
        try:
            q.put_nowait(None)
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass
            try:
                q.put_nowait(None)
            except queue.Full:
                pass

    def audio_recorder():
        try:
            capture = SystemAudio(lambda chunk: callback(chunk[:, None], len(chunk), None, None),
                                  _cfg.get("audio_app", ""))
            capture.start()
            stop_event.wait()
            capture.stop()
        except Exception as e:
            config.notify(f"\n音訊錄製停止：{e}", t("收音停止：{e}").format(e=e))
        finally:
            if live is not None:
                live.push(None)
            else:
                _put_sentinel(audio_queue)

    def audio_replay():
        """照實際時間速度播放錄音，同一個 block 同時餵給 callback，字幕和聲音同步。"""
        try:
            import sounddevice as sd    # 載入要 0.2 秒，只有重播錄音時用得到
            with wave.open(replay_path) as w:
                assert w.getframerate() == SAMPLE_RATE and w.getnchannels() == 1, "只支援 record_audio 錄的 48kHz 單聲道 wav"
                data = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
            pos = [0]

            def out_cb(outdata, frames, time_info, status):
                block = data[pos[0]:pos[0] + frames]
                pos[0] += frames
                outdata[:] = 0
                outdata[:len(block)] = block[:, None]
                if len(block):
                    callback(block[:, None], len(block), time_info, status)
                if len(block) < frames:
                    raise sd.CallbackStop

            with sd.OutputStream(samplerate=SAMPLE_RATE, channels=2, dtype="float32",
                                 blocksize=1024, callback=out_cb) as stream:
                while stream.active and not stop_event.is_set():
                    time.sleep(0.2)
            print("\n重播結束")
        except Exception as e:
            config.notify(f"\n重播失敗：{e}", t("重播失敗：{e}").format(e=e))
        finally:
            if live is not None:
                live.push(None)
            else:
                _put_sentinel(audio_queue)

    if record_path:
        rec_thread = threading.Thread(target=rec_writer, daemon=True)
        rec_thread.start()
        print(f"錄音中：{record_path}")
    if replay_path:
        print(f"重播：{replay_path}")
    if not replay_path:
        print(f"收音：{(_cfg.get('audio_app_name') or '系統聲音')}（ScreenCaptureKit）")
    print("在字幕上按右鍵選「結束 SimulSub」，或在這裡按 Ctrl+C 停止\n")
    threading.Thread(target=audio_replay if replay_path else audio_recorder, daemon=True).start()

    reopen = False
    try:
        reopen = SubtitleWindow(lambda text: translate_screen_text(backend, text),
                                lambda text: translate_chat_text(backend, text, context),
                                lambda: format_session_stats(backend)).run()
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        if live is not None and hasattr(live, "close"):
            live.close()
        if record_path:
            rec_queue.put(None)
            rec_thread.join(timeout=5)   # wav 檔頭在關檔時才寫入長度，沒等到檔案會壞
        if config.transcript_file and os.path.exists(config.transcript_file) and _session_stats["calls"]:
            with open(config.transcript_file, "a", encoding="utf-8") as f:
                f.write(f"\n[統計] {format_session_stats(backend)}\n")
    if reopen:
        # 開一個新程式重新從設定視窗開始，背景執行緒與全域狀態就不必逐一重設。
        # 不用 exec 原地重啟：同一個 pid 再建的選單列圖示不會顯示
        if config.FROZEN:
            subprocess.Popen(["open", "-n", sys.executable.rsplit("/Contents/MacOS/", 1)[0]])
        else:
            sys.exit(_REOPEN)
