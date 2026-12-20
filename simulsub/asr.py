"""語音辨識：音訊裝置、VAD、切段、Whisper 定稿辨識、Gemini Live。"""

import os
import collections
import platform
import re
import shutil
import subprocess
import json
import queue
import threading
import time
import numpy as np
from websockets.exceptions import ConnectionClosed

from . import config
from .i18n import t
from .config import (SAMPLE_RATE, SILENCE_WINDOW, SILENCE_THRESHOLD, VAD_SPEECH_THRESHOLD,
                     VAD_SILENCE_THRESHOLD, VAD_SR, VAD_CHUNK)
from .textproc import deduplicate_repetition, is_hallucination, is_prompt_echo


def resample_poly(x, up, down):
    """scipy.signal 光載入就要 0.6 秒：用到才載，設定視窗開得比較快。"""
    from scipy.signal import resample_poly as _resample_poly
    return _resample_poly(x, up, down)


class AudioPreprocessor:
    """串流音訊前處理：有狀態 100Hz 高通濾波（削低頻 BGM 轟鳴，保留濾波器延遲線不產生爆音）。

    刻意不做動態 AGC：會把輕聲母音的起音壓平或削波而誤辨，無人聲時還會放大背景音樂送進辨識模型。
    """

    def __init__(self, sample_rate: int = SAMPLE_RATE, highpass_hz: float = 100.0):
        from scipy.signal import butter, sosfilt, sosfilt_zi
        self._sos = butter(4, highpass_hz, btype="highpass", fs=sample_rate, output="sos")
        self._sosfilt = sosfilt
        self._zi = sosfilt_zi(self._sos).astype(np.float32) * 0.0

    def process(self, chunk: np.ndarray) -> np.ndarray:
        if len(chunk) == 0:
            return chunk
        hp, self._zi = self._sosfilt(self._sos, chunk.astype(np.float32, copy=False), zi=self._zi)
        return hp.astype(np.float32, copy=False)


def _sck_content():
    """ScreenCaptureKit 看得到的螢幕、app、視窗；沒有「螢幕與系統錄音」權限時回傳 None。"""
    import ScreenCaptureKit as S
    done, box = threading.Event(), {}

    def handler(content, err):
        box["content"] = content
        done.set()
    S.SCShareableContent.getShareableContentWithCompletionHandler_(handler)
    done.wait(10)
    return box.get("content")


def _sck_display():
    """取得第一個螢幕給 ScreenCaptureKit 用；沒有權限時回傳 None。"""
    content = _sck_content()
    return content.displays()[0] if content is not None and content.displays() else None


def audio_apps() -> list[tuple[str, str]]:
    """目前開著、在 Dock 有圖示的 app：[(bundle id, 名稱)]，給「收音」選單用。"""
    import AppKit
    apps = {a.bundleIdentifier(): a.localizedName()
            for a in AppKit.NSWorkspace.sharedWorkspace().runningApplications()
            if a.activationPolicy() == AppKit.NSApplicationActivationPolicyRegular
            and a.bundleIdentifier() and a.processIdentifier() != os.getpid()}
    return sorted(apps.items(), key=lambda kv: kv[1].lower())


_sck_output_class = None


class SystemAudio:
    """用 ScreenCaptureKit 擷取系統播放的聲音：喇叭照常出聲。

    on_chunk 收到 48kHz 單聲道 float32。
    影像設成 2x2、每秒 1 張且不接收，只為了滿足 SCStream 一定要有的螢幕來源。
    """
    def __init__(self, on_chunk, app_bundle: str = ""):
        global _sck_output_class
        import objc
        import ScreenCaptureKit as S
        import CoreMedia as C
        from Foundation import NSObject
        if _sck_output_class is None:
            class _Output(NSObject, protocols=[objc.protocolNamed("SCStreamOutput")]):
                def stream_didOutputSampleBuffer_ofType_(self, stream, sbuf, kind):
                    if kind != S.SCStreamOutputTypeAudio:
                        return
                    block = C.CMSampleBufferGetDataBuffer(sbuf)
                    if block is None:
                        return
                    length = C.CMBlockBufferGetDataLength(block)
                    if length <= 0:
                        return
                    _, data = C.CMBlockBufferCopyDataBytes(block, 0, length, None)
                    self.on_chunk(np.frombuffer(bytes(data), np.float32).copy())
            _sck_output_class = _Output

        content = _sck_content()
        if content is None or not content.displays():
            raise RuntimeError("無法擷取系統聲音：沒有「螢幕與系統錄音」權限")
        display = content.displays()[0]
        cfg = S.SCStreamConfiguration.alloc().init()
        cfg.setCapturesAudio_(True)
        cfg.setSampleRate_(SAMPLE_RATE)
        cfg.setChannelCount_(1)
        cfg.setExcludesCurrentProcessAudio_(True)
        cfg.setWidth_(2)
        cfg.setHeight_(2)
        cfg.setMinimumFrameInterval_(C.CMTimeMake(1, 1))
        if app_bundle:     # 只收這個 app 的聲音
            apps = [a for a in content.applications() if a.bundleIdentifier() == app_bundle]
            if not apps:
                raise RuntimeError(f"無法擷取聲音：{app_bundle} 沒有開著")
            flt = S.SCContentFilter.alloc().initWithDisplay_includingApplications_exceptingWindows_(display, apps, [])
        else:
            flt = S.SCContentFilter.alloc().initWithDisplay_excludingWindows_(display, [])
        self._stream = S.SCStream.alloc().initWithFilter_configuration_delegate_(flt, cfg, None)
        self._output = _sck_output_class.alloc().init()
        self._output.on_chunk = on_chunk
        ok, err = self._stream.addStreamOutput_type_sampleHandlerQueue_error_(
            self._output, S.SCStreamOutputTypeAudio, None, None)
        if not ok:
            raise RuntimeError(f"無法擷取系統聲音：{err}")

    def _wait(self, call):
        done, box = threading.Event(), {}

        def handler(err):
            box["err"] = err
            done.set()
        call(handler)
        done.wait(10)
        if box.get("err") is not None:
            raise RuntimeError(f"系統聲音擷取失敗：{box['err']}")

    def start(self):
        self._wait(self._stream.startCaptureWithCompletionHandler_)

    def stop(self):
        self._wait(self._stream.stopCaptureWithCompletionHandler_)


_vad_model = None
_vad_available = False


def _init_vad() -> bool:
    global _vad_model, _vad_available
    try:
        import torch
        model, _ = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            verbose=False,
        )
        model.eval()
        _vad_model = model
        _vad_available = True
        print("[VAD] Silero VAD 載入成功")
        return True
    except Exception as e:
        print(f"[VAD] 載入失敗，使用 RMS fallback：{e}")
        _vad_available = False
        return False


class VadTracker:
    """語音機率 EMA 與峰值。"""
    EMA_ALPHA = 0.6

    def __init__(self):
        self.residual = np.array([], dtype=np.float32)
        self.speech = 0.0   # 最近一次的 EMA
        self.peak = 0.0     # 上次切段以來的最高 EMA，由 Segmenter 歸零
        self._lock = threading.Lock()

    def update(self, chunk_48k: np.ndarray):
        import torch
        chunk_16k = resample_poly(chunk_48k, up=1, down=3).astype(np.float32)
        combined = np.concatenate([self.residual, chunk_16k])
        idx = 0
        with self._lock:
            ema_prob = self.speech
            peak = self.peak
        while idx + VAD_CHUNK <= len(combined):
            seg = combined[idx:idx + VAD_CHUNK]
            tensor = torch.from_numpy(seg).unsqueeze(0)
            with torch.no_grad():
                prob = _vad_model(tensor, VAD_SR).item()
            ema_prob = self.EMA_ALPHA * prob + (1 - self.EMA_ALPHA) * ema_prob
            if ema_prob > peak:
                peak = ema_prob
            idx += VAD_CHUNK
        self.residual = combined[idx:]
        with self._lock:
            self.speech = ema_prob
            if peak > self.peak:
                self.peak = peak

    def state(self) -> tuple[float, float]:
        with self._lock:
            return self.speech, self.peak

    def reset_peak(self):
        with self._lock:
            self.peak = 0.0


def vad_worker(vad_queue: queue.Queue, vad: VadTracker):
    """背景執行緒：即時更新語音機率 EMA 與峰值"""
    while True:
        try:
            chunk_48k = vad_queue.get(timeout=1.0)
        except queue.Empty:
            continue
        if chunk_48k is None:
            break
        vad.update(chunk_48k)


class Segmenter:
    """累積音訊、決定在哪裡切段。"""

    def __init__(self):
        self.buffer = []
        self._lock = threading.Lock()

    def snapshot(self) -> list[np.ndarray]:
        with self._lock:
            return list(self.buffer)

    def _recent_rms(self, n_samples: int) -> float:
        """從 buffer 尾端取最近 n_samples 算 RMS，不必每次都串接整段音訊。"""
        need = n_samples
        sq = 0.0
        count = 0
        for b in reversed(self.buffer):
            if need <= 0:
                break
            part = b[-need:] if len(b) > need else b
            sq += float(np.dot(part, part))
            count += len(part)
            need -= len(part)
        return float(np.sqrt(sq / count)) if count else 0.0

    def push(self, chunk: np.ndarray, vad: VadTracker | None) -> np.ndarray | None:
        """加入一塊音訊；該切且有語音時回傳整段，否則回傳 None"""
        with self._lock:
            self.buffer.append(chunk)
            total = sum(len(b) for b in self.buffer)
            if total < int(config.MIN_CHUNK_SECONDS * SAMPLE_RATE):
                return None
            max_samples = int(config.MAX_CHUNK_SECONDS * SAMPLE_RATE)
            if vad is not None:
                speech, peak = vad.state()
                is_pause = speech < VAD_SILENCE_THRESHOLD
                if not (is_pause or total >= max_samples):
                    return None
                has_speech = peak >= VAD_SPEECH_THRESHOLD
                vad.reset_peak()
                if not has_speech:
                    self.buffer.clear()
                    return None
                all_audio = np.concatenate(self.buffer)
                self.buffer.clear()
                return all_audio
            is_pause = self._recent_rms(int(SILENCE_WINDOW * SAMPLE_RATE)) < SILENCE_THRESHOLD
            if not (is_pause or total >= max_samples):
                return None
            all_audio = np.concatenate(self.buffer)
            self.buffer.clear()
            if np.sqrt(np.mean(all_audio ** 2)) >= SILENCE_THRESHOLD:
                return all_audio
            return None


def transcribe_final(audio_chunk: np.ndarray, whisper_prompt: str, prompt_phrases: list) -> str:
    """定稿辨識加上所有幻覺過濾；被濾掉回傳空字串。必須在 worker 那條執行緒呼叫（MLX 不是 thread-safe）。"""
    import mlx_whisper
    # 48kHz → 16kHz
    audio_16k = resample_poly(audio_chunk, up=1, down=3).astype(np.float32)
    peak = np.max(np.abs(audio_16k))
    if peak > 1.0:
        audio_16k /= peak
    # 給純量關掉溫度 fallback：全部不合格時它會回傳最隨機的結果，幻覺過濾攔不住
    result = mlx_whisper.transcribe(
        audio_16k,
        language=config.src_lang["code"],
        path_or_hf_repo=config.MODEL,
        initial_prompt=whisper_prompt or None,
        temperature=0.0
    )
    source = result["text"].strip()
    # 連續的 w 是笑聲符號，不是內容
    source = re.sub('[w\uff57]{2,}', '', source).strip()
    segments = result.get("segments", [])
    no_speech_prob = segments[0].get("no_speech_prob", 0.0) if segments else 0.0
    if segments:
        compression = segments[0].get("compression_ratio", 1) > 2.0
        # temperature 固定 0.0 後沒有 fallback，whisper 自己的低信心訊號要由這裡攔
        low_conf = segments[0].get("avg_logprob", 0.0) < -1.2
        if no_speech_prob > 0.6 or compression or low_conf:
            if low_conf:
                print(f"[過濾·低信心] {source[:30]}")
            return ""

    if not source or is_hallucination(source):
        return ""
    source = deduplicate_repetition(source)
    if is_hallucination(source):
        return ""
    if is_prompt_echo(source, whisper_prompt, prompt_phrases, no_speech_prob):
        print(f"[過濾·prompt回吐] {source} (no_speech={no_speech_prob:.2f})")
        return ""
    return source


def check_live_key(api_key: str) -> str | None:
    """連一次 Live、只送 setup 不送音訊（不收費），確認 key 能用。能用回傳 None，否則回傳錯誤原因。"""
    from websockets.sync.client import connect
    try:
        with connect(LiveTranscriber.URL + api_key, open_timeout=10) as ws:
            ws.send(json.dumps({"setup": {"model": "models/gemini-transcribe-live-1",
                                          "generationConfig": {"responseModalities": ["TEXT"]},
                                          "inputAudioTranscription": {}}}))
            ws.recv(timeout=10)
    except ConnectionClosed as e:
        return e.rcvd.reason if e.rcvd else str(e)
    except Exception as e:
        return str(e)
    return None


def _push_audio(q: queue.Queue, chunk):
    """音訊 callback 推送音訊；None 為結束訊號，佇列滿時騰出空間確保送達。"""
    if chunk is None:
        try:
            q.put_nowait(None)
            return
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass
            try:
                q.put_nowait(None)
            except queue.Full:
                pass
        return
    try:
        q.put_nowait(chunk)
    except queue.Full:
        pass


class LiveTranscriber:
    """gemini-transcribe-live-1：音訊持續串流過去，伺服器回暫時結果與定稿，放進 events。
    官方 SDK 的 live.connect 對這個模型回 404，所以照文件直接連 WebSocket。"""
    URL = ("wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta."
           "GenerativeService.BidiGenerateContent?key=")
    LANG = {"ja": "ja-JP", "en": "en-US", "ko": "ko-KR", "zh": "cmn-Hans-CN", "yue": "yue-Hant-HK",
            "es": "es-419", "fr": "fr-FR", "de": "de-DE", "it": "it-IT", "pt": "pt-BR",
            "id": "id-ID"}

    def __init__(self, api_key: str, lang_code: str, vocab: list[str]):
        from websockets.sync.client import connect
        self.audio: queue.Queue = queue.Queue(maxsize=200)
        self.events: queue.Queue = queue.Queue()   # ("interim" | "final", 文字)；None＝連線結束
        self._open = lambda: connect(self.URL + api_key, max_size=None, open_timeout=10, close_timeout=5)
        cfg = {"languageCodes": [self.LANG[lang_code]]}
        if vocab:
            cfg["customVocabulary"] = vocab
        self._setup = json.dumps({"setup": {
            "model": "models/gemini-transcribe-live-1",
            "generationConfig": {"responseModalities": ["TEXT"]},
            "inputAudioTranscription": cfg}})
        self._lock = threading.Lock()   # 換連線時不能有送到一半的音訊
        self._last_send = time.time()   # 斷線時印出來：分辨是我們停止送音訊（伺服器約 60 秒閒置就切）還是伺服器自己斷
        self._ended = False
        self.ws = self._connect()
        threading.Thread(target=self._send_loop, daemon=True).start()

    def _connect(self):
        ws = self._open()
        ws.send(self._setup)
        ws.recv(timeout=10)   # setupComplete
        threading.Thread(target=self._recv_loop, args=(ws,), daemon=True).start()
        return ws

    def _rotate(self, old):
        """收到 GoAway（連線約 10 分鐘上限）：開新連線接手音訊，舊連線送 audioStreamEnd
        讓它吐出最後一句定稿，再由 _recv_loop 關掉；不主動關會被伺服器以 1008 中斷。"""
        new = self._connect()
        with self._lock:
            self.ws = new
            self.events.put(("rotate", ""))
            try:
                old.send(json.dumps({"realtimeInput": {"audioStreamEnd": True}}))
            except (ConnectionClosed, OSError):
                pass
        timer = threading.Timer(5, old.close)   # 等不到定稿也要關
        timer.daemon = True
        timer.start()

    def _reconnect(self):
        """意外斷線：開新連線接手，字幕只停一下；連不上就放棄並結束。"""
        for attempt in range(3):
            try:
                new = self._connect()
            except Exception as e:
                print(f"[Gemini Live] 重新連線失敗（第 {attempt + 1} 次）：{e}")
                time.sleep(2)
                continue
            with self._lock:
                self.ws = new
            print("[Gemini Live] 已重新連線")
            return
        config.notify("[Gemini Live] 重新連線失敗，放棄", t("辨識連線中斷，請重新開啟 SimulSub"))

    def push(self, chunk_48k):
        """音訊 callback 呼叫；None 表示音訊結束。滿了就丟，不能卡住音訊執行緒。"""
        _push_audio(self.audio, chunk_48k)

    def _send_loop(self):
        import base64
        buf = np.zeros(0, dtype=np.float32)
        pending = collections.deque(maxlen=30)   # 每塊 100ms
        while (c := self.audio.get()) is not None:
            buf = np.concatenate([buf, c])
            if len(buf) < 4800:          # 湊滿 100ms 再送（文件建議的塊大小）
                continue
            pcm = (np.clip(resample_poly(buf, 1, 3), -1, 1) * 32767).astype(np.int16)
            buf = np.zeros(0, dtype=np.float32)
            with self._lock:
                pending.append(pcm)
                try:
                    while pending:
                        self.ws.send(json.dumps({"realtimeInput": {"audio": {
                            "data": base64.b64encode(pending[0].tobytes()).decode(), "mimeType": "audio/pcm;rate=16000"}}}))
                        pending.popleft()
                    self._last_send = time.time()
                except (ConnectionClosed, OSError):
                    pass   # 斷線中：留著最近 3 秒，等 _recv_loop 重連換上新連線後先補送
        self._ended = True
        with self._lock:
            try:
                self.ws.send(json.dumps({"realtimeInput": {"audioStreamEnd": True}}))
            except (ConnectionClosed, OSError):
                pass

    def _recv_loop(self, ws):
        interim = ""
        try:
            for msg in ws:
                data = json.loads(msg)
                if "goAway" in data and ws is self.ws:
                    print(f"[Gemini Live] 連線即將到期 {data['goAway']}，換新連線")
                    self._rotate(ws)
                sc = data.get("serverContent") or {}
                if text := (sc.get("interimInputTranscription") or {}).get("text"):
                    interim = text
                    if ws is self.ws:   # 換線後舊連線的暫時結果不顯示，免得和新連線的打架
                        self.events.put(("interim", text))
                if text := (sc.get("inputTranscription") or {}).get("text"):
                    interim = ""
                    if ws is self.ws:
                        self.events.put(("final", text))
                    else:
                        self.events.put(("stale_final", text))
                        break
        except Exception as e:
            if ws is self.ws:
                print(f"[錯誤] Gemini Live 連線中斷：{e}（距上次送出音訊 {time.time() - self._last_send:.1f} 秒）")
                if not self._ended:
                    self._reconnect()
        finally:
            ws.close()
            if ws is self.ws:
                self.events.put(None)
            elif interim:   # 舊連線沒等到定稿就關了，最後的暫時結果當定稿，不讓那句消失
                self.events.put(("final", interim))


def apple_speech_available() -> bool:
    """macOS 26 以上且已有打包的 helper 或可現場編譯 apple_speech.swift 時回傳 True。"""
    ver = platform.mac_ver()[0]
    try:
        major = int(ver.split(".")[0]) if ver else 0
    except ValueError:
        return False
    if major < 26:
        return False
    if os.path.isfile(os.path.join(config.ASSETS, "apple_speech")):
        return True
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "apple_speech.swift")
    return os.path.isfile(src) and shutil.which("swiftc") is not None


def _ensure_apple_speech_bin() -> str:
    """回傳 apple_speech helper 可執行檔路徑；原始碼執行時按需編譯並快取。"""
    bundled = os.path.join(config.ASSETS, "apple_speech")
    if os.path.isfile(bundled):
        return bundled
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "apple_speech.swift")
    out = os.path.join(config.ROOT, "bin", "apple_speech")
    if not os.path.isfile(out) or os.path.getmtime(src) > os.path.getmtime(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        print("[Apple Speech] 首次編譯原生語音辨識 helper…")
        subprocess.run(["swiftc", "-O", "-parse-as-library", src, "-o", out], check=True)
    return out


def parse_apple_speech_event(line: str) -> tuple[str, str] | None:
    """解析 apple_speech helper 輸出的 JSON 行，回傳 (kind, text) 或 None。"""
    line = line.strip()
    if not line:
        return None
    try:
        data = json.loads(line)
    except ValueError:
        return None
    kind = data.get("kind")
    text = (data.get("text") or "").strip()
    if kind in ("interim", "final") and text:
        return (kind, text)
    return None


class AppleSpeechTranscriber:
    """Apple SpeechAnalyzer（macOS 26+）本機串流辨識：透過 Swift helper 吃 16kHz PCM、吐出暫時結果與定稿。"""

    def __init__(self, lang_code: str):
        locale = LiveTranscriber.LANG[lang_code]
        self.audio: queue.Queue = queue.Queue(maxsize=200)
        self.events: queue.Queue = queue.Queue()
        self._stderr_lines: collections.deque = collections.deque(maxlen=50)
        bin_path = _ensure_apple_speech_bin()
        self.proc = subprocess.Popen(
            [bin_path, locale],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        threading.Thread(target=self._drain_stderr, daemon=True).start()
        threading.Thread(target=self._send_loop, daemon=True).start()
        threading.Thread(target=self._recv_loop, daemon=True).start()

    def push(self, chunk_48k):
        """音訊 callback 呼叫；None 表示音訊結束。滿了就丟，不能卡住音訊執行緒。"""
        _push_audio(self.audio, chunk_48k)

    def close(self):
        """結束 helper 子行程，避免卡在模型下載或收尾時殘留。"""
        self.push(None)
        try:
            self.proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def _drain_stderr(self):
        """持續讀掉 stderr，避免子行程輸出塞滿 64KB pipe buffer 造成死鎖。"""
        try:
            for raw in self.proc.stderr:
                line = raw.decode("utf-8", errors="replace").strip()
                if line:
                    self._stderr_lines.append(line)
        except OSError:
            pass

    def _send_loop(self):
        buf = np.zeros(0, dtype=np.float32)
        try:
            while (c := self.audio.get()) is not None:
                buf = np.concatenate([buf, c])
                if len(buf) < 4800:      # 湊滿 100ms 再送
                    continue
                pcm = (np.clip(resample_poly(buf, 1, 3), -1, 1) * 32767).astype(np.int16)
                buf = np.zeros(0, dtype=np.float32)
                self.proc.stdin.write(pcm.tobytes())
                self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass
        finally:
            try:
                self.proc.stdin.close()
            except OSError:
                pass

    def _recv_loop(self):
        try:
            for raw in self.proc.stdout:
                ev = parse_apple_speech_event(raw.decode("utf-8", errors="replace"))
                if ev is not None:
                    self.events.put(ev)
        finally:
            rc = self.proc.wait()
            if rc != 0 and self._stderr_lines:
                print(f"[Apple Speech] 結束碼 {rc}：{' | '.join(self._stderr_lines)}")
            self.events.put(None)
