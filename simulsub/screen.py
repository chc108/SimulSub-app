"""翻譯螢幕文字：框選畫面、用 macOS 內建的文字辨識讀出文字，以及全域快速鍵。"""

import os
import ctypes
import tempfile
import subprocess

# macOS 文字辨識的語言代碼；沒列到的交給系統自動判斷
_OCR_LANGS = {"ja": ["ja-JP", "en-US"], "en": ["en-US"], "ko": ["ko-KR", "en-US"],
              "zh": ["zh-Hans", "zh-Hant", "en-US"], "yue": ["zh-Hant", "zh-Hans", "en-US"],
              "es": ["es-ES"], "fr": ["fr-FR"], "de": ["de-DE"], "it": ["it-IT"], "pt": ["pt-BR"]}


def recognize_text(path: str, src: str) -> str:
    return "\n".join(recognize_rows(path, src))


def _merge_rows(items: list[tuple[float, float, float, str]]) -> list[str]:
    """依座標 (上緣, 下緣, 左緣, 文字) 由上到下整理成列，同列片段由左到右接回。"""
    items = sorted(items, key=lambda i: -(i[0] + i[1]))
    rows = []
    for top, bottom, x, text in items:
        mid = (top + bottom) / 2
        if rows and rows[-1][1] <= mid <= rows[-1][0]:
            rows[-1][2].append((x, text))
        else:
            rows.append([top, bottom, [(x, text)]])
    return [" ".join(t for _, t in sorted(parts)) for _, _, parts in rows]


def _rows_from_handler(handler, src: str) -> list[str]:
    """由上到下的每一列文字；同一列被拆開的片段接回一行。"""
    import Vision
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    if src in _OCR_LANGS:
        req.setRecognitionLanguages_(_OCR_LANGS[src])
    else:
        req.setAutomaticallyDetectsLanguage_(True)
    handler.performRequests_error_([req], None)
    items = []      # (上緣, 下緣, 左緣, 文字)，座標原點在左下
    for r in req.results() or []:
        c = r.topCandidates_(1)
        if c:
            (x, y), (w, h) = r.boundingBox()
            items.append((y + h, y, x, c[0].string()))
    return _merge_rows(items)


def recognize_rows(path: str, src: str) -> list[str]:
    import Vision
    from Foundation import NSURL
    return _rows_from_handler(
        Vision.VNImageRequestHandler.alloc().initWithURL_options_(NSURL.fileURLWithPath_(path), None), src)


def _grab_image(rect: tuple[int, int, int, int]):
    """直接在記憶體拍下畫面範圍；拿不到回 None。"""
    try:
        import Quartz
        return Quartz.CGWindowListCreateImage(Quartz.CGRectMake(*rect), Quartz.kCGWindowListOptionOnScreenOnly,
                                              Quartz.kCGNullWindowID, Quartz.kCGWindowImageDefault)
    except (ImportError, AttributeError):
        return None


def capture_region(rect: tuple[int, int, int, int], src: str) -> list[str]:
    """不出聲地拍下螢幕上的 (x, y, 寬, 高)，回傳 recognize_rows 的結果。
    聊天室每秒拍一次，優先在記憶體拍，省掉 screencapture 子行程和暫存檔；拍不到才退回 screencapture。"""
    img = _grab_image(rect)
    if img is not None:
        import Vision
        return _rows_from_handler(Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(img, None), src)
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        subprocess.run(["screencapture", "-x", "-R", ",".join(map(str, rect)), path])
        return recognize_rows(path, src)
    finally:
        os.remove(path)


def pick_screen_text(src: str) -> str | None:
    """讓使用者框選畫面；按 Esc 取消回 None，框到的地方沒有字回空字串。"""
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    os.remove(path)
    try:
        subprocess.run(["screencapture", "-i", "-x", path])
        if not os.path.exists(path):
            return None
        return recognize_text(path, src)
    finally:
        if os.path.exists(path):
            os.remove(path)


# ── 全域快速鍵：Carbon 的 RegisterEventHotKey，不需要「輔助使用」權限 ──
KEY_T, KEY_P, KEY_L, KEY_H = 17, 35, 37, 4     # 翻譯螢幕文字、暫停翻譯、鎖定、隱藏
CONTROL, OPTION = 0x1000, 0x0800

_carbon = None
_keep = []      # 回呼與 hotkey 參考要一直留著，被回收就會當掉或失效
_callbacks: dict[int, callable] = {}    # hotkey id → callback，事件處理器只裝一次，靠 id 分派
_next_id = 1
_SIGNATURE = int.from_bytes(b"SmSb", "big")


class _EventTypeSpec(ctypes.Structure):
    _fields_ = [("eventClass", ctypes.c_uint32), ("eventKind", ctypes.c_uint32)]


class _HotKeyID(ctypes.Structure):
    _fields_ = [("signature", ctypes.c_uint32), ("id", ctypes.c_uint32)]


def _dispatch(hotkey_id: int):
    cb = _callbacks.get(hotkey_id)
    if cb:
        cb()


def _on_event(_call, event, _data):
    hk = _HotKeyID()
    status = _carbon.GetEventParameter(event, int.from_bytes(b"----", "big"),      # kEventParamDirectObject
                                       int.from_bytes(b"hkid", "big"),             # typeEventHotKeyID
                                       None, ctypes.sizeof(hk), None, ctypes.byref(hk))
    if status == 0 and hk.signature == _SIGNATURE:
        _dispatch(hk.id)
    return 0


_EventHandlerUPP = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)


def _install_handler() -> bool:
    global _carbon
    _carbon = ctypes.CDLL("/System/Library/Frameworks/Carbon.framework/Carbon")
    _carbon.GetApplicationEventTarget.restype = ctypes.c_void_p
    _carbon.GetEventParameter.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
                                          ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
    _carbon.GetEventParameter.restype = ctypes.c_int32
    _carbon.InstallEventHandler.argtypes = [ctypes.c_void_p, _EventHandlerUPP, ctypes.c_size_t,
                                            ctypes.POINTER(_EventTypeSpec), ctypes.c_void_p, ctypes.c_void_p]
    _carbon.InstallEventHandler.restype = ctypes.c_int32
    _carbon.RegisterEventHotKey.argtypes = [ctypes.c_uint32, ctypes.c_uint32, _HotKeyID,
                                            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
    _carbon.RegisterEventHotKey.restype = ctypes.c_int32
    handler = _EventHandlerUPP(_on_event)
    spec = _EventTypeSpec(int.from_bytes(b"keyb", "big"), 5)     # kEventHotKeyPressed
    if _carbon.InstallEventHandler(ctypes.c_void_p(_carbon.GetApplicationEventTarget()), handler,
                                   1, ctypes.byref(spec), None, None) != 0:
        _carbon = None
        return False
    _keep.append(handler)
    return True


def register_hotkey(callback, key: int = KEY_T, modifiers: int = CONTROL | OPTION) -> bool:
    """按下快速鍵時在主執行緒呼叫 callback()；註冊失敗回 False。"""
    global _next_id
    if _carbon is None and not _install_handler():
        return False
    hotkey_id, _next_id = _next_id, _next_id + 1
    _callbacks[hotkey_id] = callback
    ref = ctypes.c_void_p()
    status = _carbon.RegisterEventHotKey(key, modifiers, _HotKeyID(_SIGNATURE, hotkey_id),
                                         ctypes.c_void_p(_carbon.GetApplicationEventTarget()), 0, ctypes.byref(ref))
    if status != 0:
        del _callbacks[hotkey_id]
        return False
    _keep.append(ref)
    return True
