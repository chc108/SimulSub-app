"""tkinter 介面：字幕視窗。"""

import math
import os
import queue
import re
import signal
import subprocess
import threading
import time
import tkinter as tk
from tkinter import ttk, font

from . import config
from .config import (subtitle_queue, partial_queue, partial_trans_queue,
                     status_queue, load_config, save_config)
from .i18n import t
from .ui_settings import _startup_dialog  # noqa: F401 - re-export 給 app.py 使用


def _drain_last(q: queue.Queue):
    """抽乾佇列，只回傳最後一筆（沒有就回 None）。用於會被覆蓋的部分結果。"""
    item = None
    while True:
        try:
            item = q.get_nowait()
        except queue.Empty:
            return item


_GEO_RE = re.compile(r"^(\d+)x(\d+)\+(-?\d+)\+(-?\d+)$")


def _parse_geometry(geo: str) -> tuple[int, int, int, int] | None:
    """解析 Tk geometry 字串（含多螢幕負座標如 '900x130+-400+200'）。"""
    m = _GEO_RE.match(geo)
    return tuple(int(g) for g in m.groups()) if m else None


class RoundLabel(tk.Canvas):
    """圓角底色的文字標籤，用法跟 tk.Label 一樣（text、fg、bg、font、wraplength）。

    bg 設成跟視窗相同就不畫底色；outline 大於 0 時改畫黑色描邊、不畫底色（字幕組常見的樣式）。
    """
    RADIUS = 14
    PADX, PADY = 10, 3
    _OWN = ("text", "fg", "bg", "font", "wraplength", "outline")

    def __init__(self, master, text="", fg="white", bg="black", font=("Helvetica", 13),
                 wraplength=600, justify="center", outline=0):
        super().__init__(master, highlightthickness=0, bd=0, bg=master.cget("bg"))
        self._o = {"text": text, "fg": fg, "bg": bg, "font": font, "wraplength": wraplength, "outline": outline}
        self._shape = None
        self._strokes = []
        self._justify = justify
        self._item = self.create_text(0, 0, anchor="n", justify=justify)
        self._redraw()

    def configure(self, cnf=None, **kw):
        own = {k: kw.pop(k) for k in self._OWN if k in kw}
        if kw or cnf:
            super().configure(cnf, **kw)
        if own:
            self._o.update(own)
            self._redraw()

    config = configure

    def cget(self, key):
        return self._o[key] if key in self._o else super().cget(key)

    def _redraw(self):
        o = self._o
        self.itemconfigure(self._item, text=o["text"], fill=o["fg"], font=o["font"], width=o["wraplength"])
        if o["text"]:
            x0, y0, x1, y1 = self.bbox(self._item)
            tw, th = x1 - x0, y1 - y0
        else:       # 空字串也佔一行高，跟 tk.Label 一樣
            tw, th = 0, font.Font(font=o["font"]).metrics("linespace")
        w, h = tw + self.PADX * 2, th + self.PADY * 2
        super().configure(width=w, height=h, bg=self.master.cget("bg"))    # 視窗底色可能被改過（設定預覽）
        self.coords(self._item, w / 2, self.PADY)
        if self._shape is not None:
            self.delete(self._shape)
            self._shape = None
        self.delete(*self._strokes)
        self._strokes = []
        if o["text"] and o["outline"]:     # 同一段字往四周偏移畫成黑色，疊起來就是描邊
            for i in range(16):
                a = math.radians(i * 360 / 16)
                self._strokes.append(self.create_text(
                    w / 2 + o["outline"] * math.cos(a), self.PADY + o["outline"] * math.sin(a), anchor="n",
                    justify=self._justify, text=o["text"], fill="black", font=o["font"], width=o["wraplength"]))
            self.tag_raise(self._item)
        elif o["text"] and o["bg"] != self.master.cget("bg"):
            r = min(self.RADIUS, h / 2)
            pts = []    # 四個角各用一段四分之一圓逼近
            for cx, cy, start in ((w - r, r, -90), (w - r, h - r, 0), (r, h - r, 90), (r, r, 180)):
                for i in range(9):
                    a = math.radians(start + i * 90 / 8)
                    pts += [cx + r * math.cos(a), cy + r * math.sin(a)]
            self._shape = self.create_polygon(pts, fill=o["bg"], outline="")
            self.tag_lower(self._shape)


def _keep_final(has_final: bool, shown: str) -> bool:
    """畫面上還有定稿時，太短的部分原文（另一個人「うん」「あっ」之類的插話）先不把定稿頂上去，
    長到 PARTIAL_MIN_CHARS 才換；部分譯文、下一句定稿照常換。"""
    return has_final and len(shown) < config.PARTIAL_MIN_CHARS


class SubtitleWindow:
    OUTLINE = 3         # 描邊模式的描邊粗細；原文字小，用小一號的描邊，不然字會糊掉
    PAD = 12           # 文字左右各留的邊距，折行寬度 = 視窗寬 - PAD*2
    FADE_MS = 120       # 定稿淡入的總時長
    FADE_STEPS = 4
    FADE_FROM = 0.45    # 起始亮度；不從 0 開始，否則第一格會閃一下空白
    PREV_FADE_MS = 300  # 移到上一句時由原本的亮度慢慢退成淡色
    PREV_FADE_STEPS = 8
    STATUS_SECONDS = 10
    ALPHA = 0.85        # 平常的不透明度
    WAKE_MS = 120       # 淡出後被喚醒時，透明度拉回 ALPHA 的總時長
    WAKE_STEPS = 4
    IDLE_SECONDS = 8    # 預設幾秒沒有新字幕就淡出（太短的話講話中間停一下就會閃），設定視窗可改

    def __init__(self, screen_translate=None, chat_translate=None, session_stats=None):
        self.root = tk.Tk()
        self.root.title(t("字幕"))
        self.screen_translate = screen_translate    # 給了才有「翻譯螢幕文字」
        self._screen_busy = False
        self._screen_jobs = queue.Queue()
        self._screen_seq = 0
        self._screen_wins = {}
        self.chat_translate = chat_translate        # 給了才有「翻譯聊天室」
        self._chat = None                           # 進行中時是 {"stop", "win", "text"}
        self._chat_results = queue.Queue()
        self.session_stats = session_stats          # 回傳本場用量文字，給了選單列才有資訊列
        cfg = load_config()
        self.bg_color = cfg.get("subtitle_bg_color", "#000000")
        outline = self.OUTLINE if cfg.get("subtitle_bg") == "outline" else 0
        thin = max(0, outline - 1)
        # 視窗本身透明：底色只跟著文字走（或只有描邊），沒字的地方不擋畫面
        self.root.configure(bg="systemTransparent")
        self.root.wm_attributes("-transparent", True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", self.ALPHA)
        self.fade_when_idle = cfg.get("subtitle_fade", True)
        self.idle_seconds = cfg.get("subtitle_fade_seconds", self.IDLE_SECONDS)
        self._alpha = self.ALPHA
        self._wake_job = None
        self._last_shown = time.time()

        self.jp_size = cfg.get("jp_size", 15)
        self.zh_size = cfg.get("zh_size", 22)
        self.family = cfg.get("subtitle_font", "Helvetica")

        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        default_w, default_h = 900, 130
        width  = cfg.get("width",  default_w)
        height = cfg.get("height", default_h)
        default_x = (screen_w - width) // 2
        default_y = screen_h - default_h - 60
        x      = cfg.get("x",      default_x)
        y      = cfg.get("y",      default_y)
        self.root.geometry(f"{width}x{height}+{x}+{y}")
        self.root.resizable(True, True)

        # base_h / base_y 是使用者設定的尺寸與位置。視窗會為了容納折行而長高，
        # 但存檔時要存回這組基準值，否則一次長高就被永久記住。
        self.base_h = height
        self.base_y = y
        self._last_w = None
        # _fit_height 自己設過的 (高, y)。<Configure> 回報的值和它不同就是使用者
        # 拖動或改高度，基準要跟著更新——否則下一次折行會把視窗彈回舊位置，
        # 而且存檔存的是舊的 y / height（x 存的是當下值，所以只有垂直會壞）。
        self._auto_geo = (height, y)
        self._user_until = 0.0

        self.jp_label = RoundLabel(
            self.root, text="", fg="#888888", bg=self.bg_color,
            font=(self.family, self.jp_size), wraplength=width - self.PAD * 2, outline=thin
        )

        self.zh_label = RoundLabel(
            self.root, text="", fg="white", bg=self.bg_color,
            font=(self.family, self.zh_size, "bold"), wraplength=width - self.PAD * 2, outline=outline
        )
        # 前幾句定稿：下一句開始顯示時移上來，字小一點、顏色淡一點，講話快也來得及看完；
        # 多人對話時留 2~3 句才看得出誰在回誰
        self.show_source = cfg.get("subtitle_show_source", True)
        multi = cfg.get("multi_speaker", False)     # 多人模式：至少留 2 句，沒選「上一句」也顯示
        lines = int(cfg.get("subtitle_history_lines", 1))
        self.show_prev = (cfg.get("subtitle_show_prev", True) and lines > 0) or multi
        self.prev_slots = [     # (原文 label, 譯文 label)，由舊到新
            (RoundLabel(self.root, text="", fg="#666666", bg=self.bg_color,
                        font=(self.family, self.jp_size - 2), wraplength=width - self.PAD * 2, outline=thin),
             RoundLabel(self.root, text="", fg="#b0b0b0", bg=self.bg_color,
                        font=(self.family, self.zh_size - 4, "bold"), wraplength=width - self.PAD * 2, outline=outline))
            for _ in range(min(3, max(2 if multi else 1, lines)))]
        self._history = []          # 移上去的定稿 (原文, 譯文)，由舊到新，最多 len(prev_slots) 句
        self._cur_final = None      # 目前這組顯示的定稿 (原文, 譯文)，被新內容取代時移到上一句
        self._partial_kept = False  # 太短的部分原文被擋下、定稿留著時，它的部分譯文也不能把定稿頂上去
        if self.show_source:
            self.jp_label.pack(pady=(12, 2))
        self.zh_label.pack(pady=(2, 4))
        # 跟原文同字級的單行 label，不顯示，只用來量原文多折了幾行的高度
        self._jp_probe = RoundLabel(self.root, text="あ", font=(self.family, self.jp_size), outline=thin)

        # 錯誤／狀態訊息（預設隱藏），STATUS_SECONDS 後自動收起
        self.status_label = RoundLabel(
            self.root, text="", fg="#ffb347", bg=self.bg_color, font=(self.family, 13),
            wraplength=width - self.PAD * 2, outline=outline
        )
        self._status_until = 0.0

        self.root.bind("<Configure>", self._on_resize)
        # 多綁幾個變體：實測 macOS 上只有 <Command-minus> 收不到事件
        for seq in ("<Command-equal>", "<Command-plus>", "<Command-KP_Add>"):
            self.root.bind(seq, self._font_larger)
        for seq in ("<Command-minus>", "<Command-underscore>", "<Command-KP_Subtract>"):
            self.root.bind(seq, self._font_smaller)
        self.root.bind("<Command-Key>", self._font_key)

        self._hold_until = 0.0
        self._fade_job = None
        self._prev_job = None
        self._quit_requested = False
        self._on_close = None
        self.root.update_idletasks()
        self._float_above_fullscreen()
        self.locked = cfg.get("subtitle_locked", False)
        self.visible = True
        self._ns_state = None       # 隱藏前的 NSWindow (層級, 跨 Space 設定)，再顯示時套回
        self._apply_lock()
        self._hide_from_capture(cfg.get("subtitle_hide_capture", False))
        self.root.after(100, self._poll)

    def _float_above_fullscreen(self):
        """-topmost 只在同一個 Space 有效；原生全螢幕自成 Space，要拉高 NSWindow 層級。

        順便把標題列藏掉——紅綠燈那排一樣會擋畫面。
        """
        try:
            import AppKit
        except ImportError:
            return
        app = AppKit.NSApplication.sharedApplication()
        # 一般 app 的視窗不會顯示在「別的 app 的全螢幕 Space」上，層級再高也沒用；
        # 切成 accessory（選單列工具那種）才浮得上去，代價是 Dock 與 Cmd-Tab 看不到
        app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)
        for w in app.windows():
            w.setCollectionBehavior_(
                w.collectionBehavior()
                | AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
                | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary)
            w.setLevel_(AppKit.NSScreenSaverWindowLevel)
            # 標題列留著但整條透明、三顆按鈕藏起來：還能拖曳，但看不見也不擋畫面
            w.setTitlebarAppearsTransparent_(True)
            w.setTitleVisibility_(AppKit.NSWindowTitleHidden)
            w.setMovableByWindowBackground_(True)
            w.setHasShadow_(False)
            # 淺色外觀下視窗頂端有一條亮邊，透明背景時特別明顯；深色外觀就沒有
            w.setAppearance_(AppKit.NSAppearance.appearanceNamed_(AppKit.NSAppearanceNameDarkAqua))
            for b in (AppKit.NSWindowCloseButton, AppKit.NSWindowMiniaturizeButton,
                      AppKit.NSWindowZoomButton):
                btn = w.standardWindowButton_(b)
                if btn is not None:        # 啟動設定視窗關掉後殘留的 NSWindow 沒有這些按鈕
                    btn.setHidden_(True)

    def _apply_lock(self):
        """鎖定時字幕視窗不接收滑鼠，點擊會穿到後面的影片；也因此不能拖動，要從選單列解鎖。"""
        try:
            import AppKit
        except ImportError:
            return
        for w in AppKit.NSApplication.sharedApplication().windows():
            if w.title() == t("字幕"):     # 只動字幕視窗，選單列圖示的視窗也在清單裡
                w.setIgnoresMouseEvents_(self.locked)

    def _hide_from_capture(self, hide: bool):
        """螢幕錄影與截圖拍不到字幕視窗。"""
        try:
            import AppKit
        except ImportError:
            return
        for w in AppKit.NSApplication.sharedApplication().windows():
            if w.title() == t("字幕"):
                w.setSharingType_(AppKit.NSWindowSharingNone if hide else AppKit.NSWindowSharingReadOnly)

    def _run_screen_translate(self, token: int, text: str):
        try:
            self._screen_jobs.put(("translated", (token, self.screen_translate(text), True)))
        except Exception as e:
            self._screen_jobs.put(("translated", (token, t("翻譯失敗：{e}").format(e=e), False)))

    def _translate_screen(self):
        """框選畫面 → 文字辨識 → 立刻開窗顯示原文，同時在背景翻譯。"""
        if self._screen_busy:
            return
        self._screen_busy = True
        self._screen_seq += 1
        token = self._screen_seq

        def work():
            from .screen import pick_screen_text
            try:
                text = pick_screen_text(config.src_lang["code"])
            except Exception as e:
                self._screen_jobs.put(("empty", t("翻譯失敗：{e}").format(e=e)))
                return
            if text is None:
                self._screen_jobs.put(("cancel", None))
                return
            if not text.strip():
                self._screen_jobs.put(("empty", t("框選的範圍裡沒有辨識到文字。")))
                return
            self._screen_jobs.put(("ocr", (token, text)))
            self._run_screen_translate(token, text)
        threading.Thread(target=work, daemon=True).start()

    def _poll_screen(self):
        while True:
            try:
                item = self._screen_jobs.get_nowait()
            except queue.Empty:
                break
            if item == "start":
                self._translate_screen()
                continue
            kind, payload = item
            if kind == "cancel":
                self._screen_busy = False
            elif kind == "empty":
                self._screen_busy = False
                self._show_screen_result("", payload)
            elif kind == "ocr":
                self._screen_busy = False
                token, text = payload
                self._show_screen_result(text, "", token=token)
            elif kind == "translated":
                token, out, ok = payload
                self._update_screen_result(token, out, ok)
        self.root.after(100, self._poll_screen)

    def _update_screen_result(self, token: int, translated: str, ok: bool):
        entry = self._screen_wins.get(token)
        if not entry:
            return
        entry["translated"] = translated if ok else ""
        entry["label"].configure(text=translated, foreground="" if ok else "systemSecondaryLabelColor")
        entry["retry"].state(["!disabled"])
        if ok:
            entry["copy"].state(["!disabled"])
        entry["win"].update_idletasks()

    def _show_screen_result(self, source: str, translated: str, token: int | None = None):
        win = tk.Toplevel(self.root)
        win.withdraw()      # 排好位置才顯示，不然會先在別處閃一下
        win.title(t("螢幕文字翻譯"))
        win.resizable(False, False)
        body = ttk.Frame(win, padding=(20, 16, 20, 16))
        body.pack(fill="both", expand=True)
        big = font.nametofont("TkDefaultFont").copy()
        big.configure(size=17)
        pending = token is not None and not translated
        trans_lbl = ttk.Label(
            body, text=t("翻譯中…") if pending else translated, font=big,
            wraplength=560, justify="left",
            foreground="systemSecondaryLabelColor" if pending else "",
        )
        trans_lbl.pack(anchor="w")

        entry = {"win": win, "label": trans_lbl, "translated": translated,
                 "offset": (len(self._screen_wins) % 5) * 24}

        src_box = None
        if source:
            lines = min(8, max(2, source.count("\n") + 1))
            src_box = tk.Text(
                body, height=lines, width=62, wrap="word",
                font=font.nametofont("TkDefaultFont"),
                bg="systemTextBackgroundColor", fg="systemTextColor",
                padx=8, pady=6, highlightthickness=1, borderwidth=0,
            )
            src_box.insert("1.0", source)
            src_box.pack(anchor="w", fill="x", pady=(10, 0))

        btns = ttk.Frame(body)
        btns.pack(fill="x", pady=(16, 0))
        ttk.Button(btns, text=t("關閉"), command=win.destroy, default="active").pack(side="right")

        if token is not None:
            self._screen_wins[token] = entry

            def copy(_=None):
                if not entry["translated"]:
                    return
                win.clipboard_clear()
                win.clipboard_append(entry["translated"])
                copy_btn.configure(text=t("已拷貝"))
                win.after(1000, lambda: copy_btn.winfo_exists() and copy_btn.configure(text=t("拷貝譯文")))

            def on_cmd_c(_=None):
                # 原文框有反白選字時讓系統照常複製選中的原文，沒選字就複製整段譯文
                if src_box is not None and win.focus_get() is src_box and src_box.tag_ranges("sel"):
                    return None
                if entry["translated"]:
                    copy()
                    return "break"
                return None

            def retranslate(_=None):
                if src_box is None or "disabled" in retry_btn.state():
                    return
                edited = src_box.get("1.0", "end-1c").strip()
                if not edited:
                    return
                entry["translated"] = ""
                trans_lbl.configure(text=t("翻譯中…"), foreground="systemSecondaryLabelColor")
                copy_btn.state(["disabled"])
                retry_btn.state(["disabled"])
                threading.Thread(target=self._run_screen_translate, args=(token, edited), daemon=True).start()

            copy_btn = ttk.Button(btns, text=t("拷貝譯文"), command=copy)
            copy_btn.pack(side="right", padx=(0, 8))
            retry_btn = ttk.Button(btns, text=t("重新翻譯"), command=retranslate)
            retry_btn.pack(side="right", padx=(0, 8))
            if pending:
                copy_btn.state(["disabled"])
                retry_btn.state(["disabled"])
            entry["copy"] = copy_btn
            entry["retry"] = retry_btn
            win.bind("<Command-c>", on_cmd_c)
            win.bind("<Command-Return>", retranslate)
            win.bind("<Destroy>", lambda e: e.widget is win and self._screen_wins.pop(token, None))

        win.bind("<Escape>", lambda e: win.destroy())
        if src_box is None:
            win.bind("<Return>", lambda e: win.destroy())
        win.update_idletasks()
        x = (win.winfo_screenwidth() - win.winfo_reqwidth()) // 2 + entry["offset"]
        win.geometry(f"+{x}+{win.winfo_screenheight() // 5 + entry['offset']}")
        win.deiconify()
        try:
            import AppKit
            for w in AppKit.NSApp.windows():
                if w.title() == t("螢幕文字翻譯"):     # 跟字幕一樣浮在全螢幕影片上
                    w.setCollectionBehavior_(w.collectionBehavior()
                                             | AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
                                             | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary)
                    w.setLevel_(AppKit.NSScreenSaverWindowLevel)
            AppKit.NSApp.activateIgnoringOtherApps_(True)
        except ImportError:
            pass
        win.focus_force()

    def _toggle_chat(self):
        if self._chat:
            self._stop_chat()
        else:
            self._pick_region(self._start_chat)

    def _pick_region(self, done):
        """半透明全螢幕，拖曳框出範圍後呼叫 done((x, y, 寬, 高))；按 Esc 取消。"""
        win = tk.Toplevel(self.root)
        win.title(t("框選聊天室"))
        win.overrideredirect(True)
        sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
        win.geometry(f"{sw}x{sh}+0+0")
        win.attributes("-topmost", True)
        win.attributes("-alpha", 0.3)
        canvas = tk.Canvas(win, bg="black", highlightthickness=0, cursor="crosshair")
        canvas.pack(fill="both", expand=True)
        canvas.create_text(sw // 2, sh // 2, text=t("拖曳框選聊天室，按 Esc 取消"), fill="white",
                           font=font.Font(size=24))
        start = {}

        def press(e):
            start.update(x=e.x_root, y=e.y_root, id=canvas.create_rectangle(e.x, e.y, e.x, e.y, outline="white", width=3))

        def drag(e):
            if start:
                canvas.coords(start["id"], start["x"], start["y"], e.x_root, e.y_root)

        def release(e):
            if not start:
                return
            x, y = min(start["x"], e.x_root), min(start["y"], e.y_root)
            w, h = abs(e.x_root - start["x"]), abs(e.y_root - start["y"])
            close()
            if w > 40 and h > 40:
                done((x, y, w, h))
        canvas.bind("<ButtonPress-1>", press)
        canvas.bind("<B1-Motion>", drag)
        canvas.bind("<ButtonRelease-1>", release)

        def close(e=None):
            win.unbind_all("<Escape>")
            win.destroy()
        win.bind_all("<Escape>", close)    # 無邊框視窗拿不到鍵盤焦點，Esc 交給目前有焦點的視窗
        win.update_idletasks()
        self._float_window(t("框選聊天室"))
        self.root.focus_force()

    def _float_window(self, title: str, hide: bool = False):
        """跟字幕一樣浮在全螢幕影片上；hide 時螢幕擷取拍不到它。"""
        try:
            import AppKit
        except ImportError:
            return
        for w in AppKit.NSApp.windows():
            if w.title() == title:
                w.setCollectionBehavior_(w.collectionBehavior()
                                         | AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
                                         | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary)
                w.setLevel_(AppKit.NSScreenSaverWindowLevel)
                if hide:
                    w.setSharingType_(AppKit.NSWindowSharingNone)
        AppKit.NSApp.activateIgnoringOtherApps_(True)

    CHAT_NAME_COLORS = ("#7cc4ff", "#ffb86b", "#a3e07a", "#ff8fb3", "#c9a6ff", "#6fe0d0", "#ffd866")

    def _start_chat(self, rect):
        """每秒拍一次框起來的範圍，新出現的行累積起來翻譯；同一時間只送一個請求。"""
        x, y, w, h = rect
        win = tk.Toplevel(self.root)
        win.title(t("聊天室翻譯"))
        width = 400
        wx = x + w + 12 if x + w + 12 + width <= win.winfo_screenwidth() else max(x - width - 12, 0)
        win.geometry(f"{width}x{h}+{wx}+{y}")
        win.attributes("-alpha", 0.94)
        # 中日文沒有空格，照字詞換行會整句掉到下一行
        wrap = "char" if config.tgt_lang["code"] in ("zh", "ja") else "word"
        text = tk.Text(win, wrap=wrap, font=font.Font(size=16), padx=16, pady=12, borderwidth=0,
                       highlightthickness=0, bg="#1c1d21", fg="#ececec", cursor="arrow", spacing3=10)
        text.tag_configure("name", font=font.Font(size=13, weight="bold"))
        for i, color in enumerate(self.CHAT_NAME_COLORS):
            text.tag_configure(f"c{i}", foreground=color)
        text.tag_configure("error", foreground="#ff9f43", font=font.Font(size=13))
        text.pack(fill="both", expand=True)
        text.configure(state="disabled")
        win.protocol("WM_DELETE_WINDOW", self._stop_chat)
        stop = threading.Event()
        self._chat = {"stop": stop, "win": win, "text": text}
        win.update_idletasks()
        self._float_window(t("聊天室翻譯"), hide=True)
        src = config.src_lang["code"]

        def translate(lines):
            try:
                out = self.chat_translate("\n".join(lines))
                self._chat_results.put(("ok", out))
            except Exception as e:
                self._chat_results.put(("error", t("翻譯失敗：{e}").format(e=e)))
            finally:
                busy.clear()

        def watch():
            from .screen import capture_region
            from .textproc import new_chat_lines, chat_messages
            prev, pending = [], []
            while not stop.is_set():
                began = time.time()
                try:
                    rows = chat_messages(capture_region(rect, src))
                    if new_chat_lines(prev, rows):     # 有變化時畫面可能還在重繪，等一下再拍一次
                        if stop.wait(0.2):
                            break
                        rows = chat_messages(capture_region(rect, src))
                except Exception as e:     # 拍照或辨識出錯通常每次都會錯，顯示一次就停
                    self._chat_results.put(("error", t("翻譯失敗：{e}").format(e=e)))
                    return
                if stop.is_set():
                    break
                pending = (pending + new_chat_lines(prev, rows))[-30:]
                prev = rows
                if pending and not busy.is_set():
                    busy.set()
                    threading.Thread(target=translate, args=(pending,), daemon=True).start()
                    pending = []
                stop.wait(max(0.0, 1.0 - (time.time() - began)))
        busy = threading.Event()
        threading.Thread(target=watch, daemon=True).start()
        self._poll_chat()

    def _poll_chat(self):
        if not self._chat:
            return
        text = self._chat["text"]
        at_bottom = text.yview()[1] >= 0.99   # 只有本來就在最底才自動跟隨，避免往回看時被拉走
        inserted = False
        while True:
            try:
                kind, out = self._chat_results.get_nowait()
            except queue.Empty:
                break
            inserted = True
            text.configure(state="normal")
            for line in out.strip().splitlines() if kind == "ok" else [out]:
                m = re.match(r"\s*([^\t｜|]{1,40}?)\s*[\t｜|]\s*(.+)", line)
                if kind == "error":
                    text.insert("end", line + "\n", "error")
                elif m:     # 同一個名字固定一種顏色
                    color = f"c{sum(map(ord, m.group(1))) % len(self.CHAT_NAME_COLORS)}"
                    text.insert("end", m.group(1) + "  ", ("name", color))
                    text.insert("end", m.group(2).strip() + "\n")
                elif line.strip():
                    text.insert("end", line.strip() + "\n")
            if at_bottom:
                lines = int(text.index("end-1c").split(".")[0])
                if lines > 300:
                    text.delete("1.0", f"{lines - 200}.0")
            text.configure(state="disabled")
        if inserted and at_bottom:
            text.see("end")
        self.root.after(200, self._poll_chat)

    def _stop_chat(self):
        if self._chat:
            self._chat["stop"].set()
            self._chat["win"].destroy()
            self._chat = None
            _drain_last(self._chat_results)

    def _toggle_lock(self):
        self.locked = not self.locked
        self._apply_lock()
        save_config({"subtitle_locked": self.locked})

    def _toggle_pause(self):
        if config.paused.is_set():
            config.paused.clear()
        else:
            config.paused.set()

    def _toggle_visible(self):
        """隱藏用 withdraw；再顯示時 Tk 會重設 NSWindow 的層級與跨 Space 設定，要照隱藏前的套回去。"""
        try:
            import AppKit
            wins = [w for w in AppKit.NSApplication.sharedApplication().windows() if w.title() == t("字幕")]
        except ImportError:
            wins = []
        self.visible = not self.visible
        if self.visible:
            self.root.deiconify()
            self._apply_lock()
            if self._ns_state is not None:
                level, behavior = self._ns_state
                for w in wins:
                    w.setLevel_(level)
                    w.setCollectionBehavior_(behavior)
        else:
            if wins:
                self._ns_state = (wins[0].level(), wins[0].collectionBehavior())
            self.root.withdraw()

    def _font_key(self, event=None):
        """保險絲：部分鍵盤配置下 <Command-minus> 不會觸發，改看字元本身。"""
        if event is not None and event.char in ("-", "_"):
            self._font_smaller()
        elif event is not None and event.char in ("+", "="):
            self._font_larger()

    def _font_larger(self, event=None):
        self.jp_size += 2
        self.zh_size += 2
        self._apply_font()

    def _font_smaller(self, event=None):
        if self.jp_size > 8:
            self.jp_size -= 2
            self.zh_size -= 2
            self._apply_font()

    def _apply_font(self):
        self.jp_label.config(font=(self.family, self.jp_size))
        self._jp_probe.config(font=(self.family, self.jp_size))
        self.zh_label.config(font=(self.family, self.zh_size, "bold"))
        for pj, pz in self.prev_slots:
            pj.config(font=(self.family, self.jp_size - 2))
            pz.config(font=(self.family, self.zh_size - 4, "bold"))
        self._fit_height()

    def _promote(self) -> bool:
        """目前的定稿要被新內容取代時，把它移到上一句，下面那組清空；有移才回 True。"""
        if self._cur_final is None or not self.show_prev:
            return False
        self._history = (self._history + [self._cur_final])[-len(self.prev_slots):]
        self._cur_final = None
        top = self.jp_label if self.show_source else self.zh_label
        # 文字整組往上挪一格：最新的一句放最下面那組，由上往下照舊到新重新排
        for pj, pz in self.prev_slots:
            pj.pack_forget()
            pz.pack_forget()
        for (source, translated), (pj, pz) in zip(self._history, self.prev_slots[-len(self._history):]):
            if self.show_source:
                pj.config(text=source, fg="#666666")
                pj.pack(before=top, pady=(8, 0))
            pz.config(text=translated, fg="#b0b0b0", bg=self.bg_color if translated else self.root.cget("bg"))
            pz.pack(before=top, pady=(0, 2))
        self.jp_label.config(text="")
        self.zh_label.config(text="", bg=self.root.cget("bg"))
        self._fade_prev()
        return True

    def _fade_prev(self):
        """上一句從定稿的顏色漸漸退成淡色，不要一移上去就突然變暗。"""
        if self._prev_job is not None:
            self.root.after_cancel(self._prev_job)
        pj, pz = self.prev_slots[-1]    # 只有剛移上去的那句要退色，更早的本來就是淡色
        pairs = [(lb, self.root.winfo_rgb(a), self.root.winfo_rgb(b))
                 for lb, a, b in ((pj, "#888888", "#666666"), (pz, "white", "#b0b0b0"))]

        def step(i):
            k = (i + 1) / self.PREV_FADE_STEPS
            for lb, a, b in pairs:
                lb.config(fg="#" + "".join(f"{int(x + (y - x) * k) // 257:02x}" for x, y in zip(a, b)))
            self._prev_job = self.root.after(self.PREV_FADE_MS // self.PREV_FADE_STEPS, step, i + 1) \
                if i + 1 < self.PREV_FADE_STEPS else None

        step(0)

    def _fade_in(self, pairs):
        """定稿淡入。文字立刻就位，只有顏色由暗轉亮。

        刻意不延後文字出現——整個專案的重點是即時性，為了視覺效果多等幾十毫秒
        不划算。這裡只是把「硬切」換成「亮起來」，感知延遲不變。
        pairs 是 [(label, 目標色)]，兩行一起走同一組步進。
        """
        if self._fade_job is not None:
            self.root.after_cancel(self._fade_job)
            self._fade_job = None
        if self._alpha < self.ALPHA:    # 整個視窗正要淡入，字色再由暗轉亮會變成兩層閃爍
            for lb, col in pairs:
                lb.config(fg=col)
            return
        targets = [(lb, self.root.winfo_rgb(col)) for lb, col in pairs]

        def step(i):
            k = self.FADE_FROM + (1.0 - self.FADE_FROM) * (i + 1) / self.FADE_STEPS
            for lb, (r, g, b) in targets:
                lb.config(fg=f"#{int(r*k)//257:02x}{int(g*k)//257:02x}{int(b*k)//257:02x}")
            if i + 1 < self.FADE_STEPS:
                self._fade_job = self.root.after(self.FADE_MS // self.FADE_STEPS, step, i + 1)
            else:
                self._fade_job = None
                for lb, col in pairs:
                    lb.config(fg=col)      # 最後一格設回精確的目標色

        step(0)

    def _on_resize(self, event=None):
        """折行寬度跟著視窗寬度。

        原本 wraplength 寫死 880，但視窗寬度是可變的（且由 config 還原），
        所以拉寬視窗完全沒效果——多出來的寬度永遠空著。
        只在寬度真的變了才動，否則會和 _fit_height 來回觸發。
        """
        import AppKit
        h, y = self.root.winfo_height(), self.root.winfo_y()
        # 只認按著滑鼠（含放開後一下子）時的變化：程式自己調高度時，
        # 會先收到舊值或高度、位置只套用一半的回報，不能當成使用者拖動
        if AppKit.NSEvent.pressedMouseButtons():
            self._user_until = time.time() + 0.5
        if (h, y) != self._auto_geo and time.time() < self._user_until:
            auto_h, auto_y = self._auto_geo
            if h == auto_h:
                self.base_y += y - auto_y        # 純拖動：基準跟著平移
            else:                                # 使用者改高度：整組重設，扣掉原文多長的部分
                d = self._jp_extra()
                self.base_h, self.base_y = h - d, y + d
            self._auto_geo = (h, y)

        w = self.root.winfo_width()
        if w <= 1 or w == self._last_w:
            return
        self._last_w = w
        wrap = max(200, w - self.PAD * 2)
        self.jp_label.config(wraplength=wrap)
        self.zh_label.config(wraplength=wrap)
        for pj, pz in self.prev_slots:
            pj.config(wraplength=wrap)
            pz.config(wraplength=wrap)
        self.status_label.config(wraplength=wrap)
        self._fit_height()

    def _jp_extra(self) -> int:
        """譯文上方比一行原文多出來的高度（原文折行＋上一句）；都沒有時是 0。"""
        extra = 0
        for lb in (x for slot in self.prev_slots for x in slot):
            if lb.winfo_manager():
                pady = lb.pack_info()["pady"]
                extra += lb.winfo_reqheight() + (sum(pady) if isinstance(pady, tuple) else 2 * pady)
        if not self.jp_label.winfo_manager():
            return extra
        return extra + max(0, self.jp_label.winfo_reqheight() - self._jp_probe.winfo_reqheight())

    def _fit_height(self):
        """視窗高度跟著內容，但不低於使用者設定的高度。

        原文往上長、譯文往下長，兩行的交界固定，哪一邊折行都不會推動另一邊。
        往下長碰到螢幕底就整個往上推，不讓譯文掉出螢幕外。
        """
        d = self._jp_extra()
        # 不用 root.winfo_reqheight()：pack 要到 idle 才重算，剛改的文字還沒算進去
        need = 0
        for lb in self.root.pack_slaves():
            pady = lb.pack_info()["pady"]
            need += lb.winfo_reqheight() + (sum(pady) if isinstance(pady, tuple) else 2 * pady)
        h = max(self.base_h, need - d) + d
        y = min(self.base_y - d, self.root.winfo_screenheight() - h)
        if (h, y) == self._auto_geo:
            return
        self._auto_geo = (h, y)
        self.root.geometry(f"{self.root.winfo_width()}x{h}+{self.root.winfo_x()}+{y}")

    def _poll(self):
        if self._quit_requested and self._on_close is not None:
            self._on_close()
            return
        now = time.time()
        msg = _drain_last(status_queue)
        if msg is not None:
            first = msg.strip().splitlines()[0] if msg.strip() else msg
            self.status_label.config(text=first if len(first) <= 80 else first[:80] + "…")
            self.status_label.pack(after=self.zh_label, pady=(0, 6))
            self._status_until = now + self.STATUS_SECONDS
            self._wake()
            self._fit_height()
        elif self._status_until and now >= self._status_until:
            self.status_label.pack_forget()
            self._status_until = 0.0
            self._fit_height()
        if now >= self._hold_until:
            # 定稿一次只取一筆：整個抽乾只留最後一筆會讓同一 tick 內先到的句子被跳過
            try:
                source, translated = subtitle_queue.get_nowait()
            except queue.Empty:
                # 沒有定稿才顯示部分結果，兩者都取最新的一筆
                partial = _drain_last(partial_queue)
                if partial is not None:
                    confirmed, tentative = partial
                    shown = confirmed + (tentative if config.SHOW_TENTATIVE else "")
                    self._partial_kept = bool(shown) and _keep_final(self._cur_final is not None, shown)
                    if shown and not self._partial_kept:
                        moved = self._promote()
                        self.jp_label.config(text=f"{shown}…", fg="#556677")
                        if moved:   # 換句的第一個部分結果才淡入，之後逐字長出來的不用
                            self._fade_in([(self.jp_label, "#556677")])
                        self._wake()
                        self._fit_height()
                ptrans = _drain_last(partial_trans_queue)
                if ptrans is not None and not self._partial_kept:
                    moved = self._promote()
                    self.zh_label.config(text=f"{ptrans}…", fg="#aab0d0", bg=self.bg_color)
                    if moved:
                        self._fade_in([(self.zh_label, "#aab0d0")])
                    self._wake()
                    self._fit_height()
            else:
                # 部分結果除了換句的第一個，都是逐漸長出來的，本來就讀起來連續，所以不淡入；
                # 定稿會整句換掉，那才是會感覺到「硬切」的地方。
                self._promote()
                self._partial_kept = False
                self._cur_final = (source, translated)
                self.jp_label.config(text=source)
                # 沒有譯文（單一假名不翻）時底色也拿掉，透明背景下才不會留一條色線
                self.zh_label.config(text=translated, bg=self.bg_color if translated else self.root.cget("bg"))
                self._fade_in([(self.jp_label, "#888888"), (self.zh_label, "white")])
                self._wake()
                self._fit_height()
                # 完整句停留久一點才讓下一句蓋掉，順便丟掉已過期的部分結果
                self._hold_until = now + config.FINAL_HOLD
                _drain_last(partial_queue)
                _drain_last(partial_trans_queue)
        # 滑鼠移到字幕的位置就現身，才能拖曳或按右鍵。字幕視窗不是作用中的 app，
        # 收不到 <Enter>／<Motion>，只能自己看游標位置
        px, py = self.root.winfo_pointerxy()
        if (0 <= px - self.root.winfo_rootx() < self.root.winfo_width()
                and 0 <= py - self.root.winfo_rooty() < self.root.winfo_height()):
            self._wake()
        elif self.fade_when_idle and self._alpha > 0 and now - self._last_shown > self.idle_seconds:
            self._alpha = max(0.0, self._alpha - self.ALPHA / 5)    # 每 0.1 秒一階，約 0.5 秒淡完
            self.root.attributes("-alpha", self._alpha)
            if self._alpha == 0.0:      # 淡完就清掉舊字，喚醒時才不會連舊台詞一起閃出來
                self._cur_final = None
                self._history = []
                self.jp_label.config(text="")
                self.zh_label.config(text="", bg=self.root.cget("bg"))
                for pj, pz in self.prev_slots:
                    pj.pack_forget()
                    pz.pack_forget()
                self._fit_height()
        self.root.after(100, self._poll)

    def _wake(self, event=None):
        """有新字幕或游標在字幕上：重新計時，淡出中就分幾步恢復。"""
        self._last_shown = time.time()
        if self._alpha >= self.ALPHA or self._wake_job is not None:
            return
        start = self._alpha

        # 不立刻跳回：文字與高度這一輪先在透明狀態下就位，下一輪才開始分幾步亮起來
        def step(i):
            self._alpha = start + (self.ALPHA - start) * i / self.WAKE_STEPS if i < self.WAKE_STEPS else self.ALPHA
            self.root.attributes("-alpha", self._alpha)
            self._wake_job = self.root.after(self.WAKE_MS // self.WAKE_STEPS, step, i + 1) \
                if i < self.WAKE_STEPS else None

        self._wake_job = self.root.after(self.WAKE_MS // self.WAKE_STEPS, step, 1)

    def _save_window_state(self):
        parsed = _parse_geometry(self.root.geometry())
        if parsed is None:
            return
        w, _h, x, _y = parsed
        # 存基準值而非當下值：當下可能正因為折行而長高、位置也跟著上移
        save_config({
            "width": w, "height": self.base_h,
            "x": x, "y": self.base_y,
            "jp_size": self.jp_size, "zh_size": self.zh_size,
        })

    def run(self) -> bool:
        """回傳 True 表示使用者選了「設定…」，要重新打開設定視窗。"""
        reopen = [False]

        def on_close():
            self._save_window_state()
            self.root.quit()

        self._on_close = on_close

        def on_settings():
            reopen[0] = True
            on_close()
        self.root.protocol("WM_DELETE_WINDOW", on_close)
        # 字幕視窗沒有標題列、不在 Dock，用右鍵選單結束
        menu = tk.Menu(self.root, tearoff=0)
        menu.add_command(label=t("結束 SimulSub"), command=on_close)
        for seq in ("<Button-2>", "<Control-Button-1>"):
            self.root.bind(seq, lambda e: menu.tk_popup(e.x_root, e.y_root))
        # signal handler 裡不能直接呼叫 Tcl/Tk，設旗標交由主迴圈 _poll 安全關閉
        def on_sigint(*_):
            self._quit_requested = True
        signal.signal(signal.SIGINT, on_sigint)
        def show_transcripts():     # 這場已經有紀錄就在 Finder 裡選起來，不然開資料夾
            if os.path.exists(config.transcript_file):
                subprocess.Popen(["open", "-R", config.transcript_file])
            else:
                os.makedirs(config.TRANSCRIPT_DIR, exist_ok=True)
                subprocess.Popen(["open", config.TRANSCRIPT_DIR])

        screen_entry = [(t("翻譯螢幕文字…"), self._translate_screen)] if self.screen_translate else []
        if self.chat_translate:
            screen_entry.append((t("翻譯聊天室…"), self._toggle_chat, lambda: self._chat is not None))
        from .screen import KEY_P, KEY_H, KEY_L
        info = [(self.session_stats(), None, self.session_stats), None] if self.session_stats else []
        self._status_item = self._add_status_item(screen_entry + info + [
            (t("暫停翻譯"), self._toggle_pause, config.paused.is_set, (KEY_P, "p")),
            (t("隱藏字幕視窗"), self._toggle_visible, lambda: not self.visible, (KEY_H, "h")),
            (t("鎖定字幕視窗"), self._toggle_lock, lambda: self.locked, (KEY_L, "l")),
            None,
            (t("設定…"), on_settings), (t("打開字幕紀錄"), show_transcripts),
            None, (t("結束 SimulSub"), on_close)])
        if self.screen_translate:
            from .screen import register_hotkey
            # 快速鍵回呼來自 Carbon 事件，同選單一樣只丟進佇列，交給 after 迴圈處理
            if register_hotkey(lambda: self._screen_jobs.put("start")) and self._status_item:
                import AppKit
                mi = self._status_item[0].menu().itemAtIndex_(0)
                mi.setKeyEquivalent_("t")
                mi.setKeyEquivalentModifierMask_(AppKit.NSEventModifierFlagControl | AppKit.NSEventModifierFlagOption)
            self._poll_screen()
        self.root.mainloop()
        if self._status_item:
            import AppKit
            AppKit.NSStatusBar.systemStatusBar().removeStatusItem_(self._status_item[0])
        self.root.destroy()
        return reopen[0]

    def _add_status_item(self, entries: list):
        """選單列圖示。點選單只把動作名稱丟進佇列，交給 Tk 的 after 迴圈執行：
        在 ObjC 回呼裡直接呼叫 Tk 可能讓 Python 當掉（GIL 狀態不對）。"""
        try:
            import AppKit
            from Foundation import NSObject
        except ImportError:
            return None
        pending = queue.Queue()

        class _Target(NSObject):
            def fire_(self, sender):
                pending.put(sender.tag())

        target = _Target.alloc().init()
        item = AppKit.NSStatusBar.systemStatusBar().statusItemWithLength_(AppKit.NSVariableStatusItemLength)
        # 單色版 app 圖示（36px＝18pt @2x），template 讓系統依淺色／深色選單列上色
        icon = AppKit.NSImage.alloc().initWithContentsOfFile_(os.path.join(config.ASSETS, "menubar.png"))
        icon.setSize_((18, 18))
        icon.setTemplate_(True)
        item.button().setImage_(icon)
        menu = AppKit.NSMenu.alloc().init()
        from .screen import register_hotkey
        checks = []     # 第三個元素是回傳勾選狀態的函式；第四個是全域快速鍵 (keycode, 選單顯示的字母)
        titles = []     # 第二個元素是 None 的是唯讀資訊列，第三個元素回傳標題
        for i, entry in enumerate(entries):     # None 是分隔線
            if entry is None:
                menu.addItem_(AppKit.NSMenuItem.separatorItem())
                continue
            if entry[1] is None:
                # 不設 action：選單自動啟用的判斷也會把它當成不能點
                mi = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(entry[0], None, "")
                mi.setEnabled_(False)
                menu.addItem_(mi)
                titles.append((mi, entry[2]))
                continue
            mi = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(entry[0], "fire:", "")
            mi.setTarget_(target)
            mi.setTag_(i)
            menu.addItem_(mi)
            if len(entry) > 2:
                checks.append((mi, entry[2]))
            # 快速鍵跟點選單走同一個佇列，Carbon 回呼裡不直接碰 Tk
            if len(entry) > 3 and register_hotkey(lambda i=i: pending.put(i), entry[3][0]):
                mi.setKeyEquivalent_(entry[3][1])
                mi.setKeyEquivalentModifierMask_(AppKit.NSEventModifierFlagControl | AppKit.NSEventModifierFlagOption)
        item.setMenu_(menu)

        def poll():
            try:
                entries[pending.get_nowait()][1]()
            except queue.Empty:
                pass
            for mi, state in checks:
                mi.setState_(1 if state() else 0)
            for mi, title in titles:
                mi.setTitle_(title())
            self.root.after(100, poll)
        poll()
        return item, target     # 留著參考，不然會被回收、圖示消失
