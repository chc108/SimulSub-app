"""設定視窗共用的小元件與對話框。"""

import json
import os
import threading
import webbrowser
import tkinter as tk
from tkinter import ttk, font

from . import config, updater
from .asr import audio_apps, check_live_key, _sck_display
from .i18n import t
from .llm import AnthropicBackend, GeminiBackend, ollama_models

# 設定視窗用系統原生控制項（ttk aqua），外觀跟著 macOS 的淺色／深色


def _hint(parent, text):
    """欄位下方的用途說明：系統字、次要文字色，深淺色都跟著系統。"""
    f = font.nametofont("TkDefaultFont").copy()
    f.configure(size=11)
    return ttk.Label(parent, text=text, font=f, foreground="systemSecondaryLabelColor")


def _popup(parent, choices, variable, width=12):
    """原生彈出式選單。choices 是 [(值, 顯示文字)]；variable 存的是值。之後可用 btn.set_choices 換選項。"""
    names = {}
    ttk.Style(parent).configure("Popup.TMenubutton", anchor="w")   # 跟 NSPopUpButton 一樣標題靠左
    btn = ttk.Menubutton(parent, width=width, style="Popup.TMenubutton")
    menu = tk.Menu(btn, tearoff=False)
    btn["menu"] = menu

    def set_choices(new):
        names.clear()
        names.update(new)
        menu.delete(0, "end")
        for code, name in new:
            # Tk radiobutton 的 value="" 會被當成未指定而寫入 label 文字，改由 command 設回實際值
            menu.add_radiobutton(label=name, value=code, variable=variable,
                                 command=lambda c=code: variable.set(c))
        btn.configure(text=names.get(variable.get(), variable.get()))
    btn.set_choices = set_choices
    set_choices(choices)
    variable.trace_add("write", lambda *_: btn.configure(text=names.get(variable.get(), variable.get())))
    return btn


# 字幕可選的字型，比預設不那麼制式；沒裝的不列
SUBTITLE_FONTS = ["PingFang TC", "Hiragino Sans", "Source Han Sans TC", "Yuanti TC",
                  "Hiragino Maru Gothic ProN", "Tsukushi A Round Gothic", "HanziPen TC",
                  "Hannotate TC", "Kaiti TC", "LXGW WenKai TC", "LXGW WenKai", "Klee"]

OTHER_MODEL = "__other__"   # 選單「其他…」的值，選了會跳出輸入框


def _run_modal(parent, win, focus=None):
    """排好位置的對話框顯示出來、拿到焦點並鎖住其他視窗的輸入，直到它關掉。"""
    win.deiconify()
    win.lift()
    win.focus_force()
    if focus is not None:
        focus.focus_set()
    win.grab_set()
    parent.wait_window(win)


def _ask_text(parent, title: str, prompt: str) -> str:
    """中文按鈕的單行輸入框（simpledialog 的按鈕是英文）。取消回傳空字串。"""
    win = tk.Toplevel(parent)
    win.withdraw()      # 排好位置才顯示，不然會先在別處閃一下
    win.title(title)
    win.resizable(False, False)
    win.transient(parent)
    body = ttk.Frame(win, padding=(20, 16, 20, 16))
    body.pack(fill="both", expand=True)
    ttk.Label(body, text=prompt).grid(row=0, column=0, sticky="e", padx=(0, 8))
    entry = ttk.Entry(body, width=28)
    entry.grid(row=0, column=1, sticky="we")
    result = [""]

    def ok(_=None):
        result[0] = entry.get().strip()
        win.destroy()
    btns = ttk.Frame(body)
    btns.grid(row=1, column=0, columnspan=2, sticky="e", pady=(14, 0))
    ttk.Button(btns, text=t("確定"), command=ok, default="active").pack(side="right")
    ttk.Button(btns, text=t("取消"), command=win.destroy).pack(side="right", padx=(0, 8))
    win.bind("<Return>", ok)
    win.bind("<Escape>", lambda e: win.destroy())
    win.update_idletasks()
    win.geometry(f"+{parent.winfo_rootx() + 60}+{parent.winfo_rooty() + 120}")
    _run_modal(parent, win, focus=entry)
    return result[0]


def _alert(parent, title: str, message: str, detail: str, action: str) -> bool:
    """中文按鈕的提示框（messagebox 的按鈕是英文）。按下 action 按鈕回傳 True。"""
    win = tk.Toplevel(parent)
    win.withdraw()      # 排好位置才顯示，不然會先在別處閃一下
    win.title(title)
    win.resizable(False, False)
    win.transient(parent)
    body = ttk.Frame(win, padding=(20, 16, 20, 16))
    body.pack(fill="both", expand=True)
    ttk.Label(body, text=message, font=("Helvetica", 14, "bold")).pack(anchor="w")
    ttk.Label(body, text=detail, wraplength=340, justify="left").pack(anchor="w", pady=(8, 0))
    result = [False]

    def ok(_=None):
        result[0] = True
        win.destroy()
    btns = ttk.Frame(body)
    btns.pack(fill="x", pady=(16, 0))
    ttk.Button(btns, text=action, command=ok, default="active").pack(side="right")
    ttk.Button(btns, text=t("關閉"), command=win.destroy).pack(side="right", padx=(0, 8))
    win.bind("<Return>", ok)
    win.bind("<Escape>", lambda e: win.destroy())
    win.update_idletasks()
    win.geometry(f"+{parent.winfo_rootx() + 60}+{parent.winfo_rooty() + 120}")
    _run_modal(parent, win)
    return result[0]


def _newer_release() -> tuple[str, str, str] | None:
    """問 GitHub 公開 repo 最新的 Release；比目前版本新就回傳 (版本, 下載頁, 同版本 zip 的網址)，其他情況（含沒網路）回 None。"""
    import urllib.request
    try:
        url = f"https://api.github.com/repos/{config.UPDATE_REPO}/releases/latest"
        req = urllib.request.Request(url, headers={"User-Agent": f"SimulSub/{config.VERSION}"})
        with urllib.request.urlopen(req, timeout=3) as r:
            data = json.load(r)
        latest = data["tag_name"].lstrip("v")
        if tuple(map(int, latest.split("."))) > tuple(map(int, config.VERSION.split("."))):
            zip_url = next((a["browser_download_url"] for a in data.get("assets", [])
                            if a["name"] == updater.asset_name()), "")
            return latest, data["html_url"], zip_url
    except Exception:
        pass
    return None


def _missing_keys(asr: str, llm: str) -> list[tuple[str, str]]:
    """這組辨識／翻譯後端還缺哪些 key：[(名稱, 申請頁)]。"""
    missing = []
    if (llm == "gemini" and not os.getenv("GEMINI_API_KEY")) or (
            asr == "gemini_live" and not (os.getenv("FREE_TIER_GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY"))):
        missing.append(("Gemini API key", "https://aistudio.google.com/apikey"))
    if llm == "anthropic" and not os.getenv("ANTHROPIC_API_KEY"):
        missing.append(("Claude API key", "https://platform.claude.com/settings/keys"))
    return missing


def _onboarding(parent, system_audio: bool) -> bool:
    """第一次使用的三步導覽：錄音權限、Gemini key、使用提醒。填的 key 直接存檔；回傳是否改用本機模式。
    parent 要先隱藏：兩個視窗同時在畫面上時，點導覽會把設定視窗拉到前面蓋住導覽。"""
    win = tk.Toplevel(parent)
    win.withdraw()      # 排好位置才顯示，不然會先在別處閃一下
    win.title(t("開始使用 SimulSub"))
    win.resizable(False, False)
    body = ttk.Frame(win, padding=(20, 16, 20, 16))
    body.pack(fill="both", expand=True)
    bold = font.nametofont("TkDefaultFont").copy()
    bold.configure(size=14, weight="bold")

    def page(title, text):
        f = ttk.Frame(body)
        ttk.Label(f, text=title, font=bold).pack(anchor="w")
        ttk.Label(f, text=text, wraplength=400, justify="left").pack(anchor="w", pady=(8, 12))
        return f

    def busy(fn):       # 檢查要等幾秒，期間顯示等待游標
        win.config(cursor="watch")
        win.update()
        try:
            return fn()
        finally:
            win.config(cursor="")

    pages = []
    if system_audio:
        p1 = page(t("錄音權限"), t("SimulSub 要「螢幕與系統錄音」權限才能聽到電腦播放的聲音，只錄聲音、不錄畫面。"))
        status = ttk.Label(p1)
        status.pack(anchor="w")
        perm_btns = ttk.Frame(p1)
        ttk.Button(perm_btns, text=t("開啟系統設定"), command=lambda: webbrowser.open(
            "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture")).pack(side="left")
        ttk.Button(perm_btns, text=t("重新檢查"), command=lambda: check_permission()).pack(side="left", padx=(8, 0))
        perm_hint = _hint(p1, t("在系統設定允許 SimulSub 後，要重新開啟 SimulSub 才會生效。"))

        def check_permission():
            ok = busy(_sck_display) is not None
            status.configure(text=t("✓ 已取得權限") if ok else t("尚未取得權限"))
            for w in (perm_btns, perm_hint):
                w.pack_forget() if ok else w.pack(anchor="w", pady=(8, 0))
        check_permission()
        pages.append(p1)

    p2 = page("Gemini API key", t("預設用 Gemini 辨識和翻譯。要先申請 API key，並開啟付費：免費額度不夠串流字幕用。"))
    key_row = ttk.Frame(p2)
    key_row.pack(fill="x")
    key_entry = ttk.Entry(key_row, show="•")
    key_entry.insert(0, os.getenv("GEMINI_API_KEY", ""))
    key_entry.pack(side="left", fill="x", expand=True)
    ttk.Button(key_row, text=t("申請…"), command=lambda: webbrowser.open("https://aistudio.google.com/apikey")).pack(
        side="left", padx=(8, 0))
    test_row = ttk.Frame(p2)
    test_row.pack(fill="x", pady=(8, 0))
    test_result = ttk.Label(test_row, wraplength=300, justify="left")

    def test_key():
        key = key_entry.get().strip()
        err = busy(lambda: check_live_key(key)) if key else t("還沒填 key")
        test_result.configure(text=t("✓ 可以使用") if err is None else t("無法使用：{err}").format(err=err[:120]))
    ttk.Button(test_row, text=t("測試連線"), command=test_key).pack(side="left")
    test_result.pack(side="left", padx=(10, 0))
    local_var = tk.BooleanVar(value=False)
    if config.HAS_WHISPER:
        ttk.Checkbutton(p2, text=t("改用本機模式（Whisper＋Ollama，不需要 key）"), variable=local_var).pack(
            anchor="w", pady=(14, 0))
    else:
        _hint(p2, t("不想用雲端服務的話，完整版可以改用本機模式，不需要 key。")).pack(anchor="w", pady=(14, 0))
    pages.append(p2)

    p3 = page(t("開始使用前"), t("幾個實用的功能："))
    for tip in (t("「收音」可以只收某個 app 的聲音，例如只收瀏覽器，通知音就不會被翻到。"),
                t("「內容背景」填節目或作品名稱，「辨識提示」填人名等專有名詞，辨識和翻譯會更準。"),
                t("常用的設定可以存成「場景」，下次一鍵切換。"),
                t("固定的譯名可以加進「翻譯」分頁的詞彙表。"),
                t("⌃⌥T 可以框選螢幕上的文字來翻譯；選單列圖示的「翻譯聊天室…」會持續翻譯直播聊天室。"),
                t("字幕視窗可以拖曳、拉邊緣調整大小；「鎖定字幕視窗」後滑鼠會穿過字幕，點得到後面的影片。"),
                t("不想讓字幕出現在螢幕錄影或截圖裡，可以在「字幕」分頁設定隱藏。"),
                t("設定、鎖定、字幕紀錄與結束都在選單列的圖示裡。")):
        row = ttk.Frame(p3)
        row.pack(anchor="w", fill="x", pady=(0, 6))
        ttk.Label(row, text="•").pack(side="left", anchor="n", padx=(0, 6))
        ttk.Label(row, text=tip, wraplength=380, justify="left").pack(side="left", anchor="w")
    pages.append(p3)

    nav = ttk.Frame(body)
    nav.pack(side="bottom", fill="x", pady=(18, 0))
    current = [0]

    def close():
        key = key_entry.get().strip()
        if key and key != os.getenv("GEMINI_API_KEY", ""):
            config.save_api_key("GEMINI_API_KEY", key)
        win.destroy()

    def show(i):
        pages[current[0]].pack_forget()
        current[0] = i
        pages[i].pack(fill="both", expand=True)
        back.state(["!disabled"] if i else ["disabled"])
        forward.configure(text=t("完成") if i == len(pages) - 1 else t("下一步"))

    def go_forward():
        if current[0] == len(pages) - 1:
            close()
        else:
            show(current[0] + 1)
    forward = ttk.Button(nav, command=go_forward, default="active")
    forward.pack(side="right")
    back = ttk.Button(nav, text=t("上一步"), command=lambda: show(current[0] - 1))
    back.pack(side="right", padx=(0, 8))
    ttk.Button(nav, text=t("略過"), command=close).pack(side="left")
    win.protocol("WM_DELETE_WINDOW", close)
    win.bind("<Escape>", lambda e: close())

    # 視窗大小取各頁最大的，換頁時按鈕才不會跳動
    win.update_idletasks()
    w = max(p.winfo_reqwidth() for p in pages)
    h = max(p.winfo_reqheight() for p in pages)
    body.configure(width=w + 40, height=h + nav.winfo_reqheight() + 50)
    body.pack_propagate(False)
    show(0)
    win.update_idletasks()
    win.geometry(f"+{(win.winfo_screenwidth() - win.winfo_reqwidth()) // 2}+{(win.winfo_screenheight() - win.winfo_reqheight()) // 3}")
    win.deiconify()
    try:        # 從終端機啟動時 app 不在前景，先叫到前面，第一下點擊才會落在導覽上

        import AppKit
        AppKit.NSApp.activateIgnoringOtherApps_(True)
    except ImportError:
        pass
    win.focus_force()
    win.grab_set()
    parent.wait_window(win)
    return local_var.get()


def _preflight(parent, asr: str, llm: str, replay: bool, show_keys, app=("", ""), model="") -> bool:
    """按「開始」前檢查收音與 API key；缺了就說明並問要不要開設定／下載／申請頁。
    key 有問題時呼叫 show_keys() 切到 API key 分頁。"""
    # 第一次呼叫時系統會自己跳出權限詢問；允許後要重開程式才生效
    if not replay and _sck_display() is None:
        if _alert(parent, t("需要錄音權限"), t("沒有「螢幕與系統錄音」權限"),
                  t("SimulSub 要這個權限才能聽到電腦播放的聲音，只錄聲音、不錄畫面。"
                  "到系統設定允許 SimulSub（從終端機執行時是終端機 app），再重新開啟 SimulSub。"),
                  t("開啟系統設定")):
            webbrowser.open("x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture")
        return False
    if not replay and app[0] and app[0] not in dict(audio_apps()):
        _alert(parent, t("收音的 app 沒開"), t("{app} 沒有開著").format(app=app[1]),
               t("請先打開 {app}，或把「收音」改回「所有系統聲音」。").format(app=app[1]), t("好"))
        return False
    if llm == "openai" and not os.getenv("OPENAI_COMPAT_BASE_URL"):
        show_keys()
        _alert(parent, t("缺少 API 網址"), t("還沒填相容 API 的網址"),
               t("選擇「OpenAI 相容」時，請到「API key」分頁填入服務的 API 網址。"), t("好"))
        return False
    if llm == "openai" and not model:
        _alert(parent, t("缺少模型"), t("還沒填模型名稱"),
               t("請在「翻譯」分頁的「模型」選單選「其他…」，輸入服務提供的模型名稱。"), t("好"))
        return False
    if llm == "ollama":
        models = ollama_models()
        if models is None:
            if _alert(parent, t("Ollama 沒開"), t("連不上 Ollama"),
                      t("本機翻譯要先安裝並打開 Ollama。"), t("開啟下載頁")):
                webbrowser.open("https://ollama.com/download")
            return False
        if model not in models:
            _alert(parent, t("模型還沒下載"), t("Ollama 裡沒有 {model}").format(model=model) if model else t("Ollama 裡還沒有模型"),
                   t("在終端機執行 ollama pull {model}，下載完再按一次開始。").format(model=model or "qwen3.5:27b"), t("好"))
            return False
    missing = _missing_keys(asr, llm)
    if missing:
        show_keys()
        names = t("、").join(name for name, _ in missing)
        if _alert(parent, t("缺少 API key"), t("還沒填 {names}").format(names=names),
                  t("請到「API key」分頁填入。還沒有 key 的話，可以先開申請頁申請。"), t("開啟申請頁")):
            for _, url in missing:
                webbrowser.open(url)
        return False
    if asr == "gemini_live":
        parent.config(cursor="watch")
        parent.update()
        err = check_live_key(os.getenv("FREE_TIER_GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY"))
        parent.config(cursor="")
        if err:
            show_keys()
            if "API key not valid" in err:
                if _alert(parent, t("API key 無效"), t("Gemini API key 無效"),
                          t("請確認「API key」分頁填的 key 完整、沒有多餘的空白。") + f"\n\n{err}", t("開啟申請頁")):
                    webbrowser.open("https://aistudio.google.com/apikey")
            else:
                _alert(parent, t("連不上語音辨識"), t("連不上 Gemini 語音辨識"),
                       t("請確認網路連線，再按一次開始。") + f"\n\n{err}", t("好"))
            return False
    return True


def _number(text: str):
    n = float(text)
    return int(n) if n.is_integer() else n


def _default_model(backend: str) -> str:
    if backend == "ollama":
        return (ollama_models() or [""])[0]
    if backend == "openai":
        return ""
    return config.CLAUDE_MODEL if backend == "anthropic" else GeminiBackend.DEFAULT_MODEL


def _model_choices(backend: str, current: str) -> list:
    """後端可選的模型，預設的放第一個；config.json 手寫的其他模型也列進來，不會被選單蓋掉。"""
    if backend == "ollama":     # 列出使用者在 Ollama 下載過的模型
        models = ollama_models() or []
        return [(m, m) for m in models + ([current] if current and current not in models else [])]
    if backend == "openai":     # 各家模型名稱不同，只能自己輸入
        return ([(current, current)] if current else []) + [(OTHER_MODEL, t("其他…"))]
    default = _default_model(backend)
    prices = AnthropicBackend.PRICES if backend == "anthropic" else GeminiBackend.PRICES
    models = [default] + [m for m in prices if m != default]
    if current and current not in models:
        models.append(current)
    return [(m, t("{model}（預設）").format(model=m) if m == default else m) for m in models] + [(OTHER_MODEL, t("其他…"))]


def _pick_suggestions(parent, items: list) -> dict:
    """列出建議的詞，預設全勾；按「加入」回傳勾選的。"""
    win = tk.Toplevel(parent)
    win.withdraw()      # 排好位置才顯示，不然會先在別處閃一下
    win.title(t("建議詞彙"))
    win.resizable(False, False)
    win.transient(parent)
    body = ttk.Frame(win, padding=(20, 16, 20, 16))
    body.pack(fill="both", expand=True)
    ttk.Label(body, text=t("勾選要加入詞彙表的詞：")).pack(anchor="w", pady=(0, 8))
    checks = []
    for k, v in items:
        var = tk.BooleanVar(value=True)
        ttk.Checkbutton(body, text=f"{k}  →  {v}", variable=var).pack(anchor="w", pady=1)
        checks.append((k, v, var))
    result = {}

    def ok(_=None):
        result.update({k: v for k, v, var in checks if var.get()})
        win.destroy()
    btns = ttk.Frame(body)
    btns.pack(fill="x", pady=(14, 0))
    ttk.Button(btns, text=t("加入"), command=ok, default="active").pack(side="right")
    ttk.Button(btns, text=t("取消"), command=win.destroy).pack(side="right", padx=(0, 8))
    win.bind("<Return>", ok)
    win.bind("<Escape>", lambda e: win.destroy())
    win.update_idletasks()
    win.geometry(f"+{parent.winfo_rootx() + 60}+{parent.winfo_rooty() + 60}")
    _run_modal(parent, win)
    return result


def _review_dialog(parent, result: dict, on_add_glossary, on_append_context):
    """場後審查結果：勾選建議詞彙加進詞彙表、疑似問題供參考、背景摘要可附加到內容背景。"""
    win = tk.Toplevel(parent)
    win.withdraw()      # 排好位置才顯示，不然會先在別處閃一下
    win.title(t("審查最近紀錄"))
    win.resizable(False, False)
    win.transient(parent)
    body = ttk.Frame(win, padding=(20, 16, 20, 16))
    body.pack(fill="both", expand=True)

    def heading(text, top=0):
        ttk.Label(body, text=text, font=("Helvetica", 13, "bold")).pack(anchor="w", pady=(top, 6))

    top = 0
    if result["glossary"]:
        heading(t("建議詞彙"))
        checks = []
        for k, v in result["glossary"]:
            var = tk.BooleanVar(value=True)
            ttk.Checkbutton(body, text=f"{k}  →  {v}", variable=var).pack(anchor="w", pady=1)
            checks.append((k, v, var))

        def add():
            picked = {k: v for k, v, var in checks if var.get()}
            if picked:
                on_add_glossary(picked)
                add_btn.configure(text=t("已加入"))
                add_btn.state(["disabled"])
        add_btn = ttk.Button(body, text=t("加入詞彙表"), command=add)
        add_btn.pack(anchor="e", pady=(6, 0))
        top = 14
    if result["issues"]:
        heading(t("疑似誤譯或不一致"), top)
        for line in result["issues"]:
            ttk.Label(body, text=f"• {line}", wraplength=380, justify="left").pack(anchor="w", pady=1)
        top = 14
    if result["context_summary"]:
        heading(t("建議補充的內容背景"), top)
        ttk.Label(body, text=result["context_summary"], wraplength=380, justify="left").pack(anchor="w")

        def append():
            on_append_context(result["context_summary"])
            ctx_btn.configure(text=t("已附加"))
            ctx_btn.state(["disabled"])
        ctx_btn = ttk.Button(body, text=t("附加到內容背景"), command=append)
        ctx_btn.pack(anchor="e", pady=(6, 0))

    btns = ttk.Frame(body)
    btns.pack(fill="x", pady=(16, 0))
    ttk.Button(btns, text=t("關閉"), command=win.destroy, default="active").pack(side="right")
    win.bind("<Escape>", lambda e: win.destroy())
    win.update_idletasks()
    win.geometry(f"+{parent.winfo_rootx() + 60}+{parent.winfo_rooty() + 60}")
    _run_modal(parent, win)


def _glossary_editor(parent, path: str, title: str, on_rename=None, on_delete=None, suggest=None):
    """詞彙表清單：點一列帶進下方欄位，改完按儲存；每次變動直接寫回 json。
    給了 on_rename／on_delete 就多出改名、刪除整份的按鈕（預設那份不給）。
    suggest(data) 在主執行緒呼叫、回傳一個工作，工作在背景執行緒跑，回傳建議的 [(原文, 譯文)]；沒有字幕紀錄回 None。"""
    data = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

    win = tk.Toplevel(parent)
    win.title(title)
    win.resizable(False, False)
    body = ttk.Frame(win, padding=16)
    body.pack(fill="both", expand=True)

    count = ttk.Label(body)
    count.grid(row=0, column=0, sticky="w", pady=(0, 6))
    table = ttk.Treeview(body, columns=("src", "tgt"), show="headings", height=12,
                         selectmode="browse")
    table.heading("src", text=t("原文"))
    table.heading("tgt", text=t("譯文"))
    table.column("src", width=190)
    table.column("tgt", width=190)
    table.grid(row=1, column=0, columnspan=3, sticky="nsew")
    bar = ttk.Scrollbar(body, orient="vertical", command=table.yview)
    bar.grid(row=1, column=3, sticky="ns")

    def on_scroll(first, last):
        # 內容放得下就收起捲軸，不留空的捲軸槽
        if float(first) <= 0 and float(last) >= 1:
            bar.grid_remove()
        else:
            bar.grid()
        bar.set(first, last)
    table.configure(yscrollcommand=on_scroll)

    key_entry, val_entry = ttk.Entry(body, width=22), ttk.Entry(body, width=22)
    ttk.Label(body, text=t("原文：")).grid(row=2, column=0, sticky="e", pady=(12, 0))
    key_entry.grid(row=2, column=1, columnspan=2, sticky="we", pady=(12, 0))
    ttk.Label(body, text=t("譯文：")).grid(row=3, column=0, sticky="e", pady=(6, 0))
    val_entry.grid(row=3, column=1, columnspan=2, sticky="we", pady=(6, 0))
    body.columnconfigure(1, weight=1)

    selected = [None]       # 目前選中的原文；改了原文再儲存＝改名

    def set_text(entry, text):
        entry.delete(0, "end")
        entry.insert(0, text)

    def refresh():
        table.delete(*table.get_children())
        for k in sorted(data):
            table.insert("", "end", iid=k, values=(k, data[k]))
        count.configure(text=t("共 {n} 條").format(n=len(data)))

    def on_select(_):
        sel = table.selection()
        if sel:
            selected[0] = sel[0]
            set_text(key_entry, sel[0])
            set_text(val_entry, data[sel[0]])
        del_btn.state(["!disabled"] if sel else ["disabled"])

    def clear():
        selected[0] = None
        table.selection_remove(*table.selection())
        set_text(key_entry, "")
        set_text(val_entry, "")
        del_btn.state(["disabled"])
        key_entry.focus_set()

    def write():
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        refresh()
        clear()

    def save():
        k, v = key_entry.get().strip(), val_entry.get().strip()
        if not k or not v:
            return
        if selected[0] is not None and selected[0] != k:
            data.pop(selected[0], None)
        data[k] = v
        write()

    def delete():
        if selected[0] in data:
            del data[selected[0]]
            write()

    table.bind("<<TreeviewSelect>>", on_select)
    whole = ttk.Frame(body)
    whole.grid(row=0, column=1, columnspan=3, sticky="e", pady=(0, 6))
    if suggest:
        suggest_btn = ttk.Button(whole, text=t("從紀錄建議…"), command=lambda: run_suggest())
        suggest_btn.pack(side="left")
    if on_rename:
        ttk.Button(whole, text=t("改名…"), command=lambda: on_rename(win)).pack(side="left", padx=(8, 0))
        ttk.Button(whole, text=t("刪除這份詞彙表…"), command=lambda: on_delete(win)).pack(side="left", padx=(8, 0))

    def run_suggest():
        suggest_btn.state(["disabled"])
        suggest_btn.configure(text=t("分析中…"))
        box = {}
        job = suggest(dict(data))

        def work():
            try:
                box["result"] = job()
            except Exception as e:
                box["error"] = e
        threading.Thread(target=work, daemon=True).start()

        def done():
            if not win.winfo_exists():
                return
            if not box:
                win.after(200, done)
                return
            suggest_btn.state(["!disabled"])
            suggest_btn.configure(text=t("從紀錄建議…"))
            if "error" in box:
                _alert(win, t("建議詞彙"), t("沒辦法取得建議"), str(box["error"])[:300], t("好"))
            elif box["result"] is None:
                _alert(win, t("建議詞彙"), t("還沒有字幕紀錄"), t("先用這個語言翻譯一段，再回來建議。"), t("好"))
            elif not box["result"]:
                _alert(win, t("建議詞彙"), t("沒有新的建議"), t("最近的字幕裡沒找到要加的詞。"), t("好"))
            else:
                picked = _pick_suggestions(win, box["result"])
                if picked:
                    data.update(picked)
                    write()
        done()
    btns = ttk.Frame(body)
    btns.grid(row=4, column=0, columnspan=4, sticky="e", pady=(14, 0))
    ttk.Button(btns, text=t("新增"), command=clear).pack(side="left")
    del_btn = ttk.Button(btns, text=t("刪除"), command=delete)
    del_btn.pack(side="left", padx=(8, 0))
    del_btn.state(["disabled"])
    ttk.Button(btns, text=t("儲存"), command=save, default="active").pack(side="left", padx=(8, 0))
    win.bind("<Return>", lambda e: save())
    win.bind("<Escape>", lambda e: win.destroy())
    refresh()
    return win


def _apply_appearance(mode: str):
    """設定視窗與對話框的外觀：light／dark 固定淺色或深色，system 跟著系統。"""
    try:
        import AppKit
    except ImportError:
        return
    names = {"light": AppKit.NSAppearanceNameAqua, "dark": AppKit.NSAppearanceNameDarkAqua}
    look = AppKit.NSAppearance.appearanceNamed_(names[mode]) if mode in names else None
    AppKit.NSApplication.sharedApplication().setAppearance_(look)


