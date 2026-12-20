"""啟動設定視窗。"""

import functools
import json
import os
import threading
import webbrowser
import tkinter as tk
from tkinter import ttk, font

from . import config, i18n, updater
from .asr import audio_apps, _sck_display, apple_speech_available
from .config import ROOT, LANGUAGE_OPTIONS, load_config, save_config
from .i18n import t
from .llm import (AnthropicBackend, GeminiBackend, OllamaBackend, OpenAICompatBackend, suggest_glossary,
                  review_session_logs, suggest_scene_fields)
from .textproc import glossary_names, glossary_path, log_pairs
from .ui_dialogs import (
    OTHER_MODEL, SUBTITLE_FONTS,
    _alert, _apply_appearance, _ask_text, _onboarding, _default_model, _glossary_editor,
    _hint, _missing_keys, _model_choices, _newer_release, _number, _popup,
    _preflight, _review_dialog,
)


def _recent_log_pairs(src: str, tgt: str, limit: int = 100) -> list[tuple[str, str]]:
    """最近的字幕紀錄（log）取新到舊、不重複的 limit 句。"""
    import glob
    pairs, seen = [], set()
    for f in sorted(glob.glob(os.path.join(ROOT, "log_*.txt")), reverse=True):
        with open(f, encoding="utf-8") as fh:
            for a, b in log_pairs(fh.read(), f"{src}_{tgt}"):
                if len(a) >= 3 and a not in seen and len(pairs) < limit:
                    seen.add(a)
                    pairs.append((a, b))
    return pairs


def _backend_for(llm: str, model: str, keys: dict[str, str] | None = None):
    """依設定視窗目前選的後端與模型建立翻譯後端，給整批分析用（逾時放寬）。"""
    def _get(var: str) -> str:
        if keys is not None and var in keys:
            return keys[var]
        return os.getenv(var, "")

    model = "" if model == OTHER_MODEL else model
    if llm == "anthropic":
        api_key = _get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(t("請先在「API key」分頁填好 Anthropic 的 key。"))
        backend = AnthropicBackend(api_key, model or config.CLAUDE_MODEL)
    elif llm == "gemini":
        api_key = _get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(t("請先在「API key」分頁填好 Gemini 的 key。"))
        backend = GeminiBackend(api_key, model)
    elif llm == "ollama":
        backend = OllamaBackend(model or _default_model("ollama"))
    else:
        base_url = _get("OPENAI_COMPAT_BASE_URL")
        if not base_url:
            raise RuntimeError(t("請先在「API key」分頁填好相容 API 的網址。"))
        if not model:
            raise RuntimeError(t("請先在「翻譯」分頁填好模型名稱。"))
        backend = OpenAICompatBackend(base_url, _get("OPENAI_COMPAT_API_KEY"), model)
    backend.client = backend.client.with_options(timeout=60.0)    # 翻譯用的逾時是給單句的
    return backend


def _startup_dialog() -> tuple[dict, dict, str, str, str] | None:
    """啟動設定視窗。回傳 (src, tgt, context, whisper_prompt, tone)，取消回傳 None；換介面語言時用新語言重開。"""
    while True:
        i18n.set_language(load_config().get("ui_language", "system"))
        r = _settings_window()
        if r != "reload":
            return r


def _settings_window():
    from .ui import RoundLabel, SubtitleWindow

    cfg = load_config()
    result = {}

    root = tk.Tk()
    root.withdraw()     # 排好位置才顯示，不然會先在左上角閃一下
    root.title("SimulSub")
    root.resizable(False, False)

    outer = ttk.Frame(root, padding=(4, 14, 4, 20))
    outer.pack(fill="both", expand=True)
    # 分頁按鈕預設壓在底下的方框邊上，往下推開留一點間距
    ttk.Style(root).configure("TNotebook", tabmargins=(0, 0, 0, 22))
    tabs = ttk.Notebook(outer)
    tabs.pack(fill="both", expand=True)

    def form(parent):
        f = ttk.Frame(parent, padding=(10, 14, 12, 12))
        f.columnconfigure(1, weight=1)
        return f

    def label(parent, text, row, top=8):
        ttk.Label(parent, text=text).grid(row=row, column=0, sticky="ne", padx=(0, 8), pady=(top, 0))

    # ── 一般 ──
    main = form(tabs)
    tabs.add(main, text=t("一般"))
    src_var = tk.StringVar(value=cfg.get("src_code") or LANGUAGE_OPTIONS["src"][0]["code"])
    tgt_var = tk.StringVar(value=cfg.get("tgt_code") or LANGUAGE_OPTIONS["tgt"][0]["code"])
    label(main, t("來源語言："), 0, top=3)
    _popup(main, [(o["code"], t(o["name"])) for o in LANGUAGE_OPTIONS["src"]], src_var, width=16).grid(
        row=0, column=1, sticky="w")
    label(main, t("目標語言："), 1, top=11)
    _popup(main, [(o["code"], t(o["name"])) for o in LANGUAGE_OPTIONS["tgt"]], tgt_var, width=16).grid(
        row=1, column=1, sticky="w", pady=(8, 0))
    # 收音：所有系統聲音，或只收某個 app
    app_var = tk.StringVar(value=cfg.get("audio_app", ""))
    app_names = {"": t("所有系統聲音")}
    if cfg.get("audio_app"):
        app_names[cfg["audio_app"]] = cfg.get("audio_app_name", cfg["audio_app"])
    label(main, t("收音："), 2, top=11)
    app_btn = _popup(main, list(app_names.items()), app_var, width=20)
    app_btn.grid(row=2, column=1, sticky="w", pady=(8, 0))

    def refresh_apps():     # 每次打開選單才列出當下開著的 app
        running = audio_apps()
        app_names.update(running)
        choices = [("", t("所有系統聲音"))] + running
        if app_var.get() and app_var.get() not in dict(running):    # 選過但現在沒開的留著
            choices.append((app_var.get(), app_names[app_var.get()]))
        app_btn.set_choices(choices)
    app_btn.nametowidget(app_btn["menu"]).configure(postcommand=refresh_apps)
    ttk.Separator(main).grid(row=3, column=0, columnspan=2, sticky="we", pady=14)

    entries = {}
    for i, (key, text, hint) in enumerate((
            ("last_context", t("內容背景："), ""),
            ("last_tone", t("語氣描述："), ""),
            ("last_whisper_prompt", t("辨識提示："), t("專有名詞，以頓號（、）分隔，用來源語言寫")))):
        row = 5 + i * 2
        label(main, text, row, top=10)
        e = ttk.Entry(main, width=32)
        e.insert(0, cfg.get(key, ""))
        e.grid(row=row, column=1, sticky="we", pady=(8, 0))
        if hint:
            _hint(main, hint).grid(row=row + 1, column=1, sticky="w", pady=(2, 0))
        entries[key] = e

    label(main, t("多人模式："), 11, top=11)
    multi_var = tk.BooleanVar(value=cfg.get("multi_speaker", False))
    ttk.Checkbutton(main, text=t("適用多人交替說話"), variable=multi_var).grid(
        row=11, column=1, sticky="w", pady=(10, 0))

    ttk.Separator(main).grid(row=12, column=0, columnspan=2, sticky="we", pady=14)
    label(main, t("外觀："), 13, top=3)
    look_var = tk.StringVar(value=cfg.get("ui_appearance", "system"))
    _popup(main, [("system", t("跟隨系統")), ("light", t("淺色")), ("dark", t("深色"))], look_var, width=16).grid(
        row=13, column=1, sticky="w")
    look_var.trace_add("write", lambda *_: _apply_appearance(look_var.get()))
    _apply_appearance(look_var.get())
    label(main, t("介面語言："), 14, top=11)
    lang_var = tk.StringVar(value=cfg.get("ui_language", "system"))
    _popup(main, [("system", t("跟隨系統")), ("zh", "繁體中文"), ("en", "English"), ("ja", "日本語")],
           lang_var, width=16).grid(row=14, column=1, sticky="w", pady=(8, 0))

    def relaunch():
        save_config({"ui_language": lang_var.get()})
        result["reload"] = True
        root.destroy()
    lang_var.trace_add("write", lambda *_: lang_var.get() != cfg.get("ui_language", "system")
                       and root.after(50, relaunch))

    # ── 翻譯與字幕：只寫入改過的值，沒動過的 key 不會被加進 config.json ──
    _asr_cfg = cfg.get("asr_backend", config.ASR_BACKEND)
    if _asr_cfg == "whisper" and not config.HAS_WHISPER:
        _asr_cfg = "gemini_live"
    elif _asr_cfg == "apple_speech" and not apple_speech_available():
        _asr_cfg = "gemini_live"
    adv_initial = {
        "asr_backend": _asr_cfg,
        "llm_backend": cfg.get("llm_backend") or config.DEFAULT_BACKEND,
        "llm_model": cfg.get("llm_model") or _default_model(cfg.get("llm_backend") or config.DEFAULT_BACKEND),
        "partial_translate": cfg.get("partial_translate", config.PARTIAL_TRANSLATE),
        "subtitle_fade": cfg.get("subtitle_fade", True),
        "subtitle_history_lines": (0 if not cfg.get("subtitle_show_prev", True)
                                   else min(3, max(0, int(cfg.get("subtitle_history_lines", 1))))),
        "subtitle_fade_seconds": cfg.get("subtitle_fade_seconds", SubtitleWindow.IDLE_SECONDS),
        "subtitle_bg": "outline" if cfg.get("subtitle_bg") == "outline" else "transparent",   # 舊的「不透明」已拿掉
        "subtitle_bg_color": cfg.get("subtitle_bg_color", "#000000"),
        "ui_appearance": cfg.get("ui_appearance", "system"),
        "subtitle_show_source": cfg.get("subtitle_show_source", True),
        "subtitle_show_prev": cfg.get("subtitle_show_prev", True),
        "subtitle_font": cfg.get("subtitle_font", "Helvetica"),
        "subtitle_locked": cfg.get("subtitle_locked", False),
        "subtitle_hide_capture": cfg.get("subtitle_hide_capture", False),
        "glossary": cfg.get("glossary", {}),
        "auto_context": cfg.get("auto_context", config.AUTO_CONTEXT),
        "auto_context_minutes": cfg.get("auto_context_minutes", config.AUTO_CONTEXT_MINUTES),
    }
    adv = form(tabs)
    tabs.add(adv, text=t("翻譯"))
    asr_var = tk.StringVar(value=adv_initial["asr_backend"])
    llm_var = tk.StringVar(value=adv_initial["llm_backend"])
    partial_var = tk.BooleanVar(value=adv_initial["partial_translate"])
    fade_var = tk.BooleanVar(value=adv_initial["subtitle_fade"])
    bg_var = tk.StringVar(value=adv_initial["subtitle_bg"])
    color_var = tk.StringVar(value=adv_initial["subtitle_bg_color"])
    source_var = tk.BooleanVar(value=adv_initial["subtitle_show_source"])
    font_var = tk.StringVar(value=adv_initial["subtitle_font"])
    lock_var = tk.BooleanVar(value=adv_initial["subtitle_locked"])
    capture_var = tk.BooleanVar(value=adv_initial["subtitle_hide_capture"])
    auto_var = tk.BooleanVar(value=adv_initial["auto_context"])
    minutes_var = tk.StringVar(value=str(adv_initial["auto_context_minutes"]))

    label(adv, t("語音辨識："), 0, top=3)
    asr_choices = [("whisper", t("本機（Whisper）")), ("gemini_live", "Gemini Live")]
    if apple_speech_available():
        asr_choices.append(("apple_speech", t("本機（Apple 語音辨識）")))
    _popup(adv, asr_choices, asr_var).grid(
        row=0, column=1, sticky="w")

    def on_asr_change(*_):     # 一般版沒帶 Whisper：說明要換完整版，選單退回 Gemini Live
        if asr_var.get() == "whisper" and not config.HAS_WHISPER:
            asr_var.set("gemini_live")
            if _alert(root, t("需要完整版"), t("本機辨識要用完整版"),
                      t("完整版多帶了 Whisper 本機辨識（約 1 GB）。下載後取代這個 app 即可。"), t("前往下載")):
                webbrowser.open(f"https://github.com/{config.UPDATE_REPO}/releases/latest")
    # 原生選單還在追蹤滑鼠時開對話框會被吞掉，等選單收起再開
    asr_var.trace_add("write", lambda *_: root.after(50, on_asr_change))
    label(adv, t("翻譯："), 1, top=11)
    _popup(adv, [("gemini", "Gemini"), ("anthropic", "Claude"), ("ollama", t("本機（Ollama）")),
                 ("openai", t("OpenAI 相容"))], llm_var).grid(
        row=1, column=1, sticky="w", pady=(8, 0))
    label(adv, t("模型："), 2, top=11)
    model_var = tk.StringVar(value=adv_initial["llm_model"])
    model_popup = _popup(adv, _model_choices(llm_var.get(), model_var.get()), model_var, width=24)
    model_popup.grid(row=2, column=1, sticky="w", pady=(8, 0))
    # 換後端時改成新後端的預設模型：另一個後端的模型名稱在這邊無效
    last_llm = [llm_var.get()]

    def on_llm_change(*_):
        if llm_var.get() != last_llm[0]:
            last_llm[0] = llm_var.get()
            model_var.set(_default_model(llm_var.get()))
            model_popup.set_choices(_model_choices(llm_var.get(), model_var.get()))
    llm_var.trace_add("write", on_llm_change)
    last_model = [model_var.get()]

    def ask_model():
        name = _ask_text(root, t("其他模型"), t("模型名稱："))
        model_var.set(name or last_model[0])
        model_popup.set_choices(_model_choices(llm_var.get(), model_var.get()))

    def on_model_change(*_):
        if model_var.get() != OTHER_MODEL:
            last_model[0] = model_var.get()
            return
        # 原生選單還在追蹤滑鼠時開對話框會被吞掉，等選單收起再開
        root.after(50, ask_model)
    model_var.trace_add("write", on_model_change)

    ttk.Separator(adv).grid(row=4, column=0, columnspan=2, sticky="we", pady=14)
    label(adv, t("內容背景："), 5, top=1)
    ttk.Checkbutton(adv, text=t("自動補上目前的話題"), variable=auto_var).grid(row=5, column=1, sticky="w")
    # 一次總結至少要累積 AUTO_CONTEXT_MIN_LINES（15）句，間隔再短就常常湊不滿而跳過
    minute_choices = [("3", t("每 3 分鐘")), ("5", t("每 5 分鐘")), ("10", t("每 10 分鐘"))]
    if minutes_var.get() not in dict(minute_choices):
        minute_choices.append((minutes_var.get(), t("每 {n} 分鐘").format(n=minutes_var.get())))
    label(adv, t("更新間隔："), 7, top=13)
    minutes_popup = _popup(adv, minute_choices, minutes_var, width=16)
    minutes_popup.grid(row=7, column=1, sticky="w", pady=(10, 0))
    auto_var.trace_add("write", lambda *_: minutes_popup.state(["!disabled"] if auto_var.get() else ["disabled"]))
    if not auto_var.get():
        minutes_popup.state(["disabled"])

    ttk.Separator(adv).grid(row=8, column=0, columnspan=2, sticky="we", pady=14)
    label(adv, t("詞彙表："), 9, top=4)

    def pair_name():
        src = t(next(o["name"] for o in LANGUAGE_OPTIONS["src"] if o["code"] == src_var.get()))
        tgt = t(next(o["name"] for o in LANGUAGE_OPTIONS["tgt"] if o["code"] == tgt_var.get()))
        return f"{src} → {tgt}"

    # 每個語言對各記一份「目前用哪份詞彙表」；空字串是預設那份
    gloss_choice = dict(cfg.get("glossary", {}))
    gloss_var = tk.StringVar()
    gloss_row = ttk.Frame(adv)
    gloss_row.grid(row=9, column=1, sticky="w")
    gloss_popup = _popup(gloss_row, [], gloss_var, width=10)
    gloss_popup.pack(side="left")

    def pair():
        return f"{src_var.get()}_{tgt_var.get()}"

    def reload_glossaries(select=None):
        names = glossary_names(ROOT, src_var.get(), tgt_var.get())
        current = gloss_choice.get(pair(), "") if select is None else select
        gloss_popup.set_choices([("", t("預設"))] + [(n, n) for n in names])
        gloss_var.set(current if current in names else "")
    gloss_var.trace_add("write", lambda *_: gloss_choice.__setitem__(pair(), gloss_var.get()))

    def ask_name(parent, title):
        while True:
            name = _ask_text(parent, title, t("名稱："))
            if not name:
                return ""
            if "/" in name or ":" in name or name.startswith(".") or name in ("預設", t("預設")):
                _alert(parent, title, t("這個名稱不能用"), t("名稱不能含有「/」或「:」，也不能叫「預設」。"), t("好"))
            elif name in glossary_names(ROOT, src_var.get(), tgt_var.get()):
                _alert(parent, title, t("已經有同名的詞彙表"), t("請換一個名稱。"), t("好"))
            else:
                return name

    def path_of(name):
        return glossary_path(ROOT, src_var.get(), tgt_var.get(), name)

    def rename(win):
        old = gloss_var.get()
        new = ask_name(win, t("詞彙表改名"))
        if new:
            if os.path.exists(path_of(old)):
                os.rename(path_of(old), path_of(new))
            win.destroy()
            reload_glossaries(new)
            open_glossary()

    def delete(win):
        name = gloss_var.get()
        if not _alert(win, t("刪除詞彙表"), t("刪除「{name}」？").format(name=name), t("整份詞彙表會移到垃圾桶。"), t("刪除")):
            return
        if os.path.exists(path_of(name)):
            import AppKit
            AppKit.NSFileManager.defaultManager().trashItemAtURL_resultingItemURL_error_(
                AppKit.NSURL.fileURLWithPath_(path_of(name)), None, None)
        win.destroy()
        reload_glossaries("")

    def lang_name(side, code):
        return next(o["name"] for o in LANGUAGE_OPTIONS[side] if o["code"] == code)

    def current_keys() -> dict[str, str]:
        return {var: e.get().strip() for var, e in key_entries.items()}

    def suggest_from_logs(data, llm, model, src, tgt, keys_map):
        """最近的字幕紀錄交給目前選的翻譯模型；沒有紀錄回 None。"""
        pairs = _recent_log_pairs(src, tgt)
        if not pairs:
            return None
        return suggest_glossary(_backend_for(llm, model, keys_map), pairs, data, lang_name("src", src), lang_name("tgt", tgt))

    def suggest_job(data):    # Tk 變數只在主執行緒讀
        return functools.partial(suggest_from_logs, data, llm_var.get(), model_var.get(),
                                 src_var.get(), tgt_var.get(), current_keys())

    def open_glossary():
        name = gloss_var.get()
        _glossary_editor(root, path_of(name), t("詞彙表：{name}（{pair}）").format(name=name or t("預設"), pair=pair_name()),
                         rename if name else None, delete if name else None, suggest_job)

    def new_glossary():
        name = ask_name(root, t("新增詞彙表"))
        if not name:
            return
        # 從目前選的那份複製，共用的詞不用重打
        data = {}
        if os.path.exists(path_of(gloss_var.get())):
            with open(path_of(gloss_var.get()), encoding="utf-8") as f:
                data = json.load(f)
        with open(path_of(name), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        reload_glossaries(name)
        open_glossary()

    ttk.Button(gloss_row, text=t("編輯…"), width=5, command=open_glossary).pack(side="left", padx=(8, 0))
    ttk.Button(gloss_row, text=t("新增…"), width=5, command=new_glossary).pack(side="left", padx=(6, 0))

    def load_glossary_data(path):
        if not os.path.exists(path):
            return {}
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def add_to_glossary(path, picked):
        data = load_glossary_data(path)
        data.update(picked)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def append_context(summary):
        entry = entries["last_context"]
        current = entry.get().strip()
        entry.delete(0, "end")
        entry.insert(0, f"{current} {summary}" if current else summary)

    def review_logs():
        # Tk 變數只在主執行緒讀；呼叫模型在背景跑，不卡住設定視窗
        path, src, tgt = path_of(gloss_var.get()), src_var.get(), tgt_var.get()
        llm, model, context = llm_var.get(), model_var.get(), entries["last_context"].get().strip()
        keys_map = current_keys()
        data = load_glossary_data(path)
        box = {}

        def work():
            try:
                pairs = _recent_log_pairs(src, tgt)
                box["result"] = review_session_logs(_backend_for(llm, model, keys_map), pairs, data, context,
                                                    lang_name("src", src), lang_name("tgt", tgt)) if pairs else None
            except Exception as e:
                box["error"] = e
        review_btn.state(["disabled"])
        review_btn.configure(text=t("審查中…"))
        threading.Thread(target=work, daemon=True).start()

        def done():
            if not root.winfo_exists():
                return
            if not box:
                root.after(200, done)
                return
            review_btn.state(["!disabled"])
            review_btn.configure(text=t("審查最近紀錄…"))
            r = box.get("result")
            if "error" in box:
                _alert(root, t("審查最近紀錄"), t("沒辦法完成審查"), str(box["error"])[:300], t("好"))
            elif r is None:
                _alert(root, t("審查最近紀錄"), t("還沒有字幕紀錄"), t("先用這個語言翻譯一段，再回來審查。"), t("好"))
            elif not (r["glossary"] or r["issues"] or r["context_summary"]):
                _alert(root, t("審查最近紀錄"), t("沒有發現要處理的地方"), t("最近的字幕裡沒找到要加的詞或疑似問題。"), t("好"))
            else:
                _review_dialog(root, r, lambda picked: add_to_glossary(path, picked), append_context)
        done()
    review_btn = ttk.Button(gloss_row, text=t("審查最近紀錄…"), command=review_logs)
    review_btn.pack(side="left", padx=(6, 0))
    pair_label = _hint(adv, "")
    pair_label.grid(row=10, column=1, sticky="w", pady=(2, 0))

    def show_pair(*_):
        pair_label.configure(text=t("{pair}，依「一般」分頁選的語言").format(pair=pair_name()))
        reload_glossaries()
    src_var.trace_add("write", show_pair)
    tgt_var.trace_add("write", show_pair)
    show_pair()

    # ── 場景：語言、內容背景、語氣、辨識提示與詞彙表存成一組，選了就整組填回；放在「一般」分頁 ──
    scenes = dict(cfg.get("scenes", {}))
    scene_var = tk.StringVar(value=cfg.get("last_scene", "") if cfg.get("last_scene") in scenes else "")
    label(main, t("場景："), 4, top=3)
    scene_row = ttk.Frame(main)
    scene_row.grid(row=4, column=1, sticky="w")
    scene_popup = _popup(scene_row, [], scene_var, width=8)
    scene_popup.pack(side="left")

    def scene_fields():
        return {"src_code": src_var.get(), "tgt_code": tgt_var.get(),
                "context": entries["last_context"].get().strip(), "tone": entries["last_tone"].get().strip(),
                "whisper_prompt": entries["last_whisper_prompt"].get().strip(), "glossary": gloss_var.get(),
                "multi_speaker": multi_var.get()}

    def reload_scenes(select):
        scene_popup.set_choices([("", t("無（自訂）"))] + [(n, n) for n in sorted(scenes)])
        scene_var.set(select)

    def apply_scene(*_):
        s = scenes.get(scene_var.get())
        for b in (rename_scene_btn, delete_scene_btn):
            b.state(["!disabled"] if s else ["disabled"])
        if not s:
            return
        src_var.set(s["src_code"])
        tgt_var.set(s["tgt_code"])
        for key, field in (("last_context", "context"), ("last_tone", "tone"), ("last_whisper_prompt", "whisper_prompt")):
            entries[key].delete(0, "end")
            entries[key].insert(0, s.get(field, ""))
        multi_var.set(s.get("multi_speaker", False))
        reload_glossaries(s.get("glossary", ""))

    def ask_scene_name(title):
        while True:
            name = _ask_text(root, title, t("名稱："))
            if not name or (name not in scenes and name != t("無（自訂）")):
                return name
            _alert(root, title, t("已經有同名的場景"), t("請換一個名稱。"), t("好"))

    def save_scene():
        name = ask_scene_name(t("新增場景"))
        if not name:
            return
        scenes[name] = scene_fields()
        save_config({"scenes": scenes})
        reload_scenes(name)

    def rename_scene():
        new = ask_scene_name(t("場景改名"))
        if new:
            scenes[new] = scenes.pop(scene_var.get())
            save_config({"scenes": scenes})
            reload_scenes(new)

    def delete_scene():
        name = scene_var.get()
        if _alert(root, t("刪除場景"), t("刪除「{name}」？").format(name=name), t("欄位內容和詞彙表不會變。"), t("刪除")):
            del scenes[name]
            save_config({"scenes": scenes})
            reload_scenes("")

    ttk.Button(scene_row, text=t("新增…"), width=-4, command=save_scene).pack(side="left", padx=(8, 0))
    rename_scene_btn = ttk.Button(scene_row, text=t("改名…"), width=-4, command=rename_scene)
    rename_scene_btn.pack(side="left", padx=(6, 0))
    delete_scene_btn = ttk.Button(scene_row, text=t("刪除"), width=-4, command=delete_scene)
    delete_scene_btn.pack(side="left", padx=(6, 0))

    def fill_from_title():
        title = _ask_text(root, t("依標題填寫"), t("影片或課程標題："))
        if not title:
            return
        # Tk 變數只在主執行緒讀；呼叫模型在背景跑，不卡住設定視窗
        llm, model, src, tgt = llm_var.get(), model_var.get(), src_var.get(), tgt_var.get()
        keys_map = current_keys()
        box = {}

        def work():
            try:
                box["result"] = suggest_scene_fields(_backend_for(llm, model, keys_map), title,
                                                     lang_name("src", src), lang_name("tgt", tgt))
            except Exception as e:
                box["error"] = e
        fill_btn.state(["disabled"])
        fill_btn.configure(text=t("分析中…"))
        threading.Thread(target=work, daemon=True).start()

        def done():
            if not root.winfo_exists():
                return
            if not box:
                root.after(200, done)
                return
            fill_btn.state(["!disabled"])
            fill_btn.configure(text=t("依標題填寫…"))
            if "error" in box:
                _alert(root, t("依標題填寫"), t("沒辦法取得建議"), str(box["error"])[:300], t("好"))
                return
            for key, field in (("last_context", "context"), ("last_tone", "tone"),
                               ("last_whisper_prompt", "whisper_prompt")):
                if box["result"][field]:    # 模型沒把握的欄位保留原本的內容
                    entries[key].delete(0, "end")
                    entries[key].insert(0, box["result"][field])
        done()
    fill_btn = ttk.Button(scene_row, text=t("依標題填寫…"), width=-4, command=fill_from_title)
    fill_btn.pack(side="left", padx=(12, 0))
    reload_scenes(scene_var.get())
    apply_scene()   # 只為了設改名、刪除鈕狀態；欄位本來就是上次按開始時存的內容
    scene_var.trace_add("write", apply_scene)

    # ── 字幕 ──
    sub = form(tabs)
    tabs.add(sub, text=t("字幕"))
    label(sub, t("即時顯示："), 0, top=1)
    ttk.Checkbutton(sub, text=t("翻譯部分結果"), variable=partial_var).grid(row=0, column=1, sticky="w")

    # 字級存的是譯文大小，原文跟著小 7 級（預設 22／15）；字幕視窗裡按 ⌘＋／⌘－ 也會改這兩個值
    zh_initial = int(cfg.get("zh_size", 22))
    sizes = sorted({16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 40, 44, 48, zh_initial})
    size_choices = [(str(n), str(n)) for n in sizes]
    size_var = tk.StringVar(value=str(zh_initial))
    label(sub, t("原文："), 2, top=13)
    ttk.Checkbutton(sub, text=t("顯示"), variable=source_var).grid(row=2, column=1, sticky="w", pady=(10, 0))
    label(sub, t("上一句："), 3, top=13)
    # 0 句＝不顯示；多人對話時可留 2~3 句才看得出誰在回誰
    lines_var = tk.StringVar(value=str(adv_initial["subtitle_history_lines"]))
    lines_choices = [("0", t("不顯示"))] + [(str(n), t("{n} 句").format(n=n)) for n in (1, 2, 3)]
    _popup(sub, lines_choices, lines_var, width=6).grid(row=3, column=1, sticky="w", pady=(10, 0))
    label(sub, t("字級："), 4, top=13)
    _popup(sub, size_choices, size_var, width=6).grid(row=4, column=1, sticky="w", pady=(10, 0))
    # 只列這台 Mac 有裝的；中日文都要有字形，所以挑 CJK 字型
    installed = set(font.families())
    font_choices = [("Helvetica", t("預設"))] + [(f, f) for f in SUBTITLE_FONTS if f in installed]
    if font_var.get() not in dict(font_choices):
        font_choices.append((font_var.get(), font_var.get()))
    label(sub, t("字型："), 5, top=13)
    _popup(sub, font_choices, font_var, width=20).grid(row=5, column=1, sticky="w", pady=(10, 0))
    label(sub, t("背景："), 6, top=13)
    bg_row = ttk.Frame(sub)
    bg_row.grid(row=6, column=1, sticky="w", pady=(10, 0))
    _popup(bg_row, [("transparent", t("文字底色")), ("outline", t("描邊"))], bg_var).pack(side="left")
    # 只給幾個深色：字是白色，淺色底會看不清楚
    color_choices = [("#000000", t("黑色")), ("#333333", t("深灰")), ("#1f3a5f", t("深藍")),
                     ("#1e4d2b", t("深綠")), ("#5c1a1a", t("深紅")), ("#3b2459", t("深紫"))]
    if color_var.get() not in dict(color_choices):
        color_choices.append((color_var.get(), t("自訂")))
    color_btn = _popup(bg_row, color_choices, color_var, width=9)
    color_btn.pack(side="left", padx=(8, 0))
    # 描邊模式沒有底色，顏色選單用不到
    bg_var.trace_add("write", lambda *_: color_btn.state(["disabled"] if bg_var.get() == "outline" else ["!disabled"]))
    if bg_var.get() == "outline":
        color_btn.state(["disabled"])
    width_initial = cfg.get("width", 900)
    label(sub, t("自動隱藏："), 9, top=13)
    fade_row = ttk.Frame(sub)
    fade_row.grid(row=9, column=1, sticky="w", pady=(10, 0))
    ttk.Checkbutton(fade_row, variable=fade_var).pack(side="left")
    fade_entry = ttk.Entry(fade_row, width=4, validate="key",
                           validatecommand=(root.register(str.isdigit), "%S"))
    fade_entry.insert(0, str(adv_initial["subtitle_fade_seconds"]))
    fade_entry.pack(side="left")
    ttk.Label(fade_row, text=t("秒沒有新字幕就淡出")).pack(side="left", padx=(6, 0))
    fade_var.trace_add("write", lambda *_: fade_entry.state(["!disabled"] if fade_var.get() else ["disabled"]))
    if not fade_var.get():
        fade_entry.state(["disabled"])
    label(sub, t("鎖定："), 10, top=11)
    ttk.Checkbutton(sub, text=t("點擊穿過字幕，直接點到後方畫面"), variable=lock_var).grid(
        row=10, column=1, sticky="w", pady=(10, 0))
    label(sub, t("錄影："), 12, top=11)
    ttk.Checkbutton(sub, text=t("螢幕錄影與截圖時隱藏字幕"), variable=capture_var).grid(
        row=12, column=1, sticky="w", pady=(10, 0))

    # 在「字幕」分頁時，於字幕實際的位置顯示預覽，改字級、背景、寬度即時更新。
    # 預覽視窗只建一次、之後就地更新：每次重建會讓設定視窗的點按逐漸失效
    preview = tk.Toplevel(root)
    preview.withdraw()
    preview.title(t("字幕預覽"))
    root.tk.call("::tk::unsupported::MacWindowStyle", "style", preview._w, "help", "noActivates")
    preview.attributes("-alpha", 0.85)
    preview_jp = RoundLabel(preview, text=t("原文會顯示在這裡"), fg="#888888")
    preview_zh = RoundLabel(preview, text=t("譯文會顯示在這裡"), fg="white")
    preview_zh.pack(pady=(2, 4))

    def update_preview(*_):
        if tabs.select() != str(sub):
            preview.withdraw()
            return
        zh, w = int(size_var.get()), width_initial
        outline = SubtitleWindow.OUTLINE if bg_var.get() == "outline" else 0
        preview_jp.config(outline=max(0, outline - 1))
        preview_zh.config(outline=outline)
        preview.configure(bg="systemTransparent")
        preview_jp.config(bg=color_var.get())
        preview_zh.config(bg=color_var.get())
        preview.wm_attributes("-transparent", True)
        preview_jp.config(font=(font_var.get(), zh - 7))
        if source_var.get():
            preview_jp.pack(before=preview_zh, pady=(12, 2))
        else:
            preview_jp.pack_forget()
        preview_zh.config(font=(font_var.get(), zh, "bold"))
        preview.update_idletasks()
        h = max(cfg.get("height", 130), preview.winfo_reqheight())
        sw, sh = preview.winfo_screenwidth(), preview.winfo_screenheight()
        cx = cfg["x"] + width_initial // 2 if "x" in cfg else sw // 2
        bottom = cfg["y"] + cfg.get("height", 130) if "y" in cfg else sh - 60
        preview.geometry(f"{w}x{h}+{cx - w // 2}+{bottom - h}")
        if not preview.winfo_viewable():    # 已顯示就不再 deiconify，免得每次都重新排視窗順序
            preview.deiconify()

    for var in (size_var, bg_var, color_var, source_var, font_var):
        var.trace_add("write", lambda *_: root.after_idle(update_preview))

    # ── API key ──
    keys = form(tabs)
    tabs.add(keys, text="API key")
    key_entries = {}
    key_rows = [("GEMINI_API_KEY", t("Gemini："), "", "https://aistudio.google.com/apikey"),
                ("ANTHROPIC_API_KEY", t("Claude："), "", "https://platform.claude.com/settings/keys"),
                ("FREE_TIER_GEMINI_API_KEY", t("免費辨識："),
                 t("用沒開付費的專案申請，辨識不收費"),
                 "https://aistudio.google.com/apikey"),
                ("OPENAI_COMPAT_BASE_URL", t("相容 API："), t("例如 https://api.openai.com/v1"), ""),
                ("OPENAI_COMPAT_API_KEY", t("相容 key："), "", "")]
    for i, (var, text, hint, url) in enumerate(key_rows):
        row = i * 2
        label(keys, text, row, top=3 if i == 0 else 13)
        line = ttk.Frame(keys)
        line.grid(row=row, column=1, sticky="we", pady=(0 if i == 0 else 10, 0))
        e = ttk.Entry(line, show="" if var.endswith("_URL") else "•")
        e.insert(0, os.getenv(var, ""))
        e.pack(side="left", fill="x", expand=True)
        if url:
            ttk.Button(line, text=t("申請…"), command=lambda u=url: webbrowser.open(u)).pack(side="left", padx=(8, 0))
        if hint:
            _hint(keys, hint).grid(row=row + 1, column=1, sticky="w", pady=(2, 0))
        key_entries[var] = e

    # 相容 API 兩欄只在翻譯選「OpenAI 相容」時出現；grid_remove 會記住位置，之後 grid() 原地放回
    compat_widgets = [w for i, (var, *_) in enumerate(key_rows) if var.startswith("OPENAI_COMPAT")
                      for r in (i * 2, i * 2 + 1) for w in keys.grid_slaves(row=r)]

    def show_compat(*_):
        for w in compat_widgets:
            w.grid() if llm_var.get() == "openai" else w.grid_remove()
    llm_var.trace_add("write", show_compat)
    show_compat()

    def on_start():
        for var, e in key_entries.items():
            if e.get().strip() != os.getenv(var, ""):
                config.save_api_key(var, e.get().strip())
        if not _preflight(root, asr_var.get(), llm_var.get(),
                          bool(cfg.get("replay_audio")), lambda: tabs.select(keys),
                          (app_var.get(), app_names.get(app_var.get(), "")), model_var.get()):
            return
        result["src"] = next(o for o in LANGUAGE_OPTIONS["src"] if o["code"] == src_var.get())
        result["tgt"] = next(o for o in LANGUAGE_OPTIONS["tgt"] if o["code"] == tgt_var.get())
        result["context"] = entries["last_context"].get().strip()
        result["tone"] = entries["last_tone"].get().strip()
        result["whisper_prompt"] = entries["last_whisper_prompt"].get().strip()
        if scene_var.get():     # 選著場景時改過的欄位直接寫回場景，不用另外按儲存
            scenes[scene_var.get()] = scene_fields()
        adv_now = {"asr_backend": asr_var.get(), "llm_backend": llm_var.get(),
                   "llm_model": model_var.get(), "partial_translate": partial_var.get(),
                   "subtitle_fade": fade_var.get(),
                   "subtitle_fade_seconds": int(fade_entry.get() or adv_initial["subtitle_fade_seconds"]) or 1,
                   "subtitle_bg": bg_var.get(),
                   "subtitle_bg_color": color_var.get(),
                   "ui_appearance": look_var.get(),
                   "subtitle_show_source": source_var.get(),
                   "subtitle_show_prev": int(lines_var.get()) > 0,
                   "subtitle_history_lines": int(lines_var.get()),
                   "subtitle_font": font_var.get(),
                   "subtitle_locked": lock_var.get(),
                   "subtitle_hide_capture": capture_var.get(),
                   "glossary": gloss_choice,
                   "auto_context": auto_var.get(), "auto_context_minutes": _number(minutes_var.get())}
        size = int(size_var.get())
        if size != zh_initial:
            adv_now.update(zh_size=size, jp_size=size - 7)
        save_config({"src_code": src_var.get(), "tgt_code": tgt_var.get(),
                     "audio_app": app_var.get(), "audio_app_name": app_names.get(app_var.get(), ""),
                     "last_context": result["context"],
                     "last_tone": result["tone"],
                     "last_whisper_prompt": result["whisper_prompt"],
                     "last_scene": scene_var.get(), "scenes": scenes, "multi_speaker": multi_var.get(),
                     **{k: v for k, v in adv_now.items() if v != adv_initial.get(k)}})
        root.destroy()

    def on_cancel():
        root.destroy()

    btns = ttk.Frame(outer)
    btns.pack(fill="x", padx=16, pady=(0, 0))
    ttk.Button(btns, text=t("開始"), command=on_start, default="active").pack(side="right")
    ttk.Button(btns, text=t("取消"), command=on_cancel).pack(side="right", padx=(0, 8))

    # 檢查更新：背景問 GitHub，有新版才在左下角出現一行連結；沒新版或沒網路什麼都不顯示
    update = []
    threading.Thread(target=lambda: update.append(_newer_release()), daemon=True).start()

    def show_update(tries=0):
        if not update:
            if tries < 25:      # 最多等 5 秒
                root.after(200, show_update, tries + 1)
            return
        if update[0]:
            version, url, zip_url = update[0]
            link = ttk.Label(btns, text=t("有新版 {version}").format(version=version), foreground="#2a6edb", cursor="pointinghand")
            link.pack(side="left")
            # 放開滑鼠才開提示框：在按下的事件裡開，提示框會掉到設定視窗底下，畫面看起來就卡住了
            link.bind("<ButtonRelease-1>", lambda e: root.after(1, start_update, version, url, zip_url, link))
    root.after(200, show_update)

    def start_update(version, url, zip_url, link):
        current = updater.app_path()
        if not current or not zip_url:      # 原始碼執行、沒權限取代、找不到檔案：照舊開下載頁
            webbrowser.open(url)
            return
        if not _alert(root, t("更新 SimulSub"), t("更新到 {version}？").format(version=version),
                      t("下載完成後會重新開啟 SimulSub，原有的 key 與設定都會保留。"), t("更新")):
            return
        link.unbind("<ButtonRelease-1>")
        state = {"progress": 0.0}

        def work():
            try:
                new_app = updater.download(zip_url, lambda p: state.update(progress=p))
            except Exception as e:
                state["error"] = e
                return
            try:
                updater.verify(new_app, current)
                state["app"] = new_app
            except Exception as e:
                updater.discard(new_app)
                state["error"] = e
        threading.Thread(target=work, daemon=True).start()

        def poll():
            if "error" in state:
                link.configure(text=t("有新版 {version}").format(version=version))
                link.bind("<ButtonRelease-1>", lambda e: webbrowser.open(url))
                if _alert(root, t("更新 SimulSub"), t("更新失敗"), str(state["error"])[:300], t("開啟下載頁")):
                    webbrowser.open(url)
            elif "app" in state:
                try:
                    updater.install_and_relaunch(state["app"], current)
                except Exception as e:
                    updater.discard(state.pop("app"))
                    state["error"] = e
                    return poll()
                os._exit(0)
            else:
                link.configure(text=t("下載更新中… {percent}%").format(percent=int(state["progress"] * 100)))
                root.after(200, poll)
        poll()

    def fit_tab(_=None):
        # 跟系統偏好設定一樣，視窗高度跟著目前分頁的內容，不留另一頁的空白
        tabs.configure(height=root.nametowidget(tabs.select()).winfo_reqheight())
    tabs.bind("<<NotebookTabChanged>>", fit_tab)
    tabs.bind("<<NotebookTabChanged>>", update_preview, add="+")

    root.bind("<Return>", lambda e: on_start())
    root.bind("<Escape>", lambda e: on_cancel())

    def _ime_cmd_edit(event):
        """注音／日文輸入法下按 ⌘V/⌘C/⌘X/⌘A，Tk 收到的 keysym 不是 v/c/x/a，
        導致 <<Paste>> 等虛擬事件不觸發；改看實體鍵位補送一次。"""
        if not isinstance(event.widget, (tk.Entry, ttk.Entry, tk.Text)):
            return
        if event.keysym.lower() in ("a", "c", "v", "x"):
            return
        try:
            import Quartz
        except ImportError:
            return
        for code, virtual in ((9, "<<Paste>>"), (8, "<<Copy>>"), (7, "<<Cut>>"), (0, "<<SelectAll>>")):
            if Quartz.CGEventSourceKeyState(Quartz.kCGEventSourceStateCombinedSessionState, code):
                event.widget.event_generate(virtual)
                return "break"
    root.bind_all("<Command-KeyPress>", _ime_cmd_edit)
    if _missing_keys(adv_initial["asr_backend"], adv_initial["llm_backend"]):
        tabs.select(keys)   # 第一次用還沒填 key，直接從 API key 分頁開始

    def onboarding():
        """第一次使用、缺 key 或沒有錄音權限時跑導覽；不管有沒有跑，之後都不再檢查。"""
        system = not cfg.get("replay_audio")
        if _missing_keys(asr_var.get(), llm_var.get()) or (system and _sck_display() is None):
            if _onboarding(root, system):
                asr_var.set("whisper")
                llm_var.set("ollama")
            # 導覽存了 key：分頁的欄位要跟著換，不然按開始會把空白存回去
            key_entries["GEMINI_API_KEY"].delete(0, "end")
            key_entries["GEMINI_API_KEY"].insert(0, os.getenv("GEMINI_API_KEY", ""))
            if not _missing_keys(asr_var.get(), llm_var.get()):
                tabs.select(main)
        save_config({"onboarding_done": True})
    if not cfg.get("onboarding_done"):
        onboarding()    # 設定視窗還沒顯示，導覽跑完才出現
    root.update_idletasks()
    fit_tab()
    root.update_idletasks()
    w, h = root.winfo_reqwidth(), root.winfo_reqheight()
    root.geometry(f"+{(root.winfo_screenwidth() - w) // 2}+{(root.winfo_screenheight() - h) // 3}")
    root.deiconify()
    # 從終端機啟動或剛關掉其他視窗時，讓 macOS 把輸入法焦點（NSTextInputClient）交給設定視窗
    try:
        import AppKit
        AppKit.NSApp.activateIgnoringOtherApps_(True)
    except ImportError:
        pass
    if tabs.select() == str(keys):
        next(iter(key_entries.values())).focus_set()
    else:
        entries["last_context"].focus_set()

    root.mainloop()

    if not result:
        return None
    if result.get("reload"):
        return "reload"
    return result["src"], result["tgt"], result["context"], result["whisper_prompt"], result["tone"]
