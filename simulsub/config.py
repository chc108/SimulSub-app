"""參數預設值、語言選項、config.json 讀寫，以及各模組共用的執行期狀態。

會被 main() 依 config.json 改寫的值，其他模組一律寫成 config.X 讀取；
用 from config import 拿到的是改寫前的舊值。
"""

import importlib.util
import os
import sys
os.environ["PYTHONWARNINGS"] = "ignore::UserWarning:multiprocessing.resource_tracker"

import json
import queue
import tempfile
import threading
from collections import deque
from dotenv import dotenv_values, load_dotenv, set_key, unset_key

# config.json、log、詞彙表、system_prompt.txt 都放 ROOT：原始碼執行時是專案資料夾，
# 包成 app 時 app 本身唯讀，改放 Application Support
FROZEN = getattr(sys, "frozen", False)
# app 分一般版（只有 Gemini Live）和完整版（多帶 Whisper）；原始碼執行一定有
HAS_WHISPER = not FROZEN or importlib.util.find_spec("mlx_whisper") is not None
VERSION = "0.1.7"                    # 發佈時改這裡；SimulSub.spec 也讀這個值
UPDATE_REPO = "CHC108/SimulSub-app"  # 公開下載用的 repo，檢查更新看它最新的 Release
if FROZEN:
    ROOT = os.path.expanduser("~/Library/Application Support/SimulSub")
    os.makedirs(ROOT, exist_ok=True)
else:
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 圖片等隨程式附帶的檔案：app 裡在 PyInstaller 解開的資料夾
ASSETS = os.path.join(sys._MEIPASS if FROZEN else os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")

# API key 放 ROOT/.env；設定視窗的 API key 分頁也寫這裡（不用鑰匙圈：每次更新 app 都會跳出密碼詢問）
ENV_FILE = os.path.join(ROOT, ".env")
load_dotenv(ENV_FILE)


def save_api_key(var: str, value: str):
    """寫進 .env（只有自己讀得到）並立即生效；空字串就刪掉。"""
    if value:
        set_key(ENV_FILE, var, value)
        os.chmod(ENV_FILE, 0o600)
        os.environ[var] = value
    else:
        if var in dotenv_values(ENV_FILE):
            unset_key(ENV_FILE, var)
        os.environ.pop(var, None)

subtitle_queue: queue.Queue = queue.Queue()
partial_queue: queue.Queue = queue.Queue()   # 部分辨識結果（只有原文，未翻譯）
partial_trans_queue: queue.Queue = queue.Queue()  # 部分譯文
status_queue: queue.Queue = queue.Queue()   # 要顯示在字幕視窗的錯誤／狀態訊息


def notify(console: str, screen: str):
    """印到終端機，同時顯示在字幕視窗：包成 app 後沒有終端機，錯誤要看得到。"""
    print(console)
    status_queue.put(screen)
_last_final: tuple | None = None   # 最後一句「乾淨」的定稿，給部分翻譯當上下文
_recent: deque = deque(maxlen=80)  # 最近的定稿 (原文, 譯文)，給自動背景總結用
_auto_context: str = ""            # 自動產生的背景，接在使用者手打的那段後面
_final_count: int = 0              # 累計定稿數。不能用 len(_recent) 當進度：
                                   # deque 滿了之後長度恆為 maxlen，差值永遠是 0，
                                   # 總結會在緩衝塞滿後永久停止更新。
log_file: str = ""
# 字幕紀錄：給使用者看的乾淨版（log 有除錯資訊又只留 10 個），每場一個檔，第一句出來才建立
TRANSCRIPT_DIR = os.path.expanduser("~/Documents/SimulSub 字幕紀錄")
transcript_file: str = ""
transcript_header: str = ""
transcript_start: float = 0.0   # 這場按開始的時刻，SRT 時間從這裡算
srt_count: int = 0
_stats: dict = {"calls": 0, "partial": 0, "input": 0, "output": 0, "since": None}
# 整場累計，不像 _stats 每分鐘歸零；給選單列與字幕紀錄的本場統計用，同樣用 _stats_lock 保護
_session_stats: dict = {"calls": 0, "partial": 0, "input": 0, "output": 0, "cost": 0.0}
_stats_lock = threading.Lock()
paused = threading.Event()     # 選單列「暫停翻譯」：設了就只顯示原文、不送翻譯請求

# ── 設定 ──────────────────────────────────────────────
SAMPLE_RATE = 48000
MIN_CHUNK_SECONDS = 4.0   # 最短累積時間，避免太短的片段
MAX_CHUNK_SECONDS = 8     # 超過此長度強制送出（即使沒靜音）
SILENCE_WINDOW = 0.4      # 偵測到此長度的靜音即切割
SILENCE_THRESHOLD = 0.01  # RMS 低於此值視為靜音
VAD_SPEECH_THRESHOLD = 0.5   # Silero VAD：機率 >= 此值視為有語音
VAD_SILENCE_THRESHOLD = 0.35  # Silero VAD：機率 < 此值視為靜音
VAD_SR = 16000
VAD_CHUNK = 512
# turbo: decoder 層數大幅減少，實測約快 1.7 倍，代價是偶爾誤認
# 想換回準確版：config.json 設 "whisper_model": "mlx-community/whisper-large-v3-mlx"
MODEL = "mlx-community/whisper-large-v3-turbo"
# 辨識後端：whisper（本地）或 gemini_live（gemini-transcribe-live-1 串流，用 FREE_TIER_GEMINI_API_KEY，沒設就用 GEMINI_API_KEY）
ASR_BACKEND = "gemini_live"   # 推薦搭配 gemini-3.5-flash-lite 翻譯；本機辨識在設定視窗切
CLAUDE_MODEL = "claude-haiku-4-5"
DEFAULT_BACKEND = "gemini"      # 可在 config.json 用 llm_backend / llm_model 覆寫
GLOSSARY_FILE: str = ""  # 由 main() 依語言對動態設定
HISTORY_SIZE = 3            # 傳給模型的前文句數。1 太少，跨句人名/代詞常不一致；
                            # 放大的前提是 clean_translation() 的閘門擋住了 few-shot 污染
# ── 串流字幕旋鈕（全部可在 config.json 覆寫，key 為同名小寫）──────
PARTIAL_INTERVAL = 0.5      # 部分辨識間隔（秒）
PARTIAL_MIN_SECONDS = 0.8   # 緩衝至少累積這麼長才做部分辨識（決定首次字幕多快出現）
PARTIAL_TRANSLATE = True    # 是否翻譯部分結果
PARTIAL_GROWTH = 4          # 部分原文多長這麼多字才值得重翻一次（調大＝省錢、更新變慢）
PARTIAL_MIN_CHARS = 8       # 已確認原文少於這麼多字不翻：日文動詞在句尾，開頭幾個字翻了常猜錯方向
FINAL_HOLD = 0.72           # 定稿後畫面停留秒數，讓完整句看得完
SHOW_TENTATIVE = False      # 是否連「尚未確認」的尾巴一起顯示（會抖動，預設只顯示已確認的部分）

# ── 自動更新「內容背景」────────────────────────────────────
# 每隔一段時間把最近的定稿總結成一句，接在使用者手打的背景後面。
# 解決的問題：開始前不可能知道這場會用到哪些詞，所以手打的背景只能很薄。
AUTO_CONTEXT = True
AUTO_CONTEXT_MINUTES = 3     # 更新間隔
AUTO_CONTEXT_MIN_LINES = 15  # 這段期間至少要累積這麼多新定稿才值得總結（安靜時段跳過）
                             # 15 是配著 3 分鐘定的：約 630 句/hr 下 3 分鐘累積約 32 句，
                             # 門檻 20 偶爾會卡；間隔調長的話這個也要跟著調大
AUTO_CONTEXT_MAXLEN = 40     # 硬切。這段字會跟著每一次翻譯送出，長度直接等於成本

# main() 用 config.json 的同名小寫 key 覆寫；新增可覆寫的參數加在這裡
OVERRIDABLE = ("PARTIAL_TRANSLATE", "PARTIAL_INTERVAL", "PARTIAL_MIN_SECONDS", "PARTIAL_GROWTH",
               "SHOW_TENTATIVE", "FINAL_HOLD", "MIN_CHUNK_SECONDS", "MAX_CHUNK_SECONDS", "HISTORY_SIZE",
               "AUTO_CONTEXT", "AUTO_CONTEXT_MINUTES", "AUTO_CONTEXT_MIN_LINES", "AUTO_CONTEXT_MAXLEN",
               "MERGE_WAIT_SECONDS")


# ── 多人模式 ──────────────────────────────────────────
# 一鍵切成多人對話用的參數：接話合併等短一點，免得 A 的半句黏上 B 的插話；前文多帶幾句。
# config.json 手動寫了同名 key 就以手動的為準。
MULTI_SPEAKER = False
MULTI_SPEAKER_MERGE_WAIT = 1.5
MULTI_SPEAKER_HISTORY = 5


def apply_multi_speaker(cfg: dict):
    global MULTI_SPEAKER, MERGE_WAIT_SECONDS, HISTORY_SIZE
    MULTI_SPEAKER = bool(cfg.get("multi_speaker"))
    if MULTI_SPEAKER:
        if "merge_wait_seconds" not in cfg:
            MERGE_WAIT_SECONDS = MULTI_SPEAKER_MERGE_WAIT
        if "history_size" not in cfg:
            HISTORY_SIZE = max(HISTORY_SIZE, MULTI_SPEAKER_HISTORY)


def apply_overrides(cfg: dict):
    """config.json 裡同名小寫的 key 覆寫 OVERRIDABLE 的預設值。"""
    for k in OVERRIDABLE:
        globals()[k] = cfg.get(k.lower(), globals()[k])

# ── 合併沒說完的定稿 ────────────────────────────────────
# VAD 在靜音處切段，但日文的思考停頓常落在句子中間：實測 2070 句定稿裡
# 22% 結尾是接續助詞，也就是當成一句送去翻譯的其實是半句。
# 判定沒說完就暫存，等下一段來了接起來再翻。設 0 關閉。
MERGE_WAIT_SECONDS = 6.0

# ── 語言設定 ──────────────────────────────────────────
LANGUAGE_OPTIONS = {
    "src": [
        {"code": "ja",   "name": "日文"},
        {"code": "en",   "name": "英文"},
        {"code": "ko",   "name": "韓文"},
        {"code": "zh",   "name": "中文"},
        {"code": "yue",  "name": "粵語"},
        {"code": "es",   "name": "西班牙文"},
        {"code": "fr",   "name": "法文"},
        {"code": "de",   "name": "德文"},
        {"code": "it",   "name": "義大利文"},
        {"code": "pt",   "name": "葡萄牙文"},
        {"code": "id",   "name": "印尼文"},
    ],
    "tgt": [
        {"code": "zh",   "name": "繁體中文"},
        {"code": "en",   "name": "英文"},
        {"code": "ja",   "name": "日文"},
        {"code": "ko",   "name": "韓文"},
        {"code": "es",   "name": "西班牙文"},
        {"code": "fr",   "name": "法文"},
        {"code": "de",   "name": "德文"},
        {"code": "it",   "name": "義大利文"},
        {"code": "pt",   "name": "葡萄牙文"},
        {"code": "id",   "name": "印尼文"},
    ],
}
src_lang: dict = LANGUAGE_OPTIONS["src"][0]  # 由 main() 設定
tgt_lang: dict = LANGUAGE_OPTIONS["tgt"][0]  # 由 main() 設定


CONFIG_FILE = os.path.join(ROOT, "config.json")
_config_lock = threading.Lock()


def load_config() -> dict:
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[警告] 讀取 config.json 失敗（將使用預設值）：{e}")
    return {}


def save_config(data: dict):
    tmp_path = ""
    try:
        with _config_lock:
            existing = load_config()
            existing.update(data)
            parent = os.path.dirname(CONFIG_FILE) or "."
            os.makedirs(parent, exist_ok=True)
            with tempfile.NamedTemporaryFile("w", dir=parent, prefix=".config_", suffix=".tmp",
                                             encoding="utf-8", delete=False) as f:
                tmp_path = f.name
                json.dump(existing, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, CONFIG_FILE)
            tmp_path = ""
    except Exception as e:
        print(f"[警告] 儲存設定失敗：{e}")
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
