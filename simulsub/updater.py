"""app 內更新：下載同版本的 zip、確認簽名跟目前這份同一張憑證，再換掉 app 並重新開啟。"""
import os
import sys
import shutil
import tempfile
import subprocess
import urllib.request

from . import config
from .i18n import t


def app_path() -> str | None:
    """目前執行中的 .app；原始碼執行或資料夾不能寫（沒權限取代）時回 None，改開下載頁。"""
    if not config.FROZEN:
        return None
    path = os.path.abspath(os.path.join(os.path.dirname(sys.executable), "..", ".."))
    if not path.endswith(".app") or not os.access(os.path.dirname(path), os.W_OK):
        return None
    return path


def asset_name() -> str:
    return "SimulSub-Full.zip" if config.HAS_WHISPER else "SimulSub.zip"


def download(url: str, progress) -> str:
    """下載到暫存資料夾並解開，回傳新的 .app 路徑；progress(0~1) 會在背景執行緒被呼叫。"""
    tmp = tempfile.mkdtemp(prefix="simulsub-update-")
    try:
        zip_path = os.path.join(tmp, "update.zip")
        with urllib.request.urlopen(url, timeout=30) as r, open(zip_path, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            done = 0
            while chunk := r.read(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    progress(done / total)
        subprocess.run(["ditto", "-x", "-k", zip_path, tmp], check=True)
        os.remove(zip_path)
        apps = [os.path.join(tmp, n) for n in os.listdir(tmp) if n.endswith(".app")]
        if len(apps) != 1:
            raise RuntimeError(t("下載的檔案裡找不到 SimulSub.app"))
        return apps[0]
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def discard(new_app: str):
    """更新沒裝上時，清掉下載解開的暫存資料夾。"""
    shutil.rmtree(os.path.dirname(new_app), ignore_errors=True)


def _designated_requirement(path: str) -> str:
    res = subprocess.run(["codesign", "-d", "-r-", path], capture_output=True, text=True, check=True)
    req = next((line.split("=>", 1)[1].strip() for line in res.stdout.splitlines() if line.startswith("designated =>")), "")
    if not req:
        raise RuntimeError(f"無法讀取簽名規則：{path}")
    return req


def verify(new_app: str, current: str):
    """新版必須跟目前這份由同一張憑證簽名，否則丟出錯誤。"""
    subprocess.run(["codesign", "--verify", "--deep", "--strict", f"-R={_designated_requirement(current)}", new_app],
                   check=True, capture_output=True)


def install_and_relaunch(new_app: str, current: str):
    """舊版移到垃圾桶、新版放回原位並開啟新的一份。呼叫完要馬上結束程式。"""
    from Foundation import NSFileManager, NSURL
    ok, trashed, err = NSFileManager.defaultManager().trashItemAtURL_resultingItemURL_error_(
        NSURL.fileURLWithPath_(current), None, None)
    if not ok:
        raise RuntimeError(str(err))
    try:
        shutil.move(new_app, current)
    except Exception:
        shutil.move(trashed.path(), current)      # 放不進去就把舊版搬回來
        raise
    shutil.rmtree(os.path.dirname(new_app), ignore_errors=True)
    # 先開新版再結束：留到程式結束後才開的子程序，可能會跟著 app 被系統收掉
    subprocess.run(["open", "-n", current], check=True)
