"""Screenshots of the whole screen when the displayed verdict becomes good, standard or bad.

One capture per passage (when the verdict changes), saved as JPEG in <folder>/<verdict>/ by a
background thread so that the analysis loop never waits for the disk.
The chosen folder is remembered in %APPDATA%\\PerfectQTE\\settings.json.
"""
import json
import os
import queue
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from qte_config import CLASSES

MIN_GAP_S = 0.5      # same verdict captured again only after this delay (a flickering verdict)
QUEUE_SIZE = 8       # captures waiting for the disk; more are dropped rather than slow the analysis
SETTINGS_FILE = Path(os.environ.get("APPDATA") or Path.home()) / "PerfectQTE" / "settings.json"


def _read_settings() -> dict:
    try:
        return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def pictures_folder() -> Path:
    """The user's Pictures folder as Windows knows it (it may live in OneDrive or on another
    drive), else ~/Pictures, else the home folder."""
    try:
        import ctypes
        from ctypes import wintypes

        class GUID(ctypes.Structure):
            _fields_ = [("d1", wintypes.DWORD), ("d2", wintypes.WORD), ("d3", wintypes.WORD),
                        ("d4", ctypes.c_ubyte * 8)]

        pictures = GUID(0x33E28130, 0x4E1E, 0x4676, (ctypes.c_ubyte * 8)(
            0x83, 0x5A, 0x98, 0x39, 0x5C, 0x3B, 0xC3, 0xBB))     # FOLDERID_Pictures
        out = ctypes.c_wchar_p()
        shell32 = ctypes.windll.shell32
        if shell32.SHGetKnownFolderPath(ctypes.byref(pictures), 0, None, ctypes.byref(out)) == 0:
            try:
                if out.value and Path(out.value).is_dir():
                    return Path(out.value)
            finally:
                ctypes.windll.ole32.CoTaskMemFree(out)
    except (AttributeError, OSError):
        pass
    home = Path.home()
    return home / "Pictures" if (home / "Pictures").is_dir() else home


def default_folder() -> Path:
    """Last folder chosen by the user, else Pictures\\PerfectQTE."""
    saved = _read_settings().get("screenshot_dir")
    if saved:
        return Path(saved)
    return pictures_folder() / "PerfectQTE"


def remember_folder(folder) -> None:
    """Keep the folder for the next launch (a failure only loses the memory, not the setting)."""
    data = _read_settings()
    data["screenshot_dir"] = str(folder)
    try:
        SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def check_folder(text, create=False) -> Path:
    """Absolute folder from the user's text (%VARIABLES% and ~ allowed); create=True also makes
    sure it exists. Raises ValueError with a message for the settings window."""
    text = str(text).strip().strip('"')
    if not text:
        raise ValueError("Choisir un dossier pour les captures d'écran.")
    path = Path(os.path.expandvars(text)).expanduser()
    if not path.is_absolute():
        raise ValueError("Indiquer le chemin complet du dossier des captures (ex. C:\\Captures).")
    if create:
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ValueError(f"Dossier des captures inutilisable : {exc}") from exc
    return path


def save_capture(folder: Path, verdict: str, img: np.ndarray, when: datetime) -> Path:
    """Writes a BGRA or BGR screen image to <folder>/<verdict>/PerfectQTE <date time>.jpg."""
    from PIL import Image

    target = folder / verdict
    target.mkdir(parents=True, exist_ok=True)
    stamp = when.strftime("%Y-%m-%d %H-%M-%S.%f")[:-3]
    path = target / f"PerfectQTE {stamp}.jpg"
    n = 2
    while path.exists():
        path = target / f"PerfectQTE {stamp} ({n}).jpg"
        n += 1
    rgb = np.ascontiguousarray(img[..., 2::-1])
    Image.fromarray(rgb).save(path, quality=95)
    return path


class Screenshots:
    """wants(verdict) is called for every analysed frame; it says when a capture is due.
    submit() hands the screen image to the writer thread."""

    def __init__(self, folder, verdicts=()):
        self.lock = threading.Lock()
        self.folder = None
        self.verdicts = frozenset()
        self.previous = None
        self.last = {}
        self.queue = queue.Queue(maxsize=QUEUE_SIZE)
        self.thread = None
        self.closed = False
        self.error = None
        self.saved = 0
        self.dropped = 0
        self.last_file = None
        self.configure(folder, verdicts)

    def configure(self, folder=None, verdicts=None):
        if verdicts is not None:
            unknown = set(verdicts) - set(CLASSES)
            if unknown:
                raise ValueError(f"Verdict inconnu pour les captures : {', '.join(sorted(unknown))}")
            verdicts = frozenset(verdicts)
        with self.lock:
            active = self.verdicts if verdicts is None else verdicts
            text = self.folder if folder is None else folder
        path = check_folder(text, create=bool(active))
        with self.lock:
            self.folder = path
            self.verdicts = active
            self.error = None

    def wants(self, verdict, now=None) -> bool:
        with self.lock:
            changed = verdict != self.previous
            self.previous = verdict
            if not changed or verdict not in self.verdicts or self.closed:
                return False
            now = time.monotonic() if now is None else now
            if now - self.last.get(verdict, -MIN_GAP_S) < MIN_GAP_S:
                return False
            self.last[verdict] = now
            return True

    def submit(self, verdict, img):
        if img is None:
            return
        with self.lock:
            if self.closed:
                return
            if self.thread is None:
                self.thread = threading.Thread(target=self._run, name="screenshots", daemon=True)
                self.thread.start()
            folder = self.folder
        try:
            self.queue.put_nowait((folder, verdict, np.array(img, copy=True), datetime.now()))
        except queue.Full:
            self.dropped += 1

    def _run(self):
        while True:
            item = self.queue.get()
            if item is None:
                return
            try:
                path = save_capture(*item)
            except Exception as exc:                  # disk full, folder removed...: shown in the overlay
                self.error = exc
                print(f"Screenshot failed: {exc!r}")
            else:
                self.saved += 1
                self.last_file = path

    def close(self, timeout=5.0):
        """Stops accepting captures and lets the pending ones reach the disk."""
        with self.lock:
            if self.closed:
                return
            self.closed = True
            thread = self.thread
        if thread is not None:
            self.queue.put(None)
            thread.join(timeout)
