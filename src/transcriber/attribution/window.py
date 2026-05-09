"""Sample the foreground window so we can attach a video/app context to audio.

Two modes:

* On Windows we use Win32 (``GetForegroundWindow`` + ``GetWindowText``) to get
  the active app + window title, and ``uiautomation`` to peek inside Chrome /
  Edge / Firefox and read the active tab URL.
* On non-Windows we return a stub so unit tests and dev work still run.

The probe runs in a background thread at ~2 Hz and exposes ``recent(t_start,
t_end)`` for the pipeline to query.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from typing import Optional

from ..models import WindowSnapshot

log = logging.getLogger(__name__)


class WindowProbe:
    def __init__(self, sample_hz: float = 2.0, history_seconds: float = 60.0) -> None:
        self.sample_hz = sample_hz
        self.history_seconds = history_seconds
        self._snaps: list[WindowSnapshot] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._t0 = 0.0

    def start(self) -> None:
        self._t0 = time.monotonic()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="window-probe", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def recent(self, t_start: float, t_end: float) -> Optional[WindowSnapshot]:
        """Best snapshot whose timestamp lies inside [t_start, t_end]; else nearest."""
        with self._lock:
            if not self._snaps:
                return None
            inside = [s for s in self._snaps if t_start <= s.t <= t_end]
            if inside:
                return inside[len(inside) // 2]
            return min(self._snaps, key=lambda s: min(abs(s.t - t_start), abs(s.t - t_end)))

    # --- internals -----------------------------------------------------------

    def _run(self) -> None:
        period = 1.0 / max(self.sample_hz, 0.1)
        while not self._stop.is_set():
            snap = self._sample()
            if snap is not None:
                with self._lock:
                    self._snaps.append(snap)
                    cutoff = snap.t - self.history_seconds
                    self._snaps = [s for s in self._snaps if s.t >= cutoff]
            time.sleep(period)

    def _sample(self) -> Optional[WindowSnapshot]:
        t = time.monotonic() - self._t0
        if sys.platform != "win32":
            return WindowSnapshot(t=t, app="unknown", title="unknown")
        try:
            return _sample_windows(t)
        except Exception as e:  # pragma: no cover - native path
            log.debug("window probe failed: %s", e)
            return None


def _sample_windows(t: float) -> Optional[WindowSnapshot]:  # pragma: no cover - native path
    import psutil
    import win32gui
    import win32process

    hwnd = win32gui.GetForegroundWindow()
    if not hwnd:
        return None
    title = win32gui.GetWindowText(hwnd) or ""
    _tid, pid = win32process.GetWindowThreadProcessId(hwnd)
    try:
        app = psutil.Process(pid).name()
    except Exception:
        app = "unknown"

    url: Optional[str] = None
    if app.lower() in {"chrome.exe", "msedge.exe", "firefox.exe", "brave.exe"}:
        url = _browser_active_url(hwnd)
    return WindowSnapshot(t=t, app=app, title=title, url=url)


def _browser_active_url(hwnd: int) -> Optional[str]:  # pragma: no cover - native path
    """Read the active tab's URL via UIAutomation. Returns None if unavailable."""
    try:
        import uiautomation as auto

        win = auto.ControlFromHandle(hwnd)
        if win is None:
            return None
        edit = win.EditControl(searchDepth=20)
        if not edit.Exists(0, 0):
            return None
        value = edit.GetValuePattern().Value
        if value and not value.startswith(("http://", "https://")):
            value = "https://" + value
        return value or None
    except Exception:
        return None
