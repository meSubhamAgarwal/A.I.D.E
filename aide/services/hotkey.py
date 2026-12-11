"""Global Windows hotkey listener (Ctrl+F1 Push-to-Talk) using native RegisterHotKey."""

from __future__ import annotations

import ctypes
import sys
import threading
from typing import Callable

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
VK_F1 = 0x70


def parse_hotkey(spec: str) -> tuple[int, int]:
    """Parse specs like 'ctrl+f1' into Win32 (modifiers, vk_code)."""
    parts = [p.strip().lower() for p in (spec or "ctrl+f1").split("+") if p.strip()]
    mods = MOD_NOREPEAT
    vk = VK_F1
    for p in parts:
        if p in ("ctrl", "control"):
            mods |= MOD_CONTROL
        elif p == "alt":
            mods |= MOD_ALT
        elif p == "shift":
            mods |= MOD_SHIFT
        elif p.startswith("f") and p[1:].isdigit():
            fn = int(p[1:])
            if 1 <= fn <= 24:
                vk = 0x70 + (fn - 1)
        elif len(p) == 1 and p.isalnum():
            vk = ord(p.upper())
    return mods, vk


class GlobalHotkeyListener:
    """Runs a zero-CPU Windows GetMessageW loop so Ctrl+F1 triggers Push-to-Talk inside any app."""

    def __init__(
        self,
        hotkey: str = "ctrl+f1",
        on_trigger: Callable[[], None] | None = None,
        log_fn: Callable[[str, str], None] | None = None,
    ) -> None:
        self._hotkey = hotkey or "ctrl+f1"
        self._on_trigger = on_trigger or (lambda: None)
        self._log = log_fn or (lambda _t, _m: None)
        self._thread: threading.Thread | None = None
        self._tid: int = 0
        self._ready = threading.Event()
        self._stop_event = threading.Event()
        self._active = False

    @property
    def active(self) -> bool:
        return self._active

    def start(self) -> bool:
        if sys.platform != "win32":
            return False
        if self._thread and self._thread.is_alive():
            return self._active
        self._stop_event.clear()
        self._ready.clear()
        self._thread = threading.Thread(target=self._run, name="aide-hotkey", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=1.5)
        return self._active

    def stop(self) -> None:
        self._stop_event.set()
        if sys.platform == "win32" and self._tid:
            try:
                ctypes.windll.user32.PostThreadMessageW(self._tid, WM_QUIT, 0, 0)
            except Exception:
                pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._active = False

    def _run(self) -> None:
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        self._tid = int(kernel32.GetCurrentThreadId())
        mods, vk = parse_hotkey(self._hotkey)
        hotkey_id = 1
        ok = bool(user32.RegisterHotKey(None, hotkey_id, mods, vk))
        self._active = ok
        self._ready.set()
        if not ok:
            self._log("HOTKEY", f"Could not register global hotkey '{self._hotkey}' (already in use).")
            return
        self._log("HOTKEY", f"Registered global hotkey '{self._hotkey.upper()}' for Push-to-Talk everywhere.")
        msg = wintypes.MSG()
        try:
            while not self._stop_event.is_set():
                ret = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if ret <= 0:
                    break
                if msg.message == WM_HOTKEY and msg.wParam == hotkey_id:
                    try:
                        self._on_trigger()
                    except Exception:
                        pass
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
        finally:
            try:
                user32.UnregisterHotKey(None, hotkey_id)
            except Exception:
                pass
            self._active = False
