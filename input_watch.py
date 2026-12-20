"""
Detect real (physical) keyboard and mouse input on Windows with low-level hooks.

Windows flags input created by software (SendInput, which pyautogui uses) as "injected".
Those events are ignored here, so the script's own clicks and typing never count as the user.
"""

from __future__ import annotations

import ctypes
import sys
import threading
import time
from collections.abc import Callable
from ctypes import wintypes

WH_KEYBOARD_LL = 13
WH_MOUSE_LL = 14
HC_ACTION = 0
WM_QUIT = 0x0012
LLKHF_INJECTED = 0x10
LLMHF_INJECTED = 0x01

LRESULT = ctypes.c_ssize_t
HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)


class KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("vkCode", wintypes.DWORD),
        ("scanCode", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class MSLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("pt", wintypes.POINT),
        ("mouseData", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class InputWatch:
    """
    Background thread with keyboard + mouse hooks. ``last_input`` is the time.monotonic() of the
    last physical input; ``on_input`` (optional) is called on every physical event, from the
    hook thread: keep it fast (set a flag/Event).
    """

    def __init__(self, on_input: Callable[[], None] | None = None) -> None:
        if sys.platform != "win32":
            raise OSError("InputWatch needs Windows low-level hooks")
        self._on_input = on_input
        self.last_input = time.monotonic()
        self._thread_id = 0
        self._ready = threading.Event()
        self._error: str | None = None
        # Keep the callbacks referenced: if they are garbage collected, Windows calls freed memory.
        self._kb_proc = HOOKPROC(self._keyboard)
        self._mouse_proc = HOOKPROC(self._mouse)
        self._thread = threading.Thread(target=self._run, name="input-watch", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=5)
        if self._error:
            raise OSError(self._error)

    def idle_for(self) -> float:
        return time.monotonic() - self.last_input

    def stop(self) -> None:
        if self._thread_id:
            ctypes.windll.user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
        self._thread.join(timeout=2)

    def _physical(self) -> None:
        self.last_input = time.monotonic()
        if self._on_input is not None:
            try:
                self._on_input()
            except Exception:
                pass  # never let an exception escape a hook callback

    def _keyboard(self, n_code: int, w_param: int, l_param: int) -> int:
        if n_code == HC_ACTION:
            event = ctypes.cast(l_param, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
            if not event.flags & LLKHF_INJECTED:
                self._physical()
        return self._user32.CallNextHookEx(None, n_code, w_param, l_param)

    def _mouse(self, n_code: int, w_param: int, l_param: int) -> int:
        if n_code == HC_ACTION:
            event = ctypes.cast(l_param, ctypes.POINTER(MSLLHOOKSTRUCT)).contents
            if not event.flags & LLMHF_INJECTED:
                self._physical()
        return self._user32.CallNextHookEx(None, n_code, w_param, l_param)

    def _run(self) -> None:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        user32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD]
        user32.SetWindowsHookExW.restype = wintypes.HHOOK
        user32.CallNextHookEx.argtypes = [wintypes.HHOOK, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
        user32.CallNextHookEx.restype = LRESULT
        user32.UnhookWindowsHookEx.argtypes = [wintypes.HHOOK]
        user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
        kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        kernel32.GetModuleHandleW.restype = wintypes.HMODULE
        self._user32 = user32

        module = kernel32.GetModuleHandleW(None)
        kb_hook = user32.SetWindowsHookExW(WH_KEYBOARD_LL, self._kb_proc, module, 0)
        mouse_hook = user32.SetWindowsHookExW(WH_MOUSE_LL, self._mouse_proc, module, 0)
        if not kb_hook or not mouse_hook:
            self._error = f"SetWindowsHookExW failed (error {ctypes.get_last_error()})"
            for hook in (kb_hook, mouse_hook):
                if hook:
                    user32.UnhookWindowsHookEx(hook)
            self._ready.set()
            return
        self._thread_id = kernel32.GetCurrentThreadId()
        self._ready.set()
        # Hooks only fire while this thread pumps messages.
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            pass
        user32.UnhookWindowsHookEx(kb_hook)
        user32.UnhookWindowsHookEx(mouse_hook)
