"""Find the launched game window and position the avatar on Windows."""

import ctypes as C
from ctypes import wintypes as W
from contextlib import AbstractContextManager

GA_ROOT = 2
GWL_EXSTYLE = -20
AVATAR_STYLE = 0x080800A0  # NOACTIVATE | LAYERED | TOOLWINDOW | TRANSPARENT
LWA_ALPHA = 0x00000002
SWP_NOSIZE_NOZORDER_NOACTIVATE = 0x0015


class Win32Windows(AbstractContextManager):
    def __init__(self, browser_pid: int | None = None):
        self.browser_pid = browser_pid
        self.user32 = C.WinDLL("user32", use_last_error=True)
        api = self.user32

        api.SetProcessDPIAware.argtypes = []
        api.SetProcessDPIAware.restype = W.BOOL
        api.SetProcessDPIAware()
        api.GetForegroundWindow.argtypes = []
        api.GetForegroundWindow.restype = W.HWND
        api.GetWindowThreadProcessId.argtypes = [W.HWND, C.POINTER(W.DWORD)]
        api.GetWindowThreadProcessId.restype = W.DWORD
        api.GetClientRect.argtypes = [W.HWND, C.POINTER(W.RECT)]
        api.GetClientRect.restype = W.BOOL
        api.ClientToScreen.argtypes = [W.HWND, C.POINTER(W.POINT)]
        api.ClientToScreen.restype = W.BOOL
        api.GetAncestor.argtypes = [W.HWND, W.UINT]
        api.GetAncestor.restype = W.HWND
        api.GetWindowLongPtrW.argtypes = [W.HWND, C.c_int]
        api.GetWindowLongPtrW.restype = C.c_ssize_t
        api.SetWindowLongPtrW.argtypes = [W.HWND, C.c_int, C.c_ssize_t]
        api.SetWindowLongPtrW.restype = C.c_ssize_t
        api.SetLayeredWindowAttributes.argtypes = [W.HWND, W.DWORD, W.BYTE, W.DWORD]
        api.SetLayeredWindowAttributes.restype = W.BOOL
        api.SetWindowPos.argtypes = [W.HWND, W.HWND, C.c_int, C.c_int, C.c_int, C.c_int, W.UINT]
        api.SetWindowPos.restype = W.BOOL

    def __exit__(self, *exc):
        return None

    def focused_window(self) -> int | None:
        window = self.user32.GetForegroundWindow()
        if window and self.browser_pid is not None:
            pid = W.DWORD()
            if self.user32.GetWindowThreadProcessId(window, C.byref(pid)) and pid.value == self.browser_pid:
                return window
        return None

    def focused(self) -> bool:
        return self.focused_window() is not None

    def bounds(self, window: int) -> tuple[int, int, int, int] | None:
        rect = W.RECT()
        origin = W.POINT()
        if self.user32.GetClientRect(window, C.byref(rect)) and self.user32.ClientToScreen(window, C.byref(origin)):
            return origin.x, origin.y, rect.right - rect.left, rect.bottom - rect.top
        return None

    def _outer_window(self, window: int) -> int:
        return self.user32.GetAncestor(window, GA_ROOT) or window

    def make_click_through(self, window: int) -> None:
        wrapper = self._outer_window(window)
        style = self.user32.GetWindowLongPtrW(wrapper, GWL_EXSTYLE)
        C.set_last_error(0)
        old_style = self.user32.SetWindowLongPtrW(wrapper, GWL_EXSTYLE, style | AVATAR_STYLE)
        if not old_style and C.get_last_error():
            raise C.WinError(C.get_last_error())
        if not self.user32.SetLayeredWindowAttributes(wrapper, 0, 255, LWA_ALPHA):
            raise C.WinError(C.get_last_error())

    def move_avatar(self, window: int, x: int, y: int) -> None:
        # Tk geometry uses negative offsets relative to a screen edge.
        if not self.user32.SetWindowPos(
            self._outer_window(window), None, x, y, 0, 0, SWP_NOSIZE_NOZORDER_NOACTIVATE
        ):
            raise C.WinError(C.get_last_error())
