"""Find and position windows without generating desktop input."""

import ctypes as C
from contextlib import AbstractContextManager

WINDOW_CLASS = b"SubwayGestureController"
WINDOW = C.c_ulong
DISPLAY = C.c_void_p
SHAPE_INPUT, SHAPE_SET, UNSORTED = 2, 0, 0
ERROR_HANDLER = C.CFUNCTYPE(C.c_int, DISPLAY, C.c_void_p)


class ClassHint(C.Structure):
    _fields_ = [("name", C.c_void_p), ("class_name", C.c_void_p)]


class X11Windows(AbstractContextManager):
    def __init__(self):
        try:
            self.x11 = C.CDLL("libX11.so.6")
        except OSError as exc:
            raise RuntimeError("Install the system library libX11.") from exc

        self.x11.XOpenDisplay.argtypes = [C.c_char_p]
        self.x11.XOpenDisplay.restype = DISPLAY
        self.x11.XCloseDisplay.argtypes = [DISPLAY]
        self.x11.XGetInputFocus.argtypes = [DISPLAY, C.POINTER(WINDOW), C.POINTER(C.c_int)]
        self.x11.XGetClassHint.argtypes = [DISPLAY, WINDOW, C.POINTER(ClassHint)]
        self.x11.XQueryTree.argtypes = [
            DISPLAY, WINDOW, C.POINTER(WINDOW), C.POINTER(WINDOW),
            C.POINTER(C.c_void_p), C.POINTER(C.c_uint),
        ]
        self.x11.XGetGeometry.argtypes = [
            DISPLAY, WINDOW, C.POINTER(WINDOW), C.POINTER(C.c_int), C.POINTER(C.c_int),
            *[C.POINTER(C.c_uint)] * 4,
        ]
        self.x11.XTranslateCoordinates.argtypes = [
            DISPLAY, WINDOW, WINDOW, C.c_int, C.c_int, C.POINTER(C.c_int),
            C.POINTER(C.c_int), C.POINTER(WINDOW),
        ]
        self.x11.XSync.argtypes = [DISPLAY, C.c_int]
        self.x11.XFree.argtypes = [C.c_void_p]
        self.x11.XFlush.argtypes = [DISPLAY]
        self.x11.XSetErrorHandler.argtypes = [C.c_void_p]
        self.x11.XSetErrorHandler.restype = C.c_void_p
        self.display = self.x11.XOpenDisplay(None)
        if not self.display:
            raise RuntimeError("Cannot open X11. Run from a desktop with X11 or XWayland.")
        # A window can disappear between querying focus and reading its class.
        self._handler = ERROR_HANDLER(lambda _display, _event: 0)
        self._previous_handler = self.x11.XSetErrorHandler(C.cast(self._handler, C.c_void_p))

    def __exit__(self, *exc):
        self.x11.XCloseDisplay(self.display)
        self.x11.XSetErrorHandler(self._previous_handler)

    def parent(self, window):
        root, parent = WINDOW(), WINDOW()
        children, count = C.c_void_p(), C.c_uint()
        found = self.x11.XQueryTree(
            self.display, window, C.byref(root), C.byref(parent), C.byref(children), C.byref(count)
        )
        if children:
            self.x11.XFree(children)
        return parent.value, root.value if found else 0

    def focused_window(self) -> int | None:
        window, revert = WINDOW(), C.c_int()
        self.x11.XGetInputFocus(self.display, C.byref(window), C.byref(revert))
        while window.value > 1:
            hint = ClassHint()
            if self.x11.XGetClassHint(self.display, window, C.byref(hint)):
                name = C.string_at(hint.name) if hint.name else b""
                class_name = C.string_at(hint.class_name) if hint.class_name else b""
                self.x11.XFree(hint.name)
                self.x11.XFree(hint.class_name)
                if WINDOW_CLASS in (name, class_name):
                    return window.value
            parent, root = self.parent(window)
            if parent == root:
                break
            window = WINDOW(parent)
        return None

    def focused(self) -> bool:
        return self.focused_window() is not None

    def bounds(self, window: int) -> tuple[int, int, int, int] | None:
        root, child = WINDOW(), WINDOW()
        x, y = C.c_int(), C.c_int()
        width, height, border, depth = (C.c_uint() for _ in range(4))
        if not self.x11.XGetGeometry(
            self.display, window, C.byref(root), C.byref(x), C.byref(y),
            C.byref(width), C.byref(height), C.byref(border), C.byref(depth),
        ):
            return None
        if not self.x11.XTranslateCoordinates(
            self.display, window, root, 0, 0, C.byref(x), C.byref(y), C.byref(child),
        ):
            return None
        return x.value, y.value, width.value, height.value

    def make_click_through(self, window: int) -> None:
        shape = C.CDLL("libXext.so.6")
        shape.XShapeQueryVersion.argtypes = [DISPLAY, C.POINTER(C.c_int), C.POINTER(C.c_int)]
        major, minor = C.c_int(), C.c_int()
        if not shape.XShapeQueryVersion(self.display, C.byref(major), C.byref(minor)) or (
            major.value, minor.value
        ) < (1, 1):
            raise RuntimeError("The X server needs Shape 1.1 for the avatar preview.")
        shape.XShapeCombineRectangles.argtypes = [
            DISPLAY, WINDOW, C.c_int, C.c_int, C.c_int, C.c_void_p, C.c_int, C.c_int, C.c_int,
        ]
        shape.XShapeCombineRectangles.restype = None
        shape.XShapeCombineRectangles(self.display, window, SHAPE_INPUT, 0, 0, None, 0, SHAPE_SET, UNSORTED)
        self.x11.XSync(self.display, 0)
