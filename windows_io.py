"""Standard user32 input only. Every input operation checks focus and stop keys."""
import ctypes
import time
from ctypes import wintypes as wt

user32 = ctypes.WinDLL("user32", use_last_error=True)
user32.GetForegroundWindow.restype = wt.HWND
user32.GetWindowTextLengthW.argtypes = [wt.HWND]
user32.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
user32.GetClientRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
user32.ClientToScreen.argtypes = [wt.HWND, ctypes.POINTER(wt.POINT)]
user32.IsIconic.argtypes = [wt.HWND]
user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
user32.GetAsyncKeyState.restype = ctypes.c_short
ULONG_PTR = ctypes.c_size_t


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wt.LONG), ("dy", wt.LONG), ("mouseData", wt.DWORD),
                ("dwFlags", wt.DWORD), ("time", wt.DWORD), ("dwExtraInfo", ULONG_PTR)]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wt.WORD), ("wScan", wt.WORD), ("dwFlags", wt.DWORD),
                ("time", wt.DWORD), ("dwExtraInfo", ULONG_PTR)]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wt.DWORD), ("wParamL", wt.WORD), ("wParamH", wt.WORD)]


class INPUTUNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("data",)
    _fields_ = [("type", wt.DWORD), ("data", INPUTUNION)]


user32.SendInput.argtypes = [wt.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
user32.SendInput.restype = wt.UINT
user32.MapVirtualKeyW.argtypes = [wt.UINT, wt.UINT]


def dpi_aware():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (OSError, AttributeError):
        user32.SetProcessDPIAware()


def down(vk):
    return bool(user32.GetAsyncKeyState(vk) & 0x8000)


class Interrupted(Exception):
    pass


class GameWindow:
    def __init__(self, title):
        self.title = title
        self.hwnd = None
        callback_type = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)

        @callback_type
        def visit(hwnd, _):
            length = user32.GetWindowTextLengthW(hwnd)
            text = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, text, length + 1)
            if text.value.strip().casefold() == title.strip().casefold():
                self.hwnd = hwnd
                return False
            return True

        user32.EnumWindows(visit, 0)
        if not self.hwnd:
            raise RuntimeError(f"Game window not found: {title}")

    def focused(self):
        return user32.GetForegroundWindow() == self.hwnd and not user32.IsIconic(self.hwnd)

    def bounds(self):
        rect, point = wt.RECT(), wt.POINT(0, 0)
        if not user32.GetClientRect(self.hwnd, ctypes.byref(rect)):
            raise RuntimeError("Cannot get game client rectangle")
        if not user32.ClientToScreen(self.hwnd, ctypes.byref(point)):
            raise RuntimeError("Cannot locate game client")
        if rect.right < 640 or rect.bottom < 360:
            raise RuntimeError("Game window minimized or too small")
        return {"left": point.x, "top": point.y, "width": rect.right, "height": rect.bottom}


class SafeInput:
    def __init__(self, window):
        self.window = window
        self.held = set()
        self.mouse_held = False
        self.interrupted = lambda: False

    def guard(self):
        if self.interrupted():
            raise Interrupted("Paused or stopped by input monitor")
        if down(0x79):
            raise Interrupted("Emergency stop F10")
        if down(0x78) or not self.window.focused():
            raise Interrupted("Paused: F9 or game lost focus")

    @staticmethod
    def send(event):
        if user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(INPUT)) != 1:
            raise RuntimeError("Windows rejected SendInput; no bypass attempted")

    def key(self, vk, release=False):
        scan = user32.MapVirtualKeyW(vk, 0)
        event = INPUT(type=1)
        event.ki = KEYBDINPUT(0, scan, 0x0008 | (0x0002 if release else 0), 0, 0)
        self.send(event)

    def release(self):
        errors = []
        for vk in list(self.held):
            try:
                self.key(vk, True)
                self.held.discard(vk)
            except Exception as exc:  # noqa: BLE001 - try releasing every key even after a failure
                errors.append(exc)
        if self.mouse_held:
            try:
                event = INPUT(type=0)
                event.mi.dwFlags = 0x0004
                self.send(event)
                self.mouse_held = False
            except Exception as exc:  # noqa: BLE001 - release all inputs before reporting failures
                errors.append(exc)
        if errors:
            raise RuntimeError(f"Input release failed: {errors}")

    def sleep(self, duration):
        end = time.monotonic() + duration
        while time.monotonic() < end:
            self.guard()
            time.sleep(.01)

    def hold(self, name, duration):
        self.guard()
        vk = 0x1B if name == "ESC" else ord(name.upper())
        self.held.add(vk)
        try:
            self.key(vk)
            self.sleep(duration)
        finally:
            self.release()

    def move(self, dx, dy):
        self.guard()
        event = INPUT(type=0)
        event.mi = MOUSEINPUT(int(dx), int(dy), 0, 0x0001, 0, 0)
        self.send(event)

    def click(self, point):
        self.guard()
        bounds = self.window.bounds()
        x = bounds["left"] + round(bounds["width"] * point[0])
        y = bounds["top"] + round(bounds["height"] * point[1])
        if not user32.SetCursorPos(x, y):
            raise RuntimeError("Could not position menu cursor")
        self.sleep(.12)
        event = INPUT(type=0)
        event.mi.dwFlags = 0x0002
        self.mouse_held = True
        try:
            self.guard()
            self.send(event)
            self.sleep(.07)
        finally:
            self.release()

    def execute(self, action):
        if action.kind in ("release", "stop"):
            self.release()
        elif action.kind in ("tap", "hold"):
            self.hold(action.value, action.duration or .08)
        elif action.kind == "move":
            self.move(*action.value)
        elif action.kind == "click":
            self.click(action.value)
        else:
            raise ValueError(f"Unsupported action {action.kind}")
