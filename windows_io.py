"""Standard user32 input only. Every input operation checks focus and stop keys."""
import ctypes
import math
import threading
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

# Magic tag stamped into dwExtraInfo of every bot-generated SendInput event so
# human_monitor.py can separate real human corrections from the bot's own actions.
BOT_INPUT_EXTRA_INFO = 0x41524348  # ASCII "ARCH"


class HighResTimer:
    """Request 1 ms Windows scheduler resolution so short mouse micro-steps don't stall 15.6 ms each."""

    def __init__(self, period_ms=1):
        self.period_ms = max(1, int(period_ms))
        self._active = False
        self._winmm = None

    def __enter__(self):
        try:
            self._winmm = ctypes.WinDLL("winmm")
            if self._winmm.timeBeginPeriod(self.period_ms) == 0:
                self._active = True
        except (OSError, AttributeError):
            self._active = False
        return self

    def __exit__(self, *_):
        if self._active and self._winmm is not None:
            try:
                self._winmm.timeEndPeriod(self.period_ms)
            except (OSError, AttributeError):
                pass
            self._active = False


def dpi_aware():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (OSError, AttributeError):
        user32.SetProcessDPIAware()


def down(vk):
    return bool(user32.GetAsyncKeyState(vk) & 0x8000)


def split_move(dx, dy, max_step=8):
    """Split a relative mouse delta into small smooth integer sub-steps summing exactly to (dx, dy)."""
    dx, dy = int(dx), int(dy)
    if dx == 0 and dy == 0:
        return []
    step_limit = max(1, int(max_step))
    steps = max(1, math.ceil(max(abs(dx), abs(dy)) / step_limit))
    result = []
    prev_x, prev_y = 0, 0
    for idx in range(1, steps + 1):
        cur_x = round(dx * idx / steps)
        cur_y = round(dy * idx / steps)
        sx, sy = cur_x - prev_x, cur_y - prev_y
        if sx or sy:
            result.append((sx, sy))
        prev_x, prev_y = cur_x, cur_y
    return result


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
    MOUSE_FLAGS = {
        "left": (0x0002, 0x0004),
        "lmb": (0x0002, 0x0004),
        "right": (0x0008, 0x0010),
        "rmb": (0x0008, 0x0010),
        "middle": (0x0020, 0x0040),
        "mmb": (0x0020, 0x0040),
    }

    def __init__(self, window, micro_step=8, max_hold_gap=1.0, move_step_delay=0.002):
        self.window = window
        self.held = set()
        self._mouse_release_flags = set()
        self.mouse_held = False
        self.interrupted = lambda: False
        self.micro_step = max(1, int(micro_step))
        self.max_hold_gap = max(0.2, float(max_hold_gap))
        self.move_step_delay = max(0.0, float(move_step_delay))
        self.hold_deadline = None
        self._lock = threading.RLock()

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
        event.ki = KEYBDINPUT(0, scan, 0x0008 | (0x0002 if release else 0), 0, BOT_INPUT_EXTRA_INFO)
        self.send(event)

    def _vk(self, name):
        key = str(name).strip().upper()
        named = {
            "ESC": 0x1B, "ESCAPE": 0x1B, "SPACE": 0x20, "TAB": 0x09,
            "ENTER": 0x0D, "RETURN": 0x0D, "SHIFT": 0x10, "CTRL": 0x11, "ALT": 0x12,
        }
        if key in named:
            return named[key]
        if len(key) == 1:
            return ord(key)
        raise ValueError(f"Unsupported key name: {name!r}")

    def _release_mouse_locked(self, errors):
        if self.mouse_held and not self._mouse_release_flags:
            self._mouse_release_flags.add(0x0004)
        for up_flag in list(self._mouse_release_flags):
            try:
                event = INPUT(type=0)
                event.mi.dwFlags = up_flag
                event.mi.dwExtraInfo = BOT_INPUT_EXTRA_INFO
                self.send(event)
                self._mouse_release_flags.discard(up_flag)
            except Exception as exc:  # noqa: BLE001 - release all inputs before reporting failures
                errors.append(exc)
        self.mouse_held = bool(self._mouse_release_flags)

    def release(self):
        with self._lock:
            self.hold_deadline = None
            errors = []
            for vk in list(self.held):
                try:
                    self.key(vk, True)
                    self.held.discard(vk)
                except Exception as exc:  # noqa: BLE001 - try releasing every key even after a failure
                    errors.append(exc)
            self._release_mouse_locked(errors)
            if errors:
                raise RuntimeError(f"Input release failed: {errors}")

    def release_best_effort(self):
        """Non-raising release for watchdog/emergency interrupts."""
        try:
            self.release()
        except Exception:  # noqa: BLE001
            pass

    def release_others(self, keep_vk):
        """Release any held keys/mouse other than keep_vk."""
        with self._lock:
            errors = []
            for vk in list(self.held):
                if vk == keep_vk:
                    continue
                try:
                    self.key(vk, True)
                    self.held.discard(vk)
                except Exception as exc:  # noqa: BLE001
                    errors.append(exc)
            self._release_mouse_locked(errors)
            if errors:
                raise RuntimeError(f"Input release failed: {errors}")

    def enforce_deadline(self, now):
        """Auto-release sustained keys if main loop stops refreshing them."""
        deadline = self.hold_deadline
        if deadline is not None and now >= deadline and (self.held or self.mouse_held):
            self.release_best_effort()

    def sleep(self, duration):
        end = time.monotonic() + duration
        while time.monotonic() < end:
            self.guard()
            time.sleep(min(.01, max(0.0, end - time.monotonic())))

    def _send_mouse_step(self, dx, dy):
        event = INPUT(type=0)
        event.mi = MOUSEINPUT(int(dx), int(dy), 0, 0x0001, 0, BOT_INPUT_EXTRA_INFO)
        self.send(event)

    def move(self, dx, dy, step_delay=None, duration=0.0):
        self.guard()
        dur = max(0.0, float(duration or 0.0))
        step_size = min(self.micro_step, 18) if dur > 0 else self.micro_step
        substeps = split_move(dx, dy, step_size)
        if dur > 0 and len(substeps) > 1:
            delay = max(self.move_step_delay, dur / (len(substeps) - 1))
        else:
            delay = self.move_step_delay if step_delay is None else float(step_delay)
        for index, (sx, sy) in enumerate(substeps):
            self.guard()
            with self._lock:
                self._send_mouse_step(sx, sy)
            if index + 1 < len(substeps) and delay > 0:
                self.sleep(delay)

    def hold(self, name, duration, steer=None, keep_held=False):
        self.guard()
        vk = self._vk(name)
        start = time.monotonic()
        self.release_others(vk)
        with self._lock:
            already_held = vk in self.held
            if not already_held:
                self.held.add(vk)
        try:
            if not already_held:
                with self._lock:
                    self.key(vk)
            if keep_held:
                self.hold_deadline = time.monotonic() + duration + self.max_hold_gap
            if steer is not None:
                sx, sy = int(steer[0]), int(steer[1])
                if sx or sy:
                    self.move(sx, sy)
            remaining = duration - (time.monotonic() - start)
            if remaining > 0:
                self.sleep(remaining)
            if keep_held:
                # Refresh deadline after action completes so next inference frame has a safe window.
                self.hold_deadline = time.monotonic() + self.max_hold_gap
        except BaseException:
            self.release()
            raise
        if not keep_held:
            self.release()

    def click(self, point):
        self.release()
        self.guard()
        bounds = self.window.bounds()
        x = bounds["left"] + round(bounds["width"] * point[0])
        y = bounds["top"] + round(bounds["height"] * point[1])
        if not user32.SetCursorPos(x, y):
            raise RuntimeError("Could not position menu cursor")
        self.sleep(.12)
        event = INPUT(type=0)
        event.mi.dwFlags = 0x0002
        event.mi.dwExtraInfo = BOT_INPUT_EXTRA_INFO
        with self._lock:
            self._mouse_release_flags.add(0x0004)
            self.mouse_held = True
        try:
            self.guard()
            with self._lock:
                self.send(event)
            self.sleep(.07)
        finally:
            self.release()

    def mouse_tap(self, button="left", duration=0.05):
        key = str(button).strip().lower()
        if key not in self.MOUSE_FLAGS:
            raise ValueError(f"Unsupported mouse button: {button!r}")
        down_flag, up_flag = self.MOUSE_FLAGS[key]
        self.release()
        self.guard()
        event = INPUT(type=0)
        event.mi.dwFlags = down_flag
        event.mi.dwExtraInfo = BOT_INPUT_EXTRA_INFO
        with self._lock:
            self._mouse_release_flags.add(up_flag)
            self.mouse_held = True
        try:
            self.guard()
            with self._lock:
                self.send(event)
            self.sleep(max(0.02, float(duration)))
        finally:
            self.release()

    def execute(self, action):
        if action.kind in ("release", "stop"):
            self.release()
        elif action.kind == "tap":
            self.hold(action.value, action.duration or .08, keep_held=False)
        elif action.kind == "hold":
            self.hold(
                action.value,
                action.duration or .08,
                steer=getattr(action, "steer", None),
                keep_held=bool(getattr(action, "keep_held", False)),
            )
        elif action.kind == "move":
            self.release()
            self.move(*action.value, duration=getattr(action, "duration", 0.0))
        elif action.kind == "click":
            self.click(action.value)
        elif action.kind == "mouse_tap":
            self.mouse_tap(action.value or "left", action.duration or 0.05)
        else:
            raise ValueError(f"Unsupported action {action.kind}")
