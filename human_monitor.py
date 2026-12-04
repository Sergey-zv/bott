"""Non-intrusive physical keyboard & mouse monitor for teaching and live DAgger takeover.

Uses Windows Raw Input (WM_INPUT with RIDEV_INPUTSINK on a hidden message-only window):
  - Never hooks or delays the OS input queue (zero mouse stutter in UE5 games).
  - Captures true relative mouse deltas (lLastX, lLastY) even when a 3D game locks the cursor.
  - Distinguishes real physical user input (hDevice != 0) from bot SendInput events (hDevice == 0
    or dwExtraInfo == BOT_INPUT_EXTRA_INFO) so live takeover works reliably.
  - Exposes a platform-independent state accumulator (InputAccumulator) so every piece of
    aggregation, tap capture, and takeover cooldown logic is fully unit-tested on any OS.
"""
from __future__ import annotations

import ctypes
import sys
import threading
import time
from dataclasses import dataclass, field

BOT_INPUT_EXTRA_INFO = 0x41524348  # Matches windows_io.BOT_INPUT_EXTRA_INFO

# Tracked virtual-key codes -> canonical names
TRACKED_VK_NAMES: dict[int, str] = {
    ord("W"): "W",
    ord("A"): "A",
    ord("S"): "S",
    ord("D"): "D",
    ord("F"): "F",
    ord("I"): "I",
    ord("R"): "R",
    ord("Q"): "Q",
    ord("E"): "E",
    ord("1"): "1",
    ord("2"): "2",
    ord("3"): "3",
    ord("4"): "4",
    ord("5"): "5",
    0x1B: "ESC",
    0x20: "SPACE",
    0x10: "SHIFT",
    0xA0: "SHIFT",
    0xA1: "SHIFT",
    0x09: "TAB",
}

# Control hotkeys (F8/F9/F10) are never counted as gameplay takeover actions.
CONTROL_VKS = frozenset({0x77, 0x78, 0x79})


@dataclass
class HumanInputSnapshot:
    """Aggregated human inputs observed since the previous frame snapshot."""

    keys_held: tuple[str, ...] = ()
    keys_tapped: tuple[str, ...] = ()
    mouse_held: tuple[str, ...] = ()
    mouse_tapped: tuple[str, ...] = ()
    mouse_dx: int = 0
    mouse_dy: int = 0
    last_activity_at: float = -1e9
    any_activity: bool = False

    def to_dict(self) -> dict:
        return {
            "keys_held": list(self.keys_held),
            "keys_tapped": list(self.keys_tapped),
            "mouse_held": list(self.mouse_held),
            "mouse_tapped": list(self.mouse_tapped),
            "mouse_dx": int(self.mouse_dx),
            "mouse_dy": int(self.mouse_dy),
            "any_activity": bool(self.any_activity),
        }

    @classmethod
    def from_dict(cls, data: dict) -> HumanInputSnapshot:
        return cls(
            keys_held=tuple(data.get("keys_held") or ()),
            keys_tapped=tuple(data.get("keys_tapped") or ()),
            mouse_held=tuple(data.get("mouse_held") or ()),
            mouse_tapped=tuple(data.get("mouse_tapped") or ()),
            mouse_dx=int(data.get("mouse_dx", 0)),
            mouse_dy=int(data.get("mouse_dy", 0)),
            any_activity=bool(data.get("any_activity", False)),
        )


class InputAccumulator:
    """Thread-safe accumulator for physical keyboard/mouse events between frames."""

    def __init__(self, mouse_takeover_deadzone: int = 6):
        self._lock = threading.Lock()
        self.mouse_takeover_deadzone = max(1, int(mouse_takeover_deadzone))
        self._keys_held: set[str] = set()
        self._keys_tapped: set[str] = set()
        self._mouse_held: set[str] = set()
        self._mouse_tapped: set[str] = set()
        self._dx: int = 0
        self._dy: int = 0
        self._takeover_move_accum: float = 0.0
        self._last_activity_at: float = -1e9
        self._any_since_snap: bool = False

    def reset(self) -> None:
        with self._lock:
            self._keys_held.clear()
            self._keys_tapped.clear()
            self._mouse_held.clear()
            self._mouse_tapped.clear()
            self._dx = 0
            self._dy = 0
            self._takeover_move_accum = 0.0
            self._any_since_snap = False

    def on_key(self, vk: int, is_down: bool, now: float | None = None) -> None:
        if vk in CONTROL_VKS:
            return
        name = TRACKED_VK_NAMES.get(int(vk))
        if name is None:
            return
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            if is_down:
                if name not in self._keys_held:
                    self._keys_tapped.add(name)
                self._keys_held.add(name)
                self._last_activity_at = ts
                self._any_since_snap = True
            else:
                self._keys_held.discard(name)

    def on_mouse_button(self, button: str, is_down: bool, now: float | None = None) -> None:
        btn = str(button).upper()
        if btn not in ("LMB", "RMB", "MMB"):
            return
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            if is_down:
                if btn not in self._mouse_held:
                    self._mouse_tapped.add(btn)
                self._mouse_held.add(btn)
                self._last_activity_at = ts
                self._any_since_snap = True
            else:
                self._mouse_held.discard(btn)

    def on_mouse_move(self, dx: int, dy: int, now: float | None = None) -> None:
        dx_i, dy_i = int(dx), int(dy)
        if dx_i == 0 and dy_i == 0:
            return
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            self._dx += dx_i
            self._dy += dy_i
            self._takeover_move_accum += abs(dx_i) + abs(dy_i)
            if self._takeover_move_accum >= self.mouse_takeover_deadzone:
                self._last_activity_at = ts
                self._any_since_snap = True

    def is_human_active(self, now: float | None = None, cooldown: float = 1.2) -> bool:
        """True if the user is holding a gameplay key/button or touched input within cooldown."""
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            if self._keys_held or self._mouse_held:
                return True
            return (ts - self._last_activity_at) < max(0.0, float(cooldown))

    def snapshot_and_reset_deltas(self) -> HumanInputSnapshot:
        with self._lock:
            snap = HumanInputSnapshot(
                keys_held=tuple(sorted(self._keys_held)),
                keys_tapped=tuple(sorted(self._keys_tapped)),
                mouse_held=tuple(sorted(self._mouse_held)),
                mouse_tapped=tuple(sorted(self._mouse_tapped)),
                mouse_dx=self._dx,
                mouse_dy=self._dy,
                last_activity_at=self._last_activity_at,
                any_activity=bool(
                    self._any_since_snap
                    or self._keys_held
                    or self._mouse_held
                    or self._keys_tapped
                    or self._mouse_tapped
                ),
            )
            self._keys_tapped.clear()
            self._mouse_tapped.clear()
            self._dx = 0
            self._dy = 0
            self._takeover_move_accum = 0.0
            self._any_since_snap = False
            return snap


# ---------------------------------------------------------------------------
# Windows Raw Input backend (imported & activated only on win32)
# ---------------------------------------------------------------------------
if sys.platform == "win32":
    from ctypes import wintypes as wt

    LRESULT = ctypes.c_ssize_t
    WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)

    WM_DESTROY = 0x0002
    WM_CLOSE = 0x0010
    WM_INPUT = 0x00FF
    HWND_MESSAGE = ctypes.c_void_p(-3)
    RID_INPUT = 0x10000003
    RIDEV_INPUTSINK = 0x00000100
    RIM_TYPEMOUSE = 0
    RIM_TYPEKEYBOARD = 1
    RI_KEY_BREAK = 0x0001

    RI_MOUSE_LEFT_BUTTON_DOWN = 0x0001
    RI_MOUSE_LEFT_BUTTON_UP = 0x0002
    RI_MOUSE_RIGHT_BUTTON_DOWN = 0x0004
    RI_MOUSE_RIGHT_BUTTON_UP = 0x0008
    RI_MOUSE_MIDDLE_BUTTON_DOWN = 0x0010
    RI_MOUSE_MIDDLE_BUTTON_UP = 0x0020
    MOUSE_MOVE_ABSOLUTE = 0x0001

    class WNDCLASSEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wt.UINT),
            ("style", wt.UINT),
            ("lpfnWndProc", WNDPROC),
            ("cbClsExtra", ctypes.c_int),
            ("cbWndExtra", ctypes.c_int),
            ("hInstance", wt.HINSTANCE),
            ("hIcon", wt.HICON),
            ("hCursor", wt.HANDLE),
            ("hbrBackground", wt.HBRUSH),
            ("lpszMenuName", wt.LPCWSTR),
            ("lpszClassName", wt.LPCWSTR),
            ("hIconSm", wt.HICON),
        ]

    class RAWINPUTDEVICE(ctypes.Structure):
        _fields_ = [
            ("usUsagePage", wt.USHORT),
            ("usUsage", wt.USHORT),
            ("dwFlags", wt.DWORD),
            ("hwndTarget", wt.HWND),
        ]

    class RAWINPUTHEADER(ctypes.Structure):
        _fields_ = [
            ("dwType", wt.DWORD),
            ("dwSize", wt.DWORD),
            ("hDevice", wt.HANDLE),
            ("wParam", wt.WPARAM),
        ]

    class RAWMOUSE(ctypes.Structure):
        _fields_ = [
            ("usFlags", wt.USHORT),
            ("_pad", wt.USHORT),
            ("usButtonFlags", wt.USHORT),
            ("usButtonData", wt.USHORT),
            ("ulRawButtons", wt.ULONG),
            ("lLastX", wt.LONG),
            ("lLastY", wt.LONG),
            ("ulExtraInformation", wt.ULONG),
        ]

    class RAWKEYBOARD(ctypes.Structure):
        _fields_ = [
            ("MakeCode", wt.USHORT),
            ("Flags", wt.USHORT),
            ("Reserved", wt.USHORT),
            ("VKey", wt.USHORT),
            ("Message", wt.UINT),
            ("ExtraInformation", wt.ULONG),
        ]

    class _RAWINPUT_DATA(ctypes.Union):
        _fields_ = [("mouse", RAWMOUSE), ("keyboard", RAWKEYBOARD)]

    class RAWINPUT(ctypes.Structure):
        _fields_ = [("header", RAWINPUTHEADER), ("data", _RAWINPUT_DATA)]


class HumanInputMonitor:
    """Background physical input monitor using Windows Raw Input (safe no-op on non-Windows)."""

    def __init__(
        self,
        ignore_injected: bool = True,
        mouse_takeover_deadzone: int = 8,
        focus_check=None,
    ):
        self.ignore_injected = bool(ignore_injected)
        self.focus_check = focus_check
        self.accumulator = InputAccumulator(mouse_takeover_deadzone=mouse_takeover_deadzone)
        self._thread: threading.Thread | None = None
        self._hwnd = None
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._error: str | None = None
        self._wndproc_ref = None  # prevent GC of WNDPROC callback

    @property
    def active(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and self._error is None

    @property
    def error(self) -> str | None:
        return self._error

    def start(self) -> bool:
        if sys.platform != "win32":
            return False
        if self._thread is not None and self._thread.is_alive():
            return True
        self._stop.clear()
        self._ready.clear()
        self._error = None
        self._thread = threading.Thread(target=self._run_win32, name="HumanInputMonitor", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=3.0)
        return self._error is None and self._hwnd is not None

    def stop(self) -> None:
        self._stop.set()
        if sys.platform == "win32" and self._hwnd is not None:
            try:
                user32 = ctypes.WinDLL("user32", use_last_error=True)
                user32.PostMessageW(self._hwnd, WM_CLOSE, 0, 0)
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._hwnd = None

    def reset(self) -> None:
        self.accumulator.reset()

    def is_human_active(self, now: float | None = None, cooldown: float = 1.2) -> bool:
        return self.accumulator.is_human_active(now=now, cooldown=cooldown)

    def snapshot_and_reset_deltas(self) -> HumanInputSnapshot:
        return self.accumulator.snapshot_and_reset_deltas()

    def _run_win32(self) -> None:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        user32.DefWindowProcW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
        user32.DefWindowProcW.restype = LRESULT
        user32.GetRawInputData.argtypes = [
            ctypes.c_void_p, wt.UINT, ctypes.c_void_p, ctypes.POINTER(wt.UINT), wt.UINT,
        ]
        user32.GetRawInputData.restype = wt.UINT
        user32.RegisterRawInputDevices.argtypes = [ctypes.POINTER(RAWINPUTDEVICE), wt.UINT, wt.UINT]
        user32.RegisterRawInputDevices.restype = wt.BOOL
        user32.CreateWindowExW.argtypes = [
            wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID,
        ]
        user32.CreateWindowExW.restype = wt.HWND
        kernel32.GetModuleHandleW.argtypes = [wt.LPCWSTR]
        kernel32.GetModuleHandleW.restype = wt.HINSTANCE

        header_size = ctypes.sizeof(RAWINPUTHEADER)
        raw_buf_size = ctypes.c_uint(ctypes.sizeof(RAWINPUT) + 64)
        raw_buf = ctypes.create_string_buffer(raw_buf_size.value)

        def handle_raw_input(lparam):
            nonlocal raw_buf, raw_buf_size
            if self.focus_check is not None:
                try:
                    if not self.focus_check():
                        return
                except Exception:
                    return
            sz = wt.UINT(0)
            if user32.GetRawInputData(ctypes.c_void_p(lparam), RID_INPUT, None, ctypes.byref(sz), header_size) != 0:
                return
            if sz.value == 0:
                return
            if sz.value > len(raw_buf):
                raw_buf = ctypes.create_string_buffer(sz.value)
            got = user32.GetRawInputData(
                ctypes.c_void_p(lparam), RID_INPUT, raw_buf, ctypes.byref(sz), header_size,
            )
            if got == 0xFFFFFFFF or got < header_size:
                return
            raw = ctypes.cast(raw_buf, ctypes.POINTER(RAWINPUT)).contents
            is_injected = (raw.header.hDevice is None or int(raw.header.hDevice) == 0)
            now = time.monotonic()
            if raw.header.dwType == RIM_TYPEMOUSE:
                mouse = raw.data.mouse
                if self.ignore_injected and (is_injected or int(mouse.ulExtraInformation) == BOT_INPUT_EXTRA_INFO):
                    return
                flags = int(mouse.usButtonFlags)
                if flags & RI_MOUSE_LEFT_BUTTON_DOWN:
                    self.accumulator.on_mouse_button("LMB", True, now)
                if flags & RI_MOUSE_LEFT_BUTTON_UP:
                    self.accumulator.on_mouse_button("LMB", False, now)
                if flags & RI_MOUSE_RIGHT_BUTTON_DOWN:
                    self.accumulator.on_mouse_button("RMB", True, now)
                if flags & RI_MOUSE_RIGHT_BUTTON_UP:
                    self.accumulator.on_mouse_button("RMB", False, now)
                if flags & RI_MOUSE_MIDDLE_BUTTON_DOWN:
                    self.accumulator.on_mouse_button("MMB", True, now)
                if flags & RI_MOUSE_MIDDLE_BUTTON_UP:
                    self.accumulator.on_mouse_button("MMB", False, now)
                if not (int(mouse.usFlags) & MOUSE_MOVE_ABSOLUTE):
                    dx, dy = int(mouse.lLastX), int(mouse.lLastY)
                    if dx or dy:
                        self.accumulator.on_mouse_move(dx, dy, now)
            elif raw.header.dwType == RIM_TYPEKEYBOARD:
                kb = raw.data.keyboard
                if self.ignore_injected and (is_injected or int(kb.ExtraInformation) == BOT_INPUT_EXTRA_INFO):
                    return
                is_down = not bool(int(kb.Flags) & RI_KEY_BREAK)
                self.accumulator.on_key(int(kb.VKey), is_down, now)

        def wndproc(hwnd, msg, wparam, lparam):
            if msg == WM_INPUT:
                handle_raw_input(lparam)
                return 0
            if msg == WM_CLOSE:
                user32.DestroyWindow(hwnd)
                return 0
            if msg == WM_DESTROY:
                user32.PostQuitMessage(0)
                return 0
            return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

        self._wndproc_ref = WNDPROC(wndproc)
        hinst = kernel32.GetModuleHandleW(None)
        class_name = f"ArchBotRawInput_{id(self)}"
        wc = WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
        wc.lpfnWndProc = self._wndproc_ref
        wc.hInstance = hinst
        wc.lpszClassName = class_name
        atom = user32.RegisterClassExW(ctypes.byref(wc))
        if not atom:
            self._error = f"RegisterClassExW failed ({ctypes.get_last_error()})"
            self._ready.set()
            return
        hwnd = user32.CreateWindowExW(
            0, class_name, "ArchBotInput", 0, 0, 0, 0, 0,
            HWND_MESSAGE, None, hinst, None,
        )
        if not hwnd:
            self._error = f"CreateWindowExW failed ({ctypes.get_last_error()})"
            user32.UnregisterClassW(class_name, hinst)
            self._ready.set()
            return
        self._hwnd = hwnd
        devices = (RAWINPUTDEVICE * 2)(
            RAWINPUTDEVICE(0x01, 0x02, RIDEV_INPUTSINK, hwnd),  # Physical Mouse
            RAWINPUTDEVICE(0x01, 0x06, RIDEV_INPUTSINK, hwnd),  # Physical Keyboard
        )
        if not user32.RegisterRawInputDevices(devices, 2, ctypes.sizeof(RAWINPUTDEVICE)):
            self._error = f"RegisterRawInputDevices failed ({ctypes.get_last_error()})"
            user32.DestroyWindow(hwnd)
            user32.UnregisterClassW(class_name, hinst)
            self._hwnd = None
            self._ready.set()
            return
        self._ready.set()
        msg = wt.MSG()
        while not self._stop.is_set():
            ret = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
            if ret <= 0:
                break
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))
        user32.UnregisterClassW(class_name, hinst)
        self._hwnd = None
