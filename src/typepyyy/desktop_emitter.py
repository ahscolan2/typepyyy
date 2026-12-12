"""
Project Typepyyy - Desktop Emitter

Replays a generated record's keystroke clock into whatever desktop window has
focus - Word, Notepad, any editor - using pynput keyboard events. Unlike the
Google Docs path, nothing here ties the emission to a specific application;
the user is responsible for giving the right window focus during the
countdown, and pressing Esc aborts the emission at any point.

pynput is an optional dependency: it is imported lazily inside functions, and
a missing install raises guidance rather than an opaque ImportError. The
character-to-key mapping is pynput-free and exposed as pure functions
(describe_character / describe_keystroke) so tests can exercise it without
pynput installed.
"""

import contextlib
from dataclasses import dataclass
import os
import sys
import threading
import time
from typing import Any, Callable, Optional

from typepyyy.emit_common import (
    SHIFTED_TO_BASE,
    ReplayCancelled,
    finite_number,
    iter_execution_timeline,
    physical_key,
    run_timeline,
    safe_stderr_print,
    validate_live_text,
)

# Named pynput Key attributes for characters that are not text. Key.space is
# preferred over a " " KeyCode because it hangs up on some Linux layouts less.
_NAMED_KEYS: dict[str, str] = {
    "\n": "enter",
    "\r": "enter",
    "\t": "tab",
    " ": "space",
}

# US-QWERTY shifted pairs: the base key on the left, the symbol it produces
# under Shift on the right.
SHIFT_PAIRS: dict[str, str] = {base: shifted for shifted, base in SHIFTED_TO_BASE.items()}

_UNSHIFTED_SYMBOLS = frozenset(SHIFT_PAIRS)
_SHIFTED_TO_BASE: dict[str, str] = {shifted: base for base, shifted in SHIFT_PAIRS.items()}

# Win32 virtual-key codes for pre-start safety checks.
_VK_CAPITAL = 0x14
_WIN32_SHORTCUT_VKS = (
    0x11,  # VK_CONTROL
    0x12,  # VK_MENU (Alt)
    0x5B,  # VK_LWIN
    0x5C,  # VK_RWIN
)
_WIN32_MODIFIER_VKS = (0x10, *_WIN32_SHORTCUT_VKS)  # include Shift at startup
_MODIFIER_WAIT_MAX_S = 2.0
_FOCUS_POLL_INTERVAL_S = 0.025

# Win32 LoadLibraryEx flag restricting DLL search to %SystemRoot%\System32 to
# prevent DLL planting from the current working directory.
_LOAD_LIBRARY_SEARCH_SYSTEM32 = 0x00000800

# Isolated Win32 user32 / kernel32 handles so we never mutate ctypes.windll
# global state shared with pynput or other libraries.
_WIN32_USER32 = None
_WIN32_KERNEL32 = None


@dataclass(frozen=True)
class KeySpec:
    """What must be pressed to produce one keystroke."""

    name: Optional[str] = None
    char: Optional[str] = None
    shift: bool = False


def describe_character(char: str) -> KeySpec:
    """Map one character to the key and Shift state that produces it."""
    if not isinstance(char, str) or len(char) != 1:
        raise ValueError(f"describe_character expects one character, got {char!r}")
    if char in _NAMED_KEYS:
        return KeySpec(name=_NAMED_KEYS[char])
    if "a" <= char <= "z" or char in _UNSHIFTED_SYMBOLS:
        return KeySpec(char=char)
    if "A" <= char <= "Z":
        return KeySpec(char=char.lower(), shift=True)
    base = _SHIFTED_TO_BASE.get(char)
    if base is not None:
        return KeySpec(char=base, shift=True)
    return KeySpec(char=char)


def describe_keystroke(keystroke: dict) -> KeySpec:
    """Map one record keystroke to the key and Shift state that produces it."""
    if keystroke.get("kind") == "backspace":
        return KeySpec(name="backspace")
    char = keystroke.get("char")
    if not isinstance(char, str) or len(char) != 1:
        raise ValueError(
            f"keystroke {keystroke.get('index')}: expected a single-character 'char', got {char!r}"
        )
    return describe_character(char)


def _get_win32_user32():
    """Return a private Win32 user32 DLL handle with explicit FFI signatures."""
    global _WIN32_USER32
    if _WIN32_USER32 is None:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.WinDLL(
            "user32",
            use_last_error=True,
            winmode=_LOAD_LIBRARY_SEARCH_SYSTEM32,
        )
        user32.GetForegroundWindow.argtypes = []
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.GetWindowThreadProcessId.argtypes = [
            wintypes.HWND,
            ctypes.POINTER(wintypes.DWORD),
        ]
        user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        user32.GetKeyState.argtypes = [ctypes.c_int]
        user32.GetKeyState.restype = wintypes.SHORT
        user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        user32.GetAsyncKeyState.restype = wintypes.SHORT
        _WIN32_USER32 = user32
    return _WIN32_USER32


def _get_win32_kernel32():
    """Return a private Win32 kernel32 DLL handle with explicit FFI signatures."""
    global _WIN32_KERNEL32
    if _WIN32_KERNEL32 is None:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL(
            "kernel32",
            use_last_error=True,
            winmode=_LOAD_LIBRARY_SEARCH_SYSTEM32,
        )
        kernel32.GetConsoleWindow.argtypes = []
        kernel32.GetConsoleWindow.restype = wintypes.HWND
        _WIN32_KERNEL32 = kernel32
    return _WIN32_KERNEL32


def _win32_caps_lock_on() -> bool:
    """True on Windows when Caps Lock is currently toggled on."""
    if sys.platform != "win32":
        return False
    try:
        return bool(_get_win32_user32().GetKeyState(_VK_CAPITAL) & 1)
    except Exception:
        return False


def _win32_any_modifier_down(keys: tuple[int, ...] = _WIN32_MODIFIER_VKS) -> bool:
    """Check current modifier state, including keys pressed during a pause."""
    if sys.platform != "win32":
        return False
    try:
        user32 = _get_win32_user32()
        return any(
            bool(user32.GetAsyncKeyState(vk) & 0x8000) for vk in keys
        )
    except Exception:
        return False


def _darwin_window_has_positive_area(info: Any) -> bool:
    """True when a Quartz window dict has positive on-screen width and height."""
    bounds = info.get("kCGWindowBounds")
    if bounds is None:
        return True
    try:
        width = float(bounds.get("Width", 0))
        height = float(bounds.get("Height", 0))
    except Exception:
        return True
    return width > 0.0 and height > 0.0


def _darwin_foreground_window() -> Optional[tuple[int, Optional[int]]]:
    """Return `(owner_pid, window_number)` for the frontmost macOS window.

    Wraps Objective-C calls in an autorelease pool (preventing per-poll leaks)
    and prefers Quartz CGWindowListCopyWindowInfo (filtering out zero-area and
    non-layer-0 windows) over NSWorkspace so CLI processes without a running
    NSRunLoop never observe stale frontmost state and switching between two
    windows of the same app is detected.
    """
    pool_cm: Any = contextlib.nullcontext()
    with contextlib.suppress(Exception):
        import objc  # type: ignore[import-not-found]

        pool_fn = getattr(objc, "autorelease_pool", None)
        if callable(pool_fn):
            pool_cm = pool_fn()

    with pool_cm:
        with contextlib.suppress(Exception):
            import Quartz  # type: ignore[import-not-found]

            options = (
                Quartz.kCGWindowListOptionOnScreenOnly
                | Quartz.kCGWindowListExcludeDesktopElements
            )
            windows = Quartz.CGWindowListCopyWindowInfo(
                options, Quartz.kCGNullWindowID
            )
            if windows:
                for info in windows:
                    if (
                        info.get("kCGWindowLayer") == 0
                        and info.get("kCGWindowAlpha", 1) > 0
                        and _darwin_window_has_positive_area(info)
                    ):
                        pid = info.get("kCGWindowOwnerPID")
                        if pid is not None:
                            win_num = info.get("kCGWindowNumber")
                            return (
                                int(pid),
                                int(win_num) if win_num is not None else None,
                            )

        try:
            from AppKit import NSWorkspace  # type: ignore[import-not-found]

            app = NSWorkspace.sharedWorkspace().frontmostApplication()
            if app is not None:
                return (int(app.processIdentifier()), None)
            return None
        except Exception:
            return None


def _darwin_foreground_pid() -> Optional[int]:
    """Return the frontmost application's PID on macOS safely and freshly."""
    window = _darwin_foreground_window()
    return window[0] if window is not None else None


def _foreground_window():
    """Return an identifier for the active foreground window/app when supported.

    On Windows, returns the foreground HWND (or None when no window is focused).
    On macOS, returns `(owner_pid, window_number)` via Quartz/AppKit.
    Returns None when the platform does not expose foreground window identity.
    """
    if sys.platform == "win32":
        return _get_win32_user32().GetForegroundWindow()
    if sys.platform == "darwin":
        return _darwin_foreground_window()
    return None


def _window_belongs_to_current_process(window_handle) -> bool:
    """True if `window_handle` belongs to this Typepyyy process or its CLI host."""
    if not window_handle:
        return False
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        pid = wintypes.DWORD(0)
        _get_win32_user32().GetWindowThreadProcessId(
            window_handle, ctypes.byref(pid)
        )
        if int(pid.value) == os.getpid():
            return True
        with contextlib.suppress(Exception):
            console_hwnd = _get_win32_kernel32().GetConsoleWindow()
            if console_hwnd and int(console_hwnd) == int(window_handle):
                return True
        return False
    if sys.platform == "darwin":
        if isinstance(window_handle, tuple) and window_handle:
            handle_pid = window_handle[0]
        elif isinstance(window_handle, int) and not isinstance(window_handle, bool):
            handle_pid = window_handle
        else:
            return False
        if not isinstance(handle_pid, int) or isinstance(handle_pid, bool) or handle_pid <= 0:
            return False
        if handle_pid == os.getpid():
            return True
        getppid = getattr(os, "getppid", None)
        if callable(getppid):
            ppid = getppid()
            if ppid > 1 and handle_pid == ppid:
                return True
        return False
    return False


_safe_stderr_print = safe_stderr_print


def _safe_release_all(controller, held: dict, held_shifts: dict, listener) -> None:
    """Release all held keys and stop the listener, even under repeated Ctrl+C."""
    for key in list(held.values()):
        with contextlib.suppress(BaseException):
            controller.release(key)
    for shift_key in list(held_shifts.values()):
        with contextlib.suppress(BaseException):
            controller.release(shift_key)
    if listener is not None:
        with contextlib.suppress(BaseException):
            listener.stop()
        join_fn = getattr(listener, "join", None)
        if callable(join_fn):
            with contextlib.suppress(BaseException):
                join_fn(timeout=1.0)


def emit_to_desktop(
    record: dict,
    *,
    speed: float = 1.0,
    max_gap_s: Optional[float] = None,
    initial_delay_s: float = 5.0,
    should_abort: Optional[Callable[[], bool]] = None,
    on_status: Optional[Callable[[str], None]] = None,
) -> dict:
    """Replay the record's keystroke clock as real key events on the desktop."""
    initial_delay_s = finite_number(initial_delay_s, "initial_delay_s")
    validate_live_text(record, target="desktop")
    events = list(iter_execution_timeline(record, speed=speed, max_gap_s=max_gap_s))
    keystrokes = record.get("keystrokes", [])
    if should_abort is not None and should_abort():
        return {
            "emitter": "desktop",
            "keystrokes": len(keystrokes),
            "dispatched": 0,
            "aborted": True,
            "duration_s": 0.0,
        }
    if not events:
        return {
            "emitter": "desktop",
            "keystrokes": len(keystrokes),
            "dispatched": 0,
            "aborted": False,
            "duration_s": 0.0,
        }
    try:
        from pynput import keyboard
    except ImportError as exc:
        raise ImportError(
            'pynput is required for desktop emission. Run: pip install ".[desktop]"'
        ) from exc

    abort_requested = threading.Event()
    target_window = None
    focus_lost = False
    abort_reason: Optional[str] = None
    last_focus_check = 0.0

    def cancelled(*, force_focus: bool = False) -> bool:
        nonlocal focus_lost, last_focus_check
        if target_window is not None and not focus_lost:
            now = time.perf_counter()
            if force_focus or (now - last_focus_check) >= _FOCUS_POLL_INTERVAL_S:
                last_focus_check = now
                if _foreground_window() != target_window:
                    focus_lost = True
        return (
            focus_lost
            or abort_requested.is_set()
            or (should_abort is not None and should_abort())
        )

    def status(message: str) -> None:
        safe_stderr_print(message)
        if on_status:
            on_status(message)

    def _on_press(key):
        if key == keyboard.Key.esc:
            abort_requested.set()
            return False  # stop the listener itself
        return True

    def resolve(spec: KeySpec):
        if spec.name is not None:
            return getattr(keyboard.Key, spec.name)
        if spec.char is not None and ord(spec.char) > 0xFFFF:
            raise ValueError(
                f"desktop replay does not support non-BMP / astral Unicode character "
                f"{spec.char!r} (U+{ord(spec.char):04X}); remove emoji/astral "
                f"characters or use Google Docs replay (--emit docs)"
            )
        # pynput uppercases KeyCode.char while Shift is down. Pass a base
        # character string so rollover can't change which key we release.
        return spec.char

    def resolve_shift(side: str = "left"):
        attr = "shift_r" if side == "right" else "shift_l"
        return getattr(keyboard.Key, attr, keyboard.Key.shift)

    controller = keyboard.Controller()
    held: dict[tuple[str, str], object] = {}
    held_shifts: dict[str, object] = {}

    def dispatch(event: str, keystroke: dict) -> None:
        nonlocal abort_reason
        # Keep idle polling throttled, but never reuse a cached foreground
        # window for a new press, even halfway through a Shift chord.
        if cancelled(force_focus=event == "down"):
            raise ReplayCancelled()
        # A modifier acquired during a review can turn the next letter or
        # Backspace into a command. Shift is part of our own replay timeline.
        if event == "down" and _win32_any_modifier_down(_WIN32_SHORTCUT_VKS):
            abort_reason = "shortcut_modifier"
            raise ReplayCancelled()
        if keystroke.get("kind") == "modifier" and keystroke.get("modifier") == "shift":
            side = keystroke.get("side", "left")
            if side not in ("left", "right"):
                side = "left"
            shift_key = resolve_shift(side)
            if event == "down":
                held_shifts[side] = shift_key
                controller.press(shift_key)
            else:
                held_key = held_shifts.get(side, shift_key)
                controller.release(held_key)
                held_shifts.pop(side, None)
            return

        spec = describe_keystroke(keystroke)
        key = resolve(spec)
        slot = (
            ("backspace", "")
            if keystroke.get("kind") == "backspace"
            else ("key", physical_key(keystroke["char"]))
        )
        if event == "down":
            held[slot] = key
            controller.press(key)
        else:
            controller.release(key)
            held.pop(slot, None)

    listener = keyboard.Listener(on_press=_on_press)
    try:
        listener.start()
        # AbstractListener.wait() can block forever if the platform hook
        # fails before reporting readiness. Bound startup and keep Stop live.
        is_alive_fn = getattr(listener, "is_alive", None)
        ready_deadline = time.perf_counter() + 1.0
        while (
            getattr(listener, "_ready", True) is False
            and callable(is_alive_fn) and is_alive_fn()
            and time.perf_counter() < ready_deadline and not cancelled()
        ):
            time.sleep(0.01)
        if getattr(listener, "_ready", True) is False or (
            callable(is_alive_fn) and not is_alive_fn()
        ):
            status(
                "Warning: Esc keyboard listener did not start (check OS input/accessibility permissions)."
            )

        if sys.platform.startswith("linux") and os.environ.get("WAYLAND_DISPLAY"):
            status(
                "Warning: Wayland session detected (WAYLAND_DISPLAY is set). "
                "Global Esc cancellation and synthetic desktop typing via pynput may be "
                "blocked by the compositor; use an X11/XWayland session or Docs replay if needed."
            )

        if initial_delay_s > 0:
            status("Focus the target editor. Press Esc or Stop replay to cancel.")
        deadline = time.perf_counter() + initial_delay_s
        last_second = None
        while not cancelled():
            remaining = deadline - time.perf_counter()
            if remaining <= 0.0:
                break
            second = max(1, int(remaining + 0.999))
            if second != last_second:
                status(f"Starting in {second}s...")
                last_second = second
            time.sleep(min(0.1, remaining))

        if cancelled():
            result = {"dispatched": 0, "aborted": True, "duration_s": 0.0}
        else:
            target_window = _foreground_window()
            last_focus_check = time.perf_counter()
            if sys.platform == "win32" and not target_window:
                abort_reason = "no_target_window"
                status(
                    "Replay cancelled: no active target window was focused."
                )
                result = {"dispatched": 0, "aborted": True, "duration_s": 0.0}
            elif target_window and _window_belongs_to_current_process(target_window):
                abort_reason = "self_window"
                status(
                    "Replay cancelled: focus is still on Typepyyy instead of the target editor."
                )
                result = {"dispatched": 0, "aborted": True, "duration_s": 0.0}
            else:
                if not target_window and sys.platform != "win32":
                    status(
                        "Note: automatic focus-change detection is unavailable on this platform; "
                        "keep the target editor focused and press Esc or Stop replay to cancel."
                    )
                if sys.platform == "win32":
                    if _win32_caps_lock_on():
                        status(
                            "Warning: Caps Lock is ON; typed letters will have inverted case."
                        )
                    if _win32_any_modifier_down():
                        status(
                            "Waiting briefly for held modifier keys (Shift/Ctrl/Alt/Win) to be released..."
                        )
                        mod_deadline = time.perf_counter() + _MODIFIER_WAIT_MAX_S
                        while not cancelled() and _win32_any_modifier_down():
                            remaining_mod = mod_deadline - time.perf_counter()
                            if remaining_mod <= 0.0:
                                break
                            time.sleep(min(0.05, remaining_mod))
                        if not cancelled() and _win32_any_modifier_down():
                            abort_reason = "modifiers_held"
                            status(
                                "Replay cancelled: modifier keys (Shift/Ctrl/Alt/Win) remained held."
                            )
                if abort_reason is not None or cancelled(force_focus=True):
                    result = {"dispatched": 0, "aborted": True, "duration_s": 0.0}
                else:
                    status(
                        f"Typing {len(keystrokes)} keystrokes. "
                        "Press Esc or Stop replay to cancel."
                    )
                    result = run_timeline(
                        events, dispatch, should_abort=cancelled
                    )
    except KeyboardInterrupt:
        result = {"dispatched": 0, "aborted": True, "duration_s": 0.0}
    finally:
        _safe_release_all(
            controller,
            held,
            held_shifts,
            listener,
        )

    result["emitter"] = "desktop"
    result["keystrokes"] = len(keystrokes)

    if focus_lost:
        abort_reason = "focus_changed"
    if abort_reason is not None:
        result["reason"] = abort_reason

    if focus_lost:
        state = "stopped because focus changed"
    elif abort_reason == "no_target_window":
        state = "stopped because no target window was focused"
    elif abort_reason == "self_window":
        state = "stopped because Typepyyy remained focused"
    elif abort_reason == "modifiers_held":
        state = "stopped because modifier keys remained held"
    elif abort_reason == "shortcut_modifier":
        state = "stopped because Ctrl, Alt or a Windows key was pressed"
    elif result["aborted"]:
        state = "stopped"
    else:
        state = "finished"

    summary_msg = (
        f"Typepyyy desktop emission {state}: {result['dispatched']} key events "
        f"in {result['duration_s']:.1f}s."
    )
    status(summary_msg)
    return result
