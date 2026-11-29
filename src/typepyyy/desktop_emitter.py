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
from typing import Callable, Optional

from typepyyy.emit_common import (
    SHIFTED_TO_BASE,
    ReplayCancelled,
    finite_number,
    iter_timeline,
    run_timeline,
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

# Isolated Win32 user32 handle so we never mutate ctypes.windll.user32 global
# state shared with pynput or other libraries.
_WIN32_USER32 = None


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

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.GetForegroundWindow.argtypes = []
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.GetWindowThreadProcessId.argtypes = [
            wintypes.HWND,
            ctypes.POINTER(wintypes.DWORD),
        ]
        user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        _WIN32_USER32 = user32
    return _WIN32_USER32


def _foreground_window():
    """Return an identifier for the active foreground window/app when supported.

    On Windows, returns the foreground HWND (or None when no window is focused).
    On macOS, returns the frontmost application's PID if AppKit is installed.
    Returns None when the platform does not expose foreground window identity.
    """
    if sys.platform == "win32":
        return _get_win32_user32().GetForegroundWindow()
    if sys.platform == "darwin":
        try:
            from AppKit import NSWorkspace  # type: ignore[import-not-found]

            app = NSWorkspace.sharedWorkspace().frontmostApplication()
            return int(app.processIdentifier()) if app is not None else None
        except Exception:
            return None
    return None


def _window_belongs_to_current_process(window_handle) -> bool:
    """True if `window_handle` belongs to this Typepyyy process."""
    if window_handle is None:
        return False
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        pid = wintypes.DWORD(0)
        _get_win32_user32().GetWindowThreadProcessId(
            window_handle, ctypes.byref(pid)
        )
        return int(pid.value) == os.getpid()
    if sys.platform == "darwin" and isinstance(window_handle, int):
        return window_handle == os.getpid()
    return False


def _safe_stderr_print(message: str) -> None:
    """Write a status line to stderr without failing on non-UTF-8 consoles."""
    stream = sys.stderr
    if stream is None:
        return
    try:
        print(message, file=stream, flush=True)
    except UnicodeEncodeError:
        encoding = getattr(stream, "encoding", None) or "ascii"
        safe = message.encode(encoding, errors="replace").decode(encoding, errors="replace")
        print(safe, file=stream, flush=True)


def _safe_release_all(controller, held: dict, shift_held: bool, shift_key, listener) -> None:
    """Release all held keys and stop the listener, even under repeated Ctrl+C."""
    for key in list(held.values()):
        with contextlib.suppress(BaseException):
            controller.release(key)
    if shift_held:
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
    events = list(iter_timeline(record, speed=speed, max_gap_s=max_gap_s))
    validate_live_text(record)
    if should_abort is not None and should_abort():
        return {"dispatched": 0, "aborted": True, "duration_s": 0.0}
    if not events:
        return {"dispatched": 0, "aborted": False, "duration_s": 0.0}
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

    def cancelled() -> bool:
        nonlocal focus_lost
        if target_window is not None and _foreground_window() != target_window:
            focus_lost = True
        return (
            focus_lost
            or abort_requested.is_set()
            or (should_abort is not None and should_abort())
        )

    def status(message: str) -> None:
        _safe_stderr_print(message)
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
        return keyboard.KeyCode.from_char(spec.char)

    controller = keyboard.Controller()
    held: dict[int, object] = {}
    shift_held = False

    def dispatch(event: str, keystroke: dict) -> None:
        nonlocal shift_held
        if cancelled():
            raise ReplayCancelled()
        spec = describe_keystroke(keystroke)
        key = resolve(spec)
        if event == "down":
            shift_pressed_here = False
            try:
                if spec.shift:
                    controller.press(keyboard.Key.shift)
                    shift_pressed_here = True
                    shift_held = True
                if cancelled():
                    raise ReplayCancelled()
                held[id(keystroke)] = key
                controller.press(key)
            finally:
                if shift_pressed_here:
                    controller.release(keyboard.Key.shift)
                    shift_held = False
        else:
            controller.release(key)
            held.pop(id(keystroke), None)

    listener = keyboard.Listener(on_press=_on_press)
    listener_started = False
    try:
        listener.start()
        listener_started = True
        wait_fn = getattr(listener, "wait", None)
        if callable(wait_fn):
            with contextlib.suppress(Exception):
                wait_fn()
        is_alive_fn = getattr(listener, "is_alive", None)
        if callable(is_alive_fn) and not is_alive_fn():
            status(
                "Warning: Esc keyboard listener did not start (check OS input/accessibility permissions)."
            )

        if initial_delay_s > 0:
            status("Focus the target editor. Press Esc or Stop replay to cancel.")
        deadline = time.monotonic() + initial_delay_s
        last_second = None
        while not cancelled():
            remaining = deadline - time.monotonic()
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
            if sys.platform == "win32" and target_window is None:
                abort_reason = "no_target_window"
                status(
                    "Replay cancelled: no active target window was focused."
                )
                result = {"dispatched": 0, "aborted": True, "duration_s": 0.0}
            elif target_window is not None and _window_belongs_to_current_process(target_window):
                abort_reason = "self_window"
                status(
                    "Replay cancelled: focus is still on Typepyyy instead of the target editor."
                )
                result = {"dispatched": 0, "aborted": True, "duration_s": 0.0}
            else:
                if target_window is None and sys.platform != "win32":
                    status(
                        "Note: automatic focus-change detection is unavailable on this platform; "
                        "keep the target editor focused and press Esc or Stop replay to cancel."
                    )
                status(
                    f"Typing {len(record['keystrokes'])} keystrokes. "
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
            shift_held,
            keyboard.Key.shift,
            listener if listener_started else None,
        )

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
