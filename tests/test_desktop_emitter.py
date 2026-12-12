"""Tests for desktop_emitter's dispatch loop, against a fake pynput.

The pure character mapping (describe_character / describe_keystroke) is
covered in test_keymaps; this module exercises emit_to_desktop itself. The
pynput stand-in injected via sys.modules models physical keyswitches: a key
press types its character immediately, shifted iff Shift is held at that
moment. That is exactly the situation the Shift-bleed regression came from -
Shift used to be held for the shifted keystroke's whole dwell including its
rollover extension, so a key going down before that keyup was typed shifted
("THe" for "The"). The fix binds Shift to the press alone.

pynput is an optional dependency and is imported lazily inside
emit_to_desktop, so the fake only has to be in sys.modules by call time.
"""

from itertools import pairwise
import sys
import types

import pytest

from typepyyy import pipeline

desktop_emitter = pytest.importorskip("typepyyy.desktop_emitter")


class _FakeKeyCode:
    def __init__(self, char):
        self.char = char

    @classmethod
    def from_char(cls, char):
        return cls(char)


class _FakeKey:
    """The pynput.keyboard.Key members the emitter touches."""

    esc = "esc"
    shift = "shift"
    enter = "enter"
    tab = "tab"
    space = "space"
    backspace = "backspace"


_NAMED_OUTPUT = {"enter": "\n", "tab": "\t", "space": " ", "backspace": "\b"}


class _PhysicalKeyboard:
    """A pynput.keyboard.Controller stand-in modelling physical keyswitches.

    press() types the key's character immediately, shifted iff Shift is
    currently down (letters upper-case, base symbols via SHIFT_PAIRS), and
    backspace deletes. release() only tracks the Shift state. Any Shift held
    across a keystroke boundary therefore corrupts the produced text exactly
    as it would on real hardware.
    """

    instances = []

    def __init__(self):
        type(self).instances.append(self)
        self.events = []
        self.shift_level = 0
        self.text = ""

    def press(self, key):
        self.events.append(("press", key))
        if key == _FakeKey.shift:
            self.shift_level += 1
            return
        if key in _NAMED_OUTPUT:
            char = _NAMED_OUTPUT[key]
        else:
            char = getattr(key, "char", key)
            if self.shift_level:
                char = desktop_emitter.SHIFT_PAIRS.get(char, char.upper())
        if char == "\b":
            self.text = self.text[:-1]
        else:
            self.text += char

    def release(self, key):
        self.events.append(("release", key))
        if key == _FakeKey.shift:
            self.shift_level -= 1


class _FakeListener:
    def __init__(self, on_press=None):
        self.on_press = on_press
        self.running = False

    def start(self):
        self.running = True

    def stop(self):
        self.running = False


@pytest.fixture
def fake_pynput(monkeypatch):
    """Install the fake pynput modules; return the keyboard class."""
    keyboard = types.ModuleType("pynput.keyboard")
    keyboard.Key = _FakeKey
    keyboard.KeyCode = _FakeKeyCode
    keyboard.Controller = _PhysicalKeyboard
    keyboard.Listener = _FakeListener
    pynput = types.ModuleType("pynput")
    pynput.keyboard = keyboard
    monkeypatch.setitem(sys.modules, "pynput", pynput)
    monkeypatch.setitem(sys.modules, "pynput.keyboard", keyboard)
    _PhysicalKeyboard.instances.clear()
    return _PhysicalKeyboard


def _keystroke(index, char, keydown_ms, keyup_ms, kind="key"):
    return {
        "index": index, "kind": kind, "char": char,
        "keydown_ms": keydown_ms, "keyup_ms": keyup_ms,
        "dwell_ms": keyup_ms - keydown_ms,
        "iki_ms": 0, "motor_iki_ms": 0, "flight_ms": 0, "role": "text",
    }


def _typed_name(key):
    return getattr(key, "char", key)


def test_shift_wraps_the_press_only_and_does_not_bleed_into_rollover(fake_pynput):
    # The micro-repro the regression was found with: "h" goes down while "T"
    # is still held, and must be typed as "h", not "H".
    record = {"keystrokes": [_keystroke(0, "T", 0, 130), _keystroke(1, "h", 50, 150)]}
    desktop_emitter.emit_to_desktop(record, speed=1000.0, initial_delay_s=0.0)
    keyboard = fake_pynput.instances[0]
    assert keyboard.text == "Th"
    assert [(action, _typed_name(key)) for action, key in keyboard.events] == [
        ("press", "shift"), ("press", "t"), ("release", "shift"),
        ("press", "h"), ("release", "t"), ("release", "h"),
    ]


@pytest.mark.parametrize(
    "text,seed",
    [
        ("The Quick Brown Fox jumps over the lazy dog.", 3),
        # Seeds picked to exercise shifted-key rollover after timing calibration.
        ("He laughed. She cried. Then They left.", 1),
        ("A Big Cat sat There. Wow!", 2),
    ],
)
def test_real_records_reproduce_their_target_text(fake_pynput, text, seed):
    record = pipeline.generate(text=text, seed=seed)
    keystrokes = record["keystrokes"]
    # The fixture cases only guard the bleed if a shifted keystroke's keyup
    # genuinely slides past the next keystroke's keydown; assert that holds
    # so a timing-model change cannot silently turn these into no-ops.
    assert any(
        following["keydown_ms"] < current["keyup_ms"]
        for current, following in pairwise(keystrokes)
        if desktop_emitter.describe_keystroke(current).shift
    )
    desktop_emitter.emit_to_desktop(record, speed=1000.0, initial_delay_s=0.0)
    keyboard = fake_pynput.instances[0]
    assert keyboard.text == record["target_text"]


def test_shift_presses_and_releases_stay_balanced(fake_pynput):
    record = pipeline.generate(text="She Typed CAPS! And (Maybe) More? Yes.", seed=8)
    desktop_emitter.emit_to_desktop(record, speed=1000.0, initial_delay_s=0.0)
    keyboard = fake_pynput.instances[0]
    presses = sum(
        1 for action, key in keyboard.events
        if action == "press" and key == _FakeKey.shift
    )
    releases = sum(
        1 for action, key in keyboard.events
        if action == "release" and key == _FakeKey.shift
    )
    assert presses == releases > 0
    assert keyboard.shift_level == 0


def test_repeat_releases_the_physical_key_before_pressing_its_shifted_form(fake_pynput):
    record = {"keystrokes": [
        _keystroke(0, "a", 0, 200), _keystroke(1, "A", 50, 100),
    ]}
    desktop_emitter.emit_to_desktop(record, speed=1000, initial_delay_s=0)
    keyboard = fake_pynput.instances[0]
    assert [(action, _typed_name(key)) for action, key in keyboard.events] == [
        ("press", "a"), ("release", "a"), ("press", "shift"),
        ("press", "a"), ("release", "a"), ("release", "shift"),
    ]
    assert keyboard.text == "aA"


def test_failed_listener_startup_does_not_wait_forever(fake_pynput, monkeypatch):
    class DeadListener(_FakeListener):
        _ready = False

        def wait(self):
            pytest.fail("listener failed before signalling readiness")

        def is_alive(self):
            return False

    monkeypatch.setattr(sys.modules["pynput.keyboard"], "Listener", DeadListener)
    monkeypatch.setattr(desktop_emitter, "_foreground_window", lambda: 123)
    monkeypatch.setattr(desktop_emitter, "_window_belongs_to_current_process", lambda _: False)
    messages = []
    desktop_emitter.emit_to_desktop(
        {"keystrokes": [_keystroke(0, "a", 0, 10)]},
        initial_delay_s=0, on_status=messages.append,
    )
    assert any("listener did not start" in msg for msg in messages)


def test_countdown_ctrl_c_cleans_up_without_dispatching(fake_pynput, monkeypatch):
    def interrupt(_delay):
        raise KeyboardInterrupt()

    monkeypatch.setattr(desktop_emitter.time, "sleep", interrupt)
    result = desktop_emitter.emit_to_desktop({"keystrokes": [_keystroke(0, "a", 0, 100)]})
    assert result["aborted"] is True
    assert fake_pynput.instances[0].events == []


def test_shift_release_failure_is_retried_during_cleanup(fake_pynput, monkeypatch):
    original_release = fake_pynput.release
    failed = False

    def release(self, key):
        nonlocal failed
        if key == _FakeKey.shift and not failed:
            failed = True
            raise RuntimeError("Shift release failed")
        original_release(self, key)

    monkeypatch.setattr(fake_pynput, "release", release)
    with pytest.raises(RuntimeError, match="Shift release failed"):
        desktop_emitter.emit_to_desktop(
            {"keystrokes": [_keystroke(0, "A", 0, 100)]}, initial_delay_s=0,
        )
    keyboard = fake_pynput.instances[0]
    assert keyboard.shift_level == 0
    assert ("release", "a") in [(action, _typed_name(key)) for action, key in keyboard.events]


def test_nasa_and_shifted_symbols_use_continuous_shift_hold(fake_pynput):
    record = {
        "metadata": {"profile": "average", "seed": 1},
        "keystrokes": [
            _keystroke(0, "N", 0, 80),
            _keystroke(1, "A", 120, 200),
            _keystroke(2, "S", 240, 320),
            _keystroke(3, "A", 360, 440),
            _keystroke(4, " ", 500, 560),
            _keystroke(5, "?", 640, 720),
            _keystroke(6, "!", 760, 840),
        ],
    }
    res = desktop_emitter.emit_to_desktop(record, speed=1000.0, initial_delay_s=0.0)
    keyboard = fake_pynput.instances[0]
    assert keyboard.text == "NASA ?!"
    assert res["emitter"] == "desktop"
    assert res["keystrokes"] == 7
    assert res["dispatched"] == 14
    assert res["aborted"] is False
    shift_presses = sum(1 for a, k in keyboard.events if a == "press" and k == _FakeKey.shift)
    shift_releases = sum(1 for a, k in keyboard.events if a == "release" and k == _FakeKey.shift)
    # One continuous Shift hold for "NASA", one for "?!", broken by space.
    assert shift_presses == 2
    assert shift_releases == 2
    assert keyboard.shift_level == 0


def test_the_rollover_releases_shift_early_and_preserves_case(fake_pynput):
    record = {
        "metadata": {"profile": "fast", "seed": 7},
        "keystrokes": [
            _keystroke(0, "T", 0, 140),
            _keystroke(1, "h", 60, 160),
            _keystroke(2, "e", 130, 220),
        ],
    }
    res = desktop_emitter.emit_to_desktop(record, speed=1000.0, initial_delay_s=0.0)
    keyboard = fake_pynput.instances[0]
    assert keyboard.text == "The"
    assert res["dispatched"] == 6
    assert keyboard.shift_level == 0


def test_shift_l_and_shift_r_are_used_when_exposed_by_pynput(monkeypatch):
    class _DualShiftKey(_FakeKey):
        shift_l = "shift_l"
        shift_r = "shift_r"

    class _DualShiftController(_PhysicalKeyboard):
        def press(self, key):
            self.events.append(("press", key))
            if key in (_DualShiftKey.shift, _DualShiftKey.shift_l, _DualShiftKey.shift_r):
                self.shift_level += 1
                return
            char = _NAMED_OUTPUT.get(key, getattr(key, "char", key))
            if self.shift_level and key not in _NAMED_OUTPUT:
                char = desktop_emitter.SHIFT_PAIRS.get(char, char.upper())
            self.text += char

        def release(self, key):
            self.events.append(("release", key))
            if key in (_DualShiftKey.shift, _DualShiftKey.shift_l, _DualShiftKey.shift_r):
                self.shift_level -= 1

    keyboard_mod = types.ModuleType("pynput.keyboard")
    keyboard_mod.Key = _DualShiftKey
    keyboard_mod.KeyCode = _FakeKeyCode
    keyboard_mod.Controller = _DualShiftController
    keyboard_mod.Listener = _FakeListener
    pynput_mod = types.ModuleType("pynput")
    pynput_mod.keyboard = keyboard_mod
    monkeypatch.setitem(sys.modules, "pynput", pynput_mod)
    monkeypatch.setitem(sys.modules, "pynput.keyboard", keyboard_mod)
    _DualShiftController.instances.clear()

    # Expert profile prefers opposite-hand Shift across left/right capitals.
    record = {
        "metadata": {"profile": "expert", "seed": 2},
        "keystrokes": [
            _keystroke(0, "P", 0, 60),
            _keystroke(1, " ", 120, 160),
            _keystroke(2, "A", 220, 280),
            _keystroke(3, " ", 340, 380),
            _keystroke(4, "S", 440, 500),
            _keystroke(5, " ", 560, 600),
            _keystroke(6, "D", 660, 720),
        ],
    }
    desktop_emitter.emit_to_desktop(record, speed=1000.0, initial_delay_s=0.0)
    kb = _DualShiftController.instances[0]
    assert kb.text == "P A S D"
    used_shifts = {k for a, k in kb.events if a == "press" and k in ("shift_l", "shift_r")}
    assert "shift_l" in used_shifts
    assert "shift_r" in used_shifts
    assert kb.shift_level == 0


def test_desktop_return_dict_includes_emitter_and_keystrokes_on_empty_and_precancel(fake_pynput):
    empty = desktop_emitter.emit_to_desktop({"keystrokes": []}, initial_delay_s=0.0)
    assert empty["emitter"] == "desktop"
    assert empty["keystrokes"] == 0
    assert empty["aborted"] is False

    rec = {"keystrokes": [_keystroke(0, "a", 0, 50)]}
    cancelled = desktop_emitter.emit_to_desktop(rec, initial_delay_s=0.0, should_abort=lambda: True)
    assert cancelled["emitter"] == "desktop"
    assert cancelled["keystrokes"] == 1
    assert cancelled["aborted"] is True


def test_desktop_abort_reasons_focus_changed_self_window_no_target_and_esc(
    fake_pynput, monkeypatch
):
    rec = {
        "metadata": {"profile": "average", "seed": 1},
        "keystrokes": [
            _keystroke(0, "A", 0, 80),
            _keystroke(1, "b", 120, 200),
            _keystroke(2, "c", 240, 320),
        ],
    }

    # 1. focus_changed mid-replay (zero poll interval so speed=1000.0 polls immediately)
    fg = [111]
    monkeypatch.setattr(desktop_emitter, "_FOCUS_POLL_INTERVAL_S", 0.0)
    monkeypatch.setattr(desktop_emitter, "_foreground_window", lambda: fg[0])
    monkeypatch.setattr(desktop_emitter, "_window_belongs_to_current_process", lambda _h: False)
    orig_press = fake_pynput.press

    def lose_focus_on_a(self, key):
        orig_press(self, key)
        if _typed_name(key) == "a":
            fg[0] = 222

    monkeypatch.setattr(fake_pynput, "press", lose_focus_on_a)
    res_focus = desktop_emitter.emit_to_desktop(rec, speed=1000.0, initial_delay_s=0.0)
    assert res_focus["aborted"] is True
    assert res_focus["reason"] == "focus_changed"
    assert res_focus["emitter"] == "desktop"
    assert fake_pynput.instances[-1].shift_level == 0
    monkeypatch.setattr(fake_pynput, "press", orig_press)

    # 2. self_window abort
    monkeypatch.setattr(desktop_emitter, "_foreground_window", lambda: 999)
    monkeypatch.setattr(desktop_emitter, "_window_belongs_to_current_process", lambda h: h == 999)
    res_self = desktop_emitter.emit_to_desktop(rec, speed=1000.0, initial_delay_s=0.0)
    assert res_self["aborted"] is True
    assert res_self["reason"] == "self_window"
    assert res_self["dispatched"] == 0

    # 3. no_target_window on win32
    monkeypatch.setattr(desktop_emitter.sys, "platform", "win32")
    monkeypatch.setattr(desktop_emitter, "_foreground_window", lambda: None)
    res_none = desktop_emitter.emit_to_desktop(rec, speed=1000.0, initial_delay_s=0.0)
    assert res_none["aborted"] is True
    assert res_none["reason"] == "no_target_window"
    assert res_none["dispatched"] == 0

    # 4. Esc pressed mid-run via listener callback releases held keys and shift
    monkeypatch.setattr(desktop_emitter.sys, "platform", "linux")
    monkeypatch.setattr(desktop_emitter, "_foreground_window", lambda: 111)
    monkeypatch.setattr(desktop_emitter, "_window_belongs_to_current_process", lambda _h: False)
    active_listener = []

    class _CapturingListener(_FakeListener):
        def __init__(self, on_press=None):
            super().__init__(on_press=on_press)
            active_listener.append(self)

    monkeypatch.setattr(sys.modules["pynput.keyboard"], "Listener", _CapturingListener)

    def press_esc_after_a(self, key):
        orig_press(self, key)
        if _typed_name(key) == "a":
            active_listener[-1].on_press(_FakeKey.esc)

    monkeypatch.setattr(fake_pynput, "press", press_esc_after_a)
    res_esc = desktop_emitter.emit_to_desktop(rec, speed=1000.0, initial_delay_s=0.0)
    assert res_esc["aborted"] is True
    assert "reason" not in res_esc
    assert fake_pynput.instances[-1].shift_level == 0


def test_windows_caps_lock_warning_and_modifier_wait(fake_pynput, monkeypatch):
    monkeypatch.setattr(desktop_emitter.sys, "platform", "win32")
    monkeypatch.setattr(desktop_emitter, "_foreground_window", lambda: 4242)
    monkeypatch.setattr(desktop_emitter, "_window_belongs_to_current_process", lambda _h: False)

    mod_polls = [True, True, False]

    class _FakeUser32:
        def GetKeyState(self, vk):
            return 1 if vk == 0x14 else 0

        def GetAsyncKeyState(self, vk):
            if vk == 0x11 and mod_polls:
                return 0x8000 if mod_polls.pop(0) else 0
            return 0

    monkeypatch.setattr(desktop_emitter, "_get_win32_user32", lambda: _FakeUser32())
    monkeypatch.setattr(desktop_emitter.time, "sleep", lambda _s: None)

    statuses = []
    rec = {"keystrokes": [_keystroke(0, "a", 0, 20)]}
    res = desktop_emitter.emit_to_desktop(
        rec, speed=1000.0, initial_delay_s=0.0, on_status=statuses.append
    )
    assert res["aborted"] is False
    assert any("Caps Lock" in msg for msg in statuses)
    assert any("modifier" in msg.lower() for msg in statuses)
    assert mod_polls == []


def test_macos_foreground_prefers_quartz_with_autorelease_pool_and_falls_back(monkeypatch):
    pool_entries = []

    class _Pool:
        def __enter__(self):
            pool_entries.append("enter")

        def __exit__(self, *args):
            pool_entries.append("exit")

    objc_mod = types.SimpleNamespace(autorelease_pool=lambda: _Pool())
    active_window = [
        {"kCGWindowLayer": 25, "kCGWindowOwnerPID": 99, "kCGWindowNumber": 1},
        {"kCGWindowLayer": 0, "kCGWindowAlpha": 0.0, "kCGWindowOwnerPID": 88, "kCGWindowNumber": 2},
        # Zero-area helper windows must be ignored.
        {
            "kCGWindowLayer": 0,
            "kCGWindowAlpha": 1.0,
            "kCGWindowOwnerPID": 77,
            "kCGWindowNumber": 3,
            "kCGWindowBounds": {"X": 0, "Y": 0, "Width": 0, "Height": 200},
        },
        {
            "kCGWindowLayer": 0,
            "kCGWindowAlpha": 1.0,
            "kCGWindowOwnerPID": 76,
            "kCGWindowNumber": 4,
            "kCGWindowBounds": {"X": 0, "Y": 0, "Width": 400, "Height": 0},
        },
        {
            "kCGWindowLayer": 0,
            "kCGWindowAlpha": 1.0,
            "kCGWindowOwnerPID": 7777,
            "kCGWindowNumber": 101,
            "kCGWindowBounds": {"X": 0, "Y": 0, "Width": 1200, "Height": 800},
        },
    ]
    quartz_mod = types.SimpleNamespace(
        kCGWindowListOptionOnScreenOnly=1,
        kCGWindowListExcludeDesktopElements=2,
        kCGNullWindowID=0,
        CGWindowListCopyWindowInfo=lambda _opts, _wid: active_window,
    )
    monkeypatch.setattr(desktop_emitter.sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "objc", objc_mod)
    monkeypatch.setitem(sys.modules, "Quartz", quartz_mod)
    first_win = desktop_emitter._foreground_window()
    assert first_win == (7777, 101)
    assert pool_entries == ["enter", "exit"]

    # Switching to a second window of the SAME application (same PID, new window number)
    # produces a distinct foreground identifier so focus loss is detected.
    active_window[-1] = {
        "kCGWindowLayer": 0,
        "kCGWindowAlpha": 1.0,
        "kCGWindowOwnerPID": 7777,
        "kCGWindowNumber": 202,
        "kCGWindowBounds": {"X": 50, "Y": 50, "Width": 1200, "Height": 800},
    }
    second_win = desktop_emitter._foreground_window()
    assert second_win == (7777, 202)
    assert second_win != first_win

    # Fallback to AppKit when Quartz is unavailable.
    monkeypatch.setitem(sys.modules, "Quartz", None)
    fake_app = types.SimpleNamespace(processIdentifier=lambda: 5555)
    fake_ws = types.SimpleNamespace(
        sharedWorkspace=lambda: types.SimpleNamespace(frontmostApplication=lambda: fake_app)
    )
    monkeypatch.setitem(sys.modules, "AppKit", types.SimpleNamespace(NSWorkspace=fake_ws))
    assert desktop_emitter._foreground_window() == (5555, None)
    assert pool_entries == ["enter", "exit", "enter", "exit", "enter", "exit"]


def test_linux_wayland_emits_actionable_warning(fake_pynput, monkeypatch):
    monkeypatch.setattr(desktop_emitter.sys, "platform", "linux")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setattr(desktop_emitter, "_foreground_window", lambda: None)

    statuses = []
    rec = {"keystrokes": [_keystroke(0, "a", 0, 20)]}
    res = desktop_emitter.emit_to_desktop(
        rec, speed=1000.0, initial_delay_s=0.0, on_status=statuses.append
    )
    assert res["aborted"] is False
    assert any("Wayland" in msg and "WAYLAND_DISPLAY" in msg for msg in statuses)


def test_win32_user32_loads_with_system32_winmode_flag(monkeypatch):
    import ctypes

    loads = []

    class _FakeFn:
        argtypes = None
        restype = None

    class _FakeUser32:
        def __init__(self, name, *, use_last_error=False, winmode=None):
            loads.append((name, use_last_error, winmode))
            self.GetForegroundWindow = _FakeFn()
            self.GetWindowThreadProcessId = _FakeFn()
            self.GetKeyState = _FakeFn()
            self.GetAsyncKeyState = _FakeFn()

    monkeypatch.setattr(desktop_emitter, "_WIN32_USER32", None)
    monkeypatch.setattr(ctypes, "WinDLL", _FakeUser32, raising=False)
    monkeypatch.setattr(
        ctypes,
        "wintypes",
        types.SimpleNamespace(HWND=ctypes.c_void_p, DWORD=ctypes.c_uint32, SHORT=ctypes.c_short),
        raising=False,
    )

    handle = desktop_emitter._get_win32_user32()
    assert isinstance(handle, _FakeUser32)
    assert loads == [("user32", True, 0x00000800)]


def test_win32_null_hwnd_zero_aborts_as_no_target_window(fake_pynput, monkeypatch):
    monkeypatch.setattr(desktop_emitter.sys, "platform", "win32")
    monkeypatch.setattr(desktop_emitter, "_foreground_window", lambda: 0)
    assert desktop_emitter._window_belongs_to_current_process(0) is False

    rec = {"keystrokes": [_keystroke(0, "a", 0, 20)]}
    res = desktop_emitter.emit_to_desktop(rec, speed=1000.0, initial_delay_s=0.0)
    assert res["aborted"] is True
    assert res["reason"] == "no_target_window"
    assert res["dispatched"] == 0


# --- Audit 2: Pre-press cleanup, modifier abort, focus throttling, astral ----


def test_keyboard_interrupt_during_press_still_releases_key_shift_and_stops_listener(
    fake_pynput, monkeypatch
):
    orig_press = fake_pynput.press
    stopped = []

    class _TrackingListener(_FakeListener):
        def stop(self):
            super().stop()
            stopped.append(True)

    monkeypatch.setattr(sys.modules["pynput.keyboard"], "Listener", _TrackingListener)

    def interrupt_on_a(self, key):
        orig_press(self, key)
        if _typed_name(key) == "a":
            raise KeyboardInterrupt()

    monkeypatch.setattr(fake_pynput, "press", interrupt_on_a)
    rec = {"keystrokes": [_keystroke(0, "A", 0, 80)]}
    res = desktop_emitter.emit_to_desktop(rec, speed=1000.0, initial_delay_s=0.0)
    assert res["aborted"] is True
    kb = fake_pynput.instances[-1]
    assert kb.shift_level == 0
    assert ("release", "a") in [(a, _typed_name(k)) for a, k in kb.events]
    assert ("release", "shift") in [(a, _typed_name(k)) for a, k in kb.events]
    assert stopped == [True]

    # Even KeyboardInterrupt inside listener.start() cleans up the listener.
    stopped.clear()

    class _InterruptStartListener(_FakeListener):
        def start(self):
            raise KeyboardInterrupt()

        def stop(self):
            stopped.append(True)

    monkeypatch.setattr(sys.modules["pynput.keyboard"], "Listener", _InterruptStartListener)
    res2 = desktop_emitter.emit_to_desktop(rec, speed=1000.0, initial_delay_s=0.0)
    assert res2["aborted"] is True
    assert stopped == [True]


def test_windows_persistent_held_modifier_aborts_with_modifiers_held(fake_pynput, monkeypatch):
    monkeypatch.setattr(desktop_emitter.sys, "platform", "win32")
    monkeypatch.setattr(desktop_emitter, "_foreground_window", lambda: 4242)
    monkeypatch.setattr(desktop_emitter, "_window_belongs_to_current_process", lambda _h: False)

    class _AlwaysCtrlDown:
        def GetKeyState(self, _vk):
            return 0

        def GetAsyncKeyState(self, vk):
            return 0x8000 if vk == 0x11 else 0

    clock = [100.0]
    monkeypatch.setattr(desktop_emitter, "_get_win32_user32", lambda: _AlwaysCtrlDown())
    monkeypatch.setattr(desktop_emitter.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(
        desktop_emitter.time,
        "sleep",
        lambda dt: clock.__setitem__(0, clock[0] + max(dt, 0.5)),
    )

    statuses = []
    rec = {"keystrokes": [_keystroke(0, "a", 0, 20)]}
    res = desktop_emitter.emit_to_desktop(
        rec, speed=1000.0, initial_delay_s=0.0, on_status=statuses.append
    )
    assert res["aborted"] is True
    assert res["reason"] == "modifiers_held"
    assert res["dispatched"] == 0
    assert fake_pynput.instances[-1].events == []
    assert any("modifier keys" in m.lower() and "remained held" in m.lower() for m in statuses)


def test_desktop_emitter_rejects_astral_unicode_before_timeline_or_pynput(monkeypatch):
    timeline_called = []
    monkeypatch.setattr(
        desktop_emitter,
        "iter_execution_timeline",
        lambda *a, **kw: timeline_called.append(True),
    )
    monkeypatch.setitem(sys.modules, "pynput", None)

    rec = {"keystrokes": [_keystroke(0, "🙂", 0, 50)]}
    with pytest.raises(ValueError, match="astral Unicode"):
        desktop_emitter.emit_to_desktop(rec, initial_delay_s=0.0)
    assert timeline_called == []


def test_desktop_checks_each_keydown_and_throttles_idle_focus_polling(
    fake_pynput, monkeypatch
):
    polls = []
    clock = [10.0]

    monkeypatch.setattr(desktop_emitter.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(
        desktop_emitter.time,
        "sleep",
        lambda dt: clock.__setitem__(0, clock[0] + dt),
    )
    monkeypatch.setattr(
        desktop_emitter,
        "_foreground_window",
        lambda: (polls.append(clock[0]) or (9000, 1)),
    )
    monkeypatch.setattr(desktop_emitter, "_window_belongs_to_current_process", lambda _h: False)

    # 4 rapid keystrokes (5ms apart -> 20ms total < 25ms poll interval), then a 40ms pause.
    rec = {
        "metadata": {"profile": "average", "seed": 1},
        "keystrokes": [
            _keystroke(0, "a", 0, 5),
            _keystroke(1, "b", 6, 10),
            _keystroke(2, "c", 11, 15),
            _keystroke(3, "d", 16, 20),
            _keystroke(4, "e", 65, 70),
        ],
    }
    import typepyyy.emit_common as emit_common

    monkeypatch.setattr(emit_common.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(
        emit_common.time,
        "sleep",
        lambda dt: clock.__setitem__(0, clock[0] + dt),
    )
    res = desktop_emitter.emit_to_desktop(rec, speed=1.0, initial_delay_s=0.0)
    assert res["aborted"] is False
    assert res["dispatched"] == 10
    # Initial target + preflight + five keydowns + idle checks during the gap.
    assert len(polls) <= 9
    for offset in (0, 6, 11, 16, 65):
        assert any(t == pytest.approx(10.0 + offset / 1000, abs=1e-6) for t in polls)
    # Focus WAS checked at or after the post-pause keydown (~10.065).
    assert any(t >= 10.064 for t in polls)


def test_window_belongs_to_current_process_detects_win32_console_and_posix_parent(monkeypatch):
    import ctypes

    # Windows: GetConsoleWindow() matches foreground HWND even when PID differs (conhost.exe).
    monkeypatch.setattr(desktop_emitter.sys, "platform", "win32")

    class _FakeUser32:
        def GetWindowThreadProcessId(self, _hwnd, pid_ptr):
            pid_ptr._obj.value = 999999  # Different PID (e.g. conhost.exe)
            return 1

    class _FakeKernel32:
        def GetConsoleWindow(self):
            return 0xCAFE

    monkeypatch.setattr(desktop_emitter, "_get_win32_user32", lambda: _FakeUser32())
    monkeypatch.setattr(desktop_emitter, "_get_win32_kernel32", lambda: _FakeKernel32())
    monkeypatch.setattr(
        ctypes,
        "wintypes",
        types.SimpleNamespace(DWORD=ctypes.c_uint32, HWND=ctypes.c_void_p),
        raising=False,
    )
    assert desktop_emitter._window_belongs_to_current_process(0xCAFE) is True
    assert desktop_emitter._window_belongs_to_current_process(0xBEEF) is False

    # macOS: catches own PID and parent process PID (terminal), ignores PID 1 & others.
    monkeypatch.setattr(desktop_emitter.sys, "platform", "darwin")
    monkeypatch.setattr(desktop_emitter.os, "getpid", lambda: 5000)
    monkeypatch.setattr(desktop_emitter.os, "getppid", lambda: 4000)
    assert desktop_emitter._window_belongs_to_current_process((5000, 1)) is True
    assert desktop_emitter._window_belongs_to_current_process((4000, 2)) is True
    assert desktop_emitter._window_belongs_to_current_process(4000) is True
    assert desktop_emitter._window_belongs_to_current_process((9999, 3)) is False
    monkeypatch.setattr(desktop_emitter.os, "getppid", lambda: 1)
    assert desktop_emitter._window_belongs_to_current_process((1, 5)) is False

    # Linux: X11 XIDs are unrelated to PIDs, so Darwin PID/PPID matching must NOT fire.
    monkeypatch.setattr(desktop_emitter.sys, "platform", "linux")
    monkeypatch.setattr(desktop_emitter.os, "getpid", lambda: 5000)
    monkeypatch.setattr(desktop_emitter.os, "getppid", lambda: 4000)
    assert desktop_emitter._window_belongs_to_current_process(5000) is False
    assert desktop_emitter._window_belongs_to_current_process(4000) is False
    assert desktop_emitter._window_belongs_to_current_process((5000, 1)) is False


def test_desktop_post_pause_shifted_key_with_short_lead_forces_focus_check_before_shift(
    fake_pynput, monkeypatch
):
    import typepyyy.emit_common as emit_common

    # Construct an explicit post-pause shifted keystroke with a 15ms Shift lead
    # (< 25ms _FOCUS_POLL_INTERVAL_S). Focus changes right before Shift down
    # (within < 25ms of the previous abort poll) so ONLY a forced focus check on
    # Shift down can prevent Shift and 'A' from leaking into the new window!
    clock = [10.0]
    fg = [(9000, 1)]

    def fake_sleep(dt):
        clock[0] += dt
        # Switch focus once clock approaches Shift down (10.085), well within
        # 25ms of the prior 10.070 poll!
        if clock[0] >= 10.080:
            fg[0] = (9000, 2)

    monkeypatch.setattr(desktop_emitter.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(desktop_emitter.time, "sleep", fake_sleep)
    monkeypatch.setattr(emit_common.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(emit_common.time, "sleep", fake_sleep)
    monkeypatch.setattr(desktop_emitter, "_foreground_window", lambda: fg[0])
    monkeypatch.setattr(desktop_emitter, "_window_belongs_to_current_process", lambda _h: False)

    ks_a = _keystroke(0, "a", 0, 10)
    ks_cap = _keystroke(1, "A", 100, 140)
    shift_mod = {"kind": "modifier", "modifier": "shift", "side": "left"}
    custom_events = [
        (0.000, "down", ks_a),
        (0.010, "up", ks_a),
        (0.085, "down", shift_mod),  # 75ms pause (>= 25ms), 15ms Shift lead (< 25ms)
        (0.100, "down", ks_cap),
        (0.140, "up", ks_cap),
        (0.155, "up", shift_mod),
    ]
    monkeypatch.setattr(
        desktop_emitter,
        "iter_execution_timeline",
        lambda *_a, **_kw: iter(custom_events),
    )

    rec = {"keystrokes": [ks_a, ks_cap]}
    res = desktop_emitter.emit_to_desktop(rec, speed=1.0, initial_delay_s=0.0)
    kb = fake_pynput.instances[-1]
    assert res["aborted"] is True
    assert res["reason"] == "focus_changed"
    assert kb.text == "a"
    assert ("press", "shift") not in [(a, _typed_name(k)) for a, k in kb.events]
    assert kb.shift_level == 0


@pytest.mark.parametrize("profile", ["novice", "slow", "average", "fast", "expert"])
def test_cross_profile_rich_typo_pipeline_reconstructs_exact_text_on_desktop(
    fake_pynput, profile
):
    sample = (
        "NASA's 2026 Mission: \"Check-in #42\"! Wait... does (A+B) == 100%? "
        "Yes, it does!\nSecond line\twith tabs & punctuation."
    )
    rec = pipeline.generate(
        text=sample,
        profile=profile,
        seed=17,
        typo_model="rich",
        typo_rate=0.06,
        r_burst_probability=0.35,
    )
    res = desktop_emitter.emit_to_desktop(
        rec, speed=10_000.0, max_gap_s=0.0, initial_delay_s=0.0
    )
    kb = fake_pynput.instances[-1]
    assert res["aborted"] is False
    assert res["dispatched"] == 2 * len(rec["keystrokes"])
    assert kb.text == sample
    assert kb.shift_level == 0


def test_focus_switch_between_shift_and_letter_never_types_in_new_window(fake_pynput, monkeypatch):
    original_press = fake_pynput.press
    foreground = [111]

    def change_window(self, key):
        original_press(self, key)
        if key == _FakeKey.shift:
            foreground[0] = 222

    monkeypatch.setattr(fake_pynput, "press", change_window)
    monkeypatch.setattr(desktop_emitter, "_foreground_window", lambda: foreground[0])
    monkeypatch.setattr(desktop_emitter, "_window_belongs_to_current_process", lambda _: False)
    record = {"keystrokes": [_keystroke(0, "A", 0, 80)]}
    result = desktop_emitter.emit_to_desktop(record, speed=1000, initial_delay_s=0)
    assert result["aborted"] and result["reason"] == "focus_changed"
    kb = fake_pynput.instances[-1]
    assert kb.text == "" and kb.shift_level == 0


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 pynput resolution")
def test_windows_chord_uses_same_key_code_for_down_and_up(monkeypatch):
    # Exercise the installed controller's modifier handling without OS input.
    keyboard = pytest.importorskip("pynput.keyboard")
    keys = []
    monkeypatch.setattr(keyboard, "Listener", _FakeListener)
    monkeypatch.setattr(
        keyboard.Controller, "_handle", lambda self, key, down: keys.append((key, down))
    )
    monkeypatch.setattr(desktop_emitter, "_foreground_window", lambda: 123)
    monkeypatch.setattr(desktop_emitter, "_window_belongs_to_current_process", lambda _: False)
    monkeypatch.setattr(desktop_emitter, "_win32_any_modifier_down", lambda *_: False)
    record = {"keystrokes": [_keystroke(0, "T", 0, 130), _keystroke(1, "h", 50, 150)]}
    desktop_emitter.emit_to_desktop(record, speed=1000, initial_delay_s=0)
    assert [(k.char, down) for k, down in keys if k.char] == [
        ("t", True), ("h", True), ("t", False), ("h", False)
    ]


@pytest.mark.parametrize("modifier", [0x11, 0x12, 0x5B, 0x5C])
def test_modifier_between_shift_and_letter_stops_shortcut(fake_pynput, monkeypatch, modifier):
    monkeypatch.setattr(desktop_emitter.sys, "platform", "win32")
    monkeypatch.setattr(desktop_emitter, "_foreground_window", lambda: 123)
    monkeypatch.setattr(desktop_emitter, "_window_belongs_to_current_process", lambda _: False)
    user32 = types.SimpleNamespace(
        GetKeyState=lambda _: 0,
        GetAsyncKeyState=lambda vk: (
            0x8000 if fake_pynput.instances[-1].shift_level and vk == modifier else 0
        ),
    )
    monkeypatch.setattr(desktop_emitter, "_get_win32_user32", lambda: user32)
    result = desktop_emitter.emit_to_desktop(
        {"keystrokes": [_keystroke(0, "A", 0, 110)]}, initial_delay_s=0, speed=1000,
    )
    assert result["aborted"] and result["reason"] == "shortcut_modifier"
    assert result["dispatched"] == 0
    keyboard = fake_pynput.instances[-1]
    assert keyboard.text == "" and keyboard.shift_level == 0
