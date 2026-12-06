"""Tests for the emitters' pure keystroke -> key mappings.

Both emitters keep their character-to-key mapping as module-level functions
with no playwright/pynput imports, so the mapping is testable on a machine
with neither installed. These tests pin the details the v2 emitter rewrite
was built to get right: Backspace is a bare key event with no text payload
(and vk 8 so Chrome registers it), a shifted character wraps its key in a
Shift down/Shift up pair that restores the prior state, and Enter/space carry
complete code and virtual-key fields. If an emitter module is not on disk the
whole module skips.
"""

import pytest

pytest.importorskip("typepyyy.emit_common")
docs = pytest.importorskip("typepyyy.docs_emitter")
desktop = pytest.importorskip("typepyyy.desktop_emitter")


def _keystroke(kind="key", char="a", index=0):
    """A keystroke dict in the v2 record schema."""
    return {
        "index": index,
        "kind": kind,
        "char": char,
        "keydown_ms": 0,
        "keyup_ms": 80,
        "dwell_ms": 80,
        "iki_ms": 0,
        "motor_iki_ms": 0,
        "flight_ms": 0,
        "role": "text",
    }


# --- docs_emitter: CDP key payloads ------------------------------------------


def test_docs_backspace_is_a_bare_key_event_with_no_text():
    ks = _keystroke(kind="backspace", char=None)
    for event, expected_type in (("down", "rawKeyDown"), ("up", "keyUp")):
        payloads = docs.payloads_for(ks, event)
        # No char event, and no text field anywhere: Backspace is not text.
        assert [p["type"] for p in payloads] == [expected_type]
        assert payloads[0]["code"] == "Backspace"
        assert payloads[0]["windowsVirtualKeyCode"] == 8
        assert payloads[0]["nativeVirtualKeyCode"] == 8
        assert "text" not in payloads[0]


def test_docs_uppercase_wraps_the_key_in_a_shift_press_and_release():
    ks = _keystroke(char="A")
    down = docs.payloads_for(ks, "down")
    up = docs.payloads_for(ks, "up")

    # Shift goes down first and comes up last, so it is never left held.
    assert [(p["type"], p["code"]) for p in down] == [
        ("rawKeyDown", "ShiftLeft"),
        ("rawKeyDown", "KeyA"),
        ("char", "KeyA"),
    ]
    assert [(p["type"], p["code"]) for p in up] == [
        ("keyUp", "KeyA"),
        ("keyUp", "ShiftLeft"),
    ]
    assert down[0]["windowsVirtualKeyCode"] == 16  # Shift
    assert down[0]["nativeVirtualKeyCode"] == 160  # VK_LSHIFT

    # The key itself is KeyA / vk 65, and the char event carries text & unmodifiedText.
    key_down = down[1]
    assert key_down["windowsVirtualKeyCode"] == 65
    assert key_down["nativeVirtualKeyCode"] == 65
    assert down[2]["text"] == "A"
    assert down[2]["unmodifiedText"] == "A"

    # Every payload sent while the character is typed carries the Shift
    # modifier bit (Alt=1, Ctrl=2, Meta=4, Shift=8) except the Shift key's own.
    assert all(p.get("modifiers", 0) & 8 for p in down[1:])


def test_docs_enter_maps_to_code_enter_vk_13():
    down = docs.payloads_for(_keystroke(char="\n"), "down")
    raw, char = down  # rawKeyDown, then a char event carrying "\r"
    assert raw["type"] == "rawKeyDown"
    assert raw["code"] == "Enter"
    assert raw["windowsVirtualKeyCode"] == 13
    assert raw["nativeVirtualKeyCode"] == 13
    assert char["type"] == "char"
    assert char["text"] == "\r"


def test_docs_space_maps_to_code_space_vk_32():
    down = docs.payloads_for(_keystroke(char=" "), "down")
    raw, char = down
    assert raw["type"] == "rawKeyDown"
    assert raw["code"] == "Space"
    assert raw["windowsVirtualKeyCode"] == 32
    assert raw["nativeVirtualKeyCode"] == 32
    assert char["type"] == "char"
    assert char["text"] == " "


# --- desktop_emitter: KeySpec mapping ----------------------------------------


def test_desktop_backspace_maps_to_the_backspace_key():
    spec = desktop.describe_keystroke(_keystroke(kind="backspace", char=None))
    assert spec.name == "backspace"
    assert spec.char is None
    assert spec.shift is False


def test_desktop_uppercase_holds_shift_on_the_base_key():
    # The emitter presses Shift just before the key and releases it right
    # after (desktop_emitter's dispatch), which the KeySpec records.
    assert desktop.describe_keystroke(_keystroke(char="A")) == desktop.KeySpec(
        char="a", shift=True
    )
    # A shifted symbol likewise names the unshifted keycap.
    assert desktop.describe_character("!") == desktop.KeySpec(
        char="1", shift=True
    )


def test_desktop_enter_and_space_are_named_keys():
    assert desktop.describe_character("\n") == desktop.KeySpec(name="enter")
    assert desktop.describe_character(" ") == desktop.KeySpec(name="space")
    assert desktop.describe_character("\t") == desktop.KeySpec(name="tab")
    # An ordinary letter is a plain KeyCode with no modifiers.
    assert desktop.describe_character("a") == desktop.KeySpec(char="a")


# --- Expanded US-QWERTY digits, symbols, shifted symbols, Tab & Shift codes --


@pytest.mark.parametrize("digit", list("0123456789"))
def test_docs_digits_map_to_digit_codes_and_unmodified_text(digit):
    desc = docs.descriptor_for(digit)
    assert desc["code"] == f"Digit{digit}"
    assert desc["key"] == digit
    assert desc["windowsVirtualKeyCode"] == ord(digit)
    assert desc["nativeVirtualKeyCode"] == ord(digit)
    assert desc["shift"] is False
    assert desc["text"] == digit

    down = docs.payloads_for(_keystroke(char=digit), "down")
    assert [p["type"] for p in down] == ["rawKeyDown", "char"]
    assert down[0]["code"] == f"Digit{digit}"
    assert down[0].get("modifiers", 0) == 0
    assert down[1]["text"] == digit
    assert down[1]["unmodifiedText"] == digit

    up = docs.payloads_for(_keystroke(char=digit), "up")
    assert [p["type"] for p in up] == ["keyUp"]
    assert up[0]["code"] == f"Digit{digit}"
    assert up[0].get("modifiers", 0) == 0


@pytest.mark.parametrize(
    "char, expected_code, expected_vk",
    [
        ("`", "Backquote", 192),
        ("-", "Minus", 189),
        ("=", "Equal", 187),
        ("[", "BracketLeft", 219),
        ("]", "BracketRight", 221),
        ("\\", "Backslash", 220),
        (";", "Semicolon", 186),
        ("'", "Quote", 222),
        (",", "Comma", 188),
        (".", "Period", 190),
        ("/", "Slash", 191),
    ],
)
def test_docs_and_desktop_unshifted_symbols(char, expected_code, expected_vk):
    desc = docs.descriptor_for(char)
    assert desc["code"] == expected_code
    assert desc["key"] == char
    assert desc["windowsVirtualKeyCode"] == expected_vk
    assert desc["nativeVirtualKeyCode"] == expected_vk
    assert desc["shift"] is False

    down = docs.payloads_for(_keystroke(char=char), "down")
    assert [p["type"] for p in down] == ["rawKeyDown", "char"]
    assert down[0].get("modifiers", 0) == 0
    assert down[1]["text"] == char
    assert down[1]["unmodifiedText"] == char

    assert desktop.describe_character(char) == desktop.KeySpec(char=char, shift=False)


@pytest.mark.parametrize(
    "char, expected_base, expected_code, expected_vk",
    [
        ("!", "1", "Digit1", ord("1")),
        ("@", "2", "Digit2", ord("2")),
        ("#", "3", "Digit3", ord("3")),
        ("$", "4", "Digit4", ord("4")),
        ("%", "5", "Digit5", ord("5")),
        ("^", "6", "Digit6", ord("6")),
        ("&", "7", "Digit7", ord("7")),
        ("*", "8", "Digit8", ord("8")),
        ("(", "9", "Digit9", ord("9")),
        (")", "0", "Digit0", ord("0")),
        ("_", "-", "Minus", 189),
        ("+", "=", "Equal", 187),
        ("{", "[", "BracketLeft", 219),
        ("}", "]", "BracketRight", 221),
        ("|", "\\", "Backslash", 220),
        (":", ";", "Semicolon", 186),
        ('"', "'", "Quote", 222),
        ("<", ",", "Comma", 188),
        (">", ".", "Period", 190),
        ("?", "/", "Slash", 191),
        ("~", "`", "Backquote", 192),
    ],
)
def test_docs_and_desktop_shifted_symbols(char, expected_base, expected_code, expected_vk):
    desc = docs.descriptor_for(char)
    assert desc["code"] == expected_code
    assert desc["key"] == char
    assert desc["windowsVirtualKeyCode"] == expected_vk
    assert desc["nativeVirtualKeyCode"] == expected_vk
    assert desc["shift"] is True
    assert desc["text"] == char

    down = docs.payloads_for(_keystroke(char=char), "down")
    assert [(p["type"], p["code"]) for p in down] == [
        ("rawKeyDown", "ShiftLeft"),
        ("rawKeyDown", expected_code),
        ("char", expected_code),
    ]
    assert down[1]["modifiers"] == 8
    assert down[2]["modifiers"] == 8
    assert down[2]["text"] == char
    assert down[2]["unmodifiedText"] == char

    up = docs.payloads_for(_keystroke(char=char), "up")
    assert [(p["type"], p["code"]) for p in up] == [
        ("keyUp", expected_code),
        ("keyUp", "ShiftLeft"),
    ]
    assert up[0]["modifiers"] == 8

    assert desktop.describe_character(char) == desktop.KeySpec(
        char=expected_base, shift=True
    )


def test_docs_tab_maps_to_bare_tab_key_without_char_event():
    desc = docs.descriptor_for("\t")
    assert desc["code"] == "Tab"
    assert desc["key"] == "Tab"
    assert desc["windowsVirtualKeyCode"] == 9
    assert desc["nativeVirtualKeyCode"] == 9
    assert desc["shift"] is False
    assert desc["text"] is None

    down = docs.payloads_for(_keystroke(char="\t"), "down")
    assert [p["type"] for p in down] == ["rawKeyDown"]
    assert down[0]["code"] == "Tab"
    assert down[0]["windowsVirtualKeyCode"] == 9
    assert "text" not in down[0]

    up = docs.payloads_for(_keystroke(char="\t"), "up")
    assert [p["type"] for p in up] == ["keyUp"]
    assert up[0]["code"] == "Tab"


def test_docs_shift_left_and_right_descriptors_use_vk_lshift_and_vk_rshift():
    left = docs._shift_payload("down", "left")
    right = docs._shift_payload("down", "right")
    assert left["code"] == "ShiftLeft"
    assert left["location"] == 1
    assert left["windowsVirtualKeyCode"] == 16
    assert left["nativeVirtualKeyCode"] == 160
    assert right["code"] == "ShiftRight"
    assert right["location"] == 2
    assert right["windowsVirtualKeyCode"] == 16
    assert right["nativeVirtualKeyCode"] == 161


def test_keymap_helpers_reject_invalid_inputs():
    with pytest.raises(ValueError):
        docs.descriptor_for("")
    with pytest.raises(ValueError):
        docs.descriptor_for("ab")
    with pytest.raises(ValueError):
        docs.payloads_for(_keystroke(char="a"), "press")
    with pytest.raises(ValueError):
        desktop.describe_character("")
    with pytest.raises(ValueError):
        desktop.describe_keystroke({"index": 0, "kind": "key", "char": "ab"})
