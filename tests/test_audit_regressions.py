"""Regression tests covering every High and Medium finding from the codebase audit."""

import errno
import json
import math
import os
import sys
import types
from unittest.mock import MagicMock

import pytest

from typepyyy import (
    benchmark,
    desktop_emitter,
    docs_emitter,
    emit_common,
    error_models as em,
    macro_scripter as ms,
    main,
    pipeline,
    replay,
    timing_engine as te,
)


# --- H-01: IEEE-754 subtraction inversion on max_gap_s=0.0 -------------------


def test_iter_timeline_max_gap_zero_preserves_same_key_release_and_order():
    rec_same = {
        "target_text": "aa",
        "keystrokes": [
            {"kind": "key", "char": "a", "keydown_ms": 0.0, "keyup_ms": 0.4},
            {"kind": "key", "char": "a", "keydown_ms": 5001.1, "keyup_ms": 5051.1},
        ],
    }
    events = list(emit_common.iter_timeline(rec_same, max_gap_s=0.0))
    assert [ev for _, ev, _ in events] == ["down", "up", "down", "up"]

    rec_zero = {
        "target_text": "ab",
        "keystrokes": [
            {"kind": "key", "char": "a", "keydown_ms": 0.4, "keyup_ms": 0.4},
            {"kind": "key", "char": "b", "keydown_ms": 5001.1, "keyup_ms": 5051.1},
        ],
    }
    events_zero = list(emit_common.iter_timeline(rec_zero, max_gap_s=0.0))
    typed = [ks["char"] for _, ev, ks in events_zero if ev == "down"]
    assert typed == ["a", "b"]


# --- H-02: Extreme fatigue_rate & target_autocorrelation near phi ------------


def test_target_autocorrelation_near_phi_never_overflows_or_emits_nan():
    for seed in (0, 1, 2):
        rec = pipeline.generate(
            "hello world " * 5, seed=seed, target_autocorrelation=0.899999
        )
        # Strict RFC-8259 JSON compliance (forbids NaN / Infinity).
        serialized = json.dumps(rec, allow_nan=False)
        assert serialized
        assert all(
            math.isfinite(k["keydown_ms"]) and math.isfinite(k["keyup_ms"])
            for k in rec["keystrokes"]
        )


def test_excessive_fatigue_rate_is_rejected():
    with pytest.raises(ValueError, match="fatigue_rate"):
        te.TimingEngine(fatigue_rate=1000.0)
    with pytest.raises(ValueError, match="fatigue_rate"):
        te.TimingEngine(fatigue_rate=1e308)


def test_lag1_autocorrelation_ignores_non_finite_values():
    assert math.isfinite(pipeline.lag1_autocorrelation([100.0, float("inf"), 120.0, 130.0]))


# --- H-03: CRLF and trailing-space newlines ----------------------------------


def test_crlf_single_line_break_never_inserts_pause_or_gap_between_cr_and_lf():
    scripter = ms.MacroScripter(
        seed=1, typo_rate=0.0, r_burst_probability=0.0,
        structural_revision_rate=0.0, session_chars=7,
    )
    script = scripter.generate_script("Hello.\r\nWorld")
    assert ms.replay(script) == "Hello.\r\nWorld"
    cr_idx = next(i for i, e in enumerate(script) if e.op == ms.OP_TYPE and e.char == "\r")
    assert script[cr_idx + 1].op == ms.OP_TYPE and script[cr_idx + 1].char == "\n"
    # No paragraph pause should be emitted on a single CRLF line break.
    assert not any(
        e.op == ms.OP_PAUSE and e.tag == "boundary_paragraph" for e in script
    )


def test_crlf_paragraph_break_emits_at_most_one_paragraph_pause():
    scripter = ms.MacroScripter(
        seed=1, typo_rate=0.0, r_burst_probability=0.0, structural_revision_rate=0.0
    )
    script = scripter.generate_script("Hello\r\n\r\nWorld")
    assert ms.replay(script) == "Hello\r\n\r\nWorld"
    pauses = [e for e in script if e.op == ms.OP_PAUSE]
    assert len(pauses) == 1


def test_trailing_space_before_single_lf_does_not_create_paragraph_pause():
    scripter = ms.MacroScripter(
        seed=1, typo_rate=0.0, r_burst_probability=0.0, structural_revision_rate=0.0
    )
    script = scripter.generate_script("Hello \nWorld")
    assert ms.replay(script) == "Hello \nWorld"
    assert [e for e in script if e.op == ms.OP_PAUSE] == []


# --- H-04: SemanticSubstitution apostrophe backtracking ----------------------


@pytest.mark.parametrize(
    "text",
    ["their's_foo", "its'a1", "their'1", "1'their", "a_b'its", "its'"],
)
def test_semantic_substitution_does_not_backtrack_across_apostrophes(text):
    assert em.SemanticSubstitution(seed=1).maybe_substitute(text) == (text, None)


def test_semantic_substitution_preserves_document_typographic_apostrophe():
    text = "The dog\u2019s bowl lost its lid."
    substituted, sub = em.SemanticSubstitution(seed=1).maybe_substitute(text)
    assert sub is not None
    assert sub.replacement == "it\u2019s"
    assert "'" not in substituted


# --- H-05 & H-07 & M-13 & M-14: Google Docs emitter security & reliability ---


def test_normalize_doc_id_rejects_published_to_web_urls_and_preserves_account():
    with pytest.raises(ValueError, match="published-to-web"):
        docs_emitter.normalize_doc_id(
            "https://docs.google.com/document/d/e/2PACX-1vSomePublishedId/pub"
        )
    doc_id, account = docs_emitter.parse_doc_target(
        "https://docs.google.com/document/u/2/d/MyDocId123/edit"
    )
    assert doc_id == "MyDocId123"
    assert account == "2"
    assert docs_emitter.normalize_doc_id(
        "https://docs.google.com:443/document/d/MyDocId123/edit"
    ) == "MyDocId123"


def test_replay_in_page_aborts_if_page_navigates_away_from_expected_doc():
    page = MagicMock()
    page.is_closed.return_value = False
    page.url = "https://evil.example/phish"
    rec = {
        "target_text": "a",
        "keystrokes": [
            {"index": 0, "kind": "key", "char": "a", "keydown_ms": 0, "keyup_ms": 10}
        ],
    }
    res = docs_emitter.replay_in_page(page, rec, expected_doc_id="ExpectedDoc123")
    assert res["aborted"] is True
    assert res["dispatched"] == 0
    page.context.new_cdp_session.assert_not_called()


def test_docs_emitter_omits_channel_for_chromium_and_handles_nav_redirect_and_save(
    monkeypatch, tmp_path
):
    launch_kwargs = {}
    calls = {"wait": 0}

    class _BrowserErr(Exception):
        pass

    class _BrowserTimeout(_BrowserErr):
        pass

    page = MagicMock()
    page.is_closed.return_value = False
    page.url = "https://accounts.google.com/signin"

    def wait_timeout(_ms):
        # Simulate user finishing login redirect back to the target Google Doc.
        page.url = "https://docs.google.com/document/d/MyDoc123/edit"

    page.wait_for_timeout.side_effect = wait_timeout

    def wait_selector(*_a, **_k):
        calls["wait"] += 1
        if calls["wait"] == 1:
            raise _BrowserErr("Execution context was destroyed, most likely because of a navigation")

    page.wait_for_selector.side_effect = wait_selector
    editor = page.frame_locator.return_value.locator.return_value
    editor.is_editable.return_value = True

    def locator_side_effect(selector):
        loc = MagicMock()
        if "Saving" in selector or "saving" in selector:
            loc.count.return_value = 0
        else:
            # The badge appears only after typing into the newly opened doc.
            loc.count.return_value = int(page.context.new_cdp_session.called)
        return loc

    page.locator.side_effect = locator_side_effect
    page.context.new_cdp_session.return_value = MagicMock()

    context = MagicMock()
    context.pages = [page]

    class FakeChromium:
        def launch_persistent_context(self, user_data_dir, **kwargs):
            launch_kwargs.update(kwargs)
            return context

    class FakePW:
        def __enter__(self):
            return types.SimpleNamespace(chromium=FakeChromium())

        def __exit__(self, *args):
            return False

    sync_api = types.ModuleType("playwright.sync_api")
    sync_api.sync_playwright = FakePW
    sync_api.Error = _BrowserErr
    sync_api.TimeoutError = _BrowserTimeout
    monkeypatch.setitem(sys.modules, "playwright.sync_api", sync_api)

    rec = {
        "target_text": "a",
        "keystrokes": [
            {"index": 0, "kind": "key", "char": "a", "keydown_ms": 0, "keyup_ms": 10}
        ],
    }
    res = docs_emitter.emit_to_google_docs(
        rec,
        doc_id="MyDoc123",
        browser_channel="chromium",
        profile_dir=str(tmp_path / "prof"),
    )
    assert "channel" not in launch_kwargs
    assert launch_kwargs["chromium_sandbox"] is True
    assert res["saved"] is True
    assert res["aborted"] is False
    assert calls["wait"] == 2


def test_replay_in_page_refcounts_overlapping_shifted_keys():
    sent = []

    class FakeCDP:
        def send(self, _method, payload):
            sent.append((payload["type"], payload["code"]))

        def detach(self):
            pass

    page = MagicMock()
    page.is_closed.return_value = False
    page.url = "https://docs.google.com/document/d/doc1/edit"
    page.context.new_cdp_session.return_value = FakeCDP()

    rec = {
        "target_text": "AB",
        "keystrokes": [
            {"index": 0, "kind": "key", "char": "A", "keydown_ms": 0, "keyup_ms": 20},
            {"index": 1, "kind": "key", "char": "B", "keydown_ms": 10, "keyup_ms": 30},
        ],
    }
    docs_emitter.replay_in_page(page, rec, speed=1000.0, expected_doc_id="doc1")
    shift_downs = [s for s in sent if s == ("rawKeyDown", "ShiftLeft")]
    shift_ups = [s for s in sent if s == ("keyUp", "ShiftLeft")]
    assert len(shift_downs) == 1
    assert len(shift_ups) == 1


# --- H-06: Desktop emitter Windows NULL HWND, self-window, Esc listener ------


def test_desktop_emitter_aborts_on_windows_null_hwnd(monkeypatch):
    keyboard = types.SimpleNamespace(
        Key=types.SimpleNamespace(esc="esc", shift="shift", enter="enter", tab="tab", space="space", backspace="backspace"),
        KeyCode=types.SimpleNamespace(from_char=lambda c: c),
        Controller=lambda: MagicMock(),
        Listener=lambda on_press: MagicMock(),
    )
    monkeypatch.setitem(sys.modules, "pynput", types.SimpleNamespace(keyboard=keyboard))
    monkeypatch.setitem(sys.modules, "pynput.keyboard", keyboard)
    monkeypatch.setattr(desktop_emitter.sys, "platform", "win32")
    monkeypatch.setattr(desktop_emitter, "_foreground_window", lambda: None)

    rec = {
        "target_text": "a",
        "keystrokes": [
            {"index": 0, "kind": "key", "char": "a", "keydown_ms": 0, "keyup_ms": 10}
        ],
    }
    res = desktop_emitter.emit_to_desktop(rec, initial_delay_s=0.0)
    assert res["aborted"] is True
    assert res["reason"] == "no_target_window"
    assert res["dispatched"] == 0


def test_desktop_emitter_esc_listener_aborts_and_joins(monkeypatch):
    joined = []
    stopped = []

    class FakeListener:
        def __init__(self, on_press):
            self._on_press = on_press

        def start(self):
            # Immediately trigger Esc press.
            self._on_press(keyboard.Key.esc)

        def wait(self):
            pass

        def is_alive(self):
            return True

        def stop(self):
            stopped.append(True)

        def join(self, timeout=None):
            joined.append(timeout)

    keyboard = types.SimpleNamespace(
        Key=types.SimpleNamespace(esc="esc", shift="shift", enter="enter", tab="tab", space="space", backspace="backspace"),
        KeyCode=types.SimpleNamespace(from_char=lambda c: c),
        Controller=lambda: MagicMock(),
        Listener=FakeListener,
    )
    monkeypatch.setitem(sys.modules, "pynput", types.SimpleNamespace(keyboard=keyboard))
    monkeypatch.setitem(sys.modules, "pynput.keyboard", keyboard)
    monkeypatch.setattr(desktop_emitter, "_foreground_window", lambda: 12345)
    monkeypatch.setattr(desktop_emitter, "_window_belongs_to_current_process", lambda _h: False)

    rec = {
        "target_text": "a",
        "keystrokes": [
            {"index": 0, "kind": "key", "char": "a", "keydown_ms": 0, "keyup_ms": 10}
        ],
    }
    res = desktop_emitter.emit_to_desktop(rec, initial_delay_s=0.0)
    assert res["aborted"] is True
    assert stopped == [True]
    assert len(joined) == 1


# --- H-11: write_output POSIX fallback on non-hardlink filesystems -----------


def test_write_output_falls_back_when_os_link_unsupported(monkeypatch, tmp_path):
    if os.name == "nt":
        pytest.skip("POSIX hard-link fallback test")

    def fail_link(_src, _dst):
        raise OSError(errno.EOPNOTSUPP, "Operation not supported")

    monkeypatch.setattr(main.os, "link", fail_link)
    target = tmp_path / "out.json"
    main.write_output(target, '{"ok": true}\n', overwrite=False)
    assert target.read_text(encoding="utf-8") == '{"ok": true}\n'

    # Still refuses to overwrite an existing file when overwrite=False.
    with pytest.raises(FileExistsError):
        main.write_output(target, '{"ok": false}\n', overwrite=False)


# --- M-01, M-02, M-03, M-04, M-05, M-07, M-08, M-09, M-10 --------------------


def test_json_rounding_invariants_hold_on_previously_failing_seeds():
    for seed, text in ((130, benchmark.PROSE), (848, benchmark.PROSE * 2), (34, benchmark.PROSE)):
        rec = pipeline.generate(text, seed=seed)
        ks = rec["keystrokes"]
        # No serialized same-key overlap.
        by_key = {}
        for k in ks:
            ident = ("backspace", "") if k["kind"] == "backspace" else ("key", emit_common.physical_key(k["char"]))
            if ident in by_key:
                assert by_key[ident]["keyup_ms"] <= k["keydown_ms"]
            by_key[ident] = k
        # rollover_keystrokes matches JSON flight_ms < 0.0 exactly.
        neg_flights = sum(1 for k in ks if k["flight_ms"] < 0.0)
        assert rec["statistics"]["rollover_keystrokes"] == neg_flights
        # total_time_ms >= max(keyup_ms).
        assert rec["statistics"]["total_time_ms"] >= max(k["keyup_ms"] for k in ks)


def test_unified_index_fingers_classify_cross_column_digraphs_as_same_finger():
    engine = te.TimingEngine(seed=1)
    for pair in ("rt", "tr", "ft", "fg", "gr", "fb", "rb", "un", "nu", "my", "hu", "mn"):
        assert engine._base_delay(pair[0], pair[1]) == te.BASE_DELAY_SAME_FINGER, pair


def test_no_same_finger_simultaneous_overlaps_in_timeline():
    engine = te.TimingEngine(profile="fast", seed=0)
    script = ms.MacroScripter(seed=0).generate_script(benchmark.PROSE * 2)
    timeline = pipeline.build_timeline(script, engine)
    active_by_finger = {}
    for ev in timeline.events:
        ch = te.BACKSPACE if ev.kind == pipeline.KIND_BACKSPACE else ev.char
        finger = engine._finger(ch)
        if finger != 0 and finger in active_by_finger:
            assert active_by_finger[finger].keyup_ms <= ev.keydown_ms
        if finger != 0:
            active_by_finger[finger] = ev


def test_structural_revision_does_not_cross_session_gap_or_delete_heading():
    text = "Heading\n\nFirst sentence. Second sentence."
    script = ms.MacroScripter(
        seed=1, typo_rate=0.0, r_burst_probability=0.0, structural_revision_rate=1.0
    ).generate_script(text)
    assert ms.replay(script) == text
    # Heading (len 7 + 2 newlines = 9) must never be deleted by revising "First sentence.".
    buffer = []
    for ev in script:
        if ev.op == ms.OP_TYPE:
            buffer.append(ev.char)
        elif ev.op == ms.OP_DELETE:
            del buffer[-ev.count:]
            assert "".join(buffer).startswith("Heading\n\n")


def test_pause_resets_timing_engine_digraph_context():
    engine = te.TimingEngine(seed=1)
    script = [
        ms.ScriptEvent(ms.OP_TYPE, char="t"),
        ms.ScriptEvent(ms.OP_PAUSE, duration_ms=10_000.0),
        ms.ScriptEvent(ms.OP_TYPE, char="h"),
    ]
    pipeline.build_timeline(script, engine)
    assert "th" not in engine._digraph_counts


def test_candidate_edits_stay_within_contiguous_word_letters():
    assert em.candidate_edits("a\n\nb", 0) == []
    assert all(e.typed != "N" for e in em.candidate_edits("hi. No", 1))
    assert em.candidate_edits(" a b", 1) == []
    assert em.candidate_edits("x a ", 2) == []


def test_build_timeline_rejects_delete_underflow():
    with pytest.raises(ValueError, match="exceeds buffer length"):
        pipeline.build_timeline(
            [ms.ScriptEvent(ms.OP_DELETE, count=5)], te.TimingEngine(seed=1)
        )


def test_uppercase_p_and_l_neighbor_typos_use_shifted_colon():
    scripter = ms.MacroScripter(seed=1, typo_rate=1.0)
    typos = {scripter._maybe_typo("P") for _ in range(50)} | {
        scripter._maybe_typo("L") for _ in range(50)
    }
    assert ";" not in typos
    assert ":" in typos


def test_fast_profile_dwells_never_drop_below_40ms_floor():
    engine = te.TimingEngine(profile="fast", seed=1)
    dwells = [engine.next_keystroke(c).dwell_ms for c in benchmark.PROSE * 4]
    assert min(dwells) >= te.DWELL_FLOOR


# --- M-11, M-15, M-16, M-19: Replay, validate_live_text, CLI edges -----------


def test_replay_render_sanitizes_terminal_escapes_by_default():
    rec = pipeline.generate("hi\x1b[31mred\u202espoof", seed=1)
    rendered = replay.render(rec)
    assert "\x1b" not in rendered
    assert "\u202e" not in rendered
    raw = replay.render(rec, sanitize_final=False)
    assert "\x1b[31m" in raw


def test_replay_display_cluster_protects_leading_combining_mark_with_width1_tail():
    rendered = replay._display_cluster("\u0301\u200c")
    assert rendered.startswith("◌")


@pytest.mark.parametrize("bad_char", ["\u2028", "\u2029", "\u202e", "\ufeff", "\u200b"])
def test_validate_live_text_rejects_line_separators_and_invisible_bidi(bad_char):
    rec = {
        "target_text": bad_char,
        "keystrokes": [
            {"index": 0, "kind": "key", "char": bad_char, "keydown_ms": 0, "keyup_ms": 10}
        ],
    }
    with pytest.raises(ValueError, match="unsupported live-editor control character"):
        emit_common.validate_live_text(rec)


def test_validate_live_text_rejects_backspacing_indic_conjunct_and_zwnj():
    rec = {
        "target_text": "क",
        "keystrokes": [
            {"index": 0, "kind": "key", "char": "क", "keydown_ms": 0, "keyup_ms": 10},
            {"index": 1, "kind": "key", "char": "\u094d", "keydown_ms": 20, "keyup_ms": 30},
            {"index": 2, "kind": "key", "char": "ष", "keydown_ms": 40, "keyup_ms": 50},
            {"index": 3, "kind": "backspace", "char": None, "keydown_ms": 60, "keyup_ms": 70},
        ],
    }
    with pytest.raises(ValueError, match="replay deletes within a Unicode grapheme"):
        emit_common.validate_live_text(rec)


def test_cli_rejects_empty_output_and_lone_at_and_supports_double_backslash_at(capsys):
    assert main.main(["--text", "hi", "--seed", "1", "--output", ""]) == 1
    assert "--output path must not be empty" in capsys.readouterr().err

    with pytest.raises(ValueError, match="missing file path"):
        main.load_text("@")

    assert main.load_text(r"\@hello") == "@hello"
    assert main.load_text(r"\\@hello") == r"\@hello"


def test_cli_rejects_invalid_doc_id_before_writing_output(tmp_path, capsys):
    out = tmp_path / "should_not_exist.json"
    rc = main.main([
        "--text", "hello", "--seed", "1", "--output", str(out),
        "--emit", "docs", "--doc-id", "http://evil.example/document/d/123/edit",
    ])
    assert rc == 1
    assert not out.exists()
