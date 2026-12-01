"""Regression tests for Google Docs and Desktop emitter edge cases.

Exercises URL normalization, live text pre-validation, browser sandbox configuration,
immediate and mid-run cancellation, and resource cleanup without requiring
live OS typing or interactive browser logins.
"""

import sys
import types
from unittest.mock import MagicMock

import pytest

emit_common = pytest.importorskip("typepyyy.emit_common")
docs_emitter = pytest.importorskip("typepyyy.docs_emitter")
desktop_emitter = pytest.importorskip("typepyyy.desktop_emitter")


def _make_keystroke(index, char, keydown_ms, keyup_ms, kind="key"):
    return {
        "index": index,
        "kind": kind,
        "char": char,
        "keydown_ms": keydown_ms,
        "keyup_ms": keyup_ms,
        "dwell_ms": keyup_ms - keydown_ms,
        "iki_ms": 0,
        "motor_iki_ms": 0,
        "flight_ms": 0,
        "role": "text",
    }


def _make_record(text, keystrokes):
    return {
        "target_text": text,
        "keystrokes": keystrokes,
    }


# =============================================================================
# URL Normalization Tests
# =============================================================================


@pytest.mark.parametrize(
    "raw_id",
    [
        "1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms",
        "doc_id_with_underscores_and_dashes-123",
        "  1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms  ",
    ],
)
def test_normalize_doc_id_accepts_valid_raw_identifiers(raw_id):
    assert docs_emitter.normalize_doc_id(raw_id) == raw_id.strip()


@pytest.mark.parametrize(
    "url, expected_id",
    [
        (
            "https://docs.google.com/document/d/1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms/edit",
            "1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms",
        ),
        (
            "https://docs.google.com/document/u/0/d/1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms/edit",
            "1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms",
        ),
        (
            "https://docs.google.com/document/u/2/d/doc-id-here",
            "doc-id-here",
        ),
        (
            "https://docs.google.com/document/d/doc-id-here/preview?usp=sharing",
            "doc-id-here",
        ),
        (
            "https://docs.google.com/document/d/doc-id-here#heading=h.123",
            "doc-id-here",
        ),
        (
            "  https://docs.google.com/document/d/doc-id-here/edit  ",
            "doc-id-here",
        ),
        ("HTTPS://DOCS.GOOGLE.COM/document/d/MixedCase-ID/edit", "MixedCase-ID"),
        ("hTtPs://Docs.Google.Com/document/u/1/d/MixedCase-ID", "MixedCase-ID"),
    ],
)
def test_normalize_doc_id_extracts_from_google_docs_urls(url, expected_id):
    assert docs_emitter.normalize_doc_id(url) == expected_id


@pytest.mark.parametrize(
    "bad_url, error_match",
    [
        ("http://docs.google.com/document/d/123/edit", "expected an https"),
        ("https://drive.google.com/file/d/123/view", "expected an https"),
        ("https://example.com/document/d/123/edit", "expected an https"),
        ("https://docs.google.com/spreadsheets/d/123/edit", "expected an https"),
        ("https://docs.google.com/document/d/", "expected an https"),
        ("https://docs.google.com/document/d/bad$id/edit", "expected an https"),
        ("HTTPS://docs.google.com.evil.example/document/d/123/edit", "expected an https"),
        ("HTTPS://user@docs.google.com/document/d/123/edit", "expected an https"),
    ],
)
def test_normalize_doc_id_rejects_invalid_urls(bad_url, error_match):
    with pytest.raises(ValueError, match=error_match):
        docs_emitter.normalize_doc_id(bad_url)


@pytest.mark.parametrize(
    "bad_input",
    [
        "",
        "   ",
        "../path/traversal",
        "has spaces inside",
        "invalid!chars",
        12345,
        None,
        [],
    ],
)
def test_normalize_doc_id_rejects_malformed_non_urls(bad_input):
    with pytest.raises(ValueError, match="doc_id must be a Google Docs URL or document ID"):
        docs_emitter.normalize_doc_id(bad_input)


@pytest.mark.parametrize("char", ["İ", "K", "é", "１"])
def test_non_ascii_characters_use_literal_text_instead_of_an_invalid_physical_code(char):
    descriptor = docs_emitter.descriptor_for(char)
    assert descriptor["code"] == ""
    assert descriptor["windowsVirtualKeyCode"] == 0
    assert descriptor["text"] == char


# =============================================================================
# Stream Validation Tests (validate_live_text)
# =============================================================================


def test_validate_live_text_accepts_clean_stream():
    record = _make_record(
        "Hello\tworld\n",
        [
            _make_keystroke(0, "H", 0, 50),
            _make_keystroke(1, "e", 60, 110),
            _make_keystroke(2, "\t", 120, 170),
            _make_keystroke(3, "\n", 180, 230),
        ],
    )
    # Should complete without error
    emit_common.validate_live_text(record)


@pytest.mark.parametrize(
    "control_char",
    ["\x00", "\x1b", "\r", "\x07", "\x08"],
)
def test_validate_live_text_rejects_control_characters(control_char):
    record = _make_record(
        "x",
        [_make_keystroke(0, control_char, 0, 50)],
    )
    with pytest.raises(ValueError, match="unsupported live-editor control character.*use LF newlines"):
        emit_common.validate_live_text(record)


def test_validate_live_text_rejects_backspace_on_empty_buffer():
    record = _make_record(
        "",
        [_make_keystroke(0, None, 0, 50, kind="backspace")],
    )
    with pytest.raises(ValueError, match="replay would backspace before the start of its text"):
        emit_common.validate_live_text(record)


@pytest.mark.parametrize(
    "cluster_char, description",
    [
        ("\u0301", "combining acute accent"),
        ("\u0308", "combining diaeresis"),
        ("\u200d", "zero-width joiner"),
        ("\U0001F3FB", "emoji skin-tone modifier"),
        ("\U0001F1FA", "regional indicator symbol"),
        ("\u1100", "Hangul choseong jamo"),
        ("\U000E0020", "tag character"),
    ],
)
def test_validate_live_text_rejects_deletions_inside_unicode_clusters(cluster_char, description):
    record = _make_record(
        "e",
        [
            _make_keystroke(0, "e", 0, 50),
            _make_keystroke(1, cluster_char, 60, 110),
            _make_keystroke(2, None, 120, 170, kind="backspace"),
        ],
    )
    with pytest.raises(ValueError, match="replay deletes within a Unicode grapheme"):
        emit_common.validate_live_text(record)


def test_validate_live_text_rejects_deleting_char_preceded_by_zwj():
    record = _make_record(
        "",
        [
            _make_keystroke(0, "a", 0, 50),
            _make_keystroke(1, "\u200d", 60, 110),
            _make_keystroke(2, "b", 120, 170),
            _make_keystroke(3, None, 180, 230, kind="backspace"),
        ],
    )
    with pytest.raises(ValueError, match="replay deletes within a Unicode grapheme"):
        emit_common.validate_live_text(record)


def test_docs_emitter_validates_stream_before_browser_launch(monkeypatch):
    record = _make_record(
        "",
        [_make_keystroke(0, "\x00", 0, 50)],
    )

    def fail_playwright(*args, **kwargs):
        pytest.fail("Playwright should not be imported or invoked for invalid streams")

    monkeypatch.setitem(sys.modules, "playwright", MagicMock(side_effect=fail_playwright))
    monkeypatch.setitem(sys.modules, "playwright.sync_api", MagicMock(side_effect=fail_playwright))

    with pytest.raises(ValueError, match="unsupported live-editor control character"):
        docs_emitter.emit_to_google_docs(record, doc_id="valid-doc-id")


def test_desktop_emitter_validates_stream_before_countdown(monkeypatch):
    record = _make_record(
        "",
        [_make_keystroke(0, "\x1b", 0, 50)],
    )

    def fail_pynput(*args, **kwargs):
        pytest.fail("pynput should not be invoked for invalid streams")

    monkeypatch.setitem(sys.modules, "pynput", MagicMock(side_effect=fail_pynput))

    with pytest.raises(ValueError, match="unsupported live-editor control character"):
        desktop_emitter.emit_to_desktop(record, initial_delay_s=5.0)


# =============================================================================
# Browser Sandbox and Launch Options Tests
# =============================================================================


def test_browser_channel_validation():
    record = _make_record("a", [_make_keystroke(0, "a", 0, 50)])
    with pytest.raises(ValueError, match="browser_channel must be chromium, chrome or msedge"):
        docs_emitter.emit_to_google_docs(record, doc_id="abc", browser_channel="firefox")


def test_editor_timeout_validation():
    record = _make_record("a", [_make_keystroke(0, "a", 0, 50)])
    with pytest.raises(ValueError, match="editor_timeout_s must be finite and greater than 0"):
        docs_emitter.emit_to_google_docs(record, doc_id="abc", editor_timeout_s=0)


def test_docs_emitter_launches_with_explicit_sandbox(monkeypatch, tmp_path):
    launch_kwargs = {}

    class FakeChromium:
        def launch_persistent_context(self, user_data_dir, **kwargs):
            launch_kwargs.update(kwargs)
            context = MagicMock()
            page = MagicMock()
            page.is_closed.return_value = False
            context.pages = [page]
            context.new_cdp_session.return_value = MagicMock()
            return context

    class FakePlaywrightContextManager:
        def __enter__(self):
            pw = MagicMock()
            pw.chromium = FakeChromium()
            return pw

        def __exit__(self, exc_type, exc_val, exc_tb):
            return False

    playwright_mod = types.ModuleType("playwright")
    sync_api_mod = types.ModuleType("playwright.sync_api")
    sync_api_mod.sync_playwright = FakePlaywrightContextManager
    sync_api_mod.Error = Exception
    sync_api_mod.TimeoutError = TimeoutError

    monkeypatch.setitem(sys.modules, "playwright", playwright_mod)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", sync_api_mod)

    record = _make_record("a", [_make_keystroke(0, "a", 0, 50)])

    def abort_trigger():
        if launch_kwargs:
            return True
        return False

    docs_emitter.emit_to_google_docs(
        record,
        doc_id="test-doc-123",
        browser_channel="chrome",
        headless=True,
        profile_dir=str(tmp_path / "profile"),
        should_abort=abort_trigger,
    )

    assert launch_kwargs.get("chromium_sandbox") is True
    assert launch_kwargs.get("channel") == "chrome"
    assert launch_kwargs.get("headless") is True


# =============================================================================
# Emitter Cancellation and Cleanup Tests
# =============================================================================


def test_docs_emitter_pre_cancelled_aborts_without_launch(monkeypatch):
    def fail_playwright(*args, **kwargs):
        pytest.fail("Should not launch browser when pre-cancelled")

    playwright_mod = types.ModuleType("playwright")
    sync_api_mod = types.ModuleType("playwright.sync_api")
    sync_api_mod.sync_playwright = fail_playwright
    sync_api_mod.Error = Exception
    sync_api_mod.TimeoutError = TimeoutError
    monkeypatch.setitem(sys.modules, "playwright", playwright_mod)
    # A pre-cancelled run must work even when the optional browser package
    # is missing, as well as avoid launching an installed browser.
    monkeypatch.setitem(sys.modules, "playwright.sync_api", None)

    record = _make_record("a", [_make_keystroke(0, "a", 0, 50)])
    result = docs_emitter.emit_to_google_docs(
        record, doc_id="test-doc", should_abort=lambda: True
    )

    assert result["aborted"] is True
    assert result["dispatched"] == 0


def test_desktop_emitter_pre_cancelled_aborts_immediately(monkeypatch):
    def fail_pynput(*args, **kwargs):
        pytest.fail("Should not import or run pynput when pre-cancelled")

    monkeypatch.setitem(sys.modules, "pynput", MagicMock(side_effect=fail_pynput))

    record = _make_record("a", [_make_keystroke(0, "a", 0, 50)])
    result = desktop_emitter.emit_to_desktop(
        record, initial_delay_s=5.0, should_abort=lambda: True
    )

    assert result["aborted"] is True
    assert result["dispatched"] == 0
    assert result["duration_s"] == 0.0


def test_replay_in_page_releases_held_keys_and_detaches_cdp_on_abort():
    cdp_calls = []
    detached = []
    abort_flag = False

    class FakeCDPSession:
        def send(self, method, payload):
            nonlocal abort_flag
            cdp_calls.append((method, payload))
            if payload.get("type") == "char":
                abort_flag = True

        def detach(self):
            detached.append(True)

    fake_cdp = FakeCDPSession()
    page = MagicMock()
    page.is_closed.return_value = False
    page.context.new_cdp_session.return_value = fake_cdp

    record = _make_record(
        "ab",
        [
            _make_keystroke(0, "a", 0, 100),
            _make_keystroke(1, "b", 200, 300),
        ],
    )

    def check_abort():
        return abort_flag

    clock = docs_emitter.replay_in_page(page, record, should_abort=check_abort)

    assert clock["aborted"] is True
    assert clock["dispatched"] == 1
    key_ups = [p for m, p in cdp_calls if p.get("type") == "keyUp" and p.get("key") == "a"]
    assert len(key_ups) >= 1
    assert detached == [True]


def test_replay_in_page_aborts_when_page_is_closed():
    fake_cdp = MagicMock()
    page = MagicMock()
    page.is_closed.return_value = True
    page.context.new_cdp_session.return_value = fake_cdp

    record = _make_record("a", [_make_keystroke(0, "a", 0, 50)])
    clock = docs_emitter.replay_in_page(page, record)

    assert clock["aborted"] is True
    assert clock["dispatched"] == 0
    page.context.new_cdp_session.assert_not_called()


def test_replay_in_page_preserves_progress_when_browser_closes_during_dispatch():
    page = MagicMock()
    page.is_closed.return_value = False
    cdp = page.context.new_cdp_session.return_value

    def send(_method, payload):
        if payload["type"] == "rawKeyDown" and payload["key"] == "b":
            page.is_closed.return_value = True
            raise RuntimeError("Target closed")

    cdp.send.side_effect = send
    record = _make_record("ab", [
        _make_keystroke(0, "a", 0, 0), _make_keystroke(1, "b", 1, 1),
    ])
    clock = docs_emitter.replay_in_page(page, record)
    assert clock["aborted"] is True
    assert clock["dispatched"] == 2
    cdp.detach.assert_called_once()


def test_replay_in_page_releases_shift_after_a_failed_character_release():
    page = MagicMock()
    page.is_closed.return_value = False
    cdp = page.context.new_cdp_session.return_value
    calls = []

    def send(_method, payload):
        calls.append((payload["type"], payload["key"]))
        if payload["type"] == "keyUp" and payload["key"] == "A":
            raise RuntimeError("Device failure")

    cdp.send.side_effect = send
    record = _make_record("A", [_make_keystroke(0, "A", 0, 0)])
    with pytest.raises(RuntimeError, match="Device failure"):
        docs_emitter.replay_in_page(page, record)
    assert calls[-1] == ("keyUp", "Shift")
    cdp.detach.assert_called_once()


class _BrowserError(Exception):
    pass


class _BrowserTimeout(_BrowserError):
    pass


def _install_browser(monkeypatch, page):
    context = MagicMock()
    context.pages = [page]
    context.close.side_effect = lambda: setattr(page.is_closed, "return_value", True)
    manager = MagicMock()
    manager.__enter__.return_value.chromium.launch_persistent_context.return_value = context
    module = types.ModuleType("playwright.sync_api")
    module.sync_playwright = lambda: manager
    module.Error = _BrowserError
    module.TimeoutError = _BrowserTimeout
    monkeypatch.setitem(sys.modules, "playwright.sync_api", module)
    return context


def test_docs_waits_for_an_editable_focusable_target_before_moving_the_cursor(monkeypatch):
    page = MagicMock()
    page.is_closed.return_value = False
    editor = page.frame_locator.return_value.locator.return_value
    editor.is_editable.side_effect = [False, True, True]
    page.locator.return_value.click.side_effect = [_BrowserTimeout("Not ready"), None]
    context = _install_browser(monkeypatch, page)
    monkeypatch.setattr(docs_emitter, "replay_in_page", lambda *_args, **_kwargs: {
        "dispatched": 0, "aborted": True, "duration_s": 0.0,
    })
    record = _make_record("a", [_make_keystroke(0, "a", 0, 0)])
    result = docs_emitter.emit_to_google_docs(record, doc_id="test")
    assert result["aborted"] is True
    assert editor.is_editable.call_count == 3
    editor.focus.assert_called_once()
    page.keyboard.press.assert_called_once()
    context.close.assert_called_once()


def test_docs_stop_during_readiness_does_not_move_cursor_or_replay(monkeypatch):
    page = MagicMock()
    page.is_closed.return_value = False
    context = _install_browser(monkeypatch, page)
    cancelled = False

    def wait(*_args, **_kwargs):
        nonlocal cancelled
        cancelled = True

    page.wait_for_selector.side_effect = wait
    record = _make_record("a", [_make_keystroke(0, "a", 0, 0)])
    result = docs_emitter.emit_to_google_docs(record, doc_id="test", should_abort=lambda: cancelled)
    assert result["aborted"] is True
    page.keyboard.press.assert_not_called()
    page.context.new_cdp_session.assert_not_called()
    context.close.assert_called_once()


def test_docs_reports_dispatch_errors_even_after_its_own_cleanup_closes_the_page(monkeypatch):
    page = MagicMock()
    page.is_closed.return_value = False
    context = _install_browser(monkeypatch, page)
    page.keyboard.press.side_effect = _BrowserError("Permission denied")
    record = _make_record("a", [_make_keystroke(0, "a", 0, 0)])
    with pytest.raises(RuntimeError, match="Permission denied"):
        docs_emitter.emit_to_google_docs(record, doc_id="test")
    context.close.assert_called_once()


def test_docs_browser_closure_during_readiness_is_an_abort(monkeypatch):
    page = MagicMock()
    page.is_closed.return_value = False
    context = _install_browser(monkeypatch, page)

    def closed(*_args, **_kwargs):
        page.is_closed.return_value = True
        raise _BrowserError("Target closed")

    page.wait_for_selector.side_effect = closed
    record = _make_record("a", [_make_keystroke(0, "a", 0, 0)])
    result = docs_emitter.emit_to_google_docs(record, doc_id="test")
    assert result["aborted"] is True
    page.keyboard.press.assert_not_called()
    context.close.assert_called_once()


# =============================================================================
# Contract 4: Realistic Shift, DOM Consistency, URL Drift & Stale-Save Guards
# =============================================================================


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://docs.google.com/document/d/doc123/edit", True),
        ("https://docs.google.com/document/u/1/d/doc123/edit?tab=t.0", True),
        ("https://docs.google.com/document/d/doc123", True),
        ("https://docs.google.com/document/d/doc123/preview", False),
        ("https://docs.google.com/document/d/doc123/preview?usp=sharing", False),
        ("https://docs.google.com/document/u/0/d/doc123/export?format=pdf", False),
        ("https://docs.google.com/document/d/doc123/pub", False),
        ("https://docs.google.com/document/d/other/edit", False),
        ("doc123", False),
    ],
)
def test_is_expected_doc_url_rejects_preview_export_pub_while_parse_stays_permissive(
    url, expected
):
    assert docs_emitter.is_expected_doc_url(url, "doc123") is expected
    assert (
        docs_emitter.normalize_doc_id(
            "https://docs.google.com/document/d/doc123/preview?usp=sharing"
        )
        == "doc123"
    )


def test_replay_in_page_nasa_holds_shift_once_and_counts_only_keystrokes():
    sent = []

    class FakeCDP:
        def send(self, _method, payload):
            sent.append(payload)

        def detach(self):
            pass

    page = MagicMock()
    page.is_closed.return_value = False
    page.url = "https://docs.google.com/document/d/doc1/edit"
    page.context.new_cdp_session.return_value = FakeCDP()

    rec = _make_record(
        "NASA",
        [
            _make_keystroke(0, "N", 0, 80),
            _make_keystroke(1, "A", 120, 200),
            _make_keystroke(2, "S", 240, 320),
            _make_keystroke(3, "A", 360, 440),
        ],
    )
    rec["metadata"] = {"profile": "average", "seed": 3}
    clock = docs_emitter.replay_in_page(page, rec, speed=1000.0, expected_doc_id="doc1")
    assert clock["aborted"] is False
    assert clock["dispatched"] == 8  # 4 keystrokes * 2 (Shift modifiers excluded)
    shift_downs = [p for p in sent if p["type"] == "rawKeyDown" and p["key"] == "Shift"]
    shift_ups = [p for p in sent if p["type"] == "keyUp" and p["key"] == "Shift"]
    assert len(shift_downs) == 1
    assert len(shift_ups) == 1
    chars = [p["text"] for p in sent if p["type"] == "char"]
    assert chars == ["N", "A", "S", "A"]


def test_replay_in_page_rollover_emits_unshifted_keyup_with_modifiers_zero():
    sent = []

    class FakeCDP:
        def send(self, _method, payload):
            sent.append(payload)

        def detach(self):
            pass

    page = MagicMock()
    page.is_closed.return_value = False
    page.url = "https://docs.google.com/document/d/doc1/edit"
    page.context.new_cdp_session.return_value = FakeCDP()

    # Rollover: 'T' held 0..130, 'h' pressed at 50 -> Shift releases early before 'h'.
    rec = _make_record(
        "Th",
        [
            _make_keystroke(0, "T", 0, 130),
            _make_keystroke(1, "h", 50, 150),
        ],
    )
    rec["metadata"] = {"profile": "average", "seed": 5}
    clock = docs_emitter.replay_in_page(page, rec, speed=1000.0, expected_doc_id="doc1")
    assert clock["aborted"] is False
    assert clock["dispatched"] == 4

    # Locate Shift keyUp, KeyH rawKeyDown, and KeyT keyUp in stream order.
    shift_up_idx = next(i for i, p in enumerate(sent) if p["type"] == "keyUp" and p["key"] == "Shift")
    h_down_idx = next(i for i, p in enumerate(sent) if p["type"] == "rawKeyDown" and p["code"] == "KeyH")
    t_up_idx = next(i for i, p in enumerate(sent) if p["type"] == "keyUp" and p["code"] == "KeyT")
    assert shift_up_idx < h_down_idx < t_up_idx

    # Because Shift already released before KeyT's keyUp, KeyT keyUp must be DOM-consistent:
    # modifiers == 0 (omitted) and unshifted lowercase key == 't'.
    t_up = sent[t_up_idx]
    assert t_up["key"] == "t"
    assert t_up["code"] == "KeyT"
    assert t_up.get("modifiers", 0) == 0


def test_replay_in_page_dispatches_shift_right_descriptor():
    sent = []

    class FakeCDP:
        def send(self, _method, payload):
            sent.append(payload)

        def detach(self):
            pass

    page = MagicMock()
    page.is_closed.return_value = False
    page.context.new_cdp_session.return_value = FakeCDP()

    ks = _make_keystroke(0, "A", 40, 120)
    mod = {"kind": "modifier", "modifier": "shift", "side": "right"}
    events = [
        (0.0, "down", mod),
        (0.001, "down", ks),
        (0.002, "up", ks),
        (0.003, "up", mod),
    ]
    clock = docs_emitter.replay_in_page(page, _make_record("A", [ks]), events=events)
    assert clock["aborted"] is False
    assert sent[0]["type"] == "rawKeyDown"
    assert sent[0]["code"] == "ShiftRight"
    assert sent[0]["location"] == 2
    assert sent[0]["windowsVirtualKeyCode"] == 16
    assert sent[-1]["type"] == "keyUp"
    assert sent[-1]["code"] == "ShiftRight"
    assert sent[-1]["location"] == 2


def test_replay_in_page_aborts_on_mid_replay_url_drift_and_avoids_spurious_keyup():
    sent = []

    class FakeCDP:
        def send(self, _method, payload):
            sent.append(payload)
            # Navigate to read-only /preview right after typing 'a' finishes.
            if payload["type"] == "keyUp" and payload["code"] == "KeyA":
                page.url = "https://docs.google.com/document/d/doc1/preview"

        def detach(self):
            pass

    page = MagicMock()
    page.is_closed.return_value = False
    page.url = "https://docs.google.com/document/d/doc1/edit"
    page.context.new_cdp_session.return_value = FakeCDP()

    rec = _make_record(
        "ab",
        [
            _make_keystroke(0, "a", 0, 20),
            _make_keystroke(1, "b", 40, 60),
        ],
    )
    clock = docs_emitter.replay_in_page(page, rec, speed=1000.0, expected_doc_id="doc1")
    assert clock["aborted"] is True
    assert clock["dispatched"] == 2
    # 'b' was never pressed down, so no spurious keyUp for 'b' should be sent.
    assert not any(p["code"] == "KeyB" for p in sent)


def test_docs_emitter_rejects_stale_save_response_from_during_typing(monkeypatch, tmp_path):
    response_handlers = []

    page = MagicMock()
    page.is_closed.return_value = False
    page.url = "https://docs.google.com/document/d/MyDoc123/edit"
    editor = page.frame_locator.return_value.locator.return_value
    editor.is_editable.return_value = True
    # No visible saved badge anywhere; save confirmation relies solely on /save responses.
    page.locator.return_value.count.return_value = 0
    page.on.side_effect = lambda event_name, fn: (
        response_handlers.append(fn) if event_name == "response" else None
    )

    context = _install_browser(monkeypatch, page)

    fake_monotonic = [100.0]
    monkeypatch.setattr(docs_emitter.time, "monotonic", lambda: fake_monotonic[0])

    # Advance monotonic clock in wait_for_timeout so the 30s save timeout triggers fast.
    def advance_timeout(ms):
        fake_monotonic[0] += ms / 1000.0 + 10.0

    page.wait_for_timeout.side_effect = advance_timeout

    def fake_replay(*_args, **_kwargs):
        # Fire a STALE /save 200 OK while typing is still in progress!
        for handler in response_handlers:
            handler(types.SimpleNamespace(
                url="https://docs.google.com/document/d/MyDoc123/save",
                status=200,
            ))
        return {"dispatched": 2, "aborted": False, "duration_s": 0.1}

    monkeypatch.setattr(docs_emitter, "replay_in_page", fake_replay)

    rec = _make_record("a", [_make_keystroke(0, "a", 0, 10)])
    with pytest.raises(RuntimeError, match="did not confirm saving"):
        docs_emitter.emit_to_google_docs(
            rec, doc_id="MyDoc123", profile_dir=str(tmp_path / "prof")
        )
    context.close.assert_called_once()

    # Now fire a FRESH /save 200 OK AFTER replay_in_page finishes -> must succeed!
    page.is_closed.return_value = False
    response_handlers.clear()
    fake_monotonic[0] = 200.0

    def fire_fresh_save(ms):
        for handler in response_handlers:
            handler(types.SimpleNamespace(
                url="https://docs.google.com/document/d/MyDoc123/save",
                status=200,
            ))
        fake_monotonic[0] += ms / 1000.0

    page.wait_for_timeout.side_effect = fire_fresh_save
    res = docs_emitter.emit_to_google_docs(
        rec, doc_id="MyDoc123", profile_dir=str(tmp_path / "prof2")
    )
    assert res["saved"] is True
    assert res["aborted"] is False


def test_docs_saved_selectors_exclude_saving_and_goto_timeout_cap_is_60s(monkeypatch, tmp_path):
    assert any(
        ":not(.docs-save-indicator-saving)" in sel for sel in docs_emitter._SAVED_SELECTORS
    )

    page = MagicMock()
    page.is_closed.return_value = False
    page.url = "https://docs.google.com/document/d/DocCap/edit"
    _install_browser(monkeypatch, page)

    goto_timeouts = []

    def capture_goto(_url, **kwargs):
        goto_timeouts.append(kwargs["timeout"])
        # Abort right after goto so test finishes immediately.
        page.is_closed.return_value = True

    page.goto.side_effect = capture_goto
    rec = _make_record("a", [_make_keystroke(0, "a", 0, 10)])

    docs_emitter.emit_to_google_docs(
        rec, doc_id="DocCap", editor_timeout_s=45.0, profile_dir=str(tmp_path / "p1")
    )
    page.is_closed.return_value = False
    docs_emitter.emit_to_google_docs(
        rec, doc_id="DocCap", editor_timeout_s=300.0, profile_dir=str(tmp_path / "p2")
    )
    assert goto_timeouts == [45_000, 60_000]


# =============================================================================
# Security F-01 & F-04: URL Controls, Allowlist, /save Host, Symlink Profile
# =============================================================================


@pytest.mark.parametrize(
    "injected",
    [
        "https://docs.google.com/document/d/doc123\r\n/edit",
        "https://docs.google.com/document/d/doc123/edit\r\n",
        "https://docs.google.com/document/d/doc123\t/edit",
        "https://docs.\tgoogle.com/document/d/doc123/edit",
        "https://docs.google.com/document/d/doc123/edit\n",
        "https://docs.google.com/document/d/doc123\x00/edit",
        "https://docs.google.com/document/d/doc123\x7f/edit",
        "https://docs.google.com/document/d/doc123 /edit",
        "doc123\r\n",
        "doc\t123",
    ],
)
def test_parse_doc_target_rejects_crlf_tab_and_control_characters(injected):
    with pytest.raises(ValueError, match="no whitespace or control characters"):
        docs_emitter.parse_doc_target(injected)
    assert docs_emitter.is_expected_doc_url(injected, "doc123") is False


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://docs.google.com/document/d/doc123", True),
        ("https://docs.google.com/document/d/doc123/", True),
        ("https://docs.google.com/document/d/doc123/edit", True),
        ("https://docs.google.com/document/u/0/d/doc123/edit?usp=sharing&tab=t.0", True),
        ("https://docs.google.com/document/u/2/d/doc123#heading=h.1", True),
        ("https://docs.google.com/document/d/doc123/preview", False),
        ("https://docs.google.com/document/d/doc123/export?format=pdf", False),
        ("https://docs.google.com/document/d/doc123/pub", False),
        ("https://docs.google.com/document/d/doc123/copy", False),
        ("https://docs.google.com/document/d/doc123/view", False),
        ("https://docs.google.com/document/d/doc123/mobilebasic", False),
        ("https://docs.google.com/document/d/doc123/edit/../preview", False),
        ("https://docs.google.com/document/d/doc123/edit/../edit", False),
        ("https://docs.google.com/document/d/doc123/%70review", False),
        ("https://docs.google.com/document/d/doc123/%65dit", False),
        ("https://docs.google.com/document/d/doc123/edit;preview", False),
        ("https://docs.google.com/document/d/doc123/edit/extra", False),
        ("https://docs.google.com/document/d/doc123/EDIT", False),
    ],
)
def test_is_expected_doc_url_enforces_strict_edit_allowlist(url, expected):
    assert docs_emitter.is_expected_doc_url(url, "doc123") is expected


@pytest.mark.parametrize(
    "untrusted_save_url",
    [
        "https://evil.example/document/d/MyDoc123/save",
        "https://docs.google.com.evil.example/document/d/MyDoc123/save",
        "http://docs.google.com/document/d/MyDoc123/save",
        "https://docs.google.com/other?next=/document/d/MyDoc123/save",
        "https://user@docs.google.com/document/d/MyDoc123/save",
        "https://docs.google.com:8443/document/d/MyDoc123/save",
    ],
)
def test_docs_on_response_rejects_non_google_or_non_https_save_urls(
    monkeypatch, tmp_path, untrusted_save_url
):
    response_handlers = []

    page = MagicMock()
    page.is_closed.return_value = False
    page.url = "https://docs.google.com/document/d/MyDoc123/edit"
    editor = page.frame_locator.return_value.locator.return_value
    editor.is_editable.return_value = True
    page.locator.return_value.count.return_value = 0
    page.on.side_effect = lambda event_name, fn: (
        response_handlers.append(fn) if event_name == "response" else None
    )

    _install_browser(monkeypatch, page)

    fake_monotonic = [100.0]
    monkeypatch.setattr(docs_emitter.time, "monotonic", lambda: fake_monotonic[0])

    def fire_untrusted_save(ms):
        for handler in response_handlers:
            handler(types.SimpleNamespace(url=untrusted_save_url, status=200))
        fake_monotonic[0] += ms / 1000.0 + 10.0

    page.wait_for_timeout.side_effect = fire_untrusted_save
    monkeypatch.setattr(
        docs_emitter,
        "replay_in_page",
        lambda *_a, **_kw: {"dispatched": 2, "aborted": False, "duration_s": 0.1},
    )

    rec = _make_record("a", [_make_keystroke(0, "a", 0, 10)])
    with pytest.raises(RuntimeError, match="did not confirm saving"):
        docs_emitter.emit_to_google_docs(
            rec, doc_id="MyDoc123", profile_dir=str(tmp_path / "prof")
        )


def test_prepare_profile_dir_rejects_symlinks_without_modifying_target_permissions(
    tmp_path, monkeypatch
):
    import errno
    import os
    import stat

    if os.name != "posix":
        pytest.skip("POSIX symlink/chmod permissions test")

    # 1. Existing directory target behind a symlink: must raise and preserve 0o500.
    target_dir = tmp_path / "victim_dir"
    target_dir.mkdir()
    os.chmod(target_dir, 0o500)
    link_path = tmp_path / "profile_link"
    link_path.symlink_to(target_dir)

    try:
        with pytest.raises(ValueError, match="must not be a symlink"):
            docs_emitter._prepare_profile_dir(str(link_path))
        assert stat.S_IMODE(target_dir.stat().st_mode) == 0o500
    finally:
        os.chmod(target_dir, 0o700)

    # 2. Dangling symlink: must raise and must NOT create the symlink target.
    dangling_target = tmp_path / "should_not_exist"
    dangling_link = tmp_path / "dangling_link"
    dangling_link.symlink_to(dangling_target)

    with pytest.raises(ValueError, match="must not be a symlink"):
        docs_emitter._prepare_profile_dir(str(dangling_link))
    assert not dangling_target.exists()

    # 3. Real directory: created and restricted to 0o700 via O_NOFOLLOW|O_DIRECTORY + fchmod.
    real_profile = tmp_path / "real_profile"
    prepared = docs_emitter._prepare_profile_dir(str(real_profile))
    assert prepared == real_profile.resolve()
    assert stat.S_IMODE(real_profile.stat().st_mode) == 0o700

    # 4. Simulated TOCTOU ELOOP during os.open(O_NOFOLLOW | O_DIRECTORY) -> ValueError.
    race_dir = tmp_path / "race_profile"
    race_dir.mkdir()

    def fake_open(*_args, **_kwargs):
        raise OSError(errno.ELOOP, "Too many levels of symbolic links")

    monkeypatch.setattr(docs_emitter.os, "open", fake_open)
    with pytest.raises(ValueError, match="real directory, not a symlink"):
        docs_emitter._prepare_profile_dir(str(race_dir))
