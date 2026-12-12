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
            "https://docs.google.com/document/d/doc-id-here/edit/",
            "doc-id-here",
        ),
        (
            "https://docs.google.com/a/acme.edu/document/d/doc-id-here/edit",
            "doc-id-here",
        ),
        (
            "https://docs.google.com/a/sub.acme.co.uk/document/u/1/d/doc-id-here/edit/",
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
        (
            "https://docs.google.com/document/d/doc-id-here/edit\r\n",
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
        ("https://docs.google.com/document/d/doc123/edit/", True),
        ("https://docs.google.com/document/u/1/d/doc123/edit?tab=t.0", True),
        ("https://docs.google.com/a/example.edu/document/d/doc123/edit", True),
        ("https://docs.google.com/a/example.edu/document/u/2/d/doc123/edit/", True),
        ("https://docs.google.com/document/d/doc123", True),
        ("https://docs.google.com/document/d/doc123/preview", False),
        ("https://docs.google.com/document/d/doc123/preview?usp=sharing", False),
        ("https://docs.google.com/document/u/0/d/doc123/export?format=pdf", False),
        ("https://docs.google.com/document/d/doc123/pub", False),
        ("https://docs.google.com/a/example.edu/document/d/doc123/preview", False),
        ("https://docs.google.com/document/d/other/edit", False),
        ("doc123", False),
    ],
)
def test_is_expected_doc_url_and_parse_doc_target_reject_non_edit_paths(
    url, expected
):
    assert docs_emitter.is_expected_doc_url(url, "doc123") is expected
    for non_edit in (
        "https://docs.google.com/document/d/doc123/preview?usp=sharing",
        "https://docs.google.com/document/u/0/d/doc123/export?format=pdf",
        "https://docs.google.com/document/d/doc123/pub",
        "https://docs.google.com/a/example.edu/document/d/doc123/preview",
    ):
        with pytest.raises(ValueError, match="non-edit Google Docs URLs"):
            docs_emitter.normalize_doc_id(non_edit)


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
        "https://docs.google.com/document/d/doc123\t/edit",
        "https://docs.\tgoogle.com/document/d/doc123/edit",
        "https://docs.google.com/document/d/doc123\x00/edit",
        "https://docs.google.com/document/d/doc123\x7f/edit",
        "https://docs.google.com/document/d/doc123/edit\x00",
        "https://docs.google.com/document/d/doc123 /edit",
        "doc\t123",
        "doc\n123",
    ],
)
def test_parse_doc_target_rejects_crlf_tab_and_control_characters(injected):
    with pytest.raises(ValueError, match="no whitespace or control characters"):
        docs_emitter.parse_doc_target(injected)
    assert docs_emitter.is_expected_doc_url(injected, "doc123") is False


@pytest.mark.parametrize(
    "clipboard_value, expected_id",
    [
        ("https://docs.google.com/document/d/doc123/edit\r\n", "doc123"),
        ("  https://docs.google.com/document/d/doc123/edit\n", "doc123"),
        ("\tdoc123\r\n", "doc123"),
    ],
)
def test_parse_doc_target_trims_clipboard_whitespace_while_is_expected_stays_strict(
    clipboard_value, expected_id
):
    assert docs_emitter.normalize_doc_id(clipboard_value) == expected_id
    # Live browser URL checks must still reject embedded/trailing CR/LF/TAB controls.
    assert docs_emitter.is_expected_doc_url(clipboard_value, expected_id) is False


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://docs.google.com/document/d/doc123", True),
        ("https://docs.google.com/document/d/doc123/", True),
        ("https://docs.google.com/document/d/doc123/edit", True),
        ("https://docs.google.com/document/d/doc123/edit/", True),
        ("https://docs.google.com/document/u/0/d/doc123/edit?usp=sharing&tab=t.0", True),
        ("https://docs.google.com/document/u/2/d/doc123#heading=h.1", True),
        ("https://docs.google.com/a/corp.example.com/document/d/doc123/edit", True),
        ("https://docs.google.com/a/corp.example.com/document/u/1/d/doc123/edit/", True),
        ("https://docs.google.com/a/corp.example.com/document/d/e/2PACX-pub/pub", False),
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


# =============================================================================
# Audit 2: Shift keyUp Modifiers, Save Races, Pumping, TOCTOU, Overflow, Cross-Profile
# =============================================================================


def test_replay_in_page_sets_shift_modifier_on_unshifted_keyup_while_shift_held():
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

    # Overlap: 'a' pressed at 0..120, 'B' pressed at 60..140 -> Shift goes down BEFORE 'a' keyUp!
    ks_a = _make_keystroke(0, "a", 0, 120)
    ks_b = _make_keystroke(1, "B", 60, 140)
    mod = {"kind": "modifier", "modifier": "shift", "side": "left"}
    events = [
        (0.000, "down", ks_a),
        (0.001, "down", mod),
        (0.002, "down", ks_b),
        (0.003, "up", ks_a),
        (0.004, "up", ks_b),
        (0.005, "up", mod),
    ]
    rec = _make_record("aB", [ks_a, ks_b])
    clock = docs_emitter.replay_in_page(page, rec, events=events, expected_doc_id="doc1")
    assert clock["aborted"] is False

    a_up = next(p for p in sent if p["type"] == "keyUp" and p["code"] == "KeyA")
    assert a_up["modifiers"] == 8
    assert a_up["key"] == "A"

    # Also verify unshifted symbol ('1' -> '!') and cleanup while Shift is held.
    sent.clear()
    ks_1 = _make_keystroke(0, "1", 0, 120)
    events_sym = [
        (0.000, "down", ks_1),
        (0.001, "down", mod),
        (0.002, "up", ks_1),
        (0.003, "up", mod),
    ]
    docs_emitter.replay_in_page(page, _make_record("1", [ks_1]), events=events_sym)
    digit1_up = next(p for p in sent if p["type"] == "keyUp" and p["code"] == "Digit1")
    assert digit1_up["modifiers"] == 8
    assert digit1_up["key"] == "!"


def test_is_doc_saved_rejects_offline_unable_to_save_and_error_badges():
    for bad_fragment in (
        "Offline",
        "Unable to save",
        "Reconnecting",
        "not saved",
        "not be saved",
        "unsaved",
        "offline",
        "error",
    ):
        page = MagicMock()

        def make_locator(frag):
            def _loc(sel):
                m = MagicMock()
                m.count.return_value = 1 if frag in sel else 0
                return m

            return _loc

        page.locator.side_effect = make_locator(bad_fragment)
        assert docs_emitter._is_doc_saved(page, save_response_seen=True) is False
        assert docs_emitter._is_doc_saved(page, save_response_seen=False) is False

    # _SAVED_SELECTORS[0] must explicitly exclude negative "not saved"/"not be saved"/"unsaved"
    # labels and the overly broad unlabelled selector must not exist.
    primary_sel = docs_emitter._SAVED_SELECTORS[0]
    for excl in ('not saved', 'not be saved', 'unsaved'):
        assert f':not([aria-label*="{excl}" i])' in primary_sel
    assert (
        ".docs-save-indicator-badge:not(.docs-save-indicator-saving)[aria-label]:visible"
        not in docs_emitter._SAVED_SELECTORS
    )


def test_is_matching_save_url_does_not_fall_through_to_query_when_path_has_other_doc_id():
    assert docs_emitter._is_matching_save_url(
        "https://docs.google.com/document/d/MyDoc123/save", "MyDoc123"
    ) is True
    assert docs_emitter._is_matching_save_url(
        "https://docs.google.com/document/save?id=MyDoc123&rev=5", "MyDoc123"
    ) is True
    # Path targets OtherDoc999: query ?id=MyDoc123 must NOT spoof a match!
    assert docs_emitter._is_matching_save_url(
        "https://docs.google.com/document/d/OtherDoc999/save?id=MyDoc123", "MyDoc123"
    ) is False


@pytest.mark.parametrize("failure_mode", ["http_500", "request_failed"])
def test_docs_emitter_failed_post_typing_save_blocks_stale_badge_until_recovery(
    monkeypatch, tmp_path, failure_mode
):
    handlers = {"request": [], "response": [], "requestfailed": []}

    page = MagicMock()
    page.is_closed.return_value = False
    page.url = "https://docs.google.com/document/d/MyDoc123/edit"
    editor = page.frame_locator.return_value.locator.return_value
    editor.is_editable.return_value = True
    page.on.side_effect = lambda ev, fn: handlers.get(ev, []).append(fn)

    # Stale "Saved to Drive" badge stays visible throughout (no saving indicator).
    badge_state = {"saving": False, "saved": True}

    def locator_side_effect(selector):
        loc = MagicMock()
        if "Saving" in selector or "saving" in selector:
            loc.count.return_value = 1 if (badge_state["saving"] and "Saving" in selector) else 0
        else:
            loc.count.return_value = 1 if badge_state["saved"] else 0
        return loc

    page.locator.side_effect = locator_side_effect
    _install_browser(monkeypatch, page)
    monkeypatch.setattr(
        docs_emitter,
        "replay_in_page",
        lambda *_a, **_kw: {"dispatched": 2, "aborted": False, "duration_s": 0.1},
    )

    fake_monotonic = [100.0]
    monkeypatch.setattr(docs_emitter.time, "monotonic", lambda: fake_monotonic[0])

    # 1. Failed post-typing save with only a stale badge -> must NOT confirm saved!
    fired = [False]
    failed_req = types.SimpleNamespace(
        url="https://docs.google.com/document/d/MyDoc123/save"
    )

    def fail_then_timeout(ms):
        if not fired[0]:
            fired[0] = True
            for fn in handlers["request"]:
                fn(failed_req)
            if failure_mode == "http_500":
                for fn in handlers["response"]:
                    fn(types.SimpleNamespace(url=failed_req.url, status=500, request=failed_req))
            else:
                for fn in handlers["requestfailed"]:
                    fn(failed_req)
        fake_monotonic[0] += ms / 1000.0 + 10.0

    page.wait_for_timeout.side_effect = fail_then_timeout
    rec = _make_record("a", [_make_keystroke(0, "a", 0, 10)])
    with pytest.raises(RuntimeError, match="did not confirm saving"):
        docs_emitter.emit_to_google_docs(
            rec, doc_id="MyDoc123", profile_dir=str(tmp_path / f"prof_fail_{failure_mode}")
        )

    # 2. Failed post-typing save followed by a saving -> saved UI transition -> recovers!
    page.is_closed.return_value = False
    for lst in handlers.values():
        lst.clear()
    fake_monotonic[0] = 200.0
    step = [0]
    badge_state["saving"] = False
    badge_state["saved"] = True

    def fail_then_saving_transition(ms):
        step[0] += 1
        if step[0] == 1:
            req = types.SimpleNamespace(
                url="https://docs.google.com/document/d/MyDoc123/save"
            )
            for fn in handlers["request"]:
                fn(req)
            if failure_mode == "http_500":
                for fn in handlers["response"]:
                    fn(types.SimpleNamespace(url=req.url, status=503, request=req))
            else:
                for fn in handlers["requestfailed"]:
                    fn(req)
        elif step[0] == 2:
            badge_state["saving"] = True
            badge_state["saved"] = False
        elif step[0] >= 3:
            badge_state["saving"] = False
            badge_state["saved"] = True
        fake_monotonic[0] += ms / 1000.0 + 0.5

    page.wait_for_timeout.side_effect = fail_then_saving_transition
    res = docs_emitter.emit_to_google_docs(
        rec, doc_id="MyDoc123", profile_dir=str(tmp_path / f"prof_rec_{failure_mode}")
    )
    assert res["saved"] is True
    assert res["aborted"] is False


def test_docs_emitter_rejects_late_response_for_pre_typing_save_request_and_wrong_doc_id(
    monkeypatch, tmp_path
):
    handlers = {"request": [], "response": [], "requestfailed": []}

    page = MagicMock()
    page.is_closed.return_value = False
    page.url = "https://docs.google.com/document/d/MyDoc123/edit"
    editor = page.frame_locator.return_value.locator.return_value
    editor.is_editable.return_value = True
    page.locator.return_value.count.return_value = 0
    page.on.side_effect = lambda ev, fn: handlers.get(ev, []).append(fn)

    _install_browser(monkeypatch, page)

    fake_monotonic = [100.0]
    monkeypatch.setattr(docs_emitter.time, "monotonic", lambda: fake_monotonic[0])

    # Create a pre-typing /save request R1 that starts DURING typing,
    # whose 200 OK response arrives AFTER typing finishes!
    stale_req = types.SimpleNamespace(
        url="https://docs.google.com/document/d/MyDoc123/save"
    )
    wrong_doc_req = types.SimpleNamespace(
        url="https://docs.google.com/document/d/OtherDoc999/save"
    )

    def fake_replay(*_args, **_kwargs):
        for fn in handlers["request"]:
            fn(stale_req)
        return {"dispatched": 2, "aborted": False, "duration_s": 0.1}

    monkeypatch.setattr(docs_emitter, "replay_in_page", fake_replay)

    def deliver_late_stale_and_wrong_doc(ms):
        for fn in handlers["response"]:
            fn(types.SimpleNamespace(url=stale_req.url, status=200, request=stale_req))
        for fn in handlers["request"]:
            fn(wrong_doc_req)
        for fn in handlers["response"]:
            fn(types.SimpleNamespace(url=wrong_doc_req.url, status=200, request=wrong_doc_req))
        fake_monotonic[0] += ms / 1000.0 + 10.0

    page.wait_for_timeout.side_effect = deliver_late_stale_and_wrong_doc

    rec = _make_record("a", [_make_keystroke(0, "a", 0, 10)])
    with pytest.raises(RuntimeError, match="did not confirm saving"):
        docs_emitter.emit_to_google_docs(
            rec, doc_id="MyDoc123", profile_dir=str(tmp_path / "prof_stale")
        )

    # Now fire a post-typing /save request R2 (with matching doc_id in query param) -> succeeds!
    page.is_closed.return_value = False
    for lst in handlers.values():
        lst.clear()
    fake_monotonic[0] = 200.0
    fresh_req = types.SimpleNamespace(
        url="https://docs.google.com/document/save?id=MyDoc123&rev=9"
    )

    def deliver_fresh_post_typing_save(ms):
        for fn in handlers["request"]:
            fn(fresh_req)
        for fn in handlers["response"]:
            fn(types.SimpleNamespace(url=fresh_req.url, status=200, request=fresh_req))
        fake_monotonic[0] += ms / 1000.0

    page.wait_for_timeout.side_effect = deliver_fresh_post_typing_save
    res = docs_emitter.emit_to_google_docs(
        rec, doc_id="MyDoc123", profile_dir=str(tmp_path / "prof_fresh")
    )
    assert res["saved"] is True
    assert res["aborted"] is False


def test_docs_emitter_debounce_wait_is_chunked_and_cancels_promptly(monkeypatch, tmp_path):
    page = MagicMock()
    page.is_closed.return_value = False
    page.url = "https://docs.google.com/document/d/MyDoc123/edit"
    editor = page.frame_locator.return_value.locator.return_value
    editor.is_editable.return_value = True
    page.locator.return_value.count.return_value = 0

    _install_browser(monkeypatch, page)
    monkeypatch.setattr(
        docs_emitter,
        "replay_in_page",
        lambda *_a, **_kw: {"dispatched": 2, "aborted": False, "duration_s": 0.1},
    )

    abort_now = [False]
    wait_calls = []

    def chunked_wait(ms):
        wait_calls.append(ms)
        if len(wait_calls) == 2:
            abort_now[0] = True

    page.wait_for_timeout.side_effect = chunked_wait
    rec = _make_record("a", [_make_keystroke(0, "a", 0, 10)])
    res = docs_emitter.emit_to_google_docs(
        rec,
        doc_id="MyDoc123",
        profile_dir=str(tmp_path / "prof_cancel"),
        should_abort=lambda: abort_now[0],
    )
    assert res["aborted"] is True
    assert res["saved"] is False
    assert wait_calls == [100, 100]


def test_replay_in_page_pumps_playwright_during_pause_and_reports_url_changed(monkeypatch):
    clock = [10.0]
    pumped = []

    monkeypatch.setattr(emit_common.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(
        emit_common.time, "sleep", lambda dt: clock.__setitem__(0, clock[0] + dt)
    )
    monkeypatch.setattr(docs_emitter.time, "perf_counter", lambda: clock[0])

    page = MagicMock()
    page.is_closed.return_value = False
    page.url = "https://docs.google.com/document/d/doc1/edit"
    page.context.new_cdp_session.return_value = MagicMock()

    def pump_wait(ms):
        pumped.append(ms)
        if len(pumped) >= 2:
            # Simulate tab navigating away detected via event-loop pump during long pause.
            page.url = "https://docs.google.com/document/d/doc1/preview"

    page.wait_for_timeout.side_effect = pump_wait

    rec = _make_record(
        "ab",
        [
            _make_keystroke(0, "a", 0, 20),
            _make_keystroke(1, "b", 1000, 1020),
        ],
    )
    res = docs_emitter.replay_in_page(page, rec, expected_doc_id="doc1")
    assert pumped and all(ms == 0 for ms in pumped)
    assert res["aborted"] is True
    assert res["reason"] == "url_changed"
    assert res["dispatched"] == 2

    # Pre-replay URL mismatch also returns reason="url_changed".
    res_pre = docs_emitter.replay_in_page(page, rec, expected_doc_id="doc1")
    assert res_pre["aborted"] is True
    assert res_pre["reason"] == "url_changed"


def test_replay_in_page_pre_press_tracking_releases_on_keyboard_interrupt():
    sent = []

    class FakeCDP:
        def send(self, _method, payload):
            sent.append((payload["type"], payload["code"]))
            if payload["type"] == "rawKeyDown" and payload["code"] == "KeyA":
                raise KeyboardInterrupt()

        def detach(self):
            sent.append(("detach", ""))

    page = MagicMock()
    page.is_closed.return_value = False
    page.context.new_cdp_session.return_value = FakeCDP()

    rec = _make_record("A", [_make_keystroke(0, "A", 0, 80)])
    clock = docs_emitter.replay_in_page(page, rec, speed=1000.0)
    assert clock["aborted"] is True
    assert ("keyUp", "KeyA") in sent
    assert any(ev == "keyUp" and code in ("ShiftLeft", "ShiftRight") for ev, code in sent)
    assert sent[-1] == ("detach", "")


def test_docs_emitter_rechecks_url_before_cursor_jump_and_validates_early(monkeypatch, tmp_path):
    # 1. replay_in_page validates record even when explicit events are provided.
    bad_rec = _make_record("", [_make_keystroke(0, "\x00", 0, 10)])
    with pytest.raises(ValueError, match="unsupported live-editor control character"):
        docs_emitter.replay_in_page(
            MagicMock(), bad_rec, events=[(0.0, "down", _make_keystroke(0, "a", 0, 10))]
        )

    # 2. emit_to_google_docs validates live text BEFORE materializing iter_execution_timeline.
    timeline_called = []
    monkeypatch.setattr(
        docs_emitter,
        "iter_execution_timeline",
        lambda *a, **kw: timeline_called.append(True),
    )
    with pytest.raises(ValueError, match="unsupported live-editor control character"):
        docs_emitter.emit_to_google_docs(bad_rec, doc_id="doc1")
    assert timeline_called == []


def test_docs_emitter_rechecks_url_right_before_keyboard_press_and_guards_timeout_overflow(
    monkeypatch, tmp_path
):
    # 1. Huge finite editor_timeout_s (1e308) must not raise OverflowError.
    page = MagicMock()
    page.is_closed.return_value = False
    page.url = "https://docs.google.com/document/d/DocBig/edit"
    _install_browser(monkeypatch, page)

    seen_timeouts = []

    def capture_goto(_url, **kwargs):
        seen_timeouts.append(kwargs["timeout"])
        page.is_closed.return_value = True

    page.goto.side_effect = capture_goto
    rec = _make_record("a", [_make_keystroke(0, "a", 0, 10)])
    docs_emitter.emit_to_google_docs(
        rec, doc_id="DocBig", editor_timeout_s=1e308, profile_dir=str(tmp_path / "p_big")
    )
    assert seen_timeouts == [60_000]

    # 2. URL drift happening during page.on() listener setup aborts BEFORE page.keyboard.press().
    page2 = MagicMock()
    page2.is_closed.return_value = False
    page2.url = "https://docs.google.com/document/d/DocRace/edit"
    editor = page2.frame_locator.return_value.locator.return_value
    editor.is_editable.return_value = True

    def drift_on_listener(_ev, _fn):
        page2.url = "https://docs.google.com/document/d/DocRace/preview"

    page2.on.side_effect = drift_on_listener
    _install_browser(monkeypatch, page2)
    with pytest.raises(RuntimeError, match="navigated away"):
        docs_emitter.emit_to_google_docs(
            rec, doc_id="DocRace", profile_dir=str(tmp_path / "p_race")
        )
    page2.keyboard.press.assert_not_called()


def test_prepare_profile_dir_rejects_windows_junction(tmp_path, monkeypatch):
    junc_dir = tmp_path / "junction_profile"
    junc_dir.mkdir()
    monkeypatch.setattr(
        docs_emitter.os.path,
        "isjunction",
        lambda p: str(p).endswith("junction_profile"),
        raising=False,
    )
    with pytest.raises(ValueError, match="symlink or junction"):
        docs_emitter._prepare_profile_dir(str(junc_dir))


@pytest.mark.parametrize("profile", ["novice", "slow", "average", "fast", "expert"])
def test_cross_profile_rich_typo_pipeline_reconstructs_exact_text_in_docs_cdp(profile):
    from typepyyy import pipeline

    sample = (
        "NASA's 2026 Mission: \"Check-in #42\"! Wait... does (A+B) == 100%? "
        "Yes, it does!\nSecond line\twith tabs & café."
    )
    rec = pipeline.generate(
        text=sample,
        profile=profile,
        seed=23,
        typo_model="rich",
        typo_rate=0.06,
        r_burst_probability=0.35,
    )

    buffer = []
    shift_held = set()
    keys_held = set()

    class StrictChromiumCDP:
        def send(self, method, payload):
            assert method == "Input.dispatchKeyEvent"
            ev_type = payload["type"]
            code = payload["code"]
            mods = payload.get("modifiers", 0)
            if ev_type == "rawKeyDown":
                if code in ("ShiftLeft", "ShiftRight"):
                    assert code not in shift_held
                    shift_held.add(code)
                    assert mods == 8
                else:
                    if code:
                        assert code not in keys_held
                        keys_held.add(code)
                    assert bool(mods & 8) == bool(shift_held)
                    if code == "Backspace":
                        assert buffer
                        buffer.pop()
                    elif code == "Tab":
                        buffer.append("\t")
            elif ev_type == "char":
                assert payload["unmodifiedText"] == payload["text"]
                assert bool(mods & 8) == bool(shift_held)
                buffer.append("\n" if payload["text"] == "\r" else payload["text"])
            elif ev_type == "keyUp":
                if code in ("ShiftLeft", "ShiftRight"):
                    assert code in shift_held
                    shift_held.discard(code)
                else:
                    if code:
                        assert code in keys_held
                        keys_held.discard(code)
                    # DOM-consistent Shift state on EVERY keyUp!
                    assert bool(mods & 8) == bool(shift_held)

        def detach(self):
            pass

    page = MagicMock()
    page.is_closed.return_value = False
    page.url = "https://docs.google.com/document/d/doc-int/edit"
    page.context.new_cdp_session.return_value = StrictChromiumCDP()

    clock = docs_emitter.replay_in_page(
        page, rec, speed=10_000.0, max_gap_s=0.0, expected_doc_id="doc-int"
    )
    assert clock["aborted"] is False
    assert clock["dispatched"] == 2 * len(rec["keystrokes"])
    assert not shift_held
    assert not keys_held
    assert "".join(buffer) == sample


@pytest.mark.parametrize("mode", ["url_changed", "stale_badge", "newer_failure", "late_success"])
def test_save_does_not_confirm_wrong_document_or_superseded_state(monkeypatch, tmp_path, mode):
    page = MagicMock()
    page.is_closed.return_value = False
    page.url = "https://docs.google.com/document/d/Scratch/edit"
    page.frame_locator.return_value.locator.return_value.is_editable.return_value = True
    handlers = {}
    page.on.side_effect = lambda event, fn: handlers.update({event: fn})
    page.locator.side_effect = lambda sel: MagicMock(count=MagicMock(
        return_value=int(mode in ("stale_badge", "url_changed") and sel in docs_emitter._SAVED_SELECTORS)
    ))
    _install_browser(monkeypatch, page)
    monkeypatch.setattr(docs_emitter, "replay_in_page", lambda *_a, **_kw: {
        "dispatched": 2, "aborted": False, "duration_s": 0.1,
    })
    now = [100.0]
    monkeypatch.setattr(docs_emitter.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(docs_emitter.time, "perf_counter", lambda: now[0])

    def wait(ms):
        if now[0] == 100.0:
            if mode == "url_changed":
                page.url = "https://docs.google.com/document/d/Other/edit"
            if mode in ("newer_failure", "late_success"):
                url = "https://docs.google.com/document/d/Scratch/save"
                first = types.SimpleNamespace(url=url)
                last = types.SimpleNamespace(url=url)
                handlers["request"](first)
                response = types.SimpleNamespace(url=url, request=first, status=200)
                if mode == "newer_failure":
                    handlers["response"](response)
                now[0] += 0.1
                handlers["request"](last)
                handlers["requestfailed"](last)
                if mode == "late_success":
                    handlers["response"](response)
        now[0] += 10 + ms / 1000

    page.wait_for_timeout.side_effect = wait
    rec = _make_record("a", [_make_keystroke(0, "a", 0, 10)])
    if mode == "url_changed":
        result = docs_emitter.emit_to_google_docs(rec, doc_id="Scratch", profile_dir=str(tmp_path))
        assert result["aborted"] and result["reason"] == "url_changed"
        assert not result["saved"]
    else:
        with pytest.raises(RuntimeError, match="did not confirm saving"):
            docs_emitter.emit_to_google_docs(rec, doc_id="Scratch", profile_dir=str(tmp_path))


def test_newer_success_survives_older_late_failure_even_in_same_clock_tick():
    tracker = docs_emitter._SaveTracker("Scratch")
    tracker.typing_finished = True
    url = "https://docs.google.com/document/d/Scratch/save"
    earlier = types.SimpleNamespace(url=url)
    later = types.SimpleNamespace(url=url)
    tracker.on_request(earlier)
    tracker.on_request(later)
    tracker.on_response(types.SimpleNamespace(url=url, request=later, status=200))
    assert tracker.pending
    tracker.on_failure(earlier)
    assert tracker.confirmed and not tracker.failed and not tracker.pending


@pytest.mark.parametrize("url, expected", [
    ("https://docs.google.com/a/team.example/document/u/2/d/Target/save?rev=1", True),
    ("https://docs.google.com/document/u/0/save?id=Target", True),
    ("https://docs.google.com/document/d/Other/d/Target/save", False),
    ("https://docs.google.com/document/save?id=Other&id=Target", False),
    ("https://docs.google.com/document/d/Target/save?id=Other", False),
    ("https://[broken/document/d/Target/save", False),
])
def test_save_requires_unambiguous_destination(url, expected):
    assert docs_emitter._is_matching_save_url(url, "Target") is expected


@pytest.mark.parametrize("suffix", ["copy", "view", "mobilebasic", "edit/../preview", "EDIT", "edit;p"])
def test_input_and_navigation_agree_about_non_edit_links(suffix):
    url = f"https://docs.google.com/document/d/Scratch/{suffix}"
    assert not docs_emitter.is_expected_doc_url(url, "Scratch")
    with pytest.raises(ValueError, match="non-edit"):
        docs_emitter.parse_doc_target(url)


def test_save_in_final_key_hold_is_seen_after_last_character():
    page = MagicMock()
    page.is_closed.return_value = False
    tracker = docs_emitter._SaveTracker("Scratch")
    url = "https://docs.google.com/document/d/Scratch/save"
    request = types.SimpleNamespace(url=url)
    sent = []

    def send(_method, payload):
        sent.append(payload["type"])
        if payload["type"] == "char":
            assert not tracker.typing_finished
        if payload["type"] == "keyUp" and payload["code"] == "KeyA":
            assert tracker.typing_finished
            tracker.on_request(request)
            tracker.on_response(types.SimpleNamespace(url=url, status=200, request=request))

    page.context.new_cdp_session.return_value.send.side_effect = send
    record = _make_record("A", [_make_keystroke(0, "A", 0, 100)])
    result = docs_emitter.replay_in_page(
        page, record, speed=100, on_last_edit=tracker.mark_last_edit
    )
    assert "char" in sent and tracker.confirmed and not result["aborted"]


def test_stop_while_checking_badges_does_not_move_cursor(monkeypatch, tmp_path):
    page = MagicMock()
    page.is_closed.return_value = False
    page.url = "https://docs.google.com/document/d/Scratch/edit"
    _install_browser(monkeypatch, page)
    stopped = False

    def check():
        nonlocal stopped
        stopped = True
        return 0

    page.locator.return_value.count.side_effect = check
    result = docs_emitter.emit_to_google_docs(
        _make_record("a", [_make_keystroke(0, "a", 0, 10)]),
        doc_id="Scratch", should_abort=lambda: stopped, profile_dir=str(tmp_path),
    )
    assert result["aborted"] and result["dispatched"] == 0
    page.keyboard.press.assert_not_called()


@pytest.mark.parametrize("bad_selector", docs_emitter._SAVE_ERROR_SELECTORS)
def test_clearing_save_error_does_not_establish_success(monkeypatch, tmp_path, bad_selector):
    page = MagicMock()
    page.is_closed.return_value = False
    page.url = "https://docs.google.com/document/d/Scratch/edit"
    handlers = {}
    page.on.side_effect = lambda name, callback: handlers.update({name: callback})
    now = [0]
    page.locator.side_effect = lambda sel: MagicMock(count=MagicMock(return_value=int(
        sel in docs_emitter._SAVED_SELECTORS or (now[0] == 1 and sel == bad_selector)
    )))
    _install_browser(monkeypatch, page)
    monkeypatch.setattr(docs_emitter.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(docs_emitter, "replay_in_page", lambda *_a, **_kw: {
        "dispatched": 2, "aborted": False, "duration_s": 0.1,
    })

    def wait(_ms):
        if not now[0]:
            req = types.SimpleNamespace(url="https://docs.google.com/document/d/Scratch/save")
            handlers["request"](req)
            handlers["requestfailed"](req)
            now[0] = 1
        else:
            now[0] += 12

    page.wait_for_timeout.side_effect = wait
    with pytest.raises(RuntimeError, match="did not confirm saving"):
        docs_emitter.emit_to_google_docs(
            _make_record("a", [_make_keystroke(0, "a", 0, 10)]),
            doc_id="Scratch", profile_dir=str(tmp_path),
        )
