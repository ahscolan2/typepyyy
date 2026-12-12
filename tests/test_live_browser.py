"""Opt-in real Quill / Chrome integration. See docs/live-testing.md."""

from itertools import pairwise
import os
from pathlib import Path
import time

import pytest

from typepyyy import docs_emitter, gui_state, pipeline, presets

_DIST = os.environ.get("TYPEPYYY_QUILL_DIST")
pytestmark = pytest.mark.skipif(not _DIST, reason="requires a local Quill distribution and Chrome")
_TEXT = "NASA! A café.\nBook 42?"
_ESSAY_TEXT = "We walked. This is a good example. We waited."

_HTML = """<!doctype html><meta charset="utf-8">
<link rel="stylesheet" href="/quill.core.css"><div id="editor"></div>
<script src="/quill.js"></script>
<script>
const editor = new Quill('#editor');
const saved = localStorage.getItem('doc');
if (saved) editor.setContents(JSON.parse(saved));
const read = () => editor.getText().slice(0, -1);
const edits = [], held = new Set();
editor.on('text-change', () => {
    edits.push(read());
    localStorage.setItem('doc', JSON.stringify(editor.getContents()));
});
document.addEventListener('keydown', e => held.add(e.code));
document.addEventListener('keyup', e => held.delete(e.code));
editor.focus();
</script>"""


@pytest.fixture(scope="module")
def chrome():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True, chromium_sandbox=True)
        print(f"Chrome {browser.version}")
        try:
            yield browser
        finally:
            browser.close()


@pytest.fixture
def page(chrome):
    origin = "https://editor.invalid"
    files = {f"{origin}/{f}": Path(_DIST) / f for f in ("quill.js", "quill.core.css")}

    def route_local(route):
        url = route.request.url
        if url == origin + "/":
            route.fulfill(body=_HTML, content_type="text/html")
        elif url in files:
            route.fulfill(path=files[url])
        else:
            route.abort()

    context = chrome.new_context(service_workers="block")
    try:
        context.route("**/*", route_local)
        tab = context.new_page()
        tab.goto(origin)
        print("Quill", tab.evaluate("Quill.version"))
        yield tab
    finally:
        context.close()


@pytest.mark.parametrize("speed", [1.0, 2.5])
def test_browser_typing_and_reopen(page, speed):
    record = pipeline.generate(
        _TEXT, seed=3, typo_rate=0.13, typo_model="rich",
        structural_revision_rate=0, r_burst_probability=0,
    )
    result = docs_emitter.replay_in_page(page, record, speed=speed)
    actual, edits, held = page.evaluate("[read(), edits, Array.from(held)]")
    page.reload()
    reopened = page.evaluate("read()")
    print(speed, result, "edits", edits, "reopened", repr(reopened))
    assert not result["aborted"] and not held
    assert actual == reopened == _TEXT
    expected = ""
    snapshots = []
    for k in record["keystrokes"]:
        expected = expected[:-1] if k["kind"] == "backspace" else expected + k["char"]
        snapshots.append(expected)
    assert any(len(b) < len(a) for a, b in pairwise(edits))
    assert edits == snapshots


def test_browser_stop_mid_chord_then_resume(page):
    record = pipeline.generate("NASA", seed=42, typo_rate=0)
    result = docs_emitter.replay_in_page(
        page, record, should_abort=lambda: page.evaluate("edits.length > 0")
    )
    page.wait_for_timeout(300)
    partial, held = page.evaluate("[read(), Array.from(held)]")
    print("cancelled", result, repr(partial), "held", held)
    assert result["aborted"] and partial == "N" and not held
    page.reload()
    assert page.evaluate("read()") == partial
    page.evaluate("editor.setSelection(editor.getLength() - 1)")
    recovery = docs_emitter.replay_in_page(
        page, pipeline.generate("ext.", seed=42, typo_rate=0)
    )
    page.reload()
    print("recovered", repr(page.evaluate("read()")))
    assert not recovery["aborted"] and page.evaluate("read()") == "Next."


@pytest.mark.parametrize("speed", [1.0, 2.5])
def test_browser_essay_preset_revision_and_pause_cancel(page, speed):
    params = gui_state.collect_parameters(
        presets.get_preset("essay").to_gui_parameters()
    )
    params.update(seed=42)
    record = pipeline.generate(_ESSAY_TEXT, **params)
    assert record["metadata"]["composition"] == "essay"

    expected = ""
    snapshots = []
    for k in record["keystrokes"]:
        expected = expected[:-1] if k["kind"] == "backspace" else expected + k["char"]
        snapshots.append(expected)

    review_intervals = [iv for iv in record["intervals"] if iv["role"] == "review"]
    assert len(review_intervals) == 1
    review_pause_ms = review_intervals[0]["duration_ms"]
    assert review_pause_ms >= 2000.0

    keystrokes = record["keystrokes"]
    first_rev_del = next(
        i for i, k in enumerate(keystrokes) if k["role"] == "revision_delete"
    )
    rev_del_end = next(
        i
        for i in range(first_rev_del, len(keystrokes))
        if keystrokes[i]["role"] != "revision_delete"
    )
    rev_retype_end = next(
        i
        for i in range(rev_del_end, len(keystrokes))
        if keystrokes[i]["role"] != "revision_retype"
    )
    assert keystrokes[first_rev_del]["keydown_ms"] - keystrokes[first_rev_del - 1]["keyup_ms"] == pytest.approx(
        review_pause_ms, abs=1.0
    )

    draft_before_repair = snapshots[first_rev_del - 1]
    after_delete = snapshots[rev_del_end - 1]
    after_retype = snapshots[rev_retype_end - 1]
    deleted_word = draft_before_repair[len(after_delete):]
    retyped_word = after_retype[len(after_delete):]
    assert deleted_word == "case."
    assert retyped_word == "example."
    assert deleted_word != retyped_word

    result = docs_emitter.replay_in_page(page, record, speed=speed)
    actual, edits, held = page.evaluate("[read(), edits, Array.from(held)]")
    page.reload()
    reopened = page.evaluate("read()")
    print(
        f"essay speed={speed} full={result} review_pause_ms={review_pause_ms:.3f} "
        f"revision={deleted_word!r}->{retyped_word!r} edits={len(edits)} "
        f"actual={actual!r} reopened={reopened!r} held={held}"
    )
    assert not result["aborted"] and not held
    assert result["dispatched"] == 2 * len(keystrokes)
    assert actual == reopened == _ESSAY_TEXT
    assert edits == snapshots
    draft_idx = edits.index(draft_before_repair)
    deleted_idx = edits.index(after_delete, draft_idx + 1)
    retyped_idx = edits.index(after_retype, deleted_idx + 1)
    assert (draft_idx, deleted_idx, retyped_idx) == (
        first_rev_del - 1,
        rev_del_end - 1,
        rev_retype_end - 1,
    )

    # Reset editor storage and cancel during the review pause before the repair.
    page.evaluate("localStorage.clear()")
    page.reload()
    assert page.evaluate("[read(), edits, Array.from(held)]") == ["", [], []]

    pause_seen_at = None
    last_check = 0.0
    pause_dwell_s = min(0.35, (review_pause_ms / 1000.0) / speed * 0.25)

    def cancel_during_review_pause() -> bool:
        nonlocal pause_seen_at, last_check
        now = time.perf_counter()
        if pause_seen_at is not None:
            return (now - pause_seen_at) >= pause_dwell_s
        if (now - last_check) < 0.04:
            return False
        last_check = now
        text_now, held_count = page.evaluate("[read(), held.size]")
        if text_now == draft_before_repair and held_count == 0:
            pause_seen_at = time.perf_counter()
        return False

    cancelled = docs_emitter.replay_in_page(
        page, record, speed=speed, should_abort=cancel_during_review_pause
    )
    assert pause_seen_at is not None
    abort_after_pause_s = time.perf_counter() - pause_seen_at
    page.wait_for_timeout(300)
    partial, cancel_edits, cancel_held = page.evaluate(
        "[read(), edits, Array.from(held)]"
    )
    page.reload()
    reopened_partial = page.evaluate("read()")
    print(
        f"essay speed={speed} cancelled={cancelled} abort_after_pause_s={abort_after_pause_s:.3f} "
        f"partial={partial!r} reopened_partial={reopened_partial!r} held={cancel_held}"
    )
    assert cancelled["aborted"] and not cancel_held
    assert cancelled["dispatched"] == 2 * first_rev_del
    assert pause_dwell_s <= abort_after_pause_s < (review_pause_ms / 1000.0) / speed
    assert partial == reopened_partial == draft_before_repair
    assert cancel_edits == snapshots[:first_rev_del]
