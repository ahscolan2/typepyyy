"""Opt-in real Quill / Chrome integration. See docs/live-testing.md."""

from itertools import pairwise
import os
from pathlib import Path

import pytest

from typepyyy import docs_emitter, pipeline

_DIST = os.environ.get("TYPEPYYY_QUILL_DIST")
pytestmark = pytest.mark.skipif(not _DIST, reason="requires a local Quill distribution and Chrome")
_TEXT = "NASA! A café.\nBook 42?"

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
