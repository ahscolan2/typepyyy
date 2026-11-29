"""
Project Typepyyy - Google Docs emitter

Replays a generated record into a real Google Docs document over the Chrome
DevTools Protocol, dispatching the same rawKeyDown/char/keyUp sequence a
physical keyboard would produce.

Playwright is an optional dependency of the project as a whole and is
imported lazily inside emit_to_google_docs(); without it, this module still
imports cleanly and its key mapping stays unit-testable:

    pip install ".[docs]" && playwright install chromium
"""

import contextlib
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Optional
from urllib.parse import urlparse

from typepyyy.emit_common import (
    SHIFTED_TO_BASE,
    ReplayCancelled,
    finite_number,
    iter_timeline,
    run_timeline,
    validate_live_text,
)
from typepyyy.presets import get_default_browser_profile_dir

DOCS_EDIT_URL = "https://docs.google.com/document/d/{doc_id}/edit"
DOCS_ACCOUNT_EDIT_URL = "https://docs.google.com/document/u/{account}/d/{doc_id}/edit"

# The main text surface of the Google Docs editor.
EDITOR_SELECTOR = ".kix-appview-editor"

# CDP modifier bit for Shift (Alt=1, Ctrl=2, Meta=4, Shift=8).
_SHIFT_MODIFIER = 8

# Symbol keys by their unshifted character: (CDP code, Windows virtual-key
# code). US QWERTY, matching the keyboard the timing model is built on.
_SYMBOL_KEYS = {
    "`": ("Backquote", 192),
    "-": ("Minus", 189),
    "=": ("Equal", 187),
    "[": ("BracketLeft", 219),
    "]": ("BracketRight", 221),
    "\\": ("Backslash", 220),
    ";": ("Semicolon", 186),
    "'": ("Quote", 222),
    ",": ("Comma", 188),
    ".": ("Period", 190),
    "/": ("Slash", 191),
}

_SHIFTED_CHARS = SHIFTED_TO_BASE

_SHIFT_DESCRIPTOR = {
    "code": "ShiftLeft",
    "key": "Shift",
    "windowsVirtualKeyCode": 16,
    "nativeVirtualKeyCode": 16,
    "shift": False,
    "text": None,
}

_BACKSPACE_DESCRIPTOR = {
    "code": "Backspace",
    "key": "Backspace",
    "windowsVirtualKeyCode": 8,
    "nativeVirtualKeyCode": 8,
    "shift": False,
    "text": None,
}

_NAMED_KEYS = {
    "\n": {"code": "Enter", "key": "Enter", "windowsVirtualKeyCode": 13,
           "nativeVirtualKeyCode": 13, "shift": False, "text": "\r"},
    "\t": {"code": "Tab", "key": "Tab", "windowsVirtualKeyCode": 9,
           "nativeVirtualKeyCode": 9, "shift": False, "text": None},
    " ": {"code": "Space", "key": " ", "windowsVirtualKeyCode": 32,
          "nativeVirtualKeyCode": 32, "shift": False, "text": " "},
}

_DOC_PATH_RE = re.compile(
    r"/document/(?:u/([0-9]+)/)?d/([A-Za-z0-9_-]+)(?:/.*)?",
    re.ASCII,
)
_PUBLISHED_DOC_RE = re.compile(
    r"/document/(?:u/[0-9]+/)?d/e/.*",
    re.ASCII,
)

# Transient navigation errors raised by Playwright while the user completes
# interactive OAuth redirects on accounts.google.com.
_TRANSIENT_NAV_FRAGMENTS = (
    "execution context was destroyed",
    "frame was detached",
    "cannot find context",
    "navigation",
)

# Save-status selectors: includes locale-independent Docs cloud status icons as
# well as English aria/tooltip fallbacks.
_SAVED_SELECTORS = (
    '.docs-save-indicator-badge[aria-label]:visible',
    '[aria-label*="Saved to Drive"]:visible',
    '[aria-label*="All changes saved"]:visible',
    '[data-tooltip*="Saved to Drive"]:visible',
    '[data-tooltip*="All changes saved"]:visible',
)
_SAVING_SELECTORS = (
    '[aria-label*="Saving"]:visible',
    '[data-tooltip*="Saving"]:visible',
    '.docs-save-indicator-saving:visible',
)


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


def descriptor_for(char: str) -> dict[str, Any]:
    """The physical key that produces `char`, as a CDP field set."""
    if not isinstance(char, str) or len(char) != 1:
        raise ValueError("a browser key must contain exactly one character")
    if char in _NAMED_KEYS:
        return dict(_NAMED_KEYS[char])

    shift = False
    base = char
    if char in _SHIFTED_CHARS:
        base = _SHIFTED_CHARS[char]
        shift = True

    if "a" <= base <= "z" or "A" <= base <= "Z":
        code = f"Key{base.upper()}"
        vk = ord(base.upper())
        if base.isupper():
            shift = True
    elif len(base) == 1 and "0" <= base <= "9":
        code = f"Digit{base}"
        vk = ord(base)
    elif base in _SYMBOL_KEYS:
        code, vk = _SYMBOL_KEYS[base]
    else:
        code, vk, shift = "", 0, False

    return {
        "code": code,
        "key": char,
        "windowsVirtualKeyCode": vk,
        "nativeVirtualKeyCode": vk,
        "shift": shift,
        "text": char,
    }


def _key_event(
    event_type: str,
    desc: dict[str, Any],
    *,
    modifiers: int = 0,
    location: Optional[int] = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "type": event_type,
        "key": desc["key"],
        "code": desc["code"],
        "windowsVirtualKeyCode": desc["windowsVirtualKeyCode"],
        "nativeVirtualKeyCode": desc["nativeVirtualKeyCode"],
    }
    if modifiers:
        payload["modifiers"] = modifiers
    if location is not None:
        payload["location"] = location
    return payload


def payloads_for(
    keystroke: dict[str, Any],
    event: str,
    *,
    include_shift_key: bool = True,
) -> list[dict[str, Any]]:
    """CDP payloads for one keydown/keyup of `keystroke`, in order."""
    if event not in ("down", "up"):
        raise ValueError(f"event must be 'down' or 'up', got {event!r}")

    if keystroke["kind"] == "backspace":
        return [_key_event("rawKeyDown" if event == "down" else "keyUp",
                           _BACKSPACE_DESCRIPTOR)]

    desc = descriptor_for(keystroke["char"])
    modifiers = _SHIFT_MODIFIER if desc["shift"] else 0

    if event == "down":
        payloads = []
        if desc["shift"] and include_shift_key:
            payloads.append(
                _key_event(
                    "rawKeyDown",
                    _SHIFT_DESCRIPTOR,
                    modifiers=_SHIFT_MODIFIER,
                    location=1,
                )
            )
        payloads.append(_key_event("rawKeyDown", desc, modifiers=modifiers))
        if desc["text"] is not None:
            char_event = _key_event("char", desc, modifiers=modifiers)
            char_event["text"] = desc["text"]
            payloads.append(char_event)
        return payloads

    payloads = [_key_event("keyUp", desc, modifiers=modifiers)]
    if desc["shift"] and include_shift_key:
        payloads.append(_key_event("keyUp", _SHIFT_DESCRIPTOR, location=1))
    return payloads


def parse_doc_target(value: str) -> tuple[str, Optional[str]]:
    """Parse a Google Docs ID or URL into `(doc_id, optional_account_index)`."""
    if not isinstance(value, str):
        raise ValueError("doc_id must be a Google Docs URL or document ID")
    value = value.strip()
    if value.lower().startswith(("https://", "http://")):
        parsed = urlparse(value)
        try:
            port = parsed.port
        except ValueError as exc:
            raise ValueError(
                "expected an https://docs.google.com/document/d/... URL"
            ) from exc
        if (
            parsed.scheme.lower() != "https"
            or (parsed.hostname or "").lower() != "docs.google.com"
            or port not in (None, 443)
            or parsed.username is not None
            or parsed.password is not None
        ):
            raise ValueError("expected an https://docs.google.com/document/d/... URL")
        if _PUBLISHED_DOC_RE.fullmatch(parsed.path):
            raise ValueError(
                "published-to-web Google Docs URLs (/document/d/e/...) are read-only; "
                "pass an editing URL (/document/d/<id>/edit)"
            )
        match = _DOC_PATH_RE.fullmatch(parsed.path)
        if not match:
            raise ValueError("expected an https://docs.google.com/document/d/... URL")
        return match.group(2), match.group(1)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value, re.ASCII):
        raise ValueError("doc_id must be a Google Docs URL or document ID")
    return value, None


def normalize_doc_id(value: str) -> str:
    """Accept a document ID or a Google Docs editing URL."""
    doc_id, _account = parse_doc_target(value)
    return doc_id


def is_expected_doc_url(current_url: str, expected_doc_id: str) -> bool:
    """True if `current_url` is an https Google Docs URL for `expected_doc_id`."""
    if not isinstance(current_url, str) or not current_url:
        return False
    try:
        parsed_id, _account = parse_doc_target(current_url)
    except ValueError:
        return False
    return parsed_id == expected_doc_id


def _prepare_profile_dir(profile_dir: Optional[str]) -> Path:
    """Validate and create a private persistent browser profile directory."""
    if profile_dir is None:
        resolved = get_default_browser_profile_dir().expanduser().resolve()
    else:
        if not isinstance(profile_dir, str) or not profile_dir.strip():
            raise ValueError("profile_dir must be a non-empty directory path")
        resolved = Path(profile_dir.strip()).expanduser().resolve()
    if resolved.exists() and not resolved.is_dir():
        raise ValueError(f"profile_dir must be a directory, not a file: {resolved}")
    resolved.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        try:
            os.chmod(resolved, 0o700)
        except OSError:
            pass
    return resolved


def replay_in_page(
    page,
    record,
    *,
    speed: float = 1.0,
    max_gap_s: Optional[float] = None,
    should_abort: Optional[Callable[[], bool]] = None,
    expected_doc_id: Optional[str] = None,
    events: Optional[list] = None,
) -> dict[str, Any]:
    """Replay into an already focused Chromium editor, releasing keys on exit."""
    if events is None:
        events = list(iter_timeline(record, speed=speed, max_gap_s=max_gap_s))
        validate_live_text(record)

    def url_mismatch() -> bool:
        if expected_doc_id is None:
            return False
        current = getattr(page, "url", None)
        if not isinstance(current, str):
            return False
        return not is_expected_doc_url(current, expected_doc_id)

    def cancelled() -> bool:
        return (
            page.is_closed()
            or url_mismatch()
            or (should_abort is not None and should_abort())
        )

    if cancelled():
        return {"dispatched": 0, "aborted": True, "duration_s": 0.0}
    cdp = page.context.new_cdp_session(page)
    held: dict[int, dict[str, Any]] = {}
    shift_refcount = 0

    def dispatch(event: str, key: dict[str, Any]) -> None:
        nonlocal shift_refcount
        needs_shift = (
            key["kind"] != "backspace" and descriptor_for(key["char"])["shift"]
        )
        if event == "down":
            held[id(key)] = key
            include_shift = needs_shift and shift_refcount == 0
            if needs_shift:
                shift_refcount += 1
        else:
            if needs_shift:
                shift_refcount = max(0, shift_refcount - 1)
            include_shift = needs_shift and shift_refcount == 0
        try:
            for payload in payloads_for(key, event, include_shift_key=include_shift):
                if cancelled():
                    raise ReplayCancelled()
                cdp.send("Input.dispatchKeyEvent", payload)
        except Exception as exc:
            if cancelled():
                raise ReplayCancelled() from exc
            raise
        if event == "up":
            held.pop(id(key), None)

    try:
        return run_timeline(events, dispatch, should_abort=cancelled)
    finally:
        for key in list(held.values()):
            for payload in payloads_for(key, "up", include_shift_key=False):
                with contextlib.suppress(BaseException):
                    cdp.send("Input.dispatchKeyEvent", payload)
        if shift_refcount > 0 or any(
            k["kind"] != "backspace" and descriptor_for(k["char"])["shift"]
            for k in held.values()
        ):
            with contextlib.suppress(BaseException):
                cdp.send(
                    "Input.dispatchKeyEvent",
                    _key_event("keyUp", _SHIFT_DESCRIPTOR, location=1),
                )
        with contextlib.suppress(BaseException):
            cdp.detach()


def _is_transient_nav_error(exc: Exception) -> bool:
    detail = str(exc).lower()
    return any(fragment in detail for fragment in _TRANSIENT_NAV_FRAGMENTS)


def _is_doc_saved(page, save_response_seen: bool) -> bool:
    """Check whether Google Docs shows a visible saved state and is not saving."""
    try:
        for selector in _SAVING_SELECTORS:
            if page.locator(selector).count():
                return False
        for selector in _SAVED_SELECTORS:
            if page.locator(selector).count():
                return True
        if save_response_seen:
            return True
    except Exception:
        return False
    return False


def emit_to_google_docs(
    record: dict[str, Any],
    *,
    doc_id: str,
    speed: float = 1.0,
    max_gap_s: Optional[float] = None,
    headless: bool = False,
    profile_dir: Optional[str] = None,
    browser_channel: str = "chromium",
    editor_timeout_s: float = 300.0,
    should_abort: Optional[Callable[[], bool]] = None,
    on_status: Optional[Callable[[str], None]] = None,
) -> dict[str, Any]:
    """Replay `record` into the Google Docs document `doc_id`.

    Launches Chromium with a persistent profile (`profile_dir`) so a Google
    sign-in survives between runs. Replays the record's keystroke clock at
    `speed`, shortening silences longer than `max_gap_s` seconds if given.

    Returns a summary dict: {"emitter", "doc_id", "url", "keystrokes",
    "dispatched", "aborted", "duration_s", "saved"}.
    """
    doc_id, account_index = parse_doc_target(doc_id)
    editor_timeout_s = finite_number(editor_timeout_s, "editor_timeout_s", positive=True)
    if browser_channel not in ("chromium", "chrome", "msedge"):
        raise ValueError("browser_channel must be chromium, chrome or msedge")
    events = list(iter_timeline(record, speed=speed, max_gap_s=max_gap_s))
    validate_live_text(record)
    keystrokes = record.get("keystrokes", [])
    url = (
        DOCS_ACCOUNT_EDIT_URL.format(account=account_index, doc_id=doc_id)
        if account_index is not None
        else DOCS_EDIT_URL.format(doc_id=doc_id)
    )

    def status(message: str) -> None:
        _safe_stderr_print(f"Typepyyy: {message}")
        if on_status:
            on_status(message)

    page = None

    def cancelled() -> bool:
        return (
            (should_abort is not None and should_abort())
            or (page is not None and page.is_closed())
        )

    clock: dict[str, Any] = {"dispatched": 0, "aborted": False, "duration_s": 0.0}
    saved = False
    typing_started = False
    closed_before_cleanup = False

    if cancelled():
        return {
            "emitter": "docs", "doc_id": doc_id, "url": url,
            "keystrokes": len(keystrokes), "dispatched": 0,
            "aborted": True, "duration_s": 0.0, "saved": False,
        }
    if not events:
        return {
            "emitter": "docs", "doc_id": doc_id, "url": url,
            "keystrokes": 0, "dispatched": 0,
            "aborted": False, "duration_s": 0.0, "saved": True,
        }

    resolved_profile = _prepare_profile_dir(profile_dir)

    try:
        from playwright.sync_api import (
            Error as PlaywrightError,
            TimeoutError as PlaywrightTimeoutError,
            sync_playwright,
        )
    except ImportError as exc:
        raise ImportError(
            'Emitting to Google Docs requires Playwright: '
            'pip install ".[docs]" && playwright install chromium'
        ) from exc

    try:
        if cancelled():
            clock["aborted"] = True
        else:
            with sync_playwright() as playwright:
                status("Opening Google Docs. Sign in in the browser if needed.")
                launch_kwargs: dict[str, Any] = {
                    "headless": headless,
                    "chromium_sandbox": True,
                }
                # Omit `channel` for bundled Chromium so Playwright 1.40-1.48
                # (which predate channel="chromium") work seamlessly.
                if browser_channel != "chromium":
                    launch_kwargs["channel"] = browser_channel
                context = playwright.chromium.launch_persistent_context(
                    str(resolved_profile), **launch_kwargs
                )
                try:
                    page = context.pages[0] if context.pages else context.new_page()
                    if cancelled():
                        raise ReplayCancelled()
                    goto_timeout_ms = min(30_000, max(1_000, int(editor_timeout_s * 1000)))
                    page.goto(url, wait_until="domcontentloaded", timeout=goto_timeout_ms)
                    deadline = time.monotonic() + editor_timeout_s
                    while not cancelled():
                        if time.monotonic() >= deadline:
                            raise RuntimeError(
                                "Google Docs was not ready before the timeout. Check sign-in and edit "
                                "access. If Google rejects automated sign-in, use desktop replay in "
                                "your normal browser. Increase --editor-timeout-s for more login time."
                            )
                        current_url = getattr(page, "url", None)
                        if isinstance(current_url, str) and not is_expected_doc_url(
                            current_url, doc_id
                        ):
                            # User is still signing in or on another URL; wait
                            # until the browser returns to the requested document.
                            try:
                                page.wait_for_timeout(250)
                            except PlaywrightError as exc:
                                if not _is_transient_nav_error(exc):
                                    raise
                            continue
                        try:
                            page.wait_for_selector(EDITOR_SELECTOR, timeout=500)
                            if cancelled():
                                break
                            editor = page.frame_locator('.docs-texteventtarget-iframe').locator(
                                '[contenteditable="true"]'
                            )
                            editor.wait_for(state="attached", timeout=500)
                            if not editor.is_editable(timeout=500):
                                page.wait_for_timeout(100)
                                continue
                            if cancelled():
                                break
                            current_url = getattr(page, "url", None)
                            if isinstance(current_url, str) and not is_expected_doc_url(
                                current_url, doc_id
                            ):
                                continue
                            page.locator(EDITOR_SELECTOR).click(timeout=500)
                            if cancelled():
                                break
                            editor.focus(timeout=500)
                            break
                        except PlaywrightTimeoutError:
                            continue
                        except PlaywrightError as exc:
                            if _is_transient_nav_error(exc) and not page.is_closed():
                                continue
                            raise

                    if cancelled():
                        clock["aborted"] = True
                    else:
                        current_url = getattr(page, "url", None)
                        if isinstance(current_url, str) and not is_expected_doc_url(
                            current_url, doc_id
                        ):
                            raise RuntimeError(
                                "Google Docs browser navigated away from the requested document "
                                "before typing began."
                            )
                        save_response_seen = False

                        def _on_response(response) -> None:
                            nonlocal save_response_seen
                            with contextlib.suppress(Exception):
                                resp_url = str(getattr(response, "url", ""))
                                status_code = getattr(response, "status", 0)
                                if (
                                    "/document/" in resp_url
                                    and "/save" in resp_url
                                    and 200 <= int(status_code) < 300
                                ):
                                    save_response_seen = True

                        on_fn = getattr(page, "on", None)
                        if callable(on_fn):
                            with contextlib.suppress(Exception):
                                on_fn("response", _on_response)

                        typing_started = True
                        page.keyboard.press(
                            "Meta+ArrowDown" if sys.platform == "darwin" else "Control+End"
                        )
                        status(
                            f"Appending {len(keystrokes)} keystrokes. "
                            "Press Stop replay or Ctrl+C to cancel."
                        )
                        clock = replay_in_page(
                            page,
                            record,
                            speed=speed,
                            max_gap_s=max_gap_s,
                            should_abort=cancelled,
                            expected_doc_id=doc_id,
                            events=events,
                        )
                        if not clock["aborted"]:
                            status("Typing finished. Waiting for Google Docs to save...")
                            # Allow Docs' client debounce to trigger a save before
                            # checking visible save indicators or /save responses.
                            page.wait_for_timeout(1200)
                            save_deadline = time.monotonic() + 30
                            while not cancelled() and time.monotonic() < save_deadline:
                                if _is_doc_saved(page, save_response_seen):
                                    saved = True
                                    break
                                page.wait_for_timeout(250)
                            if cancelled():
                                clock["aborted"] = True
                            elif not saved:
                                raise RuntimeError(
                                    "Typing finished, but Google Docs did not confirm saving within 30 seconds. "
                                    "Check the document before replaying again to avoid duplicate text."
                                )
                finally:
                    closed_before_cleanup = page is not None and page.is_closed()
                    try:
                        context.close()
                    except PlaywrightError:
                        pass
    except (KeyboardInterrupt, ReplayCancelled):
        clock["aborted"] = True
    except PlaywrightError as exc:
        if closed_before_cleanup or (should_abort is not None and should_abort()):
            clock["aborted"] = True
        else:
            warning = (
                "Check the document before retrying; some text may already have been typed. "
                if typing_started
                else "No text was typed into the document. "
            )
            raise RuntimeError(
                f"Google Docs replay failed. {warning}"
                "Close other browsers using the Typepyyy profile. "
                f"Browser detail: {exc}"
            ) from exc

    aborted = clock["aborted"]
    state = "aborted" if aborted else "finished"
    status(f"{state}: {clock['dispatched']} key events in {clock['duration_s']:.1f}s")

    return {
        "emitter": "docs",
        "doc_id": doc_id,
        "url": url,
        "keystrokes": len(keystrokes),
        "dispatched": clock["dispatched"],
        "aborted": aborted,
        "duration_s": clock["duration_s"],
        "saved": saved,
    }
