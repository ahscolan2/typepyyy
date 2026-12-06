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
import errno
import os
from pathlib import Path
import re
import stat
import sys
import time
from typing import Any, Callable, Optional
from urllib.parse import parse_qs, urlparse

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
_BASE_TO_SHIFTED: dict[str, str] = {
    base: shifted for shifted, base in SHIFTED_TO_BASE.items()
}

_SHIFT_DESCRIPTOR = {
    "code": "ShiftLeft",
    "key": "Shift",
    "windowsVirtualKeyCode": 16,
    "nativeVirtualKeyCode": 160,
    "shift": False,
    "text": None,
}

_SHIFT_RIGHT_DESCRIPTOR = {
    "code": "ShiftRight",
    "key": "Shift",
    "windowsVirtualKeyCode": 16,
    "nativeVirtualKeyCode": 161,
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

_WORKSPACE_PREFIX = r"(?:/a/[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)?"
_DOC_PATH_RE = re.compile(
    rf"{_WORKSPACE_PREFIX}/document/(?:u/([0-9]+)/)?d/([A-Za-z0-9_-]+)(?:/(.*))?",
    re.ASCII,
)
_PUBLISHED_DOC_RE = re.compile(
    rf"{_WORKSPACE_PREFIX}/document/(?:u/[0-9]+/)?d/e/.*",
    re.ASCII,
)
_EDIT_DOC_PATH_RE = re.compile(
    rf"{_WORKSPACE_PREFIX}/document/(?:u/[0-9]+/)?d/([A-Za-z0-9_-]+)(?:/(?:edit/?)?)?",
    re.ASCII,
)
_NON_EDIT_SUFFIX_RE = re.compile(
    r"(?:preview|export|pub)(?:/.*)?",
    re.ASCII | re.IGNORECASE,
)

# Transient navigation errors raised by Playwright while the user completes
# interactive OAuth redirects on accounts.google.com.
_TRANSIENT_NAV_FRAGMENTS = (
    "execution context was destroyed",
    "frame was detached",
    "cannot find context",
    "navigation",
)

# Save-status selectors: require a positive saved state and exclude active
# saving, offline, reconnecting, or error indicators.
_SAVED_SELECTORS = (
    (
        '.docs-save-indicator-badge'
        ':not(.docs-save-indicator-saving)'
        ':not(.docs-save-indicator-offline)'
        ':not(.docs-save-indicator-error)'
        '[aria-label*="Saved" i]'
        ':not([aria-label*="not saved" i])'
        ':not([aria-label*="not be saved" i])'
        ':not([aria-label*="unsaved" i]):visible'
    ),
    '[aria-label*="Saved to Drive"]:visible',
    '[aria-label*="All changes saved"]:visible',
    '[data-tooltip*="Saved to Drive"]:visible',
    '[data-tooltip*="All changes saved"]:visible',
)
_SAVING_SELECTORS = (
    '[aria-label*="Saving"]:visible',
    '[data-tooltip*="Saving"]:visible',
    '.docs-save-indicator-saving:visible',
    '.docs-save-indicator-badge:not(.docs-save-indicator-saving)[aria-label*="Offline" i]:visible',
    '.docs-save-indicator-badge:not(.docs-save-indicator-saving)[aria-label*="Unable to save" i]:visible',
    '.docs-save-indicator-badge:not(.docs-save-indicator-saving)[aria-label*="Reconnecting" i]:visible',
    '.docs-save-indicator-badge:not(.docs-save-indicator-saving)[aria-label*="not saved" i]:visible',
    '.docs-save-indicator-badge:not(.docs-save-indicator-saving)[aria-label*="not be saved" i]:visible',
    '.docs-save-indicator-badge:not(.docs-save-indicator-saving)[aria-label*="unsaved" i]:visible',
    '.docs-save-indicator-offline:not(.docs-save-indicator-saving):visible',
    '.docs-save-indicator-error:not(.docs-save-indicator-saving):visible',
)

# Playwright event-loop pumping intervals during live replay.
_PUMP_IDLE_INTERVAL_S = 0.150
_PUMP_PRE_DISPATCH_GAP_S = 0.050

_safe_stderr_print = safe_stderr_print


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
            char_event["unmodifiedText"] = desc["text"]
            payloads.append(char_event)
        return payloads

    payloads = [_key_event("keyUp", desc, modifiers=modifiers)]
    if desc["shift"] and include_shift_key:
        payloads.append(_key_event("keyUp", _SHIFT_DESCRIPTOR, location=1))
    return payloads


def _shift_payload(event: str, side: str = "left") -> dict[str, Any]:
    """Build a CDP ShiftLeft/ShiftRight rawKeyDown or keyUp payload."""
    desc = _SHIFT_RIGHT_DESCRIPTOR if side == "right" else _SHIFT_DESCRIPTOR
    location = 2 if side == "right" else 1
    if event == "down":
        return _key_event(
            "rawKeyDown",
            desc,
            modifiers=_SHIFT_MODIFIER,
            location=location,
        )
    return _key_event("keyUp", desc, location=location)


def _held_slot(key: dict[str, Any]) -> tuple[str, str]:
    """Stable physical-key identifier for tracking currently pressed keys."""
    if key["kind"] == "backspace":
        return ("backspace", "")
    return ("key", physical_key(key["char"]))


def _unshifted_keyup_payload(key: dict[str, Any]) -> dict[str, Any]:
    """Build a DOM-consistent unshifted keyUp payload after early Shift release."""
    base_desc = descriptor_for(physical_key(key["char"]))
    return _key_event("keyUp", base_desc, modifiers=0)


def _shifted_keyup_payload(key: dict[str, Any]) -> dict[str, Any]:
    """Build a DOM-consistent shifted keyUp payload while Shift is actively held."""
    if key["kind"] == "backspace":
        return _key_event("keyUp", _BACKSPACE_DESCRIPTOR, modifiers=_SHIFT_MODIFIER)
    char = key["char"]
    if "a" <= char <= "z":
        shifted_char = char.upper()
    else:
        shifted_char = _BASE_TO_SHIFTED.get(char, char)
    desc = descriptor_for(shifted_char)
    return _key_event("keyUp", desc, modifiers=_SHIFT_MODIFIER)


def parse_doc_target(value: str) -> tuple[str, Optional[str]]:
    """Parse a Google Docs ID or URL into `(doc_id, optional_account_index)`."""
    if not isinstance(value, str):
        raise ValueError("doc_id must be a Google Docs URL or document ID")
    raw_stripped = value.strip()
    if any(ord(c) < 0x20 or c == "\x7f" or c.isspace() for c in raw_stripped):
        raise ValueError(
            "doc_id must be a Google Docs URL or document ID "
            "(no whitespace or control characters)"
        )
    if raw_stripped.lower().startswith(("https://", "http://")):
        parsed = urlparse(raw_stripped)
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
        suffix = match.group(3)
        if suffix and _NON_EDIT_SUFFIX_RE.fullmatch(suffix):
            raise ValueError(
                "non-edit Google Docs URLs (/preview, /export, /pub) are read-only; "
                "pass an editing URL (/document/d/<id>/edit)"
            )
        return match.group(2), match.group(1)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", raw_stripped, re.ASCII):
        raise ValueError("doc_id must be a Google Docs URL or document ID")
    return raw_stripped, None


def normalize_doc_id(value: str) -> str:
    """Accept a document ID or a Google Docs editing URL."""
    doc_id, _account = parse_doc_target(value)
    return doc_id


def is_expected_doc_url(current_url: str, expected_doc_id: str) -> bool:
    """True if `current_url` is an editable https Google Docs URL for `expected_doc_id`."""
    if not isinstance(current_url, str) or not current_url:
        return False
    stripped = current_url.strip(" ")
    if any(ord(c) < 0x20 or c == "\x7f" or c.isspace() for c in stripped):
        return False
    if not stripped.lower().startswith("https://"):
        return False
    try:
        parsed_id, _account = parse_doc_target(stripped)
    except ValueError:
        return False
    if parsed_id != expected_doc_id:
        return False
    parsed = urlparse(stripped)
    if parsed.params or "%" in parsed.path or ".." in parsed.path:
        return False
    match = _EDIT_DOC_PATH_RE.fullmatch(parsed.path)
    return bool(match and match.group(1) == expected_doc_id)


def _prepare_profile_dir(profile_dir: Optional[str]) -> Path:
    """Validate and create a private persistent browser profile directory."""
    if profile_dir is None:
        candidate = get_default_browser_profile_dir().expanduser()
    else:
        if not isinstance(profile_dir, str) or not profile_dir.strip():
            raise ValueError("profile_dir must be a non-empty directory path")
        raw_profile = profile_dir.strip()
        if "\x00" in raw_profile:
            raise ValueError("profile_dir must not contain NUL bytes")
        candidate = Path(raw_profile).expanduser()

    isjunction = getattr(os.path, "isjunction", None)
    if candidate.is_symlink() or (callable(isjunction) and isjunction(candidate)):
        raise ValueError(f"profile_dir must not be a symlink or junction: {candidate}")
    candidate = Path(os.path.abspath(candidate))
    if candidate.is_symlink() or (callable(isjunction) and isjunction(candidate)):
        raise ValueError(f"profile_dir must not be a symlink or junction: {candidate}")
    if candidate.exists() and not candidate.is_dir():
        raise ValueError(f"profile_dir must be a directory, not a file: {candidate}")

    candidate.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name == "posix":
        flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_DIRECTORY", 0)
        )
        try:
            fd = os.open(candidate, flags)
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                raise ValueError(
                    f"profile_dir must be a real directory, not a symlink or file: {candidate}"
                ) from exc
            raise
        try:
            st = os.fstat(fd)
            if not stat.S_ISDIR(st.st_mode):
                raise ValueError(
                    f"profile_dir must be a directory, not a file: {candidate}"
                )
            if hasattr(os, "fchmod"):
                try:
                    os.fchmod(fd, 0o700)
                except OSError:
                    pass
        finally:
            os.close(fd)
    return candidate.resolve()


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
    if record is not None:
        validate_live_text(record, target="docs")
    if events is None:
        events = list(iter_execution_timeline(record, speed=speed, max_gap_s=max_gap_s))
    else:
        events = list(events)

    has_explicit_modifiers = any(
        isinstance(payload, dict) and payload.get("kind") == "modifier"
        for _offset, _ev, payload in events
    )

    url_changed = False
    last_pump_at = time.perf_counter()

    def _pump_page(*, min_interval_s: float = _PUMP_IDLE_INTERVAL_S) -> None:
        nonlocal last_pump_at
        now = time.perf_counter()
        if (now - last_pump_at) < min_interval_s:
            return
        last_pump_at = now
        wait_fn = getattr(page, "wait_for_timeout", None)
        if callable(wait_fn) and not page.is_closed():
            with contextlib.suppress(Exception):
                wait_fn(0)

    def url_mismatch() -> bool:
        nonlocal url_changed
        if expected_doc_id is None:
            return False
        current = getattr(page, "url", None)
        if not isinstance(current, str):
            return False
        if not is_expected_doc_url(current, expected_doc_id):
            url_changed = True
            return True
        return False

    def cancelled() -> bool:
        return (
            page.is_closed()
            or url_mismatch()
            or (should_abort is not None and should_abort())
        )

    if cancelled():
        early: dict[str, Any] = {"dispatched": 0, "aborted": True, "duration_s": 0.0}
        if url_changed:
            early["reason"] = "url_changed"
        return early
    cdp = page.context.new_cdp_session(page)
    held: dict[tuple[str, str], dict[str, Any]] = {}
    held_shifts: set[str] = set()
    shift_refcount = 0

    def dispatch(event: str, key: dict[str, Any]) -> None:
        nonlocal shift_refcount, last_pump_at
        _pump_page(min_interval_s=_PUMP_PRE_DISPATCH_GAP_S)
        if key.get("kind") == "modifier" and key.get("modifier") == "shift":
            side = key.get("side", "left")
            if side not in ("left", "right"):
                side = "left"
            if cancelled():
                raise ReplayCancelled()
            payload = _shift_payload(event, side)
            if event == "down":
                held_shifts.add(side)
            try:
                cdp.send("Input.dispatchKeyEvent", payload)
                last_pump_at = time.perf_counter()
            except Exception as exc:
                if cancelled():
                    raise ReplayCancelled() from exc
                raise
            if event == "up":
                held_shifts.discard(side)
            return

        slot = _held_slot(key)
        needs_shift = (
            key["kind"] != "backspace" and descriptor_for(key["char"])["shift"]
        )
        if has_explicit_modifiers:
            if event == "down":
                payloads = payloads_for(key, "down", include_shift_key=False)
            elif held_shifts:
                payloads = [_shifted_keyup_payload(key)]
            elif needs_shift:
                payloads = [_unshifted_keyup_payload(key)]
            else:
                payloads = payloads_for(key, "up", include_shift_key=False)
            include_shift = False
        else:
            if event == "down":
                include_shift = needs_shift and shift_refcount == 0
                payloads = payloads_for(key, "down", include_shift_key=include_shift)
            elif not needs_shift and held_shifts:
                include_shift = False
                payloads = [_shifted_keyup_payload(key)]
            else:
                include_shift = needs_shift and shift_refcount <= 1
                payloads = payloads_for(key, "up", include_shift_key=include_shift)

        try:
            for payload in payloads:
                if cancelled():
                    raise ReplayCancelled()
                ev_type = payload["type"]
                code = payload["code"]
                if ev_type == "rawKeyDown":
                    if code == "ShiftLeft":
                        held_shifts.add("left")
                        shift_refcount += 1
                    elif code == "ShiftRight":
                        held_shifts.add("right")
                        shift_refcount += 1
                    else:
                        held[slot] = key
                        if not has_explicit_modifiers and needs_shift and not include_shift:
                            shift_refcount += 1
                cdp.send("Input.dispatchKeyEvent", payload)
                last_pump_at = time.perf_counter()
                if ev_type == "keyUp":
                    if code == "ShiftLeft":
                        held_shifts.discard("left")
                        shift_refcount = max(0, shift_refcount - 1)
                    elif code == "ShiftRight":
                        held_shifts.discard("right")
                        shift_refcount = max(0, shift_refcount - 1)
                    else:
                        held.pop(slot, None)
                        if not has_explicit_modifiers and needs_shift and not include_shift:
                            shift_refcount = max(0, shift_refcount - 1)
        except Exception as exc:
            if cancelled():
                raise ReplayCancelled() from exc
            raise

    try:
        result = run_timeline(
            events,
            dispatch,
            should_abort=cancelled,
            pump_fn=_pump_page,
        )
        if url_changed and result.get("aborted"):
            result["reason"] = "url_changed"
        return result
    finally:
        for key in list(held.values()):
            needs_shift = (
                key["kind"] != "backspace" and descriptor_for(key["char"])["shift"]
            )
            if held_shifts:
                cleanup_payloads = [_shifted_keyup_payload(key)]
            elif needs_shift:
                cleanup_payloads = [_unshifted_keyup_payload(key)]
            else:
                cleanup_payloads = payloads_for(key, "up", include_shift_key=False)
            for payload in cleanup_payloads:
                with contextlib.suppress(BaseException):
                    cdp.send("Input.dispatchKeyEvent", payload)
        for side in sorted(held_shifts):
            with contextlib.suppress(BaseException):
                cdp.send("Input.dispatchKeyEvent", _shift_payload("up", side))
        with contextlib.suppress(BaseException):
            cdp.detach()


def _is_transient_nav_error(exc: Exception) -> bool:
    detail = str(exc).lower()
    return any(fragment in detail for fragment in _TRANSIENT_NAV_FRAGMENTS)


def _is_matching_save_url(url_str: str, doc_id: str) -> bool:
    """True if `url_str` is an HTTPS docs.google.com `/save` endpoint for `doc_id`."""
    if not isinstance(url_str, str) or not url_str:
        return False
    if any(ord(c) < 0x20 or c == "\x7f" or c.isspace() for c in url_str):
        return False
    parsed = urlparse(url_str)
    try:
        port = parsed.port
    except ValueError:
        return False
    if not (
        parsed.scheme.lower() == "https"
        and (parsed.hostname or "").lower() == "docs.google.com"
        and port in (None, 443)
        and parsed.username is None
        and parsed.password is None
        and "/document/" in parsed.path
        and parsed.path.rstrip("/").endswith("/save")
    ):
        return False
    if "/d/" in parsed.path:
        return f"/d/{doc_id}/" in parsed.path
    query_ids = parse_qs(parsed.query).get("id", [])
    return doc_id in query_ids


def _is_doc_saving(page) -> bool:
    """True when Google Docs shows an active saving, offline, or error indicator."""
    try:
        for selector in _SAVING_SELECTORS:
            if page.locator(selector).count():
                return True
    except Exception:
        return False
    return False


def _is_doc_saved(
    page,
    save_response_seen: bool,
    *,
    allow_badge: bool = True,
) -> bool:
    """Check whether Google Docs shows a visible saved state and is not saving."""
    try:
        for selector in _SAVING_SELECTORS:
            if page.locator(selector).count():
                return False
        if allow_badge:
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
    validate_live_text(record, target="docs")
    events = list(iter_execution_timeline(record, speed=speed, max_gap_s=max_gap_s))
    keystrokes = record.get("keystrokes", [])
    url = (
        DOCS_ACCOUNT_EDIT_URL.format(account=account_index, doc_id=doc_id)
        if account_index is not None
        else DOCS_EDIT_URL.format(doc_id=doc_id)
    )

    def status(message: str) -> None:
        safe_stderr_print(f"Typepyyy: {message}")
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
                    goto_timeout_ms = int(min(60.0, max(1.0, editor_timeout_s)) * 1000)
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
                        save_request_started_at: dict[int, float] = {}
                        pending_post_typing_saves: set[int] = set()
                        saw_request_events = False
                        saw_stale_post_typing_response = False
                        post_typing_save_failed = False
                        saw_saving_after_typing = False
                        last_save_request_at: Optional[float] = None
                        fresh_save_response_at: Optional[float] = None
                        typing_finished_at: Optional[float] = None

                        def _on_request(request) -> None:
                            nonlocal saw_request_events, last_save_request_at
                            with contextlib.suppress(Exception):
                                saw_request_events = True
                                req_url = str(getattr(request, "url", ""))
                                if _is_matching_save_url(req_url, doc_id):
                                    now = time.perf_counter()
                                    req_id = id(request)
                                    if len(save_request_started_at) >= 128:
                                        oldest = next(iter(save_request_started_at))
                                        save_request_started_at.pop(oldest, None)
                                        pending_post_typing_saves.discard(oldest)
                                    save_request_started_at[req_id] = now
                                    last_save_request_at = now
                                    if (
                                        typing_finished_at is not None
                                        and now >= typing_finished_at
                                    ):
                                        pending_post_typing_saves.add(req_id)

                        def _on_request_failed(request) -> None:
                            nonlocal post_typing_save_failed, saw_saving_after_typing
                            with contextlib.suppress(Exception):
                                req_id = id(request)
                                req_started = save_request_started_at.pop(req_id, None)
                                was_post_typing = req_id in pending_post_typing_saves
                                pending_post_typing_saves.discard(req_id)
                                req_url = str(getattr(request, "url", ""))
                                if typing_finished_at is not None and (
                                    was_post_typing
                                    or (
                                        req_started is not None
                                        and req_started >= typing_finished_at
                                    )
                                    or (
                                        req_started is None
                                        and _is_matching_save_url(req_url, doc_id)
                                    )
                                ):
                                    post_typing_save_failed = True
                                    saw_saving_after_typing = False

                        def _on_response(response) -> None:
                            nonlocal fresh_save_response_at, saw_stale_post_typing_response
                            nonlocal post_typing_save_failed, saw_saving_after_typing
                            with contextlib.suppress(Exception):
                                resp_url = str(getattr(response, "url", ""))
                                req = getattr(response, "request", None)
                                req_id = id(req) if req is not None else None
                                req_started = (
                                    save_request_started_at.pop(req_id, None)
                                    if req_id is not None
                                    else None
                                )
                                was_post_typing = (
                                    req_id is not None
                                    and req_id in pending_post_typing_saves
                                )
                                if req_id is not None:
                                    pending_post_typing_saves.discard(req_id)
                                if not _is_matching_save_url(resp_url, doc_id):
                                    return
                                status_code = int(getattr(response, "status", 0))
                                now = time.perf_counter()
                                if typing_finished_at is None:
                                    return
                                if not (200 <= status_code < 300):
                                    is_post_typing_failure = (
                                        was_post_typing
                                        or (
                                            req_started is not None
                                            and req_started >= typing_finished_at
                                        )
                                        or (
                                            req_started is None
                                            and (
                                                not saw_request_events
                                                or (
                                                    last_save_request_at is not None
                                                    and last_save_request_at
                                                    >= typing_finished_at
                                                )
                                            )
                                        )
                                    )
                                    if is_post_typing_failure:
                                        post_typing_save_failed = True
                                        saw_saving_after_typing = False
                                    return
                                if req_started is not None:
                                    if req_started >= typing_finished_at:
                                        fresh_save_response_at = now
                                        post_typing_save_failed = False
                                    else:
                                        saw_stale_post_typing_response = True
                                elif saw_request_events:
                                    if (
                                        last_save_request_at is not None
                                        and last_save_request_at >= typing_finished_at
                                        and req is None
                                    ):
                                        fresh_save_response_at = now
                                        post_typing_save_failed = False
                                    else:
                                        saw_stale_post_typing_response = True
                                else:
                                    if now >= typing_finished_at:
                                        fresh_save_response_at = now
                                        post_typing_save_failed = False

                        on_fn = getattr(page, "on", None)
                        if callable(on_fn):
                            with contextlib.suppress(Exception):
                                on_fn("request", _on_request)
                            with contextlib.suppress(Exception):
                                on_fn("requestfailed", _on_request_failed)
                            with contextlib.suppress(Exception):
                                on_fn("response", _on_response)

                        # Re-verify URL right before dispatching cursor jump to
                        # close any TOCTOU window after listener setup.
                        current_url = getattr(page, "url", None)
                        if isinstance(current_url, str) and not is_expected_doc_url(
                            current_url, doc_id
                        ):
                            raise RuntimeError(
                                "Google Docs browser navigated away from the requested document "
                                "before typing began."
                            )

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
                        typing_finished_at = time.perf_counter()
                        if not clock["aborted"]:
                            status("Typing finished. Waiting for Google Docs to save...")
                            saw_saving_after_typing = False
                            # Allow Docs' client debounce to trigger a save before
                            # checking visible save indicators or /save responses,
                            # chunked so stop/cancel responds promptly.
                            debounce_deadline = time.monotonic() + 1.2
                            for _ in range(12):
                                if cancelled() or time.monotonic() >= debounce_deadline:
                                    break
                                if _is_doc_saving(page):
                                    saw_saving_after_typing = True
                                page.wait_for_timeout(100)
                            save_deadline = time.monotonic() + 30
                            stale_badge_grace_until = time.monotonic() + 2.0
                            while not cancelled() and time.monotonic() < save_deadline:
                                if _is_doc_saving(page):
                                    saw_saving_after_typing = True
                                fresh_save_response = (
                                    fresh_save_response_at is not None
                                    and fresh_save_response_at >= typing_finished_at
                                )
                                if not pending_post_typing_saves:
                                    if post_typing_save_failed:
                                        allow_badge = saw_saving_after_typing
                                    else:
                                        allow_badge = (
                                            saw_saving_after_typing
                                            or not saw_stale_post_typing_response
                                            or time.monotonic() >= stale_badge_grace_until
                                        )
                                    if _is_doc_saved(
                                        page,
                                        fresh_save_response,
                                        allow_badge=allow_badge,
                                    ):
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

    summary: dict[str, Any] = {
        "emitter": "docs",
        "doc_id": doc_id,
        "url": url,
        "keystrokes": len(keystrokes),
        "dispatched": clock["dispatched"],
        "aborted": aborted,
        "duration_s": clock["duration_s"],
        "saved": saved,
    }
    if clock.get("reason"):
        summary["reason"] = clock["reason"]
    return summary
