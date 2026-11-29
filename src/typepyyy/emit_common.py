"""
Project Typepyyy - Emission timeline

Both emitters (docs_emitter for Google Docs, desktop_emitter for the focused
window) replay the same artifact: the "keystrokes" list of a generated record.
That list already carries everything there is to know about when keys go down
and come up, so the scheduling logic lives here exactly once. Each emitter
supplies only a dispatch callback that translates ("down"|"up", keystroke)
into whatever its backend expects.

- iter_timeline() turns the record's absolute millisecond clock into a merged,
  time-ordered stream of (offset_s, event, keystroke) triples.
- run_timeline() sleeps those offsets out against time.monotonic and calls the
  dispatch callback.
"""

from collections.abc import Iterator
import math
import time
from typing import Any, Callable, Optional
import unicodedata

from wcwidth import iter_graphemes

# One merged timeline event: seconds from the start of emission, "down" or
# "up", and the keystroke dict from the record.
TimelineEvent = tuple[float, str, dict[str, Any]]

DispatchFn = Callable[[str, dict[str, Any]], None]
AbortFn = Callable[[], bool]


class ReplayCancelled(Exception):
    """A backend lost its target or was cancelled during a dispatch."""


# Upper bound on one sleep slice while waiting for the next dispatch.
_ABORT_POLL_S = 0.05

# US-QWERTY physical keys, shared by the timing model and both emitters.
SHIFTED_TO_BASE = {
    "~": "`", "!": "1", "@": "2", "#": "3", "$": "4", "%": "5", "^": "6",
    "&": "7", "*": "8", "(": "9", ")": "0", "_": "-", "+": "=", "{": "[",
    "}": "]", "|": "\\", ":": ";", '"': "'", "<": ",", ">": ".", "?": "/",
}


def physical_key(char: str) -> str:
    """Return the unshifted US key, preserving literal non-ASCII characters."""
    if "A" <= char <= "Z":
        return char.lower()
    return SHIFTED_TO_BASE.get(char, char)


def finite_number(value: float, name: str, *, positive: bool = False) -> float:
    """Validate a replay option before opening a browser or touching keys."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        bound = "greater than 0" if positive else "0 or greater"
        raise ValueError(f"{name} must be finite and {bound}")
    return float(value)


def _is_cluster_piece(char: str, prev_char: Optional[str]) -> bool:
    """True if `char` is a code point that editors may delete as part of a cluster."""
    code = ord(char)
    if (
        unicodedata.category(char).startswith("M")
        or char in ("\u200c", "\u200d")
        or prev_char in ("\u200c", "\u200d")
        or 0x1F1E6 <= code <= 0x1F1FF
        or 0x1F3FB <= code <= 0x1F3FF
        or 0x1100 <= code <= 0x11FF
        or 0xA960 <= code <= 0xA97F
        or 0xD7B0 <= code <= 0xD7FF
        or 0xE0020 <= code <= 0xE007F
    ):
        return True
    return False


def _is_allowed_format_char(char: str) -> bool:
    """Format code points that participate in visible grapheme clusters."""
    code = ord(char)
    return char in ("\u200c", "\u200d") or 0xE0020 <= code <= 0xE007F


def validate_live_text(record: dict) -> None:
    """Reject keys that would invoke controls or split editor grapheme deletion."""
    buffer: list[str] = []
    for key in record.get("keystrokes", []):
        if key["kind"] == "backspace":
            if not buffer:
                raise ValueError("replay would backspace before the start of its text")
            char = buffer[-1]
            prev_char = buffer[-2] if len(buffer) > 1 else None
            # Check both explicit cluster pieces and UAX #29 grapheme clusters
            # via wcwidth.iter_graphemes (catching Indic Virama conjuncts,
            # Hangul Jamo Extended-A/B, Prepend chars, ZWNJ/ZWJ, etc.).
            tail = "".join(buffer[-16:])
            clusters = list(iter_graphemes(tail))
            in_multi_cluster = bool(clusters and len(clusters[-1]) > 1)
            if in_multi_cluster or _is_cluster_piece(char, prev_char):
                raise ValueError(
                    "replay deletes within a Unicode grapheme (combined accent or emoji); "
                    "use text without these clusters, or disable typos and revisions"
                )
            buffer.pop()
        else:
            char = key["char"]
            category = unicodedata.category(char)
            if (
                (category in ("Cc", "Cs", "Zl", "Zp") and char not in "\n\t")
                or (category == "Cf" and not _is_allowed_format_char(char))
            ):
                raise ValueError(
                    f"unsupported live-editor control character {char!r}; use LF newlines"
                )
            buffer.append(char)


def iter_timeline(
    record: dict[str, Any],
    *,
    speed: float = 1.0,
    max_gap_s: Optional[float] = None,
) -> Iterator[TimelineEvent]:
    """Yield (offset_s, "down"|"up", keystroke) for the whole record."""
    speed = finite_number(speed, "speed", positive=True)
    if max_gap_s is not None:
        max_gap_s = finite_number(max_gap_s, "max_gap_s")
    if not isinstance(record, dict) or not isinstance(record.get("keystrokes"), list):
        raise ValueError("record must contain a keystrokes list")

    validated = []
    previous_by_key: dict[tuple[str, str], list[Any]] = {}
    previous_down_ms = -1.0
    for keystroke in record["keystrokes"]:
        if not isinstance(keystroke, dict) or keystroke.get("kind") not in ("key", "backspace"):
            raise ValueError("each keystroke must have kind 'key' or 'backspace'")
        if keystroke["kind"] == "key" and (
            not isinstance(keystroke.get("char"), str) or len(keystroke["char"]) != 1
        ):
            raise ValueError("each key must contain a single-character char")
        down = finite_number(keystroke.get("keydown_ms"), "keydown_ms")
        up = finite_number(keystroke.get("keyup_ms"), "keyup_ms")
        if down < previous_down_ms or up < down:
            raise ValueError("keystrokes must have ordered keydowns and keyup >= keydown")
        previous_down_ms = down
        identity = (
            ("backspace", "")
            if keystroke["kind"] == "backspace"
            else ("key", physical_key(keystroke["char"]))
        )
        previous = previous_by_key.get(identity)
        if previous is not None:
            previous[1] = min(previous[1], down)
        current = [down, up, keystroke]
        validated.append(current)
        previous_by_key[identity] = current

    adjusted = []
    removed_ms = 0.0
    previous_keyup_ms: Optional[float] = None
    for down, up, keystroke in validated:
        dwell_ms = up - down
        down_ms = down - removed_ms
        up_ms = down_ms + dwell_ms
        if previous_keyup_ms is not None and max_gap_s is not None:
            # Assign target_down_ms directly rather than subtracting excess_ms
            # from down_ms, avoiding IEEE-754 rounding inversion when
            # max_gap_s == 0.0 (which could place down_ms 1 ULP before
            # previous_keyup_ms and reorder same-key or zero-dwell events).
            target_down_ms = previous_keyup_ms + max_gap_s * 1000.0
            if down_ms > target_down_ms:
                removed_ms = down - target_down_ms
                down_ms = target_down_ms
                up_ms = down_ms + dwell_ms
        previous_keyup_ms = up_ms if previous_keyup_ms is None else max(previous_keyup_ms, up_ms)
        adjusted.append((down_ms, up_ms, keystroke))

    # Merge keydowns and keyups into one stream. The sort key orders a keyup
    # before the next keystroke's keydown on a tie (earlier position wins),
    # and a keystroke's keydown before its own keyup (event order wins).
    merged = []
    for position, (down_ms, up_ms, keystroke) in enumerate(adjusted):
        merged.append((down_ms, position, 0, "down", keystroke))
        merged.append((up_ms, position, 1, "up", keystroke))
    merged.sort(key=lambda item: (item[0], item[1], item[2]))

    origin_ms = merged[0][0] if merged else 0.0
    scale = 1000.0 * speed
    for at_ms, _position, _order, event, keystroke in merged:
        yield ((at_ms - origin_ms) / scale, event, keystroke)


def run_timeline(
    events: Iterator[TimelineEvent],
    dispatch: DispatchFn,
    *,
    initial_delay_s: float = 0.0,
    should_abort: Optional[AbortFn] = None,
) -> dict[str, Any]:
    """Replay `events` against time.monotonic, calling dispatch() on cue."""
    initial_delay_s = finite_number(initial_delay_s, "initial_delay_s")
    started_at = time.monotonic()
    origin = started_at + initial_delay_s

    def abort_requested() -> bool:
        return should_abort is not None and should_abort()

    dispatched = 0
    aborted = False
    previous_offset = 0.0
    try:
        aborted = abort_requested()
        if not aborted:
            for raw_offset, event, keystroke in events:
                offset_s = finite_number(raw_offset, "event offset")
                if offset_s < previous_offset or event not in ("down", "up"):
                    raise ValueError("timeline events must be ordered down/up events")
                previous_offset = offset_s
                if abort_requested():
                    aborted = True
                    break
                target = origin + offset_s
                while True:
                    remaining = target - time.monotonic()
                    if remaining <= 0.0:
                        break
                    if abort_requested():
                        aborted = True
                        break
                    time.sleep(min(remaining, _ABORT_POLL_S))
                if aborted or abort_requested():
                    aborted = True
                    break
                dispatch(event, keystroke)
                dispatched += 1
                if abort_requested():
                    aborted = True
                    break
    except (KeyboardInterrupt, ReplayCancelled):
        aborted = True

    return {
        "dispatched": dispatched,
        "aborted": aborted,
        "duration_s": time.monotonic() - started_at,
    }
