"""
Project Typepyyy - Emission timeline

Both emitters (docs_emitter for Google Docs, desktop_emitter for the focused
window) replay the same artifact: the "keystrokes" list of a generated record.
That list already carries everything there is to know about when keys go down
and come up, so the scheduling logic lives here exactly once. Each emitter
supplies only a dispatch callback that translates ("down"|"up", payload)
into whatever its backend expects.

- iter_timeline() turns the record's absolute millisecond clock into a merged,
  time-ordered stream of (offset_s, event, keystroke) triples.
- iter_execution_timeline() adds realistic profile-aware Shift modifier
  press/release scheduling (pre-shift lead, continuous holds across consecutive
  shifted runs, post-shift lag, and early rollover release without Shift bleed).
- run_timeline() sleeps those offsets out against time.perf_counter with hybrid
  sleep/spin precision, Windows 1 ms timer resolution, and stall-slip protection.
"""

from collections.abc import Iterator
import contextlib
import ctypes
import hashlib
import math
import random
import sys
import time
from typing import Any, Callable, Optional
import unicodedata

from wcwidth import iter_graphemes

# One merged timeline event: seconds from the start of emission, "down" or
# "up", and the keystroke or modifier dict.
TimelineEvent = tuple[float, str, dict[str, Any]]

DispatchFn = Callable[[str, dict[str, Any]], None]
AbortFn = Callable[[], bool]


class ReplayCancelled(Exception):
    """A backend lost its target or was cancelled during a dispatch."""


# Upper bound on one sleep slice while waiting for the next dispatch.
_ABORT_POLL_S = 0.05

# Final hybrid yield/spin window below which coarse OS sleep jitter dominates.
_SPIN_THRESHOLD_S = 0.002
_MIN_COARSE_SLEEP_S = 0.0005

# Default soft deadline-slip threshold: OS/IPC stalls larger than this advance
# the replay origin so subsequent events do not fire in a 0 ms catch-up burst.
_DEFAULT_MAX_SLIP_S = 0.04

# Maximum flight gap (ms) over which Shift stays continuously held across
# consecutive shifted characters (e.g., "NASA", "?!").
_SHIFT_CONTINUITY_MAX_FLIGHT_MS = 600.0

# Win32 LoadLibraryEx flag restricting DLL search to %SystemRoot%\System32 to
# prevent DLL planting from the current working directory.
_LOAD_LIBRARY_SEARCH_SYSTEM32 = 0x00000800

# US-QWERTY physical keys, shared by the timing model and both emitters.
SHIFTED_TO_BASE = {
    "~": "`", "!": "1", "@": "2", "#": "3", "$": "4", "%": "5", "^": "6",
    "&": "7", "*": "8", "(": "9", ")": "0", "_": "-", "+": "=", "{": "[",
    "}": "]", "|": "\\", ":": ";", '"': "'", "<": ",", ">": ".", "?": "/",
}

_LEFT_HAND_BASE = frozenset("qwertasdfgbzxcv12345`")
_RIGHT_HAND_BASE = frozenset("yuiophjklnm67890-=[]\\;',./")
_LEFT_PINKY_BASE = frozenset("qaz1`")
_RIGHT_PINKY_BASE = frozenset("p0-=[];'/\\")

# Reference human key dwell (ms) for gentle Shift lead/lag dwell coupling.
_TYPICAL_DWELL_MS = 115.0

# Fallback Shift lead/lag ranges (ms) matching Contract 1 (timing_engine.PROFILES).
_FALLBACK_SHIFT_RANGES: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "novice": ((85.0, 180.0), (45.0, 110.0)),
    "slow": ((55.0, 125.0), (30.0, 75.0)),
    "average": ((35.0, 85.0), (18.0, 52.0)),
    "fast": ((25.0, 62.0), (14.0, 40.0)),
    "expert": ((18.0, 46.0), (10.0, 32.0)),
}

# Probability that a typist (consistent per-record Shift persona) alternates
# opposite-hand Shift rather than exhibiting Left-Shift dominance.
_ALTERNATING_SHIFT_PERSONA_PROB: dict[str, float] = {
    "novice": 0.05,
    "slow": 0.12,
    "average": 0.28,
    "fast": 0.65,
    "expert": 0.88,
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


def safe_stderr_print(message: str) -> None:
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


def validate_live_text(record: dict, *, target: Optional[str] = None) -> None:
    """Reject keys that would invoke controls or split editor grapheme deletion.

    When ``target="desktop"``, also rejects astral / non-BMP Unicode characters
    (``ord(char) > 0xFFFF``) because ``pynput`` / Win32 ``KEYEVENTF_UNICODE``
    cannot reliably synthesize single-event astral code points.
    """
    if target not in (None, "docs", "desktop"):
        raise ValueError(f"target must be None, 'docs', or 'desktop', got {target!r}")
    if not isinstance(record, dict):
        raise ValueError("record must be a dict containing a keystrokes list")
    keystrokes = record.get("keystrokes", [])
    if not isinstance(keystrokes, list):
        raise ValueError("record must contain a keystrokes list")
    buffer: list[str] = []
    for key in keystrokes:
        if not isinstance(key, dict):
            raise ValueError("each keystroke must be a dict")
        kind = key.get("kind")
        if kind not in ("key", "backspace"):
            raise ValueError("each keystroke must have kind 'key' or 'backspace'")
        if kind == "backspace":
            if not buffer:
                raise ValueError("replay would backspace before the start of its text")
            char = buffer[-1]
            prev_char = buffer[-2] if len(buffer) > 1 else None
            # Check both explicit cluster pieces and UAX #29 grapheme clusters
            # via wcwidth.iter_graphemes (catching Indic Virama conjuncts,
            # Hangul Jamo Extended-A/B, Prepend chars, ZWNJ/ZWJ, etc.).
            tail = "".join(buffer[-64:])
            clusters = list(iter_graphemes(tail))
            in_multi_cluster = bool(clusters and len(clusters[-1]) > 1)
            if in_multi_cluster or _is_cluster_piece(char, prev_char):
                raise ValueError(
                    "replay deletes within a Unicode grapheme (combined accent or emoji); "
                    "use text without these clusters, or disable typos and revisions"
                )
            buffer.pop()
        else:
            char = key.get("char")
            if not isinstance(char, str) or len(char) != 1:
                raise ValueError("each key must contain a single-character char")
            category = unicodedata.category(char)
            if (
                (category in ("Cc", "Cs", "Zl", "Zp") and char not in "\n\t")
                or (category == "Cf" and not _is_allowed_format_char(char))
            ):
                raise ValueError(
                    f"unsupported live-editor control character {char!r}; use LF newlines"
                )
            if target == "desktop" and ord(char) > 0xFFFF:
                raise ValueError(
                    f"desktop replay does not support non-BMP / astral Unicode character "
                    f"{char!r} (U+{ord(char):04X}); remove emoji/astral characters or use "
                    f"Google Docs replay (--emit docs)"
                )
            buffer.append(char)


def _needs_shift(keystroke: dict[str, Any]) -> bool:
    """True when `keystroke` requires holding Shift on US-QWERTY."""
    if keystroke["kind"] != "key":
        return False
    char = keystroke["char"]
    return ("A" <= char <= "Z") or (char in SHIFTED_TO_BASE)


def _is_valid_range(value: Any) -> bool:
    return (
        isinstance(value, tuple)
        and len(value) == 2
        and all(
            isinstance(x, (int, float))
            and not isinstance(x, bool)
            and math.isfinite(x)
            and x >= 0.0
            for x in value
        )
        and value[0] <= value[1]
    )


def _shift_ranges_for_profile(
    profile_name: Optional[str],
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return `(lead_range_ms, lag_range_ms)` for `profile_name`."""
    name = profile_name if isinstance(profile_name, str) else "average"
    with contextlib.suppress(Exception):
        from typepyyy import timing_engine

        profiles = getattr(timing_engine, "PROFILES", None)
        if isinstance(profiles, dict) and name in profiles:
            prof = profiles[name]
            lead = getattr(prof, "shift_lead_range_ms", None)
            lag = getattr(prof, "shift_lag_range_ms", None)
            if _is_valid_range(lead) and _is_valid_range(lag):
                return (float(lead[0]), float(lead[1])), (float(lag[0]), float(lag[1]))
    return _FALLBACK_SHIFT_RANGES.get(name, _FALLBACK_SHIFT_RANGES["average"])


def _sample_shift_timing_ms(
    lo: float,
    hi: float,
    key_dwell_ms: float,
    rng: random.Random,
) -> float:
    """Sample right-skewed Shift lead/lag (ms) gently coupled to key dwell."""
    if hi <= lo:
        return lo
    base = lo + (hi - lo) * rng.betavariate(2.0, 2.8)
    if key_dwell_ms > 0.0:
        rel_dwell = max(-1.0, min(1.0, (key_dwell_ms - _TYPICAL_DWELL_MS) / _TYPICAL_DWELL_MS))
        base *= 1.0 + 0.15 * rel_dwell
    return max(lo, min(hi, base))


def _choose_shift_side_for_run(
    run_chars: list[str],
    persona: str,
    rng: random.Random,
) -> str:
    """Choose `'left'` or `'right'` Shift for a continuous shifted run.

    Uses a consistent per-record persona (`"left_dominant"` ~96% Left Shift vs
    `"alternating"` ~95% opposite-hand Shift) while preventing impossible
    same-pinky Shift chords on runs containing right-pinky or left-pinky keys.
    """
    bases = [physical_key(ch) for ch in run_chars]
    has_right_pinky = any(b in _RIGHT_PINKY_BASE for b in bases)
    has_left_pinky = any(b in _LEFT_PINKY_BASE for b in bases)
    has_right_hand = any(b in _RIGHT_HAND_BASE for b in bases)
    has_left_hand = any(b in _LEFT_HAND_BASE for b in bases)

    # Never hold Right Shift when any key in the continuous run uses the right pinky.
    if has_right_pinky:
        return "left"

    if persona == "alternating":
        # Avoid holding Left Shift when the run contains left-pinky keys.
        if has_left_pinky:
            return "right"
        if has_left_hand and has_right_hand:
            # Mixed-hand run with no pinky conflicts: bias toward Left Shift.
            return "left" if rng.random() < 0.80 else "right"
        if has_right_hand:
            return "left" if rng.random() < 0.95 else "right"
        if has_left_hand:
            return "right" if rng.random() < 0.95 else "left"
        return "left"

    # Left-Shift dominant persona (~96% Left Shift overall).
    if has_right_hand and not has_left_hand:
        return "left"
    if has_left_hand and not has_right_hand:
        return "right" if rng.random() < 0.04 else "left"
    if has_left_hand and has_right_hand:
        return "left" if rng.random() < 0.96 else "right"
    return "left"


def _normalize_keystrokes(
    record: dict[str, Any],
    *,
    max_gap_s: Optional[float] = None,
) -> list[tuple[float, float, dict[str, Any]]]:
    """Validate keystrokes, clip overlapping physical repeats, and cap silences."""
    if not isinstance(record, dict) or not isinstance(record.get("keystrokes"), list):
        raise ValueError("record must contain a keystrokes list")

    validated: list[list[Any]] = []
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
        current = [down, up, keystroke, identity]
        validated.append(current)
        previous_by_key[identity] = current

    adjusted_entries: list[list[Any]] = []
    removed_ms = 0.0
    previous_keyup_ms: Optional[float] = None
    previous_adjusted_down_ms: Optional[float] = None
    last_adjusted_by_key: dict[tuple[str, str], list[Any]] = {}
    for down, up, keystroke, identity in validated:
        dwell_ms = up - down
        if removed_ms == 0.0:
            down_ms = down
            up_ms = up
        else:
            down_ms = down - removed_ms
            if previous_adjusted_down_ms is not None and down_ms < previous_adjusted_down_ms:
                down_ms = previous_adjusted_down_ms
            up_ms = max(down_ms, up - removed_ms)

        if previous_keyup_ms is not None and max_gap_s is not None:
            # Assign target_down_ms directly rather than subtracting excess_ms
            # from down_ms, avoiding IEEE-754 rounding inversion when
            # max_gap_s == 0.0 (which could place down_ms 1 ULP before
            # previous_keyup_ms and reorder same-key or zero-dwell events).
            target_down_ms = previous_keyup_ms + max_gap_s * 1000.0
            if down_ms > target_down_ms:
                removed_ms = down - target_down_ms
                down_ms = target_down_ms
                if previous_adjusted_down_ms is not None and down_ms < previous_adjusted_down_ms:
                    down_ms = previous_adjusted_down_ms
                up_ms = down_ms + dwell_ms

        # Enforce post-subtraction same-physical-key repeat clamping so a 1-ULP
        # IEEE-754 drift between (target_down_ms + dwell_ms) and (down - removed_ms)
        # can never leave a prior release strictly after the next press.
        prev_adj = last_adjusted_by_key.get(identity)
        if prev_adj is not None and prev_adj[1] > down_ms:
            old_prev_up = prev_adj[1]
            prev_adj[1] = down_ms
            if previous_keyup_ms is not None and old_prev_up == previous_keyup_ms:
                previous_keyup_ms = max(
                    entry[1] for entry in last_adjusted_by_key.values()
                )

        previous_adjusted_down_ms = down_ms
        previous_keyup_ms = (
            up_ms if previous_keyup_ms is None else max(previous_keyup_ms, up_ms)
        )
        entry = [down_ms, up_ms, keystroke]
        adjusted_entries.append(entry)
        last_adjusted_by_key[identity] = entry

    return [(entry[0], entry[1], entry[2]) for entry in adjusted_entries]


def _timeline_scale(speed: float, span_ms: float) -> float:
    """Check both endpoints before the first dispatch, including extreme speeds."""
    scale = 1000.0 * speed
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("speed overflows or underflows finite float")
    if not math.isfinite(span_ms / scale):
        raise ValueError("replay duration overflows finite float")
    return scale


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
    adjusted = _normalize_keystrokes(record, max_gap_s=max_gap_s)

    # Merge keydowns and keyups into one stream. The sort key orders a keyup
    # before the next keystroke's keydown on a tie (earlier position wins),
    # and a keystroke's keydown before its own keyup (event order wins).
    merged = []
    for position, (down_ms, up_ms, keystroke) in enumerate(adjusted):
        merged.append((down_ms, position, 0, "down", keystroke))
        merged.append((up_ms, position, 1, "up", keystroke))
    merged.sort(key=lambda item: (item[0], item[1], item[2]))

    origin_ms = merged[0][0] if merged else 0.0
    scale = _timeline_scale(speed, merged[-1][0] - origin_ms if merged else 0.0)
    for at_ms, _position, _order, event, keystroke in merged:
        yield ((at_ms - origin_ms) / scale, event, keystroke)


def _make_shift_rng(
    record: dict[str, Any],
    adjusted: list[tuple[float, float, dict[str, Any]]],
) -> random.Random:
    """Create a deterministic per-record RNG for Shift modifier scheduling."""
    meta = record.get("metadata")
    seed = meta.get("seed") if isinstance(meta, dict) else None
    if isinstance(seed, int) and not isinstance(seed, bool):
        rng_seed = (seed ^ 0x5EED541F) & 0xFFFFFFFFFFFFFFFF
    else:
        digest = hashlib.sha256()
        for down_ms, up_ms, ks in adjusted:
            ch = ks.get("char") or ""
            digest.update(f"{ks['kind']}:{ch}:{down_ms:.3f}:{up_ms:.3f}|".encode("utf-8"))
        rng_seed = int.from_bytes(digest.digest()[:8], "big")
    return random.Random(rng_seed)


def _shift_events(
    record: dict[str, Any],
    adjusted: list[tuple[float, float, dict[str, Any]]],
) -> Iterator[tuple[float, int, int, str, dict[str, Any]]]:
    """Yield modifier edges with the same position and phase keys as the replay merge."""
    meta = record.get("metadata")
    profile_name = (
        meta.get("profile")
        if isinstance(meta, dict) and isinstance(meta.get("profile"), str)
        else "average"
    )
    (lead_lo, lead_hi), (lag_lo, lag_hi) = _shift_ranges_for_profile(profile_name)
    rng = _make_shift_rng(record, adjusted)
    p_alt = _ALTERNATING_SHIFT_PERSONA_PROB.get(
        profile_name, _ALTERNATING_SHIFT_PERSONA_PROB["average"]
    )
    shift_persona = "alternating" if rng.random() < p_alt else "left_dominant"

    # Identify maximal runs of consecutive shifted characters whose flight stays
    # within _SHIFT_CONTINUITY_MAX_FLIGHT_MS (and never spans whitespace/backspace).
    runs: list[tuple[int, int]] = []
    idx = 0
    total = len(adjusted)
    while idx < total:
        if not _needs_shift(adjusted[idx][2]):
            idx += 1
            continue
        run_start = idx
        run_end = idx
        while run_end + 1 < total and _needs_shift(adjusted[run_end + 1][2]):
            prev_down, prev_up, prev_ks = adjusted[run_end]
            next_down, _next_up, next_ks = adjusted[run_end + 1]
            adj_flight = next_down - prev_up
            raw_flight = float(next_ks["keydown_ms"]) - float(prev_ks["keyup_ms"])
            if (
                adj_flight <= _SHIFT_CONTINUITY_MAX_FLIGHT_MS
                and raw_flight <= _SHIFT_CONTINUITY_MAX_FLIGHT_MS
            ):
                run_end += 1
            else:
                break
        runs.append((run_start, run_end))
        idx = run_end + 1

    # Track the latest normalized keyup per physical key prior to each index so
    # pre-shift lead never precedes releasing an earlier press of the same key
    # (e.g. "aA").
    prev_same_key_keyup: list[Optional[float]] = [None] * total
    last_keyup_by_phys: dict[str, float] = {}
    for pos, (_down_ms, up_ms, ks) in enumerate(adjusted):
        if ks["kind"] == "key":
            phys = physical_key(ks["char"])
            prev_same_key_keyup[pos] = last_keyup_by_phys.get(phys)
            last_keyup_by_phys[phys] = up_ms

    prev_shift_up_ms: Optional[float] = None
    for run_start, run_end in runs:
        first_down, first_up = adjusted[run_start][0], adjusted[run_start][1]
        last_down, last_up = adjusted[run_end][0], adjusted[run_end][1]
        run_max_up = max(adjusted[k][1] for k in range(run_start, run_end + 1))

        first_dwell_ms = max(0.0, first_up - first_down)
        last_dwell_ms = max(0.0, last_up - last_down)
        lead_ms = _sample_shift_timing_ms(lead_lo, lead_hi, first_dwell_ms, rng)
        lag_ms = _sample_shift_timing_ms(lag_lo, lag_hi, last_dwell_ms, rng)
        run_chars = [adjusted[k][2]["char"] for k in range(run_start, run_end + 1)]
        side = _choose_shift_side_for_run(run_chars, shift_persona, rng)

        # Schedule Shift press: lead before first_down, clamped strictly after
        # any prior unshifted keydown_ms, >= prev_same_key_keyup, and >= previous
        # Shift release.
        desired_down = first_down - lead_ms
        min_down: Optional[float] = None
        if run_start > 0:
            prev_down, _prev_up, prev_ks = adjusted[run_start - 1]
            if not _needs_shift(prev_ks):
                gap_before = first_down - prev_down
                if gap_before > 0.0:
                    min_down = prev_down + min(5.0, 0.5 * gap_before)
                else:
                    min_down = first_down
        same_key_up = prev_same_key_keyup[run_start]
        if same_key_up is not None:
            min_down = same_key_up if min_down is None else max(min_down, same_key_up)
        if prev_shift_up_ms is not None:
            min_down = prev_shift_up_ms if min_down is None else max(min_down, prev_shift_up_ms)

        if min_down is not None:
            shift_down_ms = min(first_down, max(desired_down, min_down))
        else:
            shift_down_ms = desired_down

        # Schedule Shift release: natural post-shift lag after run_max_up when
        # clear of the next keystroke, or early release between last_down and
        # next_down during shifted->unshifted rollovers (zero Shift-bleed).
        if run_end + 1 < total:
            next_down = adjusted[run_end + 1][0]
            if next_down <= run_max_up:
                delta = next_down - last_down
                if delta <= 0.0:
                    shift_up_ms = last_down
                elif delta < 12.0:
                    shift_up_ms = last_down + 0.5 * delta
                else:
                    early = min(max(12.0, 0.55 * delta), 0.9 * delta)
                    shift_up_ms = last_down + early
            else:
                gap_after = next_down - run_max_up
                max_up = next_down - min(5.0, 0.5 * gap_after)
                shift_up_ms = min(run_max_up + lag_ms, max_up)
        else:
            shift_up_ms = run_max_up + lag_ms

        prev_shift_up_ms = shift_up_ms
        modifier_payload: dict[str, Any] = {
            "kind": "modifier",
            "modifier": "shift",
            "side": side,
        }
        yield (shift_down_ms, run_start, 1, "down", modifier_payload)
        yield (shift_up_ms, run_end, 4, "up", modifier_payload)


def execution_duration_s(
    record: dict[str, Any], *, speed: float, max_gap_s: Optional[float]
) -> float:
    """Measure the normalized schedule without materializing or sorting dispatches."""
    speed = finite_number(speed, "speed", positive=True)
    if max_gap_s is not None:
        max_gap_s = finite_number(max_gap_s, "max_gap_s")
    adjusted = _normalize_keystrokes(record, max_gap_s=max_gap_s)
    if not adjusted:
        _timeline_scale(speed, 0.0)
        return 0.0
    start = adjusted[0][0]
    end = max(up for _, up, _ in adjusted)
    # Interior runs are clamped between adjacent keydowns. A trailing run
    # needs the entire seeded sequence of draws, even for a single final '!'.
    if _needs_shift(adjusted[0][2]) or _needs_shift(adjusted[-1][2]):
        for at, _, _, _, _ in _shift_events(record, adjusted):
            start = min(start, at)
            end = max(end, at)
    span_ms = end - start
    return span_ms / _timeline_scale(speed, span_ms)


def iter_execution_timeline(
    record: dict[str, Any],
    *,
    speed: float = 1.0,
    max_gap_s: Optional[float] = None,
    realistic_shift: bool = True,
) -> Iterator[TimelineEvent]:
    """Yield timed `(offset_s, "down"|"up", payload)` including Shift modifiers.

    When `realistic_shift=True` (default), consecutive shifted characters with
    flight `<= 600 ms` share a continuous Shift hold (`{"kind": "modifier",
    "modifier": "shift", "side": "left"|"right"}`) with profile-aware pre-shift
    lead, post-shift release lag, and early Shift release during shifted->unshifted
    rollovers so Shift has realistic dwell and zero Shift-bleed.
    """
    if not realistic_shift:
        yield from iter_timeline(record, speed=speed, max_gap_s=max_gap_s)
        return

    speed = finite_number(speed, "speed", positive=True)
    if max_gap_s is not None:
        max_gap_s = finite_number(max_gap_s, "max_gap_s")
    adjusted = _normalize_keystrokes(record, max_gap_s=max_gap_s)
    if not adjusted:
        _timeline_scale(speed, 0.0)
        return

    # Merge keystrokes and scheduled Shift modifier events using a sort key
    # (time_ms, anchor_pos, phase) where phases are:
    #   1: Shift down (anchored at run_start)
    #   2: Keystroke down (anchored at pos)
    #   3: Keystroke up (anchored at pos)
    #   4: Shift up (anchored at run_end)
    merged: list[tuple[float, int, int, str, dict[str, Any]]] = []
    for pos, (down_ms, up_ms, keystroke) in enumerate(adjusted):
        merged.append((down_ms, pos, 2, "down", keystroke))
        merged.append((up_ms, pos, 3, "up", keystroke))

    merged.extend(_shift_events(record, adjusted))
    merged.sort(key=lambda item: (item[0], item[1], item[2]))

    origin_ms = merged[0][0]
    scale = _timeline_scale(speed, merged[-1][0] - origin_ms if merged else 0.0)
    for at_ms, _anchor, _phase, event, payload in merged:
        yield ((at_ms - origin_ms) / scale, event, payload)


@contextlib.contextmanager
def _high_res_timer() -> Iterator[None]:
    """Request 1 ms system timer granularity on Windows for the active replay."""
    if sys.platform != "win32":
        yield
        return
    winmm = None
    began = False
    try:
        winmm = ctypes.WinDLL("winmm", winmode=_LOAD_LIBRARY_SEARCH_SYSTEM32)
        winmm.timeBeginPeriod.argtypes = [ctypes.c_uint]
        winmm.timeBeginPeriod.restype = ctypes.c_uint
        winmm.timeEndPeriod.argtypes = [ctypes.c_uint]
        winmm.timeEndPeriod.restype = ctypes.c_uint
        began = winmm.timeBeginPeriod(1) == 0
    except Exception:
        winmm = None
        began = False
    try:
        yield
    finally:
        if began and winmm is not None:
            with contextlib.suppress(Exception):
                winmm.timeEndPeriod(1)


def run_timeline(
    events: Iterator[TimelineEvent],
    dispatch: DispatchFn,
    *,
    initial_delay_s: float = 0.0,
    should_abort: Optional[AbortFn] = None,
    max_slip_s: Optional[float] = _DEFAULT_MAX_SLIP_S,
    pump_fn: Optional[Callable[[], None]] = None,
) -> dict[str, Any]:
    """Replay `events` against time.perf_counter, calling dispatch() on cue."""
    initial_delay_s = finite_number(initial_delay_s, "initial_delay_s")
    if max_slip_s is not None:
        max_slip_s = finite_number(max_slip_s, "max_slip_s")
    started_at = time.perf_counter()
    origin = started_at + initial_delay_s

    def abort_requested() -> bool:
        return should_abort is not None and should_abort()

    dispatched = 0
    aborted = False
    previous_offset = 0.0
    with _high_res_timer():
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
                    last_wait_now: Optional[float] = None
                    stuck_iters = 0
                    while True:
                        now = time.perf_counter()
                        remaining = target - now
                        if remaining <= 0.0:
                            if max_slip_s is not None and (now - target) > max_slip_s:
                                origin += now - target
                            break
                        if abort_requested():
                            aborted = True
                            break
                        if remaining > _SPIN_THRESHOLD_S + _MIN_COARSE_SLEEP_S:
                            sleep_for = min(remaining - _SPIN_THRESHOLD_S, _ABORT_POLL_S)
                            time.sleep(sleep_for)
                            if pump_fn is not None:
                                pump_fn()
                            after = time.perf_counter()
                            if after <= now:
                                stuck_iters += 1
                                if stuck_iters >= 256:
                                    break
                            else:
                                stuck_iters = 0
                            last_wait_now = None
                        else:
                            if last_wait_now is not None and now <= last_wait_now:
                                stuck_iters += 1
                                if stuck_iters >= 256:
                                    time.sleep(remaining)
                                    if time.perf_counter() <= now:
                                        break
                                    stuck_iters = 0
                                    last_wait_now = None
                                    continue
                            else:
                                last_wait_now = now
                                stuck_iters = 0
                            time.sleep(0)
                    if aborted or abort_requested():
                        aborted = True
                        break
                    dispatch(event, keystroke)
                    if not (
                        isinstance(keystroke, dict) and keystroke.get("kind") == "modifier"
                    ):
                        dispatched += 1
                    if abort_requested():
                        aborted = True
                        break
        except (KeyboardInterrupt, ReplayCancelled):
            aborted = True

    return {
        "dispatched": dispatched,
        "aborted": aborted,
        "duration_s": time.perf_counter() - started_at,
    }
