"""
Project Typepyyy - Writing replay

Renders a generated record as a readable account of the writing process:
what the document looked like as it was being written, where the writer
paused, what they mistyped, what they went back and rewrote, and where they
stopped for the day.
"""

import math
from typing import Any, Optional
import unicodedata

from wcwidth import iter_graphemes, wcswidth

# Events quieter than this are not worth a line of their own; the writer is
# simply typing.
DEFAULT_PAUSE_THRESHOLD_MS = 400.0

# How much of the document tail to show alongside each event.
DEFAULT_WIDTH = 56

CURSOR = "|"
ELLIPSIS = "…"

_CONTROL_DISPLAY = {
    "\n": "↵",   # return arrow
    "\r": "↵",
    "\t": "→",   # rightwards arrow
    "\b": "⌫",   # erase to the left
    "\x00": "␀",
    "\u2028": "↵",  # LINE SEPARATOR
    "\u2029": "¶",  # PARAGRAPH SEPARATOR
}

_INVISIBLE_CATEGORIES = frozenset({"Cc", "Cf", "Zl", "Zp"})
_CONTROL_PICTURES = 0x2400
_SYMBOL_FOR_DELETE = "␡"
# For the C1 controls, which have no picture of their own.
_UNKNOWN_CONTROL = "␦"


def format_timestamp(ms: float) -> str:
    """Elapsed time as a fixed-width, human-scaled string."""
    if _finite_float(ms) is None:
        return "00:00.000"
    sign = "-" if ms < 0 else ""
    total_seconds = abs(ms) / 1000.0
    whole = int(total_seconds)
    milliseconds = round((total_seconds - whole) * 1000)
    if milliseconds == 1000:
        whole += 1
        milliseconds = 0

    if whole == 0 and milliseconds == 0:
        sign = ""

    days, remainder = divmod(whole, 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes, seconds = divmod(remainder, 60)

    if days:
        return f"{sign}{days}d {hours:02d}:{minutes:02d}:{seconds:02d}"
    if hours:
        return f"{sign}{hours}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"
    return f"{sign}{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def format_duration(ms: float) -> str:
    """A duration in whichever unit reads naturally at that scale."""
    val = _finite_float(ms)
    if val is None:
        return "0 ms"
    if round(abs(val)) == 0:
        return "0 ms"
    if val < 0.0:
        return f"-{format_duration(-val)}"
    rounded_ms = round(val)
    if rounded_ms < 1000:
        return f"{rounded_ms} ms"
    seconds = val / 1000.0
    if round(seconds, 1) < 60.0:
        return f"{seconds:.1f} s"
    minutes = val / 60_000.0
    if round(minutes, 1) < 60.0:
        return f"{minutes:.1f} min"
    hours = val / 3_600_000.0
    if round(hours, 1) < 48.0:
        return f"{hours:.1f} hours"
    return f"{hours / 24.0:.1f} days"


def display_char(char: Optional[str]) -> str:
    """A printable stand-in for a character that would break the layout."""
    if char is None:
        return ""
    glyph = _CONTROL_DISPLAY.get(char)
    if glyph is not None:
        return glyph
    if len(char) == 1 and unicodedata.category(char) in _INVISIBLE_CATEGORIES:
        code = ord(char)
        if code < 0x20:
            return chr(_CONTROL_PICTURES + code)
        if code == 0x7F:
            return _SYMBOL_FOR_DELETE
        return _UNKNOWN_CONTROL
    return char


def sanitize_terminal_text(text: str, *, preserve_whitespace: bool = True) -> str:
    """Replace terminal escape/control/BiDi characters with visible pictures.

    When `preserve_whitespace` is True, LF (`\\n`) and Tab (`\\t`) are kept for
    readable multi-line text while ANSI ESC, C0/C1 controls, BiDi overrides,
    and Unicode line/paragraph separators are neutralized.
    """
    out: list[str] = []
    for cluster in iter_graphemes(text):
        for index, ch in enumerate(cluster):
            if preserve_whitespace and ch in ("\n", "\t"):
                out.append(ch)
            elif ch == "\u200d" and 0 < index < len(cluster) - 1:
                out.append(ch)
            elif unicodedata.category(ch) in _INVISIBLE_CATEGORIES:
                out.append(display_char(ch))
            else:
                out.append(ch)
    return "".join(out)


def visible_tail(text: str, width: int) -> str:
    """The last `width` terminal cells of `text`, with the cursor marked."""
    clusters = list(iter_graphemes(text))
    tail = []
    cells = 0
    for cluster in reversed(clusters):
        rendered = _display_cluster(cluster)
        cells += wcswidth(rendered)
        if cells > max(width, 0):
            break
        tail.append(rendered)
    prefix = ELLIPSIS if len(tail) < len(clusters) else ""
    return f"{prefix}{''.join(reversed(tail))}{CURSOR}"


def _display_cluster(cluster: str) -> str:
    # Joiners inside a grapheme belong to its glyph, such as a family emoji.
    # Standalone format characters still receive the visible control marker.
    rendered = "".join(
        ch if ch == "\u200d" and 0 < index < len(cluster) - 1 else display_char(ch)
        for index, ch in enumerate(cluster)
    )
    # A leading, unattached combining mark must not decorate the table's
    # padding or ellipsis, even when paired with a width-1 character later in
    # the cluster (e.g. "\u0301\u200c").
    if wcswidth(rendered) == 0 or (
        rendered and unicodedata.category(rendered[0]).startswith("M")
    ):
        return "◌" + rendered
    return rendered


def _finite_float(value: Any) -> Optional[float]:
    """Return `float(value)` when `value` is a finite real number, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        val = float(value)
    except OverflowError:
        return None
    return val if math.isfinite(val) else None


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Linearly interpolated percentile over a non-empty sorted list."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * (pct / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(
        sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo])
    )


def _pause_category(role: Any) -> str:
    """Map an interval role into 'typo', 'revision', or 'thinking'."""
    if role in ("typo", "correction"):
        return "typo"
    if role in ("revision", "revision_delete", "revision_retype"):
        return "revision"
    return "thinking"


def _legacy_intervals(keystrokes: list) -> dict[int, dict]:
    """Infer missing intervals, indexed by the stroke that resumes typing."""
    intervals = {}
    last_release = None
    seen_key = False
    for index, event in enumerate(keystrokes):
        if not isinstance(event, dict):
            continue
        iki = _finite_float(event.get("iki_ms"))
        motor = _finite_float(event.get("motor_iki_ms"))
        if seen_key and iki is not None and motor is not None and iki > motor >= 0:
            down = _finite_float(event.get("keydown_ms"))
            duration = iki - motor
            if last_release is not None and down is not None:
                # The inter-key interval includes time spent holding the
                # previous key. Only the idle part can be a gap or pause.
                duration = min(duration, down - last_release)
            if duration > 0.0:
                intervals[index] = {
                    "kind": "session_gap" if motor == 0.0 else "pause",
                    "start_ms": last_release if last_release is not None else max(
                        0.0, (down or 0.0) - duration
                    ),
                    "duration_ms": duration,
                    "role": event.get("role", "text"),
                }
        up = _finite_float(event.get("keyup_ms"))
        if up is not None:
            last_release = max(last_release or 0.0, up)
        seen_key = True
    return intervals


def _record_intervals(record: dict, keystrokes: list) -> list:
    intervals = record.get("intervals")
    if isinstance(intervals, list):
        return intervals
    return list(_legacy_intervals(keystrokes).values())


def _interval_end_ms(intervals: list) -> float:
    """Include trailing pauses and gaps in the duration of partial records."""
    end = 0.0
    for iv in intervals:
        if not isinstance(iv, dict) or iv.get("kind") not in ("pause", "session_gap"):
            continue
        start = _finite_float(iv.get("start_ms"))
        duration = _finite_float(iv.get("duration_ms"))
        if start is not None and duration is not None and start >= 0 and duration >= 0:
            if math.isfinite(start + duration):
                end = max(end, start + duration)
    return end


def _elapsed_times(
    stats: dict, max_keyup_ms: float, intervals: list, gap_ms: float
) -> tuple[float, float]:
    """Return active and wall times, preferring any saved measurements."""
    total = _finite_float(stats.get("total_time_ms"))
    active = _finite_float(stats.get("active_time_ms"))
    if total is not None and active is not None:
        return active, total
    stat_gap = _finite_float(stats.get("session_gap_ms"))
    if stat_gap is not None:
        gap_ms = stat_gap
    if total is None:
        total = max(max_keyup_ms, _interval_end_ms(intervals), (active or 0.0) + gap_ms)
    if active is None:
        active = max(0.0, total - gap_ms)
    return active, total


def compute_diagnostics(record: dict[str, Any]) -> dict[str, Any]:
    """Derive kinematic, rollover, pause, and burst diagnostics without mutating `record`.

    Safe on empty records and legacy records that omit `"intervals"` or newer
    `statistics` keys. All returned values are finite builtin `int`/`float`.
    """
    if not isinstance(record, dict):
        record = {}
    raw_keystrokes = record.get("keystrokes")
    keystrokes = raw_keystrokes if isinstance(raw_keystrokes, list) else []
    raw_stats = record.get("statistics")
    stats = raw_stats if isinstance(raw_stats, dict) else {}

    ikis: list[float] = []
    motor_ikis: list[float] = []
    key_dwells: list[float] = []
    all_dwells: list[float] = []
    overlaps: list[float] = []
    max_keyup_ms = 0.0

    for idx, ev in enumerate(keystrokes):
        if not isinstance(ev, dict):
            continue
        dwell = _finite_float(ev.get("dwell_ms"))
        if dwell is not None and dwell >= 0.0:
            all_dwells.append(dwell)
            if ev.get("kind") == "key":
                key_dwells.append(dwell)
        keyup = _finite_float(ev.get("keyup_ms"))
        if keyup is not None and keyup > max_keyup_ms:
            max_keyup_ms = keyup
        if idx > 0:
            iki = _finite_float(ev.get("iki_ms"))
            if iki is not None and iki > 0.0:
                ikis.append(iki)
            motor = _finite_float(ev.get("motor_iki_ms"))
            if motor is not None and motor > 0.0:
                motor_ikis.append(motor)
            flight = _finite_float(ev.get("flight_ms"))
            if flight is not None and round(flight, 3) < 0.0:
                overlaps.append(-flight)

    dwells = key_dwells if key_dwells else all_dwells

    raw_intervals = _record_intervals(record, keystrokes)

    pause_durations: list[float] = []
    thinking_pauses = 0
    typo_pauses = 0
    revision_pauses = 0
    long_pauses_2s = 0
    session_gap_ms = 0.0

    for iv in raw_intervals:
        if not isinstance(iv, dict):
            continue
        kind = iv.get("kind")
        dur = _finite_float(iv.get("duration_ms"))
        if dur is None or dur < 0.0:
            continue
        if kind == "pause":
            pause_durations.append(dur)
            cat = _pause_category(iv.get("role"))
            if cat == "typo":
                typo_pauses += 1
            elif cat == "revision":
                revision_pauses += 1
            else:
                thinking_pauses += 1
            if dur >= 2000.0:
                long_pauses_2s += 1
        elif kind == "session_gap":
            session_gap_ms += dur

    # Fluency P/R-bursts and contiguous backspace runs, matching pipeline.summarize():
    # a character burst terminates on backspace, on iki_ms >= 2000 ms, or on a
    # session-gap resume (motor_iki_ms == 0.0 and iki_ms > 0.0).
    char_bursts: list[int] = []
    bs_runs: list[int] = []
    cur_chars = 0
    cur_bs = 0

    for ev in keystrokes:
        if not isinstance(ev, dict):
            continue
        if ev.get("kind") == "backspace":
            if cur_chars > 0:
                char_bursts.append(cur_chars)
                cur_chars = 0
            cur_bs += 1
        else:
            if cur_bs > 0:
                bs_runs.append(cur_bs)
                cur_bs = 0
            iki = _finite_float(ev.get("iki_ms"))
            motor = _finite_float(ev.get("motor_iki_ms"))
            if cur_chars > 0 and (
                (iki is not None and iki >= 2000.0)
                or (
                    motor is not None
                    and motor == 0.0
                    and iki is not None
                    and iki > 0.0
                )
            ):
                char_bursts.append(cur_chars)
                cur_chars = 0
            cur_chars += 1

    if cur_chars > 0:
        char_bursts.append(cur_chars)
    if cur_bs > 0:
        bs_runs.append(cur_bs)

    ikis_sorted = sorted(ikis)
    motor_sorted = sorted(motor_ikis)
    dwells_sorted = sorted(dwells)
    pauses_sorted = sorted(pause_durations)

    active_ms, _ = _elapsed_times(stats, max_keyup_ms, raw_intervals, session_gap_ms)

    total_pause_ms = float(math.fsum(pause_durations))
    pause_time_ratio = (
        min(1.0, total_pause_ms / active_ms) if active_ms > 0.0 else 0.0
    )

    n_keys = len(keystrokes)
    rollover_count = len(overlaps)
    if rollover_count == 0 and n_keys == 0:
        stat_rollover = stats.get("rollover_keystrokes")
        if isinstance(stat_rollover, int) and not isinstance(stat_rollover, bool):
            rollover_count = max(0, stat_rollover)
    if n_keys > 1:
        rollover_rate = rollover_count / (n_keys - 1)
    elif n_keys == 0:
        stat_rollover_rate = _finite_float(stats.get("rollover_rate"))
        rollover_rate = (
            max(0.0, min(1.0, stat_rollover_rate))
            if stat_rollover_rate is not None
            else 0.0
        )
    else:
        rollover_rate = 0.0

    mean_iki = (
        math.fsum(ikis) / len(ikis)
        if ikis
        else (_finite_float(stats.get("mean_iki_ms")) or 0.0)
    )
    mean_motor = (
        math.fsum(motor_ikis) / len(motor_ikis)
        if motor_ikis
        else (_finite_float(stats.get("mean_motor_iki_ms")) or 0.0)
    )
    mean_dwell = (
        math.fsum(dwells) / len(dwells)
        if dwells
        else (_finite_float(stats.get("mean_dwell_ms")) or 0.0)
    )
    median_dwell = (
        _percentile(dwells_sorted, 50.0)
        if dwells_sorted
        else (_finite_float(stats.get("median_dwell_ms")) or 0.0)
    )
    lag1 = _finite_float(stats.get("lag1_autocorrelation")) or 0.0

    raw_stat_burst_count = stats.get("burst_count")
    if (
        isinstance(raw_stat_burst_count, int)
        and not isinstance(raw_stat_burst_count, bool)
        and raw_stat_burst_count >= 0
    ):
        burst_count = int(raw_stat_burst_count)
    else:
        burst_count = len(char_bursts)

    stat_mean_burst = _finite_float(stats.get("mean_burst_chars"))
    if stat_mean_burst is not None and stat_mean_burst >= 0.0:
        mean_burst_chars = round(float(stat_mean_burst), 3) + 0.0
    else:
        mean_burst_chars = (
            round(float(sum(char_bursts) / len(char_bursts)), 3) + 0.0
            if char_bursts
            else 0.0
        )

    return {
        "keystrokes": int(n_keys),
        "mean_iki_ms": round(float(mean_iki), 3) + 0.0,
        "median_iki_ms": round(_percentile(ikis_sorted, 50.0), 3) + 0.0,
        "p95_iki_ms": round(_percentile(ikis_sorted, 95.0), 3) + 0.0,
        "mean_motor_iki_ms": round(float(mean_motor), 3) + 0.0,
        "median_motor_iki_ms": round(_percentile(motor_sorted, 50.0), 3) + 0.0,
        "mean_dwell_ms": round(float(mean_dwell), 3) + 0.0,
        "median_dwell_ms": round(float(median_dwell), 3) + 0.0,
        "lag1_autocorrelation": round(float(lag1), 4) + 0.0,
        "rollover_keystrokes": int(rollover_count),
        "rollover_rate": round(float(rollover_rate), 4) + 0.0,
        "mean_overlap_ms": round(
            float(math.fsum(overlaps) / len(overlaps)) if overlaps else 0.0, 3
        ) + 0.0,
        "pause_count": len(pause_durations),
        "total_pause_ms": round(total_pause_ms, 3) + 0.0,
        "mean_pause_ms": round(
            float(total_pause_ms / len(pause_durations)) if pause_durations else 0.0, 3
        ) + 0.0,
        "median_pause_ms": round(_percentile(pauses_sorted, 50.0), 3) + 0.0,
        "max_pause_ms": round(float(pauses_sorted[-1]) if pauses_sorted else 0.0, 3) + 0.0,
        "thinking_pauses": thinking_pauses,
        "typo_pauses": typo_pauses,
        "revision_pauses": revision_pauses,
        "long_pauses_2s": long_pauses_2s,
        "pause_time_ratio": round(float(pause_time_ratio), 4) + 0.0,
        "burst_count": burst_count,
        "mean_burst_chars": mean_burst_chars,
        "max_burst_chars": max(char_bursts) if char_bursts else 0,
        "backspace_bursts": len(bs_runs),
        "mean_backspace_burst_len": round(
            float(sum(bs_runs) / len(bs_runs)) if bs_runs else 0.0, 2
        ) + 0.0,
    }


FOLDABLE_KINDS = {
    "typing": "run",
    "revision_delete": "revision_delete_run",
    "revision_retype": "revision_retype_run",
}


def _moments(
    record: dict[str, Any],
    pause_threshold_ms: float,
    width: int = DEFAULT_WIDTH,
    *,
    collapse: bool = False,
) -> list[dict]:
    """Merge intervals and keys, retaining only the visible document tail.

    When ``collapse=True``, consecutive ``FOLDABLE_KINDS`` keystrokes are folded
    on the fly so ``snapshot()`` is only computed when flushing a run or
    emitting an uncollapsed moment (avoiding O(N * width) snapshot work).
    """
    if not isinstance(record, dict):
        record = {}
    raw_intervals = record.get("intervals")
    has_intervals = "intervals" in record and isinstance(raw_intervals, list)
    intervals = sorted(
        (
            iv
            for iv in (raw_intervals if has_intervals else [])
            if isinstance(iv, dict)
            and _finite_float(iv.get("start_ms")) is not None
            and (duration := _finite_float(iv.get("duration_ms"))) is not None
            and duration >= 0.0
            and isinstance(iv.get("kind"), str)
        ),
        key=lambda item: item["start_ms"],
    )
    raw_keystrokes = record.get("keystrokes")
    keystrokes = raw_keystrokes if isinstance(raw_keystrokes, list) else []

    interval_index = 0
    moments: list[dict] = []
    buffer: list[str] = []
    run_kind: Optional[str] = None
    run_chars = 0
    run_last_at_ms = 0.0

    def snapshot() -> str:
        tail = []
        cells = 0
        for cluster in reversed(buffer):
            tail.append(cluster)
            cells += wcswidth(_display_cluster(cluster))
            if cells > width:
                break
        return "".join(reversed(tail))

    def flush_run() -> None:
        nonlocal run_kind, run_chars
        if run_kind is None:
            return
        moments.append({
            "kind": FOLDABLE_KINDS[run_kind],
            "at_ms": run_last_at_ms,
            "chars": run_chars,
            "text": snapshot(),
        })
        run_kind = None
        run_chars = 0

    def add_interval(interval: dict) -> None:
        if interval["kind"] == "pause":
            if interval["duration_ms"] < pause_threshold_ms:
                return
            if collapse:
                flush_run()
            moments.append({
                "kind": "pause",
                "at_ms": interval["start_ms"],
                "pause_ms": interval["duration_ms"],
                "role": interval.get("role", "text"),
                "text": snapshot(),
            })
        elif interval["kind"] == "session_gap":
            if collapse:
                flush_run()
            moments.append({
                "kind": "session_gap",
                "at_ms": interval["start_ms"],
                "duration_ms": interval["duration_ms"],
                "text": snapshot(),
            })

    inferred = {} if has_intervals else _legacy_intervals(keystrokes)
    previous: Optional[dict[str, Any]] = None
    for position, event in enumerate(keystrokes):
        if not isinstance(event, dict):
            continue
        ev_down = _finite_float(event.get("keydown_ms"))
        if ev_down is None:
            ev_down = 0.0
        ev_up = _finite_float(event.get("keyup_ms"))
        ev_dwell = _finite_float(event.get("dwell_ms"))
        is_zero_dwell = (
            (ev_up is not None and ev_up <= ev_down)
            or (ev_up is None and ev_dwell is not None and ev_dwell <= 0.0)
        )

        while interval_index < len(intervals):
            iv_start = intervals[interval_index]["start_ms"]
            if iv_start < ev_down or (iv_start == ev_down and not is_zero_dwell):
                add_interval(intervals[interval_index])
                interval_index += 1
            else:
                break

        if position in inferred:
            add_interval(inferred[position])

        is_backspace = event.get("kind") == "backspace"
        char = event.get("char")
        role = event.get("role", "text")
        if role in ("typo", "correction", "revision_delete", "revision_retype"):
            kind = role
        else:
            kind = "backspace" if is_backspace else ("begin" if previous is None else "typing")

        if collapse and kind in FOLDABLE_KINDS:
            if run_kind is not None and run_kind != kind:
                flush_run()
            if is_backspace:
                if buffer:
                    buffer.extend(iter_graphemes(buffer.pop()[:-1]))
            elif isinstance(char, str):
                previous_cluster = buffer.pop() if buffer else ""
                buffer.extend(iter_graphemes(previous_cluster + char))
            run_kind = kind
            run_chars += 1
            run_last_at_ms = ev_down
        else:
            if collapse:
                flush_run()
            if is_backspace:
                if buffer:
                    buffer.extend(iter_graphemes(buffer.pop()[:-1]))
            elif isinstance(char, str):
                previous_cluster = buffer.pop() if buffer else ""
                buffer.extend(iter_graphemes(previous_cluster + char))
            moments.append({
                "kind": kind,
                "at_ms": ev_down,
                "char": char,
                "is_backspace": is_backspace,
                "role": role,
                "dwell_ms": event.get("dwell_ms"),
                "iki_ms": event.get("iki_ms"),
                "flight_ms": event.get("flight_ms"),
                "text": snapshot(),
                "index": position,
            })
        previous = event

    for interval in intervals[interval_index:]:
        add_interval(interval)
    if collapse:
        flush_run()
    return moments


def _collapse(moments: list[dict]) -> list[dict]:
    """Fold consecutive keystrokes of the same routine kind into one line."""
    collapsed: list[dict] = []
    run: list[dict] = []

    def flush() -> None:
        if not run:
            return
        collapsed.append({
            "kind": FOLDABLE_KINDS[run[0]["kind"]],
            "at_ms": run[-1]["at_ms"],
            "chars": len(run),
            "text": run[-1]["text"],
        })
        run.clear()

    for moment in moments:
        kind = moment["kind"]
        if kind in FOLDABLE_KINDS:
            if run and run[0]["kind"] != kind:
                flush()
            run.append(moment)
            continue
        flush()
        collapsed.append(moment)

    flush()
    return collapsed


def _format_timing_suffix(moment: dict) -> str:
    """Format inline dwell/IKI/rollover brackets for a single-keystroke moment."""
    dwell = _finite_float(moment.get("dwell_ms"))
    iki = _finite_float(moment.get("iki_ms"))
    flight = _finite_float(moment.get("flight_ms"))
    parts: list[str] = []
    if dwell is not None:
        parts.append(f"dwell {dwell:.0f}ms")
    if iki is not None:
        parts.append(f"iki {iki:.0f}ms")
    suffix = f" [{', '.join(parts)}]" if parts else ""
    if flight is not None and round(flight, 3) < 0.0:
        overlap = abs(flight)
        if round(overlap) == 0:
            suffix += f" [rollover -{overlap:.1f}ms]"
        else:
            suffix += f" [rollover -{round(overlap):.0f}ms]"
    return suffix


_SINGLE_KEY_KINDS = frozenset(
    {"begin", "typing", "backspace", "typo", "correction", "revision_delete", "revision_retype"}
)


def _describe(
    moment: dict,
    *,
    show_timings: bool = False,
    full: bool = False,
    continuation_backspace: bool = False,
) -> str:
    kind = moment["kind"]
    if kind == "begin":
        if full and not moment.get("is_backspace") and moment.get("char") is not None:
            desc = f"start writing {display_char(moment['char'])!r}"
        else:
            desc = "start writing"
    elif kind == "run":
        return f"type {moment['chars']} characters"
    elif kind == "revision_delete_run":
        return f"delete back {moment['chars']} characters"
    elif kind == "revision_retype_run":
        return f"rewrite {moment['chars']} characters"
    elif kind == "pause":
        base = f"pause {format_duration(moment['pause_ms'])}"
        role = moment.get("role")
        if role and role != "text":
            if role in ("typo", "correction"):
                label = "typo"
            elif role in ("revision", "revision_delete", "revision_retype"):
                label = "revision"
            else:
                label = sanitize_terminal_text(str(role), preserve_whitespace=False)
            return f"{base} ({label})"
        return base
    elif kind == "typo":
        desc = f"mistype {display_char(moment['char'])!r}"
    elif kind == "correction":
        if moment["is_backspace"]:
            desc = "backspace" if continuation_backspace else "notice it, backspace"
        else:
            desc = f"retype {display_char(moment['char'])!r}"
    elif kind == "revision_delete":
        desc = "delete back" if moment["is_backspace"] else "revise"
    elif kind == "revision_retype":
        if moment.get("char") is not None:
            desc = f"rewrite {display_char(moment['char'])!r}"
        else:
            desc = "rewrite"
    elif kind == "session_gap":
        return f"STOP - {format_duration(moment['duration_ms'])} until the next session"
    elif kind in ("typing", "backspace"):
        if moment.get("is_backspace"):
            desc = "backspace"
        else:
            desc = f"type {display_char(moment['char'])!r}"
    else:
        return sanitize_terminal_text(str(kind), preserve_whitespace=False)

    if show_timings and kind in _SINGLE_KEY_KINDS:
        return desc + _format_timing_suffix(moment)
    return desc


def render(
    record: dict[str, Any],
    full: bool = False,
    width: int = DEFAULT_WIDTH,
    pause_threshold_ms: float = DEFAULT_PAUSE_THRESHOLD_MS,
    *,
    sanitize_final: bool = True,
    show_timings: bool = False,
) -> str:
    """Render `record` as a plain-text replay of the writing process.

    With `full`, every keystroke gets its own line. Otherwise runs of ordinary
    typing are collapsed and only the interesting moments are listed.
    `sanitize_final` (default True) neutralizes terminal escape/control/BiDi
    sequences in the trailing `Final text` block and metadata header.
    `show_timings` (default False) annotates single-keystroke rows in `full=True`
    mode with inline `[dwell Xms, iki Yms]` and `[rollover -Zms]` tags.
    """
    if isinstance(width, bool) or not isinstance(width, int) or width < 0:
        raise ValueError("width must be a non-negative integer")
    if (
        isinstance(pause_threshold_ms, bool)
        or not isinstance(pause_threshold_ms, (int, float))
        or not math.isfinite(pause_threshold_ms)
        or pause_threshold_ms < 0
    ):
        raise ValueError("pause_threshold_ms must be finite and >= 0")

    if not isinstance(record, dict):
        record = {}
    raw_stats = record.get("statistics")
    stats = raw_stats if isinstance(raw_stats, dict) else {}
    raw_meta = record.get("metadata")
    meta = raw_meta if isinstance(raw_meta, dict) else {}
    raw_target = record.get("target_text")
    target = raw_target if isinstance(raw_target, str) else ""
    raw_keystrokes = record.get("keystrokes")
    keystrokes = raw_keystrokes if isinstance(raw_keystrokes, list) else []
    intervals_list = _record_intervals(record, keystrokes)
    diag = compute_diagnostics({**record, "intervals": intervals_list})

    max_keyup_ms = 0.0
    for ev in keystrokes:
        if isinstance(ev, dict):
            up = _finite_float(ev.get("keyup_ms"))
            if up is not None and up > max_keyup_ms:
                max_keyup_ms = up
    session_gap_total_ms = math.fsum(
        dur
        for iv in intervals_list
        if isinstance(iv, dict)
        and iv.get("kind") == "session_gap"
        and (dur := _finite_float(iv.get("duration_ms"))) is not None
        and dur >= 0.0
    )

    active_time_ms, total_time_ms = _elapsed_times(
        stats, max_keyup_ms, intervals_list, session_gap_total_ms
    )
    wpm_active = _finite_float(stats.get("wpm_active"))
    if wpm_active is None:
        minutes = active_time_ms / 60_000.0
        wpm_active = (len(target) / 5.0) / minutes if minutes > 0.0 else 0.0
        if not math.isfinite(wpm_active):
            wpm_active = 0.0

    fallback_backspaces = sum(
        1 for ev in keystrokes if isinstance(ev, dict) and ev.get("kind") == "backspace"
    )
    fallback_typos = sum(
        1 for ev in keystrokes if isinstance(ev, dict) and ev.get("role") == "typo"
    )
    fallback_gaps = sum(
        1 for iv in intervals_list
        if isinstance(iv, dict) and iv.get("kind") == "session_gap"
        and (duration := _finite_float(iv.get("duration_ms"))) is not None
        and duration >= 0.0
    )
    stat_session_gaps = stats.get("session_gaps", fallback_gaps)
    has_session_gaps = bool(stat_session_gaps) and str(stat_session_gaps) != "0"

    safe_profile = sanitize_terminal_text(
        str(meta.get("profile", "unknown")), preserve_whitespace=False
    )
    safe_seed = (
        sanitize_terminal_text(str(meta["seed"]), preserve_whitespace=False)
        if meta.get("seed") is not None
        else None
    )
    safe_input_chars = sanitize_terminal_text(
        str(meta.get("input_chars", len(target))), preserve_whitespace=False
    )
    safe_input_words = sanitize_terminal_text(
        str(meta.get("input_words", len(target.split()))), preserve_whitespace=False
    )
    safe_keystrokes = sanitize_terminal_text(
        str(stats.get("keystrokes", len(keystrokes))), preserve_whitespace=False
    )
    safe_backspaces = sanitize_terminal_text(
        str(stats.get("backspaces", fallback_backspaces)), preserve_whitespace=False
    )
    safe_typo_keystrokes = sanitize_terminal_text(
        str(stats.get("typo_keystrokes", fallback_typos)), preserve_whitespace=False
    )
    safe_session_gaps = sanitize_terminal_text(
        str(stat_session_gaps), preserve_whitespace=False
    )
    rendered_target = sanitize_terminal_text(target) if sanitize_final else target

    lines = [
        "Typepyyy writing replay",
        "=" * 23,
        "",
        f"  characters : {safe_input_chars}  ({safe_input_words} words)",
        f"  profile    : {safe_profile}"
        + (f", seed {safe_seed}" if safe_seed is not None else ""),
        f"  elapsed    : {format_duration(active_time_ms)} writing"
        + (
            f", {format_duration(total_time_ms)} wall clock"
            if has_session_gaps
            else ""
        ),
        f"  speed      : {wpm_active:.1f} WPM",
        f"  keystrokes : {safe_keystrokes}"
        f" ({safe_backspaces} backspaces,"
        f" {safe_typo_keystrokes} typo keystrokes,"
        f" {safe_session_gaps} session gap{'s' if safe_session_gaps != '1' else ''})",
        f"  kinematics : dwell {diag['mean_dwell_ms']:.0f} ms mean"
        f" ({diag['median_dwell_ms']:.0f} ms med),"
        f" motor IKI {diag['mean_motor_iki_ms']:.0f} ms mean"
        f" ({diag['median_motor_iki_ms']:.0f} ms med),"
        f" lag-1 r={diag['lag1_autocorrelation']:.2f}",
        f"  rollover   : {diag['rollover_keystrokes']} keystrokes"
        f" ({diag['rollover_rate'] * 100.0:.1f}%)"
        + (
            f", mean overlap {diag['mean_overlap_ms']:.0f} ms"
            if diag["rollover_keystrokes"] > 0
            else ""
        ),
        f"  pauses     : {diag['pause_count']}"
        f" ({diag['thinking_pauses']} thinking,"
        f" {diag['typo_pauses']} typo,"
        f" {diag['revision_pauses']} revision,"
        f" {diag['long_pauses_2s']} >=2s;"
        f" total {format_duration(diag['total_pause_ms'])},"
        f" {diag['pause_time_ratio'] * 100.0:.0f}% of active time)",
        f"  bursts     : {diag['burst_count']}"
        f" (mean {diag['mean_burst_chars']:.1f} chars,"
        f" max {diag['max_burst_chars']};"
        f" {diag['backspace_bursts']} backspace bursts)",
        "",
    ]

    moments = _moments(record, pause_threshold_ms, width, collapse=not full)

    if not moments:
        lines.append("  (no keystrokes)")
        return "\n".join(lines)

    lines.append(f"  {'TIME':>12}  {'DOCUMENT'[:width + 2]:<{width + 2}} EVENT")
    lines.append(f"  {'-' * 12}  {'-' * (width + 2)} {'-' * 30}")

    inline_timings = bool(show_timings and full)
    prev_was_correction_bs = False
    for moment in moments:
        if moment["kind"] == "session_gap":
            prev_was_correction_bs = False
            lines.append("")
            lines.append(
                f"  {format_timestamp(moment['at_ms']):>12}  {_describe(moment)}"
            )
            lines.append("")
            continue
        is_correction_bs = (
            moment["kind"] == "correction" and bool(moment.get("is_backspace"))
        )
        document = visible_tail(moment["text"], width)
        padding = " " * max(0, width + 2 - wcswidth(document))
        lines.append(
            f"  {format_timestamp(moment['at_ms']):>12}  "
            f"{document}{padding} "
            f"{_describe(moment, show_timings=inline_timings, full=full, continuation_backspace=is_correction_bs and prev_was_correction_bs)}"
        )
        prev_was_correction_bs = is_correction_bs

    lines.extend(["", "Final text", "-" * 10, rendered_target, ""])
    return "\n".join(lines)
