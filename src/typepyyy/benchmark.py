"""
Project Typepyyy - 5-skill statistical realism and autocorrelation benchmark.

Measures keystroke WPM, active WPM, dwell distribution, motor inter-key
intervals, IKI CV/skewness/kurtosis, multi-lag autocorrelation (lag-1/2/5),
dwell-IKI correlation, rollover rate, deletion ratio, floor-bin density, and
how closely emitted autocorrelation tracks `--target-autocorrelation` across
five digraph mixes.

    python benchmark.py            # full 5-profile + tracking tables
    python benchmark.py --seeds 80 # steadier means, slower; bracketed bands are
                                   # observed min-max ranges
    python benchmark.py --json     # structured RFC-8259 JSON export

Everything here is measured through typepyyy.pipeline.generate, so what it
reports is what the CLI produces. It writes nothing.
"""

import argparse
from collections.abc import Callable, Mapping, Sequence
from itertools import pairwise
import json
import math
import sys
from typing import Any

from typepyyy import emit_common
from typepyyy import macro_scripter as ms
from typepyyy import pipeline
from typepyyy import timing_engine as te

DEFAULT_SEEDS = 40

PROSE = (
    "Academic integrity depends on evidence that a piece of writing was "
    "actually composed by the person who submitted it. The process leaves "
    "traces that a finished document does not: the pauses where the writer "
    "was thinking, the sentences that were written and then taken back, the "
    "gaps where they stopped for a while and came back to it. A finished "
    "essay records none of that. Process data records all of it, and that "
    "asymmetry is what makes it worth collecting. "
)

TEXT_KINDS = {
    "English prose": PROSE,
    "Same-finger heavy": (
        "deed feed greed breed freed treed decreed agreed exceed proceed "
        "kimono minimum unmimicked lollipop pupil bubble juju numb humdrum "
    ) * 4,
    "Alternation heavy": (
        "the them then they their theme there thence rhythm eighth height "
        "problem penalty auditor turkey dormant island signal profit "
    ) * 4,
    "Punctuation/caps heavy": (
        'He said, "Why NOW?" - and (again) asked: "WHO, exactly?" '
        "A.B.C.; D.E.F.! G/H\\I? J-K_L. M+N=O. P*Q&R^S. "
    ) * 4,
    "Digits/code heavy": (
        "def parse_v2(x0=1024, y1=2048): return (x0 * 37 + y1) % 9973\n"
        "for idx in range(128): total += items[idx] * 0.25 + 42\n"
    ) * 4,
}

TARGETS = (0.35, 0.50, 0.65)


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values) if values else 0.0


def _std(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2 or min(values) == max(values):
        return 0.0
    mu = math.fsum(values) / n
    var = math.fsum((x - mu) ** 2 for x in values) / n
    return math.sqrt(max(0.0, var))


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    n = len(sorted_values)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_values[0])
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(
        sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo])
    )


def _skewness(values: Sequence[float]) -> float:
    n = len(values)
    if n < 3:
        return 0.0
    sd = _std(values)
    if sd <= 0.0:
        return 0.0
    mu = math.fsum(values) / n
    return float(math.fsum(((x - mu) / sd) ** 3 for x in values) / n)


def _kurtosis(values: Sequence[float]) -> float:
    """Non-excess kurtosis (Gaussian = 3.0). Returns 0.0 if undefined."""
    n = len(values)
    if n < 4:
        return 0.0
    sd = _std(values)
    if sd <= 0.0:
        return 0.0
    mu = math.fsum(values) / n
    return float(math.fsum(((x - mu) / sd) ** 4 for x in values) / n)


def _pearson_correlation(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = min(len(xs), len(ys))
    if n < 3:
        return 0.0
    mx = math.fsum(xs[:n]) / n
    my = math.fsum(ys[:n]) / n
    vx = math.fsum((x - mx) ** 2 for x in xs[:n])
    vy = math.fsum((y - my) ** 2 for y in ys[:n])
    if vx <= 0.0 or vy <= 0.0:
        return 0.0
    cov = math.fsum((x - mx) * (y - my) for x, y in zip(xs[:n], ys[:n], strict=True))
    return float(max(-1.0, min(1.0, cov / math.sqrt(vx * vy))))


def lag_autocorrelation_segments(
    segments: Sequence[Sequence[float]], lag: int
) -> float:
    """Pooled within-segment lag-k autocorrelation of log(values)."""
    if isinstance(lag, bool) or not isinstance(lag, int) or lag < 1:
        raise ValueError(f"lag must be >= 1, got {lag}")
    xs: list[float] = []
    ys: list[float] = []
    for seg in segments:
        logs = [math.log(v) for v in seg if math.isfinite(v) and v > 0.0]
        if len(logs) > lag:
            xs.extend(logs[:-lag])
            ys.extend(logs[lag:])
    n = len(xs)
    if n < 2:
        return 0.0
    if min(xs) == max(xs) or min(ys) == max(ys):
        return 0.0
    mean_x = math.fsum(xs) / n
    mean_y = math.fsum(ys) / n
    var_x = math.fsum((x - mean_x) ** 2 for x in xs)
    var_y = math.fsum((y - mean_y) ** 2 for y in ys)
    if var_x <= 0.0 or var_y <= 0.0:
        return 0.0
    cov = math.fsum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    return float(max(-1.0, min(1.0, cov / math.sqrt(var_x * var_y))))


def _floor_bin_density(
    values: Sequence[float],
    bin_width_ms: float = 5.0,
    *,
    floor_ms: float = te.MIN_IKI_MS,
) -> float:
    """Fraction of values landing within `bin_width_ms` of `floor_ms`."""
    if len(values) < 2:
        return 0.0
    ceiling = floor_ms + bin_width_ms
    count = sum(1 for v in values if v <= ceiling)
    return float(count / len(values))


def _record_finger_of(record: Any) -> Callable[[str], int]:
    """Recover the seeded finger strategy, using touch typing for legacy data."""
    meta = record.get("metadata") if isinstance(record, Mapping) else None
    if isinstance(meta, Mapping):
        profile = meta.get("profile")
        seed = meta.get("seed")
        if (
            isinstance(profile, str)
            and profile in te.PROFILES
            and isinstance(seed, int)
            and not isinstance(seed, bool)
            and seed >= 0
        ):
            return te.TimingEngine(profile=profile, seed=seed).finger_of
    return te.finger_of


def _event_finger(event: dict, finger_of: Callable[[str], int]) -> int:
    if event.get("kind") == pipeline.KIND_BACKSPACE:
        return finger_of(te.BACKSPACE)
    char = event.get("char")
    if not isinstance(char, str) or not char or char == te.BACKSPACE:
        return 0
    return finger_of(char)


def _event_hand(char: str) -> str:
    """Return hand classification matching TimingEngine._hand()."""
    if not isinstance(char, str) or len(char) != 1:
        return "unknown"
    key = te._base_key_of(char)
    if key == " ":
        return "thumb"
    if key == "\t":
        return "left"
    if key in ("\n", "\r", te.BACKSPACE):
        return "right"
    if key in te.LEFT_HAND_KEYS:
        return "left"
    if key in te.RIGHT_HAND_KEYS:
        return "right"
    return "unknown"


def _round_finite(value: float, digits: int = 4) -> float:
    if not math.isfinite(value):
        return 0.0
    return round(float(value), digits) + 0.0


def _clean_finite_float(
    value: Any, default: float | None = None
) -> float | None:
    """Coerce numeric finite scalars (rejecting bool, None, str/bytes, NaN/Inf)."""
    if value is None or isinstance(value, (bool, str, bytes)):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(num):
        return default
    return num


def _sanitize_events(events: Any) -> list[dict]:
    """Return valid dict event entries from any sequence, else an empty list."""
    if isinstance(events, (str, bytes)) or not isinstance(events, Sequence):
        return []
    return [ev for ev in events if isinstance(ev, dict)]


# --- Forensic Realism Metric Calculators (12 metrics) ------------------------


def dfa_alpha(values: Sequence[float]) -> float:
    """DFA-1 scaling exponent on log(values) over box sizes n in [8, min(256, N/4)]."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        return 0.0
    logs: list[float] = []
    for raw in values:
        v = _clean_finite_float(raw)
        if v is not None and v > 0.0:
            logs.append(math.log(v))
    n_pts = len(logs)
    max_box = min(256, n_pts // 4)
    if max_box < 8:
        return 0.0

    mu = math.fsum(logs) / n_pts
    profile: list[float] = []
    acc = 0.0
    for val in logs:
        acc += val - mu
        profile.append(acc)

    lo_l = math.log(8.0)
    hi_l = math.log(float(max_box))
    boxes = sorted(
        {
            max(8, min(max_box, round(math.exp(lo_l + (hi_l - lo_l) * i / 13.0))))
            for i in range(14)
        }
    )
    if len(boxes) < 2:
        return 0.0

    log_n: list[float] = []
    log_f: list[float] = []
    for box in boxes:
        n_seg = n_pts // box
        if n_seg < 1:
            continue
        t_bar = 0.5 * (box - 1)
        s_tt = box * (box * box - 1) / 12.0
        if s_tt <= 0.0:
            continue

        starts = [idx * box for idx in range(n_seg)]
        rem = n_pts % box
        if rem > 0:
            starts.extend(n_pts - (idx + 1) * box for idx in range(n_seg))

        seg_vars: list[float] = []
        for start in starts:
            seg = profile[start:start + box]
            y_bar = math.fsum(seg) / box
            s_ty = math.fsum(
                (t - t_bar) * (val - y_bar) for t, val in enumerate(seg)
            )
            slope = s_ty / s_tt
            intercept = y_bar - slope * t_bar
            mse = (
                math.fsum(
                    (val - (intercept + slope * t)) ** 2
                    for t, val in enumerate(seg)
                )
                / box
            )
            seg_vars.append(max(0.0, mse))

        fluct = math.sqrt(math.fsum(seg_vars) / len(seg_vars)) if seg_vars else 0.0
        if fluct > 0.0 and math.isfinite(fluct):
            log_n.append(math.log(float(box)))
            log_f.append(math.log(fluct))

    if len(log_n) < 2:
        return 0.0
    mx = math.fsum(log_n) / len(log_n)
    my = math.fsum(log_f) / len(log_f)
    vx = math.fsum((x - mx) ** 2 for x in log_n)
    if vx <= 0.0:
        return 0.0
    cov = math.fsum((x - mx) * (y - my) for x, y in zip(log_n, log_f, strict=True))
    return float(cov / vx)


def _flight_cliff_counts(events: Sequence[dict]) -> tuple[int, int]:
    """Counts of cross-hand motor flights in (15, 40] ms vs (40, 65] ms."""
    clean = _sanitize_events(events)
    in_lo = 0
    in_hi = 0
    for prev, curr in pairwise(clean):
        if prev.get("kind") != pipeline.KIND_KEY or curr.get("kind") != pipeline.KIND_KEY:
            continue
        motor = _clean_finite_float(curr.get("motor_iki_ms"))
        iki = _clean_finite_float(curr.get("iki_ms"))
        flight = _clean_finite_float(curr.get("flight_ms"))
        if motor is None or iki is None or flight is None:
            continue
        if motor <= 0.0 or (iki - motor) >= 1.0:
            continue
        p_hand = _event_hand(prev.get("char", ""))
        c_hand = _event_hand(curr.get("char", ""))
        if "unknown" in (p_hand, c_hand) or p_hand == c_hand:
            continue
        if 15.0 < flight <= 40.0:
            in_lo += 1
        elif 40.0 < flight <= 65.0:
            in_hi += 1
    return in_lo, in_hi


def flight_cliff_ratio_40ms(events: Sequence[dict]) -> float:
    """Opposite-hand flight density in (15, 40] ms divided by (40, 65] ms."""
    in_lo, in_hi = _flight_cliff_counts(events)
    return float(in_lo / in_hi) if in_hi > 0 else 0.0


def _shdf_rollover_counts(
    events: Sequence[dict], *, finger_of: Callable[[str], int] = te.finger_of
) -> tuple[int, int]:
    """Count (rollovers, transitions) on same-hand different-finger motor pairs."""
    clean = _sanitize_events(events)
    rollovers = 0
    transitions = 0
    for prev, curr in pairwise(clean):
        if prev.get("kind") != pipeline.KIND_KEY or curr.get("kind") != pipeline.KIND_KEY:
            continue
        motor = _clean_finite_float(curr.get("motor_iki_ms"))
        flight = _clean_finite_float(curr.get("flight_ms"))
        if motor is None or flight is None or motor <= 0.0:
            continue
        p_ch = prev.get("char", "")
        c_ch = curr.get("char", "")
        p_hand = _event_hand(p_ch)
        c_hand = _event_hand(c_ch)
        if p_hand not in ("left", "right") or p_hand != c_hand:
            continue
        pf = finger_of(p_ch)
        cf = finger_of(c_ch)
        if pf == 0 or cf == 0 or pf == cf:
            continue
        transitions += 1
        if round(flight, 3) < 0.0:
            rollovers += 1
    return rollovers, transitions


def same_hand_diff_finger_rollover_rate(events: Sequence[dict]) -> float:
    """Same-hand different-finger rollover assuming canonical touch typing."""
    rollovers, transitions = _shdf_rollover_counts(events)
    return float(rollovers / transitions) if transitions > 0 else 0.0


def _revision_verbatim_counts(
    events: Sequence[dict], *, min_chars: int = 6
) -> tuple[int, int]:
    """Count `(verbatim, total)` multi-char (`>= min_chars`) delete->retype spans."""
    clean = _sanitize_events(events)
    buf: list[str] = []
    verbatim = 0
    total = 0
    i = 0
    n = len(clean)
    while i < n:
        ev = clean[i]
        if ev.get("kind") == pipeline.KIND_BACKSPACE:
            j = i
            while j < n and clean[j].get("kind") == pipeline.KIND_BACKSPACE:
                j += 1
            dlen = j - i
            actual = min(dlen, len(buf))
            deleted = "".join(buf[-actual:]) if actual else ""
            if actual:
                del buf[-actual:]
            if actual >= min_chars:
                total += 1
                # Compare deleted span against the net text produced right after
                # the deletion (allowing brief 1-4 char local typo repairs).
                added: list[str] = []
                k = j
                while k < n and len(added) < actual:
                    nxt = clean[k]
                    if nxt.get("kind") == pipeline.KIND_BACKSPACE:
                        if nxt.get("role") == ms.ROLE_REVISION_DELETE:
                            break
                        bs_run = 0
                        while (
                            k + bs_run < n
                            and clean[k + bs_run].get("kind") == pipeline.KIND_BACKSPACE
                        ):
                            bs_run += 1
                        if bs_run >= min_chars or bs_run > len(added):
                            break
                        del added[-bs_run:]
                        k += bs_run
                        continue
                    ch = nxt.get("char")
                    if isinstance(ch, str):
                        added.append(ch)
                    k += 1
                if "".join(added) == deleted:
                    verbatim += 1
            i = j
        else:
            ch = ev.get("char")
            if isinstance(ch, str):
                buf.append(ch)
            i += 1
    return verbatim, total


def verbatim_revision_rate(events: Sequence[dict], *, min_chars: int = 6) -> float:
    """Fraction of `>= min_chars` delete->retype spans where deleted == retyped."""
    verbatim, total = _revision_verbatim_counts(events, min_chars=min_chars)
    return float(verbatim / total) if total > 0 else 0.0


def _paragraph_resume_offset(whitespace: str) -> int | None:
    """Index of the first key after a paragraph break, including indentation."""
    newlines = 0
    for i, char in enumerate(whitespace):
        if not ms._is_newline(char):
            continue
        following = whitespace[i + 1:i + 2]
        if char == "\r" and following == "\n":
            continue  # Count a CRLF pair once, on the LF.
        newlines += 1
        # MacroScripter pauses after the last consecutive newline, before
        # any indentation. A whitespace-only line also counts as blank.
        if (newlines >= 2 or char == "\u2029") and not ms._is_newline(following):
            return i + 1
    return None


def _collect_pause_hierarchy_samples(
    events: Sequence[dict],
) -> dict[str, list[float]]:
    """Collect boundary latency samples (ms) by syntactic location in O(N) time."""
    clean = _sanitize_events(events)
    buckets: dict[str, list[float]] = {
        "within_word": [],
        "between_word": [],
        "clause": [],
        "sentence": [],
        "paragraph": [],
    }
    buf: list[str] = []
    n = len(clean)
    i = 0
    while i < n:
        ev = clean[i]
        kind = ev.get("kind")
        if kind == pipeline.KIND_BACKSPACE:
            if buf:
                buf.pop()
            i += 1
            continue
        ch = ev.get("char")
        # The whitespace loop below only consumes key events. Skip malformed
        # kinds here so a stray space can never leave the cursor stationary.
        if kind != pipeline.KIND_KEY or not isinstance(ch, str) or len(ch) != 1:
            i += 1
            continue

        # Detect whitespace runs bridging two clean forward text characters.
        if ch.isspace():
            ws_start = i
            ws_chars: list[str] = []
            ws_has_gap = False
            while (
                i < n
                and clean[i].get("kind") == pipeline.KIND_KEY
                and isinstance(clean[i].get("char"), str)
                and len(clean[i]["char"]) == 1
                and clean[i]["char"].isspace()
            ):
                w_ev = clean[i]
                w_motor = _clean_finite_float(w_ev.get("motor_iki_ms"))
                if w_motor is None or (i > 0 and w_motor == 0.0):
                    ws_has_gap = True
                ws_chars.append(w_ev["char"])
                buf.append(w_ev["char"])
                i += 1

            ws_str = "".join(ws_chars)
            if (
                not ws_has_gap
                and ws_start > 0
                and i < n
                and clean[ws_start - 1].get("kind") == pipeline.KIND_KEY
                and clean[ws_start - 1].get("role")
                in (ms.ROLE_TEXT, ms.ROLE_CORRECTION, ms.ROLE_REVISION_RETYPE)
                and clean[ws_start].get("role") == ms.ROLE_TEXT
                and clean[i].get("kind") == pipeline.KIND_KEY
                and clean[i].get("role") == ms.ROLE_TEXT
            ):
                next_motor = _clean_finite_float(clean[i].get("motor_iki_ms"))
                next_iki = _clean_finite_float(clean[i].get("iki_ms"))
                ws_iki = _clean_finite_float(clean[ws_start].get("iki_ms"))
                if (
                    next_motor is not None
                    and next_motor > 0.0
                    and next_iki is not None
                    and ws_iki is not None
                ):
                    resume = _paragraph_resume_offset(ws_str)
                    if resume is not None:
                        onset = clean[ws_start + resume]
                        latency = _clean_finite_float(onset.get("iki_ms"))
                        if latency is not None and onset.get("role") == ms.ROLE_TEXT:
                            buckets["paragraph"].append(latency)
                    elif ws_str == " ":
                        # O(1) backward scan over the preceding word in `buf`.
                        word_end = len(buf) - len(ws_chars)
                        while word_end > 0 and buf[word_end - 1].isspace():
                            word_end -= 1
                        word_start = word_end
                        while word_start > 0 and not buf[word_start - 1].isspace():
                            word_start -= 1
                        prev_word = "".join(buf[word_start:word_end])
                        ctx = ms.MacroScripter._context_after(prev_word)
                        boundary_iki = max(ws_iki, next_iki)
                        if ctx == "sentence":
                            buckets["sentence"].append(boundary_iki)
                        elif ctx == "clause":
                            buckets["clause"].append(boundary_iki)
                        else:
                            buckets["between_word"].append(boundary_iki)
            continue

        # Within-word clean forward letter-to-letter transition.
        if (
            i > 0
            and ev.get("role") == ms.ROLE_TEXT
            and clean[i - 1].get("kind") == pipeline.KIND_KEY
            and clean[i - 1].get("role") == ms.ROLE_TEXT
            and isinstance(clean[i - 1].get("char"), str)
            and len(clean[i - 1]["char"]) == 1
            and clean[i - 1]["char"].isalpha()
            and ch.isalpha()
        ):
            motor = _clean_finite_float(ev.get("motor_iki_ms"))
            iki = _clean_finite_float(ev.get("iki_ms"))
            if motor is not None and motor > 0.0 and iki is not None:
                buckets["within_word"].append(iki)

        buf.append(ch)
        i += 1
    return buckets


def _summarize_pause_buckets(
    buckets: dict[str, list[float]],
) -> dict[str, dict[str, float]]:
    medians: dict[str, float] = {}
    pct_over_2s: dict[str, float] = {}
    for key in ("within_word", "between_word", "clause", "sentence", "paragraph"):
        vals = buckets.get(key, [])
        medians[key] = _round_finite(_quantile(sorted(vals), 0.5), 3) if vals else 0.0
        if key != "within_word":
            pct_over_2s[key] = (
                _round_finite(
                    100.0 * sum(1 for v in vals if v >= 2000.0) / len(vals), 2
                )
                if vals
                else 0.0
            )
    return {"medians_ms": medians, "pct_over_2s": pct_over_2s}


def measure_pause_hierarchy(events: Sequence[dict]) -> dict[str, dict[str, float]]:
    """Compute boundary median latencies (ms) and `% >= 2000 ms` by location."""
    return _summarize_pause_buckets(_collect_pause_hierarchy_samples(events))


def _extract_p_burst_word_lengths(events: Sequence[dict]) -> list[int]:
    """Extract word lengths of pause-terminated cognitive P-bursts."""
    clean = _sanitize_events(events)
    bursts: list[int] = []
    words = 0
    in_word = False
    for idx, ev in enumerate(clean):
        kind = ev.get("kind")
        role = ev.get("role")
        if kind == pipeline.KIND_BACKSPACE:
            if role == ms.ROLE_REVISION_DELETE:
                # Revision terminates an R-burst rather than a P-burst.
                words = 0
                in_word = False
            continue
        if role in (ms.ROLE_TYPO, ms.ROLE_CORRECTION):
            continue
        ch = ev.get("char")
        if not isinstance(ch, str) or len(ch) != 1:
            continue

        iki = _clean_finite_float(ev.get("iki_ms"))
        motor = _clean_finite_float(ev.get("motor_iki_ms"))
        silence = (
            (iki - motor)
            if iki is not None and motor is not None and motor > 0.0
            else 0.0
        )
        is_gap = (
            idx > 0
            and iki is not None
            and iki > 0.0
            and motor is not None
            and motor == 0.0
        )
        is_thinking_pause = (
            idx > 0
            and role == ms.ROLE_TEXT
            and (
                silence >= 350.0
                or (iki is not None and iki >= 2000.0)
                or is_gap
            )
        )
        if is_thinking_pause and words > 0:
            bursts.append(words)
            words = 0
            in_word = False

        if ch.isspace():
            in_word = False
        elif not in_word:
            words += 1
            in_word = True

    if words > 0:
        bursts.append(words)
    return bursts


def measure_p_burst_shape(events: Sequence[dict]) -> tuple[float, float]:
    """Return `(p_burst_cv, p_burst_skew)` of P-burst word lengths."""
    lengths = [float(x) for x in _extract_p_burst_word_lengths(events)]
    if len(lengths) < 3:
        return 0.0, 0.0
    m = _mean(lengths)
    if m <= 0.0:
        return 0.0, 0.0
    return float(_std(lengths) / m), _skewness(lengths)


def split_half_key_dwell_r(
    events: Sequence[dict], *, min_per_half: int = 5
) -> float:
    """Pearson r of per-letter mean dwell between 1st and 2nd half of document."""
    clean = _sanitize_events(events)
    alpha_events: list[tuple[str, float]] = []
    for ev in clean:
        if ev.get("kind") != pipeline.KIND_KEY:
            continue
        ch = ev.get("char")
        if not isinstance(ch, str) or len(ch) != 1 or not ch.isalpha():
            continue
        dwell = _clean_finite_float(ev.get("dwell_ms"))
        if dwell is not None:
            alpha_events.append((ch.lower(), dwell))
    mid = len(alpha_events) // 2
    if mid < min_per_half:
        return 0.0
    first_half: dict[str, list[float]] = {}
    second_half: dict[str, list[float]] = {}
    for ch, dwell in alpha_events[:mid]:
        first_half.setdefault(ch, []).append(dwell)
    for ch, dwell in alpha_events[mid:]:
        second_half.setdefault(ch, []).append(dwell)

    common = sorted(
        ch
        for ch in first_half
        if len(first_half[ch]) >= min_per_half
        and len(second_half.get(ch, ())) >= min_per_half
    )
    if len(common) < 3:
        return 0.0
    xs = [_mean(first_half[ch]) for ch in common]
    ys = [_mean(second_half[ch]) for ch in common]
    return _pearson_correlation(xs, ys)


def _post_error_samples(events: Sequence[dict]) -> tuple[list[float], list[float]]:
    """Collect `(correction_char_1_to_3_motor_ikis, baseline_motor_ikis)`."""
    clean = _sanitize_events(events)
    corr_ikis: list[float] = []
    base_ikis: list[float] = []
    corr_run_pos = 0
    prev_kind = ""
    prev_role = ""
    for ev in clean:
        kind = ev.get("kind", "")
        role = ev.get("role", "")
        motor = _clean_finite_float(ev.get("motor_iki_ms"))
        valid_motor = motor is not None and motor > 0.0
        if kind == pipeline.KIND_KEY and role == ms.ROLE_CORRECTION:
            corr_run_pos += 1
            if corr_run_pos <= 3 and valid_motor and motor is not None:
                corr_ikis.append(motor)
        else:
            corr_run_pos = 0
            if (
                kind == pipeline.KIND_KEY
                and role == ms.ROLE_TEXT
                and prev_kind == pipeline.KIND_KEY
                and prev_role == ms.ROLE_TEXT
                and valid_motor
                and motor is not None
            ):
                base_ikis.append(motor)
        prev_kind = kind
        prev_role = role
    return corr_ikis, base_ikis


def post_error_slowing_ms(events: Sequence[dict]) -> float:
    """`mean(motor_iki on correction chars 1..3) - mean(baseline motor_iki)`."""
    corr_ikis, base_ikis = _post_error_samples(events)
    if not corr_ikis or not base_ikis:
        return 0.0
    return float(_mean(corr_ikis) - _mean(base_ikis))


def _lexical_onset_samples(events: Sequence[dict]) -> tuple[list[float], list[float]]:
    """Collect `(content_word_onset_ikis, function_word_onset_ikis)` (ms)."""
    clean = _sanitize_events(events)
    content_ikis: list[float] = []
    function_ikis: list[float] = []
    n = len(clean)
    prev_non_space = ""
    after_plain_space = False
    for i, ev in enumerate(clean):
        kind = ev.get("kind")
        if kind == pipeline.KIND_BACKSPACE:
            after_plain_space = False
            prev_non_space = ""
            continue
        ch = ev.get("char")
        if not isinstance(ch, str) or len(ch) != 1:
            after_plain_space = False
            continue
        if ch == " ":
            after_plain_space = (
                ev.get("role") == ms.ROLE_TEXT
                and prev_non_space not in (".", "!", "?", ",", ";", ":", "")
                and prev_non_space.isalpha()
            )
            continue
        if ch.isspace():
            after_plain_space = False
            prev_non_space = ""
            continue

        if (
            after_plain_space
            and ev.get("role") == ms.ROLE_TEXT
            and ch.isalpha()
        ):
            motor = _clean_finite_float(ev.get("motor_iki_ms"))
            iki = _clean_finite_float(ev.get("iki_ms"))
            if (
                motor is not None
                and motor > 0.0
                and iki is not None
                and 0.0 < iki < 2000.0
            ):
                # Look ahead over contiguous forward letters to identify the word.
                letters = [ch]
                j = i + 1
                while (
                    j < n
                    and clean[j].get("kind") == pipeline.KIND_KEY
                    and clean[j].get("role") == ms.ROLE_TEXT
                    and isinstance(clean[j].get("char"), str)
                    and len(clean[j]["char"]) == 1
                    and (
                        clean[j]["char"].isalpha()
                        or clean[j]["char"] in ("'", "\u2019")
                    )
                ):
                    letters.append(clean[j]["char"])
                    j += 1
                word = "".join(letters).lower().replace("\u2019", "'")
                if word in ms.FUNCTION_WORDS:
                    function_ikis.append(iki)
                elif len(word) >= 4 and word.isalpha():
                    content_ikis.append(iki)

        after_plain_space = False
        prev_non_space = ch
    return content_ikis, function_ikis


def lexical_onset_contrast_ms(events: Sequence[dict]) -> float:
    """`mean(IKI_content_word_onset) - mean(IKI_function_word_onset)` (ms)."""
    content_ikis, function_ikis = _lexical_onset_samples(events)
    if not content_ikis or not function_ikis:
        return 0.0
    return float(_mean(content_ikis) - _mean(function_ikis))


def autorepeat_delay_valid(events: Sequence[dict]) -> bool:
    """True if every backspace run entering < 45 ms repeat cadence had >= 250 ms delay."""
    clean = _sanitize_events(events)
    n = len(clean)
    i = 0
    while i < n:
        if clean[i].get("kind") != pipeline.KIND_BACKSPACE:
            i += 1
            continue
        j = i
        while j < n and clean[j].get("kind") == pipeline.KIND_BACKSPACE:
            j += 1
        run = clean[i:j]
        for k in range(1, len(run)):
            motor = _clean_finite_float(run[k].get("motor_iki_ms"))
            if motor is not None and 0.0 < motor < 45.0:
                had_delay = any(
                    (iki := _clean_finite_float(run[m].get("iki_ms"))) is not None
                    and iki >= 250.0
                    for m in range(1, k + 1)
                )
                if not had_delay:
                    return False
                break
        i = j
    return True


def _collect_shift_samples(
    record: Any,
) -> tuple[list[str], list[str], list[float]]:
    """Extract `(left_key_shift_sides, right_key_shift_sides, shift_leads_ms)`."""
    left_sides: list[str] = []
    right_sides: list[str] = []
    leads_ms: list[float] = []
    if not isinstance(record, Mapping):
        return left_sides, right_sides, leads_ms
    clean_ks = _sanitize_events(record.get("keystrokes"))
    if not clean_ks:
        return left_sides, right_sides, leads_ms
    try:
        timeline = list(
            emit_common.iter_execution_timeline(
                {"keystrokes": clean_ks, "metadata": record.get("metadata")},
                speed=1.0,
                realistic_shift=True,
            )
        )
    except (TypeError, ValueError, OverflowError):
        return left_sides, right_sides, leads_ms

    active_shift_t: float | None = None
    active_shift_side: str = ""
    waiting_first_key = False
    for offset_s, ev_type, payload in timeline:
        if not isinstance(payload, dict):
            continue
        if payload.get("kind") == "modifier" and payload.get("modifier") == "shift":
            if ev_type == "down":
                active_shift_t = offset_s * 1000.0
                active_shift_side = str(payload.get("side", "left"))
                waiting_first_key = True
            elif ev_type == "up":
                active_shift_t = None
                waiting_first_key = False
        elif ev_type == "down" and payload.get("kind") == "key" and waiting_first_key:
            ch = payload.get("char", "")
            if isinstance(ch, str) and len(ch) == 1 and emit_common._needs_shift(payload):
                if active_shift_t is not None:
                    lead = offset_s * 1000.0 - active_shift_t
                    if math.isfinite(lead) and lead >= 0.0:
                        leads_ms.append(lead)
                base = emit_common.physical_key(ch)
                if base in emit_common._LEFT_HAND_BASE:
                    left_sides.append(active_shift_side)
                elif base in emit_common._RIGHT_HAND_BASE:
                    right_sides.append(active_shift_side)
                waiting_first_key = False
    return left_sides, right_sides, leads_ms


def _shift_consistency_from_sides(
    left_sides: Sequence[str], right_sides: Sequence[str]
) -> float:
    total = len(left_sides) + len(right_sides)
    if total == 0:
        return 0.0
    aligned = 0
    for bucket in (left_sides, right_sides):
        if bucket:
            n_left = sum(1 for s in bucket if s == "left")
            n_right = len(bucket) - n_left
            aligned += max(n_left, n_right)
    return float(aligned / total)


def measure_shift_kinematics(record: Any) -> tuple[float, float]:
    """Return `(shift_side_consistency, shift_lead_skew)` via iter_execution_timeline()."""
    left_sides, right_sides, leads_ms = _collect_shift_samples(record)
    return _shift_consistency_from_sides(left_sides, right_sides), _skewness(leads_ms)


def _prose_motor_segments(events: Sequence[dict]) -> list[list[float]]:
    """Split prose character-to-character motor IKIs into continuous segments."""
    clean = _sanitize_events(events)
    segments: list[list[float]] = []
    current: list[float] = []
    for prev, curr in pairwise(clean):
        motor = _clean_finite_float(curr.get("motor_iki_ms"))
        if (
            prev.get("kind") == pipeline.KIND_KEY
            and curr.get("kind") == pipeline.KIND_KEY
            and motor is not None
            and motor > 0.0
        ):
            current.append(motor)
        elif current:
            segments.append(current)
            current = []
    if current:
        segments.append(current)
    return segments


def _collect_raw_forensic_samples(
    record: Any,
    *,
    finger_of: Callable[[str], int],
    prose_segments: list[list[float]] | None = None,
) -> dict[str, Any]:
    """Single-pass collection of raw per-record forensic samples and scalars."""
    clean = _sanitize_events(record.get("keystrokes")) if isinstance(record, Mapping) else []
    segs = _prose_motor_segments(clean) if prose_segments is None else prose_segments
    prose_motor = [v for seg in segs for v in seg]

    cliff_lo, cliff_hi = _flight_cliff_counts(clean)
    shdf_ro, shdf_tr = _shdf_rollover_counts(clean, finger_of=finger_of)
    rev_verb, rev_tot = _revision_verbatim_counts(clean)
    p_bursts = _extract_p_burst_word_lengths(clean)
    pause_buckets = _collect_pause_hierarchy_samples(clean)
    dwell_r = split_half_key_dwell_r(clean)
    corr_ikis, base_ikis = _post_error_samples(clean)
    content_ikis, func_ikis = _lexical_onset_samples(clean)
    ar_valid = bool(autorepeat_delay_valid(clean))
    left_sides, right_sides, shift_leads = _collect_shift_samples(record)

    return {
        "dfa_alpha": dfa_alpha(prose_motor),
        "lag20_acf": lag_autocorrelation_segments(segs, 20),
        "lag50_acf": lag_autocorrelation_segments(segs, 50),
        "cliff_counts": (cliff_lo, cliff_hi),
        "shdf_counts": (shdf_ro, shdf_tr),
        "rev_counts": (rev_verb, rev_tot),
        "p_bursts": p_bursts,
        "pause_buckets": pause_buckets,
        "split_half_key_dwell_r": dwell_r,
        "post_error_samples": (corr_ikis, base_ikis),
        "lexical_onset_samples": (content_ikis, func_ikis),
        "autorepeat_delay_valid": ar_valid,
        "shift_samples": (left_sides, right_sides, shift_leads),
    }


def _summarize_raw_forensics(raw: dict[str, Any]) -> dict[str, Any]:
    """Summarize raw single-record forensic samples into the public schema."""
    cliff_lo, cliff_hi = raw["cliff_counts"]
    shdf_ro, shdf_tr = raw["shdf_counts"]
    rev_verb, rev_tot = raw["rev_counts"]
    pause_hier = _summarize_pause_buckets(raw["pause_buckets"])

    p_burst_vals = [float(x) for x in raw["p_bursts"]]
    if len(p_burst_vals) >= 3 and (pb_mean := _mean(p_burst_vals)) > 0.0:
        p_burst_cv = float(_std(p_burst_vals) / pb_mean)
        p_burst_skew = _skewness(p_burst_vals)
    else:
        p_burst_cv = 0.0
        p_burst_skew = 0.0

    corr_ikis, base_ikis = raw["post_error_samples"]
    post_err = (
        float(_mean(corr_ikis) - _mean(base_ikis))
        if corr_ikis and base_ikis
        else 0.0
    )
    content_ikis, func_ikis = raw["lexical_onset_samples"]
    lex_contrast = (
        float(_mean(content_ikis) - _mean(func_ikis))
        if content_ikis and func_ikis
        else 0.0
    )
    left_sides, right_sides, shift_leads = raw["shift_samples"]
    shift_cons = _shift_consistency_from_sides(left_sides, right_sides)
    shift_skew = _skewness(shift_leads)

    return {
        "dfa_alpha": _round_finite(raw["dfa_alpha"], 4),
        "lag20_acf": _round_finite(raw["lag20_acf"], 4),
        "lag50_acf": _round_finite(raw["lag50_acf"], 4),
        "flight_cliff_ratio_40ms": _round_finite(
            cliff_lo / cliff_hi if cliff_hi > 0 else 0.0, 4
        ),
        "same_hand_diff_finger_rollover_rate": _round_finite(
            shdf_ro / shdf_tr if shdf_tr > 0 else 0.0, 4
        ),
        "verbatim_revision_rate": _round_finite(
            rev_verb / rev_tot if rev_tot > 0 else 0.0, 4
        ),
        "pause_hierarchy_medians_ms": pause_hier["medians_ms"],
        "pause_pct_over_2s": pause_hier["pct_over_2s"],
        "p_burst_cv": _round_finite(p_burst_cv, 4),
        "p_burst_skew": _round_finite(p_burst_skew, 4),
        "split_half_key_dwell_r": _round_finite(raw["split_half_key_dwell_r"], 4),
        "post_error_slowing_ms": _round_finite(post_err, 3),
        "lexical_onset_contrast_ms": _round_finite(lex_contrast, 3),
        "autorepeat_delay_valid": bool(raw["autorepeat_delay_valid"]),
        "shift_side_consistency": _round_finite(shift_cons, 4),
        "shift_lead_skew": _round_finite(shift_skew, 4),
    }


def measure_forensic_realism(record: Any) -> dict[str, Any]:
    """Compute all 12 forensic realism metrics for a single generated record."""
    raw = _collect_raw_forensic_samples(record, finger_of=_record_finger_of(record))
    return _summarize_raw_forensics(raw)


def keystroke_wpm(text: str, profile: str, seed: int) -> float:
    """WPM on the keystroke clock: transcription through the engine alone."""
    if not text:
        return 0.0
    engine = te.TimingEngine(profile=profile, seed=seed)
    engine.calibrate(text)
    timings = [engine.next_keystroke(char, is_backspace=False) for char in text]
    keydown = 0.0
    max_release = 0.0
    for idx, timing in enumerate(timings):
        if idx > 0:
            keydown += timing.iki_ms
            if timing.prev_overlap_ms > 0.0:
                max_release = max(max_release, keydown + timing.prev_overlap_ms)
        max_release = max(max_release, keydown + timing.dwell_ms)
    if max_release <= 0.0:
        return 0.0
    return (len(text) / 5.0) / (max_release / 60_000.0)


def _measure_record_base(
    record: Any, *, finger_of: Callable[[str], int]
) -> tuple[dict[str, float], list[list[float]]]:
    """Compute core per-record realism metrics and prose motor segments safely."""
    rec = record if isinstance(record, Mapping) else {}
    raw_stats = rec.get("statistics")
    stats = raw_stats if isinstance(raw_stats, Mapping) else {}
    events = _sanitize_events(rec.get("keystrokes"))

    key_events = [e for e in events if e.get("kind") == pipeline.KIND_KEY]
    dwell_source = key_events if key_events else events
    dwells: list[float] = []
    for ev in dwell_source:
        d = _clean_finite_float(ev.get("dwell_ms"))
        if d is not None:
            dwells.append(d)

    # Exclude session-gap resume IKIs (motor_iki_ms == 0.0) so multi-minute
    # inter-session breaks do not distort within-session IKI CV/skew/kurtosis.
    ikis: list[float] = []
    for ev in events[1:]:
        iki = _clean_finite_float(ev.get("iki_ms"))
        motor = _clean_finite_float(ev.get("motor_iki_ms"))
        if iki is not None and iki > 0.0 and motor is not None and motor > 0.0:
            ikis.append(iki)

    # Track active release per finger across both adjacent and non-adjacent
    # events (including thumb finger 11) to detect any physical same-finger overlap.
    same_finger_transitions = 0
    same_finger_rollovers = 0
    last_release_by_finger: dict[int, float] = {}
    for ev in events:
        cf = _event_finger(ev, finger_of)
        keydown = _clean_finite_float(ev.get("keydown_ms"))
        keyup = _clean_finite_float(ev.get("keyup_ms"))
        if cf != 0 and keydown is not None and keyup is not None:
            prev_rel = last_release_by_finger.get(cf)
            if prev_rel is not None:
                same_finger_transitions += 1
                if keydown < prev_rel:
                    same_finger_rollovers += 1
            last_release_by_finger[cf] = (
                keyup if prev_rel is None else max(prev_rel, keyup)
            )

    # Prose motor segments (character-to-character motor runs, matching
    # pipeline.summarize's lag1_autocorrelation segmentation).
    prose_segments: list[list[float]] = []
    current_segment: list[float] = []
    dwell_pairs_d: list[float] = []
    dwell_pairs_m: list[float] = []

    for prev, curr in pairwise(events):
        motor = _clean_finite_float(curr.get("motor_iki_ms"))
        if (
            prev.get("kind") == pipeline.KIND_KEY
            and curr.get("kind") == pipeline.KIND_KEY
            and motor is not None
            and motor > 0.0
        ):
            current_segment.append(motor)
            c_dwell = _clean_finite_float(curr.get("dwell_ms"))
            if c_dwell is not None:
                dwell_pairs_d.append(c_dwell)
                dwell_pairs_m.append(motor)
        elif current_segment:
            prose_segments.append(current_segment)
            current_segment = []
    if current_segment:
        prose_segments.append(current_segment)

    prose_motor = [v for seg in prose_segments for v in seg]
    sorted_motor = sorted(prose_motor)

    mean_iki = _mean(ikis)
    iki_cv = _std(ikis) / mean_iki if mean_iki > 0.0 else 0.0
    mean_motor = _mean(prose_motor)
    motor_cv = _std(prose_motor) / mean_motor if mean_motor > 0.0 else 0.0

    base: dict[str, float] = {
        "wpm_active": _round_finite(_clean_finite_float(stats.get("wpm_active"), 0.0) or 0.0),
        "mean_dwell_ms": _round_finite(_clean_finite_float(stats.get("mean_dwell_ms"), 0.0) or 0.0),
        "std_dwell_ms": _round_finite(_clean_finite_float(stats.get("std_dwell_ms"), 0.0) or 0.0),
        "dwell_skew": _skewness(dwells),
        "mean_motor_iki_ms": mean_motor,
        "median_motor_iki_ms": _quantile(sorted_motor, 0.5),
        "p90_motor_iki_ms": _quantile(sorted_motor, 0.9),
        "motor_iki_skew": _skewness(prose_motor),
        "motor_iki_cv": motor_cv,
        "iki_cv": iki_cv,
        "iki_skew": _skewness(ikis),
        "iki_kurtosis": _kurtosis(ikis),
        "lag1_autocorrelation": _round_finite(
            _clean_finite_float(stats.get("lag1_autocorrelation"), 0.0) or 0.0
        ),
        "lag2_autocorrelation": lag_autocorrelation_segments(prose_segments, 2),
        "lag5_autocorrelation": lag_autocorrelation_segments(prose_segments, 5),
        "dwell_iki_correlation": _pearson_correlation(dwell_pairs_d, dwell_pairs_m),
        "rollover_rate": _round_finite(
            _clean_finite_float(stats.get("rollover_rate"), 0.0) or 0.0
        ),
        "deletion_ratio": _round_finite(
            _clean_finite_float(stats.get("deletion_ratio"), 0.0) or 0.0
        ),
        "floor_bin_density": _floor_bin_density(prose_motor, bin_width_ms=5.0),
        "same_finger_rollover_rate": (
            same_finger_rollovers / same_finger_transitions
            if same_finger_transitions
            else 0.0
        ),
    }
    return base, prose_segments


def _measure_record_parts(record: Any) -> tuple[dict[str, float], dict[str, Any]]:
    """Share one seeded finger strategy and prose segmentation across metrics."""
    finger_of = _record_finger_of(record)
    base, prose_segments = _measure_record_base(record, finger_of=finger_of)
    raw = _collect_raw_forensic_samples(
        record, finger_of=finger_of, prose_segments=prose_segments
    )
    return base, raw


def measure_record_realism(record: dict) -> dict[str, float]:
    """Compute per-record statistical and forensic realism diagnostics as finite floats."""
    base, raw = _measure_record_parts(record)
    forensic = _summarize_raw_forensics(raw)
    p_meds = forensic["pause_hierarchy_medians_ms"]
    p_2s = forensic["pause_pct_over_2s"]

    return {
        **base,
        "lag20_acf": forensic["lag20_acf"],
        "lag50_acf": forensic["lag50_acf"],
        "dfa_alpha": forensic["dfa_alpha"],
        "flight_cliff_ratio_40ms": forensic["flight_cliff_ratio_40ms"],
        "same_hand_diff_finger_rollover_rate": forensic[
            "same_hand_diff_finger_rollover_rate"
        ],
        "verbatim_revision_rate": forensic["verbatim_revision_rate"],
        "pause_median_between_word_ms": p_meds["between_word"],
        "pause_median_clause_ms": p_meds["clause"],
        "pause_median_sentence_ms": p_meds["sentence"],
        "pause_median_paragraph_ms": p_meds["paragraph"],
        "pause_pct_over_2s_between_word": p_2s["between_word"],
        "pause_pct_over_2s_clause": p_2s["clause"],
        "pause_pct_over_2s_sentence": p_2s["sentence"],
        "pause_pct_over_2s_paragraph": p_2s["paragraph"],
        "p_burst_cv": forensic["p_burst_cv"],
        "p_burst_skew": forensic["p_burst_skew"],
        "split_half_key_dwell_r": forensic["split_half_key_dwell_r"],
        "post_error_slowing_ms": forensic["post_error_slowing_ms"],
        "lexical_onset_contrast_ms": forensic["lexical_onset_contrast_ms"],
        "autorepeat_delay_valid": 1.0 if forensic["autorepeat_delay_valid"] else 0.0,
        "shift_side_consistency": forensic["shift_side_consistency"],
        "shift_lead_skew": forensic["shift_lead_skew"],
    }


def _pause_hierarchy_is_monotonic(medians: dict[str, float]) -> bool:
    """True if observed pause medians follow between_word < clause < sentence (< paragraph)."""
    bw = medians.get("between_word", 0.0)
    cl = medians.get("clause", 0.0)
    se = medians.get("sentence", 0.0)
    pa = medians.get("paragraph", 0.0)
    if not (bw > 0.0 and cl > bw and se > cl):
        return False
    if pa > 0.0:
        return pa > se
    return True


def collect_achieved(
    seeds: int,
    text: str,
    *,
    typo_model: str = ms.TYPO_MODEL_DEFAULT,
) -> dict:
    """Collect 5-profile benchmark statistics and forensic realism diagnostics."""
    if not text:
        raise ValueError("benchmark text must not be empty")
    if isinstance(seeds, bool) or not isinstance(seeds, int) or seeds < 1:
        raise ValueError(f"seeds must be at least 1, got {seeds!r}")

    metric_names = (
        "keystroke_wpm",
        "wpm_active",
        "mean_dwell_ms",
        "std_dwell_ms",
        "dwell_skew",
        "mean_motor_iki_ms",
        "median_motor_iki_ms",
        "p90_motor_iki_ms",
        "motor_iki_skew",
        "motor_iki_cv",
        "iki_cv",
        "iki_skew",
        "iki_kurtosis",
        "lag1_autocorrelation",
        "lag2_autocorrelation",
        "lag5_autocorrelation",
        "lag20_acf",
        "lag50_acf",
        "dfa_alpha",
        "dwell_iki_correlation",
        "rollover_rate",
        "deletion_ratio",
        "floor_bin_density",
        "same_finger_rollover_rate",
    )
    banded_metrics = (
        "keystroke_wpm",
        "wpm_active",
        "mean_dwell_ms",
        "mean_motor_iki_ms",
        "lag1_autocorrelation",
        "deletion_ratio",
    )

    profiles_summary: dict[str, dict] = {}
    for profile in te.PROFILE_NAMES:
        rows: dict[str, list[float]] = {name: [] for name in metric_names}
        # Pooled forensic accumulators per profile so ratios, medians, and
        # burst shapes are unbiased across seeds.
        pooled_cliff_lo = 0
        pooled_cliff_hi = 0
        pooled_shdf_ro = 0
        pooled_shdf_tr = 0
        pooled_rev_verb = 0
        pooled_rev_tot = 0
        pooled_p_bursts: list[float] = []
        pooled_pause_buckets: dict[str, list[float]] = {
            "within_word": [],
            "between_word": [],
            "clause": [],
            "sentence": [],
            "paragraph": [],
        }
        pooled_dwell_r: list[float] = []
        pooled_corr_ikis: list[float] = []
        pooled_base_ikis: list[float] = []
        pooled_content_ikis: list[float] = []
        pooled_func_ikis: list[float] = []
        pooled_autorepeat_valid = True
        pooled_shift_cons: list[float] = []
        pooled_shift_leads: list[float] = []

        for seed in range(seeds):
            record = pipeline.generate(
                text, profile=profile, seed=seed, typo_model=typo_model
            )
            base, raw_f = _measure_record_parts(record)
            rows["keystroke_wpm"].append(keystroke_wpm(text, profile, seed))
            for name in metric_names:
                if name == "keystroke_wpm":
                    continue
                if name in base:
                    rows[name].append(base[name])
                else:
                    rows[name].append(_round_finite(raw_f[name], 4))

            lo_c, hi_c = raw_f["cliff_counts"]
            pooled_cliff_lo += lo_c
            pooled_cliff_hi += hi_c

            s_ro, s_tr = raw_f["shdf_counts"]
            pooled_shdf_ro += s_ro
            pooled_shdf_tr += s_tr

            rv, rt = raw_f["rev_counts"]
            pooled_rev_verb += rv
            pooled_rev_tot += rt

            pooled_p_bursts.extend(float(x) for x in raw_f["p_bursts"])

            for b_key, vals in raw_f["pause_buckets"].items():
                pooled_pause_buckets[b_key].extend(vals)

            pooled_dwell_r.append(_round_finite(raw_f["split_half_key_dwell_r"], 4))

            c_ikis, b_ikis = raw_f["post_error_samples"]
            pooled_corr_ikis.extend(c_ikis)
            pooled_base_ikis.extend(b_ikis)

            cnt_ikis, fnc_ikis = raw_f["lexical_onset_samples"]
            pooled_content_ikis.extend(cnt_ikis)
            pooled_func_ikis.extend(fnc_ikis)

            if not raw_f["autorepeat_delay_valid"]:
                pooled_autorepeat_valid = False

            l_sides, r_sides, s_leads = raw_f["shift_samples"]
            if l_sides or r_sides:
                pooled_shift_cons.append(_shift_consistency_from_sides(l_sides, r_sides))
            pooled_shift_leads.extend(s_leads)

        entry: dict[str, object] = {
            "target_wpm": float(te.PROFILES[profile].target_wpm),
        }
        for name in metric_names:
            digits = 3 if name.endswith("_ms") or "wpm" in name else 4
            entry[name] = _round_finite(_mean(rows[name]), digits)
            if name in banded_metrics:
                entry[f"{name}_band"] = [
                    _round_finite(min(rows[name]), digits),
                    _round_finite(max(rows[name]), digits),
                ]

        pause_summary = _summarize_pause_buckets(pooled_pause_buckets)
        p_burst_mean = _mean(pooled_p_bursts)
        p_burst_cv_val = (
            _std(pooled_p_bursts) / p_burst_mean if p_burst_mean > 0.0 else 0.0
        )
        p_burst_skew_val = _skewness(pooled_p_bursts)
        forensic_entry: dict[str, Any] = {
            "dfa_alpha": _round_finite(_mean(rows["dfa_alpha"]), 4),
            "lag20_acf": _round_finite(_mean(rows["lag20_acf"]), 4),
            "lag50_acf": _round_finite(_mean(rows["lag50_acf"]), 4),
            "flight_cliff_ratio_40ms": _round_finite(
                pooled_cliff_lo / pooled_cliff_hi if pooled_cliff_hi > 0 else 0.0, 4
            ),
            "same_hand_diff_finger_rollover_rate": _round_finite(
                pooled_shdf_ro / pooled_shdf_tr if pooled_shdf_tr > 0 else 0.0, 4
            ),
            "verbatim_revision_rate": _round_finite(
                pooled_rev_verb / pooled_rev_tot if pooled_rev_tot > 0 else 0.0, 4
            ),
            "verbatim_revision_samples": int(pooled_rev_tot),
            "pause_hierarchy_medians_ms": pause_summary["medians_ms"],
            "pause_pct_over_2s": pause_summary["pct_over_2s"],
            "p_burst_cv": _round_finite(p_burst_cv_val, 4),
            "p_burst_skew": _round_finite(p_burst_skew_val, 4),
            "split_half_key_dwell_r": _round_finite(_mean(pooled_dwell_r), 4),
            "post_error_slowing_ms": _round_finite(
                (_mean(pooled_corr_ikis) - _mean(pooled_base_ikis))
                if pooled_corr_ikis and pooled_base_ikis
                else 0.0,
                3,
            ),
            "lexical_onset_contrast_ms": _round_finite(
                (_mean(pooled_content_ikis) - _mean(pooled_func_ikis))
                if pooled_content_ikis and pooled_func_ikis
                else 0.0,
                3,
            ),
            "autorepeat_delay_valid": bool(pooled_autorepeat_valid),
            "shift_side_consistency": _round_finite(_mean(pooled_shift_cons), 4),
            "shift_lead_skew": _round_finite(_skewness(pooled_shift_leads), 4),
        }
        entry["forensic"] = forensic_entry
        profiles_summary[profile] = entry

    ks_wpms = [profiles_summary[p]["keystroke_wpm"] for p in te.PROFILE_NAMES]
    act_wpms = [profiles_summary[p]["wpm_active"] for p in te.PROFILE_NAMES]
    rollovers = [profiles_summary[p]["rollover_rate"] for p in te.PROFILE_NAMES]

    monotone_ks = all(a < b for a, b in pairwise(ks_wpms))
    monotone_act = all(a < b for a, b in pairwise(act_wpms))
    monotone_rollover = all(a <= b for a, b in pairwise(rollovers)) and (
        rollovers[-1] > rollovers[0]
    )

    novice_dwell = profiles_summary["novice"]["mean_dwell_ms"]
    expert_dwell = profiles_summary["expert"]["mean_dwell_ms"]
    dwell_ratio = novice_dwell / expert_dwell if expert_dwell > 0.0 else 0.0
    wpm_ratio = ks_wpms[-1] / ks_wpms[0] if ks_wpms[0] > 0.0 else 0.0

    avg = profiles_summary["average"]
    avg_forensic = avg["forensic"]
    max_floor = max(
        profiles_summary[p]["floor_bin_density"] for p in te.PROFILE_NAMES
    )
    max_sf_ro = max(
        profiles_summary[p]["same_finger_rollover_rate"]
        for p in te.PROFILE_NAMES
    )

    pause_hier_ok = _pause_hierarchy_is_monotonic(
        avg_forensic["pause_hierarchy_medians_ms"]
    )
    sent_2s_pct = avg_forensic["pause_pct_over_2s"]["sentence"]
    sent_2s_ok = 6.0 <= sent_2s_pct <= 28.0
    para_med_ms = avg_forensic["pause_hierarchy_medians_ms"]["paragraph"]
    para_2s_pct = avg_forensic["pause_pct_over_2s"]["paragraph"]
    para_2s_ok = (
        15.0 <= para_2s_pct <= 55.0
        if para_med_ms > 0.0
        else True
    )
    verbatim_ok = (
        avg_forensic["verbatim_revision_rate"] < 0.15
        if typo_model == "rich"
        else True
    )
    p_burst_ok = (
        0.40 <= avg_forensic["p_burst_cv"] <= 1.30
        and avg_forensic["p_burst_skew"] > 0.40
    )

    diagnostics = {
        "monotone_keystroke_wpm": bool(monotone_ks),
        "monotone_active_wpm": bool(monotone_act),
        "monotone_rollover": bool(monotone_rollover),
        "dwell_ratio_novice_to_expert": _round_finite(dwell_ratio, 3),
        "wpm_ratio_expert_to_novice": _round_finite(wpm_ratio, 3),
        "dwell_invariance_ok": bool(0.9 <= dwell_ratio <= 1.5 and wpm_ratio >= 2.5),
        "average_iki_cv": avg["iki_cv"],
        "average_iki_cv_in_band": bool(0.55 <= avg["iki_cv"] <= 2.50),
        "average_iki_skew": avg["iki_skew"],
        "average_iki_kurtosis": avg["iki_kurtosis"],
        "average_acf_monotone_decay": bool(
            avg["lag1_autocorrelation"]
            > avg["lag2_autocorrelation"]
            > avg["lag5_autocorrelation"]
        ),
        "average_dwell_iki_corr": avg["dwell_iki_correlation"],
        "max_floor_bin_density": _round_finite(max_floor, 4),
        "floor_bin_density_ok": bool(max_floor < 0.02),
        "max_same_finger_rollover_rate": _round_finite(max_sf_ro, 4),
        "same_finger_rollover_ok": bool(max_sf_ro == 0.0),
        # Cognitive forensic checks (Branch 5)
        "verbatim_revision_rate_ok": bool(verbatim_ok),
        "p_burst_shape_ok": bool(p_burst_ok),
        "pause_hierarchy_ok": bool(pause_hier_ok),
        "sentence_pause_over_2s_ok": bool(sent_2s_ok),
        "paragraph_pause_over_2s_ok": bool(para_2s_ok),
        # Motor/spectral/biometric/Shift forensic checks (PASS/INFO target bands)
        "dfa_alpha_in_band": bool(0.65 <= avg_forensic["dfa_alpha"] <= 1.05),
        "flight_cliff_ratio_ok": bool(
            0.65 <= avg_forensic["flight_cliff_ratio_40ms"] <= 1.45
        ),
        "same_hand_diff_finger_rollover_ok": bool(
            avg_forensic["same_hand_diff_finger_rollover_rate"] >= 0.02
        ),
        "split_half_key_dwell_r_ok": bool(
            avg_forensic["split_half_key_dwell_r"] >= 0.60
        ),
        "post_error_slowing_ok": bool(
            avg_forensic["post_error_slowing_ms"] >= 15.0
        ),
        "lexical_onset_contrast_ok": bool(
            avg_forensic["lexical_onset_contrast_ms"] > 5.0
        ),
        "autorepeat_delay_valid": bool(avg_forensic["autorepeat_delay_valid"]),
        "shift_side_consistency_ok": bool(
            avg_forensic["shift_side_consistency"] >= 0.85
        ),
        "shift_lead_skew_ok": bool(avg_forensic["shift_lead_skew"] > 0.35),
    }

    return {
        "seeds": seeds,
        "chars": len(text),
        "typo_model": typo_model,
        "profiles": profiles_summary,
        "forensic": avg_forensic,
        "diagnostics": diagnostics,
    }


def _fmt_band(mean_val: float, band: Sequence[float], digits: int = 1) -> str:
    return (
        f"{mean_val:.{digits}f} "
        f"[{band[0]:.{digits}f}, {band[1]:.{digits}f}]"
    )


def achieved(
    seeds: int,
    text: str,
    *,
    typo_model: str = ms.TYPO_MODEL_DEFAULT,
) -> dict:
    """Measure and print 5-profile typing metrics and realism diagnostics."""
    data = collect_achieved(seeds, text, typo_model=typo_model)
    profiles = data["profiles"]
    avg = profiles["average"]
    f = data["forensic"]
    diag = data["diagnostics"]

    print(
        f"Achieved, {seeds} seeds, {len(text)} chars of English prose, "
        f"typo_model={typo_model}"
    )
    print(f"{'-' * 76}")
    print(
        f"  {'average profile, keystroke clock':<34} "
        f"{_fmt_band(avg['keystroke_wpm'], avg['keystroke_wpm_band'], 1)} WPM"
    )
    wpm_strip = " | ".join(
        f"{name} {profiles[name]['keystroke_wpm']:.1f}"
        for name in te.PROFILE_NAMES
    )
    print(f"  {'all 5 profiles (keystroke WPM)':<34} {wpm_strip}")
    print(
        f"  {'wpm_active, whole pipeline':<34} "
        f"{_fmt_band(avg['wpm_active'], avg['wpm_active_band'], 1)}"
    )
    print(
        f"  {'mean dwell':<34} "
        f"{_fmt_band(avg['mean_dwell_ms'], avg['mean_dwell_ms_band'], 1)} ms"
    )
    print(
        f"  {'mean motor interval':<34} "
        f"{_fmt_band(avg['mean_motor_iki_ms'], avg['mean_motor_iki_ms_band'], 1)} ms"
    )
    print(
        f"  {'lag-1 autocorrelation':<34} "
        f"{_fmt_band(avg['lag1_autocorrelation'], avg['lag1_autocorrelation_band'], 3)}"
    )
    print(
        f"  {'deletion ratio':<34} "
        f"{_fmt_band(avg['deletion_ratio'], avg['deletion_ratio_band'], 3)}"
    )
    print(
        f"  {'rollover':<34} "
        f"{100.0 * avg['rollover_rate']:.1f}% of transitions"
    )
    print()

    print("Per-profile kinematics (5 skill tiers)")
    print(f"{'-' * 98}")
    print(
        f"  {'profile':<8} {'ksWPM':>6} {'actWPM':>7} "
        f"{'dwlMu':>6} {'dwlSD':>6} {'dwlSk':>6} "
        f"{'mIKI':>7} {'mP50':>7} {'mP90':>7} {'mSkew':>6} {'mCV':>5}"
    )
    for name in te.PROFILE_NAMES:
        p = profiles[name]
        print(
            f"  {name:<8} {p['keystroke_wpm']:>6.1f} {p['wpm_active']:>7.1f} "
            f"{p['mean_dwell_ms']:>6.1f} {p['std_dwell_ms']:>6.1f} "
            f"{p['dwell_skew']:>6.2f} {p['mean_motor_iki_ms']:>7.1f} "
            f"{p['median_motor_iki_ms']:>7.1f} {p['p90_motor_iki_ms']:>7.1f} "
            f"{p['motor_iki_skew']:>6.2f} {p['motor_iki_cv']:>5.2f}"
        )
    print()

    print("Per-profile temporal and behavioral realism")
    print(f"{'-' * 98}")
    print(
        f"  {'profile':<8} {'ACF1':>6} {'ACF2':>6} {'ACF5':>6} "
        f"{'r(d,m)':>7} {'roll%':>6} {'delR':>6} {'flr5%':>6} "
        f"{'ikiCV':>6} {'ikiSk':>6} {'ikiKt':>6}"
    )
    for name in te.PROFILE_NAMES:
        p = profiles[name]
        print(
            f"  {name:<8} {p['lag1_autocorrelation']:>6.3f} "
            f"{p['lag2_autocorrelation']:>6.3f} {p['lag5_autocorrelation']:>6.3f} "
            f"{p['dwell_iki_correlation']:>7.3f} "
            f"{100.0 * p['rollover_rate']:>5.1f}% "
            f"{p['deletion_ratio']:>6.3f} "
            f"{100.0 * p['floor_bin_density']:>5.2f}% "
            f"{p['iki_cv']:>6.2f} {p['iki_skew']:>6.2f} "
            f"{p['iki_kurtosis']:>6.1f}"
        )
    print()

    def _status(ok: bool) -> str:
        return "PASS" if ok else "WARN"

    def _info_status(ok: bool) -> str:
        return "PASS" if ok else "INFO"

    print("Realism Diagnostics")
    print(f"{'-' * 76}")
    print(
        f"  [{_status(diag['monotone_keystroke_wpm'])}] "
        f"Monotone keystroke WPM across 5 profiles "
        f"({profiles['novice']['keystroke_wpm']:.1f} -> "
        f"{profiles['expert']['keystroke_wpm']:.1f} WPM)"
    )
    print(
        f"  [{_status(diag['monotone_rollover'])}] "
        f"Monotone rollover scaling "
        f"({100.0 * profiles['novice']['rollover_rate']:.1f}% -> "
        f"{100.0 * profiles['expert']['rollover_rate']:.1f}%)"
    )
    print(
        f"  [{_status(diag['dwell_invariance_ok'])}] "
        f"Dwell invariance vs WPM "
        f"(dwell ratio {diag['dwell_ratio_novice_to_expert']:.2f}x vs "
        f"WPM ratio {diag['wpm_ratio_expert_to_novice']:.2f}x)"
    )
    print(
        f"  [{_status(diag['average_iki_cv_in_band'])}] "
        f"Average session IKI shape "
        f"(CV={diag['average_iki_cv']:.2f}, skew={diag['average_iki_skew']:.2f}, "
        f"kurt={diag['average_iki_kurtosis']:.1f})"
    )
    print(
        f"  [{_status(diag['average_acf_monotone_decay'])}] "
        f"Average ACF decay "
        f"(lag1={avg['lag1_autocorrelation']:.3f}, "
        f"lag2={avg['lag2_autocorrelation']:.3f}, "
        f"lag5={avg['lag5_autocorrelation']:.3f}; "
        f"r(dwell,IKI)={diag['average_dwell_iki_corr']:.3f})"
    )
    print(
        f"  [{_status(diag['floor_bin_density_ok'] and diag['same_finger_rollover_ok'])}] "
        f"Floor & biomechanical guards "
        f"(max 5ms floor bin={100.0 * diag['max_floor_bin_density']:.2f}%, "
        f"same-finger rollover={100.0 * diag['max_same_finger_rollover_rate']:.2f}%)"
    )
    print()

    pm = f["pause_hierarchy_medians_ms"]
    p2 = f["pause_pct_over_2s"]
    print("Forensic Realism Telemetry (average profile)")
    print(f"{'-' * 98}")
    rev_tag = (
        _status(diag["verbatim_revision_rate_ok"])
        if typo_model == "rich"
        else "INFO"
    )
    print(
        f"  [{rev_tag}] Verbatim revision rate (>=6ch)   "
        f"{100.0 * f['verbatim_revision_rate']:5.1f}%  "
        f"(n={f['verbatim_revision_samples']}; target <15% in rich)"
    )
    print(
        f"  [{_status(diag['p_burst_shape_ok'])}] P-burst word-length shape        "
        f"CV={f['p_burst_cv']:.2f}, skew={f['p_burst_skew']:.2f}  "
        f"(target CV 0.40-1.30, skew>0.40)"
    )
    para_str = (
        f" < para {pm['paragraph']:.0f}ms ({p2['paragraph']:.1f}% >=2s)"
        if pm["paragraph"] > 0.0
        else ""
    )
    pause_all_ok = (
        diag["pause_hierarchy_ok"]
        and diag["sentence_pause_over_2s_ok"]
        and diag["paragraph_pause_over_2s_ok"]
    )
    print(
        f"  [{_status(pause_all_ok)}] "
        f"Pause-location hierarchy         "
        f"word {pm['between_word']:.0f}ms < clause {pm['clause']:.0f}ms "
        f"< sent {pm['sentence']:.0f}ms ({p2['sentence']:.1f}% >=2s){para_str}"
    )
    print(
        f"  [{_info_status(diag['dfa_alpha_in_band'])}] Long-range temporal scaling      "
        f"DFA-1 alpha={f['dfa_alpha']:.3f}, lag20={f['lag20_acf']:.3f}, "
        f"lag50={f['lag50_acf']:.3f}  (target alpha 0.65-1.05)"
    )
    print(
        f"  [{_info_status(diag['flight_cliff_ratio_ok'])}] Opposite-hand 40ms flight ratio  "
        f"{f['flight_cliff_ratio_40ms']:.2f}x  "
        f"(target 0.65-1.45x; smooth rollover)"
    )
    print(
        f"  [{_info_status(diag['same_hand_diff_finger_rollover_ok'])}] "
        f"Same-hand diff-finger rollover   "
        f"{100.0 * f['same_hand_diff_finger_rollover_rate']:5.1f}%  "
        f"(target >=2.0%)"
    )
    print(
        f"  [{_info_status(diag['split_half_key_dwell_r_ok'])}] Split-half key dwell r           "
        f"r={f['split_half_key_dwell_r']:.3f}  (target >=0.60)"
    )
    print(
        f"  [{_info_status(diag['post_error_slowing_ok'])}] Post-error slowing (chars 1..3)  "
        f"{f['post_error_slowing_ms']:+.1f} ms  (target >=+15 ms)"
    )
    print(
        f"  [{_info_status(diag['lexical_onset_contrast_ok'])}] Lexical onset contrast           "
        f"{f['lexical_onset_contrast_ms']:+.1f} ms  (content - function >+5 ms)"
    )
    print(
        f"  [{_info_status(diag['autorepeat_delay_valid'])}] Auto-repeat >=250ms delay guard  "
        f"{'valid' if f['autorepeat_delay_valid'] else 'missing'}  "
        f"(target valid typematic delay)"
    )
    print(
        f"  [{_info_status(diag['shift_side_consistency_ok'] and diag['shift_lead_skew_ok'])}] "
        f"Shift side & lead kinematics     "
        f"consistency={100.0 * f['shift_side_consistency']:.1f}%, "
        f"lead_skew={f['shift_lead_skew']:.2f}  "
        f"(target >=85%, skew>0.35)"
    )
    print()
    return data


def collect_tracking(
    seeds: int,
    *,
    typo_model: str = ms.TYPO_MODEL_DEFAULT,
) -> dict:
    """Measure autocorrelation tracking across all TARGETS x TEXT_KINDS."""
    if isinstance(seeds, bool) or not isinstance(seeds, int) or seeds < 1:
        raise ValueError(f"seeds must be at least 1, got {seeds!r}")

    matrix: dict[str, dict[str, float]] = {}
    for target in TARGETS:
        row: dict[str, float] = {}
        for name, text in TEXT_KINDS.items():
            values = [
                pipeline.generate(
                    text,
                    seed=seed,
                    target_autocorrelation=target,
                    typo_model=typo_model,
                )["statistics"]["lag1_autocorrelation"]
                for seed in range(seeds)
            ]
            row[name] = _round_finite(_mean(values), 4)
        matrix[f"{target:.2f}"] = row

    return {
        "seeds": seeds,
        "targets": [float(t) for t in TARGETS],
        "texts": list(TEXT_KINDS),
        "matrix": matrix,
    }


def tracking(
    seeds: int,
    *,
    typo_model: str = ms.TYPO_MODEL_DEFAULT,
) -> dict:
    """Measure and print autocorrelation tracking across digraph corpora."""
    data = collect_tracking(seeds, typo_model=typo_model)
    print(f"Autocorrelation tracking, {seeds} seeds per cell")
    print(f"{'-' * 124}")
    header = f"  {'target':<8}" + "".join(f"{name:>23}" for name in TEXT_KINDS)
    print(header)
    for target in TARGETS:
        row = data["matrix"][f"{target:.2f}"]
        cells = [f"{row[name]:>23.3f}" for name in TEXT_KINDS]
        print(f"  {target:<8.2f}" + "".join(cells))
    print()
    return data


def _tracking_seed_count(seeds: int) -> int:
    """Respect small `--seeds` (1..3) while sampling ~seeds/4 for large runs."""
    return min(seeds, max(seeds // 4, 4))


def main(argv=None) -> int:
    description = __doc__.strip().splitlines()[0]
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS)
    parser.add_argument(
        "--repeat",
        type=int,
        default=3,
        help="how many times to repeat the prose sample (default 3)",
    )
    parser.add_argument(
        "--skip-tracking",
        action="store_true",
        help="only measure the Achieved tables",
    )
    parser.add_argument(
        "--typo-model",
        choices=ms.TYPO_MODELS,
        default=ms.TYPO_MODEL_DEFAULT,
        help=f"typo model to benchmark (default {ms.TYPO_MODEL_DEFAULT})",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="emit structured benchmark results as strict JSON",
    )
    args = parser.parse_args(argv)

    if args.seeds < 1:
        parser.error("--seeds must be at least 1")
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")

    text = (
        "\n\n".join(PROSE.strip() for _ in range(args.repeat))
        if args.repeat > 1
        else PROSE
    )
    tracking_seeds = _tracking_seed_count(args.seeds)

    if args.json_output:
        payload = {
            "benchmark": "typepyyy",
            "python": sys.version.split()[0],
            "numpy": str(getattr(te.np, "__version__", "?")),
            "seeds": args.seeds,
            "repeat": args.repeat,
            "typo_model": args.typo_model,
            "profiles_order": list(te.PROFILE_NAMES),
            "achieved": collect_achieved(
                args.seeds, text, typo_model=args.typo_model
            ),
            "tracking": (
                None
                if args.skip_tracking
                else collect_tracking(
                    tracking_seeds, typo_model=args.typo_model
                )
            ),
        }
        print(json.dumps(payload, indent=2, allow_nan=False))
        return 0

    print(
        f"Typepyyy benchmark - numpy {getattr(te.np, '__version__', '?')}, "
        f"python {sys.version.split()[0]}"
    )
    print()
    achieved(args.seeds, text, typo_model=args.typo_model)
    if not args.skip_tracking:
        tracking(tracking_seeds, typo_model=args.typo_model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
