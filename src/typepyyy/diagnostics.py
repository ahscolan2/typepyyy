"""Tk-free realism diagnostics and replay-duration estimators for Typepyyy.

Shared by the CLI (``--stats``) and the desktop GUI (live duration estimates
and Summary tab). Contains no Tkinter or optional emitter imports.
"""

from collections.abc import Sequence
import math
from typing import Any, Optional

from typepyyy import benchmark
from typepyyy import macro_scripter as ms
from typepyyy import pipeline
from typepyyy import replay
from typepyyy import timing_engine as te
from typepyyy.emit_common import finite_number, physical_key

# Default pre-typing focus countdown used by desktop_emitter.emit_to_desktop().
DESKTOP_INITIAL_DELAY_S = 5.0

# Pause threshold (ms) matching pipeline.BURST_PAUSE_THRESHOLD_MS.
_LONG_PAUSE_THRESHOLD_MS = 2000.0

# Lognormal dispersion used by estimate_typing_duration_s() to model capped
# pause expectations smoothly across emit_max_gap_s >= 1.0.
_HEURISTIC_PAUSE_MEAN_S = 1.0
_HEURISTIC_PAUSE_SIGMA = 0.65

_UNSET: Any = object()


def _validate_probability(value: Any, name: str) -> float:
    """Validate a probability in [0, 1], rejecting bools and non-finite values."""
    val = finite_number(value, name) + 0.0
    if val > 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")
    return val


def _expected_capped_lognormal_s(
    mean_s: float, sigma: float, cap_s: Optional[float]
) -> float:
    """Exact E[min(X, cap_s)] for X ~ LogNormal with mean `mean_s` and dispersion `sigma`."""
    if cap_s is None:
        return mean_s
    if cap_s <= 0.0:
        return 0.0
    m = math.log(mean_s) - 0.5 * sigma * sigma
    log_cap = math.log(cap_s)
    z_hi = (log_cap - m) / sigma
    if z_hi > 10.0:
        return mean_s
    z_lo = z_hi - sigma
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    cdf_lo = 0.5 * (1.0 + math.erf(z_lo * inv_sqrt2))
    sf_hi = 0.5 * math.erfc(z_hi * inv_sqrt2)
    return mean_s * cdf_lo + cap_s * sf_hi


def _clean_float(value: Any, default: float = 0.0) -> float:
    """Return a finite builtin float, or `default` if missing/invalid."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return float(default)
    result = float(value)
    if not math.isfinite(result):
        return float(default)
    return result + 0.0


def _clean_optional_float(value: Any) -> Optional[float]:
    """Return a finite builtin float, or None if missing/invalid."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    if not math.isfinite(result):
        return None
    return result + 0.0


def _clean_int(value: Any, default: int = 0) -> int:
    """Return a builtin int (excluding bool), or `default` if missing/invalid."""
    if isinstance(value, bool):
        return int(default)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float) and math.isfinite(value):
        return int(value)
    return int(default)


def _sanitize_report_field(value: Any) -> str:
    """Neutralize terminal escape, control, and BiDi characters in report fields."""
    return replay.sanitize_terminal_text(str(value), preserve_whitespace=False)


def _median(values: Sequence[float]) -> float:
    """Return the median of a sequence of finite floats, or 0.0 if empty."""
    n = len(values)
    if n == 0:
        return 0.0
    ordered = sorted(values)
    mid = n // 2
    if n % 2 == 1:
        return float(ordered[mid]) + 0.0
    return float(0.5 * (ordered[mid - 1] + ordered[mid])) + 0.0


def format_duration_human(seconds: float) -> str:
    """Format a duration in seconds as a compact ASCII human-readable string.

    Examples: ``0.0s``, ``12.4s``, ``2m 15s``, ``1h 04m``, ``1d 02h``.
    """
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        return "0.0s"
    sec = float(seconds) + 0.0
    if not math.isfinite(sec) or sec <= 0.0:
        return "0.0s"
    if round(sec, 1) < 60.0:
        return f"{sec:.1f}s"
    total_s = round(sec)
    if total_s < 3600:
        mins, rem_s = divmod(total_s, 60)
        return f"{mins}m {rem_s:02d}s"
    total_mins = round(sec / 60.0)
    hours, rem_mins = divmod(total_mins, 60)
    if hours < 24:
        return f"{hours}h {rem_mins:02d}m"
    days, rem_hours = divmod(hours, 24)
    return f"{days}d {rem_hours:02d}h"


def _adjusted_up_ms(
    down_ms: float,
    orig_down: float,
    orig_up: float,
    removed_ms: float,
    was_capped: bool,
) -> float:
    """Compute adjusted keyup matching emit_common._normalize_keystrokes()."""
    if was_capped:
        return down_ms + (orig_up - orig_down)
    if removed_ms == 0.0:
        return orig_up
    return max(down_ms, orig_up - removed_ms)


def estimate_replay_duration_s(
    record: dict[str, Any],
    *,
    speed: float = 1.0,
    max_gap_s: Optional[float] = None,
    initial_delay_s: float = 0.0,
) -> float:
    """Compute exact replay duration in seconds in O(N) time and O(1) memory.

    Mirrors ``emit_common.iter_timeline()`` physical-repeat clamping,
    ``max_gap_s`` silence capping, and ``speed`` scaling without materializing
    the 2N merged event list, then adds ``initial_delay_s`` for non-empty
    records.
    """
    speed = finite_number(speed, "speed", positive=True) + 0.0
    if max_gap_s is not None:
        max_gap_s = finite_number(max_gap_s, "max_gap_s") + 0.0
    initial_delay_s = finite_number(initial_delay_s, "initial_delay_s") + 0.0

    if not isinstance(record, dict):
        raise ValueError("record must be a dict containing a keystrokes list")
    keystrokes = record.get("keystrokes")
    if keystrokes is None:
        return 0.0
    if not isinstance(keystrokes, list):
        raise ValueError("record must contain a keystrokes list")
    if not keystrokes:
        return 0.0

    # Active physical keys whose original or adjusted keyup may still interact
    # with a subsequent keystroke:
    # identity -> (adjusted_down_ms, orig_down_ms, orig_up_ms, removed_ms, was_capped).
    # Bounded by simultaneously held keys (O(1) on real typing).
    active_by_key: dict[tuple[str, str], tuple[float, float, float, float, bool]] = {}
    retired_max_up: Optional[float] = None
    origin_ms: Optional[float] = None
    removed_ms = 0.0
    previous_down_ms = -1.0
    previous_adjusted_down_ms: Optional[float] = None
    gap_cap_ms: Optional[float] = None
    if max_gap_s is not None:
        raw_cap = max_gap_s * 1000.0
        if math.isfinite(raw_cap):
            gap_cap_ms = raw_cap

    for keystroke in keystrokes:
        if not isinstance(keystroke, dict) or keystroke.get("kind") not in (
            "key",
            "backspace",
        ):
            raise ValueError("each keystroke must have kind 'key' or 'backspace'")
        if keystroke["kind"] == "key" and (
            not isinstance(keystroke.get("char"), str) or len(keystroke["char"]) != 1
        ):
            raise ValueError("each key must contain a single-character char")
        down = finite_number(keystroke.get("keydown_ms"), "keydown_ms")
        up = finite_number(keystroke.get("keyup_ms"), "keyup_ms")
        if down < previous_down_ms or up < down:
            raise ValueError(
                "keystrokes must have ordered keydowns and keyup >= keydown"
            )
        previous_down_ms = down

        identity = (
            ("backspace", "")
            if keystroke["kind"] == "backspace"
            else ("key", physical_key(keystroke["char"]))
        )

        # Pass-1 equivalent raw repeat clamp on the same physical key before
        # computing `previous_keyup_ms` for silence capping.
        prev_same = active_by_key.get(identity)
        if prev_same is not None:
            a_down_ms, a_down, a_up, a_rem, a_capped = prev_same
            if a_up > down:
                active_by_key[identity] = (a_down_ms, a_down, down, a_rem, a_capped)

        previous_keyup_ms = retired_max_up
        if active_by_key:
            for entry in active_by_key.values():
                cand_up = _adjusted_up_ms(*entry)
                previous_keyup_ms = (
                    cand_up
                    if previous_keyup_ms is None
                    else max(previous_keyup_ms, cand_up)
                )

        if removed_ms == 0.0:
            down_ms = down
        else:
            down_ms = down - removed_ms
            if (
                previous_adjusted_down_ms is not None
                and down_ms < previous_adjusted_down_ms
            ):
                down_ms = previous_adjusted_down_ms

        was_capped = False
        if previous_keyup_ms is not None and gap_cap_ms is not None:
            target_down_ms = previous_keyup_ms + gap_cap_ms
            if down_ms > target_down_ms:
                removed_ms = down - target_down_ms
                down_ms = target_down_ms
                if (
                    previous_adjusted_down_ms is not None
                    and down_ms < previous_adjusted_down_ms
                ):
                    down_ms = previous_adjusted_down_ms
                was_capped = True
        previous_adjusted_down_ms = down_ms

        # Post-subtraction same-physical-key repeat clamp: if 1-ULP float
        # rounding leaves the prior press's adjusted keyup past `down_ms`,
        # clamp it to `down_ms` before retiring it.
        prev_same = active_by_key.pop(identity, None)
        if prev_same is not None:
            cand_up = min(_adjusted_up_ms(*prev_same), down_ms)
            retired_max_up = (
                cand_up if retired_max_up is None else max(retired_max_up, cand_up)
            )

        # Retire keys that have finished in both raw and adjusted clocks (no
        # later same-key repeat can clamp them because both clocks are
        # non-decreasing).
        if active_by_key:
            finished_keys = [
                k
                for k, entry in active_by_key.items()
                if entry[2] <= down and _adjusted_up_ms(*entry) <= down_ms
            ]
            for k in finished_keys:
                cand_up = _adjusted_up_ms(*active_by_key.pop(k))
                retired_max_up = (
                    cand_up
                    if retired_max_up is None
                    else max(retired_max_up, cand_up)
                )

        if origin_ms is None:
            origin_ms = down_ms
        active_by_key[identity] = (down_ms, down, up, removed_ms, was_capped)

    for entry in active_by_key.values():
        cand_up = _adjusted_up_ms(*entry)
        retired_max_up = (
            cand_up if retired_max_up is None else max(retired_max_up, cand_up)
        )

    if origin_ms is None or retired_max_up is None:
        return 0.0
    scale = 1000.0 * speed
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("speed overflows or underflows finite float")
    span_ms = max(0.0, retired_max_up - origin_ms)
    typing_s = span_ms / scale if span_ms > 0.0 else 0.0
    total_s = typing_s + initial_delay_s
    if not math.isfinite(total_s):
        raise ValueError("replay duration overflows finite float")
    return float(total_s) + 0.0


def estimate_typing_duration_s(
    char_count: int,
    profile: str = "average",
    *,
    emit_speed: float = 1.0,
    emit_max_gap_s: Optional[float] = None,
    typo_rate: float = 0.03,
    r_burst_probability: float = 0.20,
    structural_revision_rate: float = 0.08,
    initial_delay_s: float = 0.0,
    session_chars: Optional[int] = None,
) -> float:
    """Instantaneous O(1) pre-generation heuristic duration in seconds.

    Combines the selected profile's ``target_wpm`` with expected edit-keystroke,
    pause, and session-gap overhead, then applies ``emit_max_gap_s``,
    ``emit_speed``, and ``initial_delay_s``.
    """
    prof = te.get_profile(profile)
    emit_speed = finite_number(emit_speed, "emit_speed", positive=True) + 0.0
    if emit_max_gap_s is not None:
        emit_max_gap_s = finite_number(emit_max_gap_s, "emit_max_gap_s") + 0.0
    typo_rate = _validate_probability(typo_rate, "typo_rate")
    r_burst_probability = _validate_probability(
        r_burst_probability, "r_burst_probability"
    )
    structural_revision_rate = _validate_probability(
        structural_revision_rate, "structural_revision_rate"
    )
    initial_delay_s = finite_number(initial_delay_s, "initial_delay_s") + 0.0
    if session_chars is not None and (
        isinstance(session_chars, bool)
        or not isinstance(session_chars, int)
        or session_chars <= 0
    ):
        raise ValueError(
            f"session_chars must be a positive integer, got {session_chars!r}"
        )

    if isinstance(char_count, bool) or not isinstance(char_count, (int, float)):
        raise ValueError("char_count must be a non-negative number")
    chars = float(char_count) + 0.0
    if not math.isfinite(chars) or chars < 0.0:
        raise ValueError("char_count must be finite and 0 or greater")
    if chars == 0.0:
        return 0.0

    # Pure active motor time at the profile's target WPM (5 chars = 1 word).
    base_chars_per_s = prof.target_wpm * 5.0 / 60.0
    base_motor_s = chars / base_chars_per_s

    # Expected extra motor keystrokes from typos, R-burst rewrites, and
    # sentence-level structural revisions.
    edit_factor = (
        1.0
        + 2.2 * typo_rate
        + 0.45 * r_burst_probability
        + 1.4 * structural_revision_rate
    )
    motor_s = base_motor_s * edit_factor

    # Expected cognitive/reaction pauses (roughly speed-independent per char),
    # capped smoothly via an analytic lognormal expectation so emit_max_gap_s
    # responds accurately both below and above 1.0 s.
    effective_pause_s = _expected_capped_lognormal_s(
        _HEURISTIC_PAUSE_MEAN_S, _HEURISTIC_PAUSE_SIGMA, emit_max_gap_s
    )
    pauses_per_char = (
        0.035
        + 0.65 * typo_rate
        + 0.04 * r_burst_probability
        + 0.03 * structural_revision_rate
    )
    pause_s = chars * pauses_per_char * effective_pause_s

    # Expected inter-session gap overhead (for explicit session_chars or very
    # long texts exceeding the mean automatic session length), capped by
    # emit_max_gap_s.
    effective_session_chars = (
        session_chars
        if session_chars is not None
        else max(
            1,
            int(
                0.5
                * sum(ms.SESSION_MINUTES_RANGE)
                * ms.effective_composition_cpm(profile)
            ),
        )
    )
    expected_gaps = (
        int((chars - 1.0) // effective_session_chars)
        if chars > effective_session_chars
        else 0
    )
    if expected_gaps > 0:
        expected_gap_s = math.fsum(
            w
            * (
                min(m * 60.0, emit_max_gap_s)
                if emit_max_gap_s is not None
                else m * 60.0
            )
            for m, w in zip(
                ms.SESSION_GAP_MINUTES, ms.SESSION_GAP_WEIGHTS, strict=True
            )
        )
        session_gap_s = expected_gaps * expected_gap_s
    else:
        session_gap_s = 0.0

    total_s = (motor_s + pause_s + session_gap_s) / emit_speed + initial_delay_s
    if not math.isfinite(total_s):
        raise ValueError("estimated duration overflows finite float")
    return float(total_s) + 0.0


def _fallback_keystroke_metrics(
    keystrokes: list[Any],
) -> dict[str, Any]:
    """Derive kinematics/edit fallbacks for legacy or partial records."""
    dwells: list[float] = []
    ikis: list[float] = []
    motor_ikis: list[float] = []
    acf_segments: list[list[float]] = []
    current_acf_seg: list[float] = []
    char_keys = 0
    backspaces = 0
    correction_bs = 0
    revision_deleted = 0
    typo_keys = 0
    rollover_keys = 0
    burst_lengths: list[int] = []
    current_burst = 0
    max_keyup_ms = 0.0
    prev_kind: Optional[str] = None

    for ev in keystrokes:
        if not isinstance(ev, dict):
            continue
        kind = ev.get("kind")
        if kind not in ("key", "backspace"):
            continue
        keyup = _clean_optional_float(ev.get("keyup_ms"))
        if keyup is not None and keyup > max_keyup_ms:
            max_keyup_ms = keyup
        role = ev.get("role")
        iki_val = _clean_optional_float(ev.get("iki_ms"))
        motor_val = _clean_optional_float(ev.get("motor_iki_ms"))
        if kind == "backspace":
            backspaces += 1
            if role == "correction":
                correction_bs += 1
            elif role == "revision_delete":
                revision_deleted += 1
            if current_burst > 0:
                burst_lengths.append(current_burst)
                current_burst = 0
            if current_acf_seg:
                acf_segments.append(current_acf_seg)
                current_acf_seg = []
        else:
            char_keys += 1
            dwell = _clean_optional_float(ev.get("dwell_ms"))
            if dwell is not None and dwell >= 0.0:
                dwells.append(dwell)
            if current_burst > 0 and (
                (iki_val is not None and iki_val >= _LONG_PAUSE_THRESHOLD_MS)
                or (
                    motor_val is not None
                    and motor_val == 0.0
                    and iki_val is not None
                    and iki_val > 0.0
                )
            ):
                burst_lengths.append(current_burst)
                current_burst = 0
            current_burst += 1
            if (
                prev_kind == "key"
                and motor_val is not None
                and motor_val > 0.0
            ):
                current_acf_seg.append(motor_val)
            elif current_acf_seg:
                acf_segments.append(current_acf_seg)
                current_acf_seg = []

        if role == "typo":
            typo_keys += 1
        if prev_kind is not None:
            flight = _clean_optional_float(ev.get("flight_ms"))
            if flight is not None and round(flight, 3) < 0.0:
                rollover_keys += 1
            if iki_val is not None and iki_val > 0.0:
                ikis.append(iki_val)
            if motor_val is not None and motor_val > 0.0:
                motor_ikis.append(motor_val)
        prev_kind = kind

    if current_burst > 0:
        burst_lengths.append(current_burst)
    if current_acf_seg:
        acf_segments.append(current_acf_seg)

    if not dwells:
        for ev in keystrokes:
            if isinstance(ev, dict) and ev.get("kind") in ("key", "backspace"):
                dwell = _clean_optional_float(ev.get("dwell_ms"))
                if dwell is not None and dwell >= 0.0:
                    dwells.append(dwell)

    return {
        "keystrokes": char_keys + backspaces,
        "character_keystrokes": char_keys,
        "backspaces": backspaces,
        "correction_backspaces": correction_bs,
        "revision_deleted_chars": revision_deleted,
        "typo_keystrokes": typo_keys,
        "rollover_keystrokes": rollover_keys,
        "mean_dwell_ms": round(math.fsum(dwells) / len(dwells), 3) + 0.0
        if dwells
        else 0.0,
        "median_dwell_ms": round(_median(dwells), 3) + 0.0,
        "mean_iki_ms": round(math.fsum(ikis) / len(ikis), 3) + 0.0
        if ikis
        else 0.0,
        "median_iki_ms": round(_median(ikis), 3) + 0.0,
        "mean_motor_iki_ms": round(math.fsum(motor_ikis) / len(motor_ikis), 3) + 0.0
        if motor_ikis
        else 0.0,
        "median_motor_iki_ms": round(_median(motor_ikis), 3) + 0.0,
        "lag1_autocorrelation": round(
            pipeline.lag1_autocorrelation_segments(acf_segments), 4
        ) + 0.0,
        "burst_count": len(burst_lengths),
        "mean_burst_chars": (
            round(sum(burst_lengths) / len(burst_lengths), 3) + 0.0
            if burst_lengths
            else 0.0
        ),
        "max_keyup_ms": round(max_keyup_ms, 3) + 0.0,
    }


def _fallback_pause_metrics(intervals: list[Any]) -> dict[str, Any]:
    """Derive pause counts and totals from `record["intervals"]`."""
    pauses = 0
    thinking = 0
    typo = 0
    revision = 0
    long_2s = 0
    session_gaps = 0
    pause_durations: list[float] = []
    gap_durations: list[float] = []
    max_end_ms = 0.0

    for iv in intervals:
        if not isinstance(iv, dict):
            continue
        kind = iv.get("kind")
        if kind not in ("pause", "session_gap"):
            continue
        dur = _clean_optional_float(iv.get("duration_ms"))
        if dur is None or dur < 0.0:
            continue
        start = _clean_optional_float(iv.get("start_ms"))
        if start is not None and start >= 0.0:
            end_ms = start + dur
            if math.isfinite(end_ms) and end_ms > max_end_ms:
                max_end_ms = end_ms
        if kind == "pause":
            pauses += 1
            pause_durations.append(dur)
            role = iv.get("role")
            if role in ("typo", "correction"):
                typo += 1
            elif role in ("revision", "revision_delete", "revision_retype"):
                revision += 1
            else:
                thinking += 1
            if dur >= _LONG_PAUSE_THRESHOLD_MS:
                long_2s += 1
        else:
            session_gaps += 1
            gap_durations.append(dur)

    return {
        "pauses": pauses,
        "thinking_pauses": thinking,
        "typo_pauses": typo,
        "revision_pauses": revision,
        "long_pauses_2s": long_2s,
        "total_pause_ms": round(math.fsum(pause_durations), 3) + 0.0,
        "session_gaps": session_gaps,
        "session_gap_ms": round(math.fsum(gap_durations), 3) + 0.0,
        "max_end_ms": round(max_end_ms, 3) + 0.0,
    }


def summarize_realism(
    record: dict[str, Any],
    *,
    emit_speed: float = 1.0,
    emit_max_gap_s: Optional[float] = None,
    emit_target: Optional[str] = None,
) -> dict[str, Any]:
    """Return a clean, strict-JSON realism summary dictionary for `record`.

    Safe on complete v2 records as well as minimal, empty, or legacy records.
    """
    emit_speed = finite_number(emit_speed, "emit_speed", positive=True) + 0.0
    if emit_max_gap_s is not None:
        emit_max_gap_s = finite_number(emit_max_gap_s, "emit_max_gap_s") + 0.0

    rec = record if isinstance(record, dict) else {}
    meta = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else {}
    stats = rec.get("statistics") if isinstance(rec.get("statistics"), dict) else {}
    keystrokes = rec.get("keystrokes") if isinstance(rec.get("keystrokes"), list) else []
    intervals = rec.get("intervals") if isinstance(rec.get("intervals"), list) else []
    target_text = rec.get("target_text") if isinstance(rec.get("target_text"), str) else ""

    # Compute fallback scans lazily so complete v2 records avoid O(N log N) work.
    _ks_fb_cache: Optional[dict[str, Any]] = None
    _iv_fb_cache: Optional[dict[str, Any]] = None

    def get_ks_fb() -> dict[str, Any]:
        nonlocal _ks_fb_cache
        if _ks_fb_cache is None:
            _ks_fb_cache = _fallback_keystroke_metrics(keystrokes)
        return _ks_fb_cache

    def get_iv_fb() -> dict[str, Any]:
        nonlocal _iv_fb_cache
        if _iv_fb_cache is None:
            _iv_fb_cache = _fallback_pause_metrics(intervals)
        return _iv_fb_cache

    raw_profile = meta.get("profile")
    profile = raw_profile if isinstance(raw_profile, str) and raw_profile else "unknown"
    profile_obj = te.PROFILES.get(profile)
    profile_label = profile_obj.label if profile_obj is not None else profile

    raw_seed = meta.get("seed")
    seed = (
        int(raw_seed)
        if isinstance(raw_seed, int) and not isinstance(raw_seed, bool)
        else None
    )

    raw_typo_model = meta.get("typo_model")
    typo_model = (
        raw_typo_model
        if isinstance(raw_typo_model, str) and raw_typo_model
        else "unknown"
    )

    input_chars = _clean_int(meta.get("input_chars"), len(target_text))
    input_words = _clean_int(meta.get("input_words"), len(target_text.split()))
    target_acf = _clean_optional_float(meta.get("target_autocorrelation"))

    raw_total_ms = (
        _clean_optional_float(stats["total_time_ms"])
        if "total_time_ms" in stats
        else None
    )
    if raw_total_ms is not None:
        total_time_ms = raw_total_ms
    else:
        total_time_ms = max(get_ks_fb()["max_keyup_ms"], get_iv_fb()["max_end_ms"])

    session_gap_ms = (
        _clean_float(stats["session_gap_ms"])
        if "session_gap_ms" in stats
        else get_iv_fb()["session_gap_ms"]
    )
    active_time_ms = (
        _clean_float(stats["active_time_ms"])
        if "active_time_ms" in stats
        else round(max(0.0, total_time_ms - session_gap_ms), 3) + 0.0
    )

    def _calc_wpm(chars: int, elapsed_ms: float) -> float:
        if chars <= 0 or elapsed_ms <= 0.0:
            return 0.0
        elapsed_min = elapsed_ms / 60_000.0
        if elapsed_min <= 0.0:
            return 0.0
        wpm = (chars / 5.0) / elapsed_min
        if not math.isfinite(wpm):
            return 0.0
        return round(wpm, 3) + 0.0

    wpm_active = (
        _clean_float(stats["wpm_active"])
        if "wpm_active" in stats
        else _calc_wpm(input_chars, active_time_ms)
    )
    wpm_wall_clock = (
        _clean_float(stats["wpm_wall_clock"])
        if "wpm_wall_clock" in stats
        else _calc_wpm(input_chars, total_time_ms)
    )

    n_keystrokes = (
        _clean_int(stats["keystrokes"])
        if "keystrokes" in stats
        else get_ks_fb()["keystrokes"]
    )
    char_keystrokes = (
        _clean_int(stats["character_keystrokes"])
        if "character_keystrokes" in stats
        else get_ks_fb()["character_keystrokes"]
    )
    backspaces = (
        _clean_int(stats["backspaces"])
        if "backspaces" in stats
        else get_ks_fb()["backspaces"]
    )

    rollover_keystrokes = (
        _clean_int(stats["rollover_keystrokes"])
        if "rollover_keystrokes" in stats
        else get_ks_fb()["rollover_keystrokes"]
    )
    if "rollover_rate" in stats:
        rollover_rate = _clean_float(stats["rollover_rate"])
    else:
        rollover_rate = (
            round(rollover_keystrokes / (n_keystrokes - 1), 4) + 0.0
            if n_keystrokes >= 2
            else 0.0
        )

    if "deletion_ratio" in stats:
        deletion_ratio = _clean_float(stats["deletion_ratio"])
    else:
        deletion_ratio = (
            round(backspaces / char_keystrokes, 4) + 0.0
            if char_keystrokes > 0
            else 0.0
        )

    mean_dwell_ms = (
        _clean_float(stats["mean_dwell_ms"])
        if "mean_dwell_ms" in stats
        else get_ks_fb()["mean_dwell_ms"]
    )
    median_dwell_ms = (
        _clean_float(stats["median_dwell_ms"])
        if "median_dwell_ms" in stats
        else get_ks_fb()["median_dwell_ms"]
    )
    mean_iki_ms = (
        _clean_float(stats["mean_iki_ms"])
        if "mean_iki_ms" in stats
        else get_ks_fb()["mean_iki_ms"]
    )
    median_iki_ms = (
        _clean_float(stats["median_iki_ms"])
        if "median_iki_ms" in stats
        else get_ks_fb()["median_iki_ms"]
    )
    mean_motor_iki_ms = (
        _clean_float(stats["mean_motor_iki_ms"])
        if "mean_motor_iki_ms" in stats
        else get_ks_fb()["mean_motor_iki_ms"]
    )
    median_motor_iki_ms = (
        _clean_float(stats["median_motor_iki_ms"])
        if "median_motor_iki_ms" in stats
        else get_ks_fb()["median_motor_iki_ms"]
    )

    lag1_autocorrelation = (
        _clean_float(stats["lag1_autocorrelation"])
        if "lag1_autocorrelation" in stats
        else get_ks_fb()["lag1_autocorrelation"]
    )
    typo_keystrokes = (
        _clean_int(stats["typo_keystrokes"])
        if "typo_keystrokes" in stats
        else get_ks_fb()["typo_keystrokes"]
    )
    correction_backspaces = (
        _clean_int(stats["correction_backspaces"])
        if "correction_backspaces" in stats
        else get_ks_fb()["correction_backspaces"]
    )
    revision_deleted_chars = (
        _clean_int(stats["revision_deleted_chars"])
        if "revision_deleted_chars" in stats
        else get_ks_fb()["revision_deleted_chars"]
    )

    pauses = _clean_int(stats["pauses"]) if "pauses" in stats else get_iv_fb()["pauses"]
    thinking_pauses = (
        _clean_int(stats["thinking_pauses"])
        if "thinking_pauses" in stats
        else get_iv_fb()["thinking_pauses"]
    )
    typo_pauses = (
        _clean_int(stats["typo_pauses"])
        if "typo_pauses" in stats
        else get_iv_fb()["typo_pauses"]
    )
    revision_pauses = (
        _clean_int(stats["revision_pauses"])
        if "revision_pauses" in stats
        else get_iv_fb()["revision_pauses"]
    )
    long_pauses_2s = (
        _clean_int(stats["long_pauses_2s"])
        if "long_pauses_2s" in stats
        else get_iv_fb()["long_pauses_2s"]
    )
    total_pause_ms = (
        _clean_float(stats["total_pause_ms"])
        if "total_pause_ms" in stats
        else get_iv_fb()["total_pause_ms"]
    )
    session_gaps = (
        _clean_int(stats["session_gaps"])
        if "session_gaps" in stats
        else get_iv_fb()["session_gaps"]
    )

    if "pause_time_ratio" in stats:
        pause_time_ratio = _clean_float(stats["pause_time_ratio"])
    else:
        pause_time_ratio = (
            round(min(1.0, total_pause_ms / active_time_ms), 4) + 0.0
            if active_time_ms > 0.0
            else 0.0
        )

    burst_count = (
        _clean_int(stats["burst_count"])
        if "burst_count" in stats
        else get_ks_fb()["burst_count"]
    )
    mean_burst_chars = (
        _clean_float(stats["mean_burst_chars"])
        if "mean_burst_chars" in stats
        else get_ks_fb()["mean_burst_chars"]
    )

    raw_error_kinds = rec.get("error_kinds")
    error_kinds: dict[str, int] = {}
    if isinstance(raw_error_kinds, dict):
        for k, v in raw_error_kinds.items():
            count = _clean_int(v, 0)
            if count > 0:
                error_kinds[str(k)] = count

    initial_delay_s = DESKTOP_INITIAL_DELAY_S if emit_target == "desktop" else 0.0
    if keystrokes:
        try:
            emit_duration_s = estimate_replay_duration_s(
                rec,
                speed=emit_speed,
                max_gap_s=emit_max_gap_s,
                initial_delay_s=initial_delay_s,
            )
        except ValueError:
            emit_duration_s = 0.0
    elif "keystrokes" not in rec and total_time_ms > 0.0:
        scale = 1000.0 * emit_speed
        if math.isfinite(scale) and scale > 0.0:
            cand_s = total_time_ms / scale + initial_delay_s
            emit_duration_s = float(cand_s) + 0.0 if math.isfinite(cand_s) else 0.0
        else:
            emit_duration_s = 0.0
    else:
        emit_duration_s = 0.0

    emit_duration_s = round(emit_duration_s, 3) + 0.0

    # Lightweight cognitive/forensic summary fields (computed directly from
    # valid keystroke dicts without triggering legacy fallback scans).
    valid_ks = [ev for ev in keystrokes if isinstance(ev, dict)]
    if valid_ks:
        verbatim_rev_rate = round(
            _clean_float(benchmark.verbatim_revision_rate(valid_ks), 0.0), 4
        ) + 0.0
        raw_pb_cv, raw_pb_skew = benchmark.measure_p_burst_shape(valid_ks)
        p_burst_cv = round(_clean_float(raw_pb_cv, 0.0), 4) + 0.0
        p_burst_skew = round(_clean_float(raw_pb_skew, 0.0), 4) + 0.0
        pause_hier = benchmark.measure_pause_hierarchy(valid_ks)
        pause_hierarchy_medians_ms = {
            k: round(_clean_float(pause_hier["medians_ms"].get(k), 0.0), 3) + 0.0
            for k in ("between_word", "clause", "sentence", "paragraph")
        }
        pause_pct_over_2s = {
            k: round(_clean_float(pause_hier["pct_over_2s"].get(k), 0.0), 2) + 0.0
            for k in ("between_word", "clause", "sentence", "paragraph")
        }
        prose_segs = benchmark._prose_motor_segments(valid_ks)
        prose_motor = [v for seg in prose_segs for v in seg]
        dfa_val = round(_clean_float(benchmark.dfa_alpha(prose_motor), 0.0), 4) + 0.0
    else:
        verbatim_rev_rate = 0.0
        p_burst_cv = 0.0
        p_burst_skew = 0.0
        pause_hierarchy_medians_ms = {
            "between_word": 0.0,
            "clause": 0.0,
            "sentence": 0.0,
            "paragraph": 0.0,
        }
        pause_pct_over_2s = {
            "between_word": 0.0,
            "clause": 0.0,
            "sentence": 0.0,
            "paragraph": 0.0,
        }
        dfa_val = 0.0

    return {
        "profile": profile,
        "profile_label": profile_label,
        "seed": seed,
        "typo_model": typo_model,
        "input_chars": input_chars,
        "input_words": input_words,
        "target_autocorrelation": target_acf,
        "total_time_ms": total_time_ms,
        "active_time_ms": active_time_ms,
        "session_gap_ms": session_gap_ms,
        "session_gaps": session_gaps,
        "wpm_active": wpm_active,
        "wpm_wall_clock": wpm_wall_clock,
        "keystrokes": n_keystrokes,
        "character_keystrokes": char_keystrokes,
        "backspaces": backspaces,
        "mean_dwell_ms": mean_dwell_ms,
        "median_dwell_ms": median_dwell_ms,
        "mean_iki_ms": mean_iki_ms,
        "median_iki_ms": median_iki_ms,
        "mean_motor_iki_ms": mean_motor_iki_ms,
        "median_motor_iki_ms": median_motor_iki_ms,
        "rollover_keystrokes": rollover_keystrokes,
        "rollover_rate": rollover_rate,
        "rollover_pct": round(rollover_rate * 100.0, 1) + 0.0,
        "lag1_autocorrelation": lag1_autocorrelation,
        "dfa_alpha": dfa_val,
        "typo_keystrokes": typo_keystrokes,
        "correction_backspaces": correction_backspaces,
        "revision_deleted_chars": revision_deleted_chars,
        "deletion_ratio": deletion_ratio,
        "deletion_ratio_pct": round(deletion_ratio * 100.0, 1) + 0.0,
        "verbatim_revision_rate": verbatim_rev_rate,
        "pauses": pauses,
        "thinking_pauses": thinking_pauses,
        "typo_pauses": typo_pauses,
        "revision_pauses": revision_pauses,
        "long_pauses_2s": long_pauses_2s,
        "total_pause_ms": total_pause_ms,
        "pause_time_ratio": pause_time_ratio,
        "pause_hierarchy_medians_ms": pause_hierarchy_medians_ms,
        "pause_pct_over_2s": pause_pct_over_2s,
        "burst_count": burst_count,
        "mean_burst_chars": mean_burst_chars,
        "p_burst_cv": p_burst_cv,
        "p_burst_skew": p_burst_skew,
        "error_kinds": error_kinds,
        "emit_speed": emit_speed,
        "emit_max_gap_s": emit_max_gap_s,
        "emit_target": emit_target,
        "initial_delay_s": initial_delay_s,
        "emit_duration_s": emit_duration_s,
        "emit_duration_human": format_duration_human(emit_duration_s),
    }


def _is_summary_dict(candidate: Any) -> bool:
    """True if `candidate` already looks like a `summarize_realism()` result."""
    if not isinstance(candidate, dict):
        return False
    keystrokes = candidate.get("keystrokes")
    return (
        "emit_duration_s" in candidate
        and "wpm_active" in candidate
        and "statistics" not in candidate
        and isinstance(keystrokes, int)
        and not isinstance(keystrokes, bool)
    )


def format_realism_report(
    record_or_summary: dict[str, Any],
    *,
    emit_speed: Any = _UNSET,
    emit_max_gap_s: Any = _UNSET,
    emit_target: Any = _UNSET,
) -> str:
    """Format a concise multi-line ASCII realism report for CLI or GUI display.

    Accepts either a full Typepyyy record or a pre-built ``summarize_realism()``
    summary dict. Explicit ``emit_speed``, ``emit_max_gap_s``, and ``emit_target``
    overrides are honored on both inputs; however, exact ``emit_max_gap_s``
    replay-duration recalculation requires passing the full record (pre-built
    summary dicts lack keystroke timestamps and only rescale ``emit_speed`` and
    ``emit_target`` duration offsets).
    """
    if _is_summary_dict(record_or_summary):
        s = dict(record_or_summary)
        has_override = (
            emit_speed is not _UNSET
            or emit_max_gap_s is not _UNSET
            or emit_target is not _UNSET
        )
        if has_override:
            old_speed = _clean_float(s.get("emit_speed"), 1.0)
            if old_speed <= 0.0:
                old_speed = 1.0
            old_delay = _clean_float(s.get("initial_delay_s"), 0.0)
            old_dur = _clean_float(s.get("emit_duration_s"), 0.0)

            new_speed = (
                finite_number(emit_speed, "emit_speed", positive=True) + 0.0
                if emit_speed is not _UNSET
                else old_speed
            )
            if emit_max_gap_s is _UNSET:
                new_max_gap = _clean_optional_float(s.get("emit_max_gap_s"))
            elif emit_max_gap_s is None:
                new_max_gap = None
            else:
                new_max_gap = finite_number(emit_max_gap_s, "emit_max_gap_s") + 0.0

            new_target = (
                s.get("emit_target") if emit_target is _UNSET else emit_target
            )
            if emit_target is not _UNSET:
                new_delay = (
                    DESKTOP_INITIAL_DELAY_S if new_target == "desktop" else 0.0
                )
            else:
                new_delay = old_delay

            s["emit_speed"] = new_speed
            s["emit_max_gap_s"] = new_max_gap
            s["emit_target"] = new_target
            s["initial_delay_s"] = new_delay

            if emit_speed is not _UNSET or emit_target is not _UNSET:
                base_typing_s = max(0.0, old_dur - old_delay)
                has_content = base_typing_s > 0.0 or _clean_int(
                    s.get("keystrokes"), 0
                ) > 0
                if has_content:
                    scaled_s = (base_typing_s * old_speed) / new_speed
                    cand_dur = scaled_s + new_delay
                    new_dur = (
                        round(cand_dur, 3) + 0.0
                        if math.isfinite(cand_dur)
                        else 0.0
                    )
                else:
                    new_dur = 0.0
                s["emit_duration_s"] = new_dur
                s["emit_duration_human"] = format_duration_human(new_dur)
    else:
        s = summarize_realism(
            record_or_summary,
            emit_speed=1.0 if emit_speed is _UNSET else emit_speed,
            emit_max_gap_s=None if emit_max_gap_s is _UNSET else emit_max_gap_s,
            emit_target=None if emit_target is _UNSET else emit_target,
        )

    profile_text = _sanitize_report_field(
        s.get("profile_label")
        if s.get("profile_label") is not None
        else s.get("profile", "unknown")
    )
    raw_seed = s.get("seed")
    seed_text = "n/a" if raw_seed is None else _sanitize_report_field(raw_seed)
    typo_model_text = _sanitize_report_field(s.get("typo_model", "unknown"))

    lag1 = _clean_float(s.get("lag1_autocorrelation"), 0.0)
    target_acf = _clean_optional_float(s.get("target_autocorrelation"))
    acf_part = f"Lag-1 ACF {lag1:.3f}"
    if target_acf is not None:
        acf_part += f" (target {target_acf:.3f})"

    active_ms = _clean_float(s.get("active_time_ms"), 0.0)
    total_ms = _clean_float(s.get("total_time_ms"), 0.0)
    total_pause_ms = _clean_float(s.get("total_pause_ms"), 0.0)
    active_h = format_duration_human(active_ms / 1000.0)
    wall_h = format_duration_human(total_ms / 1000.0)
    pause_h = format_duration_human(total_pause_ms / 1000.0)

    disp_speed = _clean_float(s.get("emit_speed"), 1.0)
    if disp_speed <= 0.0:
        disp_speed = 1.0
    disp_max_gap = _clean_optional_float(s.get("emit_max_gap_s"))
    disp_target = s.get("emit_target")
    disp_delay = _clean_float(s.get("initial_delay_s"), 0.0)

    replay_notes: list[str] = [f"{disp_speed:g}x"]
    if disp_max_gap is not None:
        replay_notes.append(f"max gap {disp_max_gap + 0.0:g}s")
    if disp_target == "desktop":
        replay_notes.append(f"desktop +{disp_delay + 0.0:g}s countdown")
    elif disp_target == "docs":
        replay_notes.append("docs")

    input_chars = _clean_int(s.get("input_chars"), 0)
    input_words = _clean_int(s.get("input_words"), 0)
    keystrokes = _clean_int(s.get("keystrokes"), 0)
    char_keystrokes = _clean_int(s.get("character_keystrokes"), 0)
    backspaces = _clean_int(s.get("backspaces"), 0)
    wpm_active = _clean_float(s.get("wpm_active"), 0.0)
    wpm_wall_clock = _clean_float(s.get("wpm_wall_clock"), 0.0)
    mean_dwell = _clean_float(s.get("mean_dwell_ms"), 0.0)
    median_dwell = _clean_float(s.get("median_dwell_ms"), 0.0)
    mean_iki = _clean_float(s.get("mean_iki_ms"), 0.0)
    median_iki = _clean_float(s.get("median_iki_ms"), 0.0)
    mean_motor = _clean_float(s.get("mean_motor_iki_ms"), 0.0)
    median_motor = _clean_float(s.get("median_motor_iki_ms"), 0.0)
    rollover_ks = _clean_int(s.get("rollover_keystrokes"), 0)
    rollover_pct = _clean_float(s.get("rollover_pct"), 0.0)
    burst_count = _clean_int(s.get("burst_count"), 0)
    mean_burst = _clean_float(s.get("mean_burst_chars"), 0.0)
    typo_ks = _clean_int(s.get("typo_keystrokes"), 0)
    corr_bs = _clean_int(s.get("correction_backspaces"), 0)
    rev_del = _clean_int(s.get("revision_deleted_chars"), 0)
    del_pct = _clean_float(s.get("deletion_ratio_pct"), 0.0)
    pauses = _clean_int(s.get("pauses"), 0)
    thinking_pauses = _clean_int(s.get("thinking_pauses"), 0)
    typo_pauses = _clean_int(s.get("typo_pauses"), 0)
    revision_pauses = _clean_int(s.get("revision_pauses"), 0)
    long_pauses_2s = _clean_int(s.get("long_pauses_2s"), 0)
    session_gaps = _clean_int(s.get("session_gaps"), 0)

    lines = [
        (
            f"Profile:       {profile_text}  |  Seed: {seed_text}"
            f"  |  Typo model: {typo_model_text}"
        ),
        (
            f"Text:          {input_chars} chars ({input_words} words)"
            f"  |  Keystrokes: {keystrokes}"
            f" ({char_keystrokes} chars, {backspaces} backspaces)"
        ),
        (
            f"Speed:         {wpm_active:.1f} WPM active"
            f"  |  {wpm_wall_clock:.1f} WPM wall-clock"
            f"  |  Active: {active_h} (Wall: {wall_h})"
        ),
        (
            f"Timing (ms):   Dwell mean {mean_dwell:.1f} / med {median_dwell:.1f}"
            f"  |  IKI mean {mean_iki:.1f} / med {median_iki:.1f}"
            f"  |  Motor mean {mean_motor:.1f} / med {median_motor:.1f}"
        ),
        (
            f"Rhythm:        Rollover {rollover_ks} ({rollover_pct:.1f}%)"
            f"  |  {acf_part}"
            f"  |  Bursts: {burst_count} (avg {mean_burst:.1f} chars)"
        ),
        (
            f"Edits:         Typos {typo_ks}"
            f"  |  Correction BS {corr_bs}"
            f"  |  Revision del {rev_del}"
            f"  |  Deletion ratio {del_pct:.1f}%"
        ),
    ]

    error_kinds = s.get("error_kinds")
    if isinstance(error_kinds, dict) and error_kinds:
        ordered_kinds = sorted(
            error_kinds.items(), key=lambda item: (-_clean_int(item[1], 0), str(item[0]))
        )
        kinds_str = ", ".join(
            f"{_sanitize_report_field(kind)}={_clean_int(count, 0)}"
            for kind, count in ordered_kinds
        )
        lines.append(f"Error kinds:   {kinds_str}")

    lines.append(
        (
            f"Pauses:        {pauses} total ({pause_h})"
            f" - thinking {thinking_pauses}, typo {typo_pauses},"
            f" revision {revision_pauses}, >=2s: {long_pauses_2s}"
            f"  |  Session gaps: {session_gaps}"
        )
    )

    pb_cv = _clean_float(s.get("p_burst_cv"), 0.0)
    pb_skew = _clean_float(s.get("p_burst_skew"), 0.0)
    verb_rate = _clean_float(s.get("verbatim_revision_rate"), 0.0)
    ph_meds = s.get("pause_hierarchy_medians_ms")
    ph_sent = (
        _clean_float(ph_meds.get("sentence"), 0.0)
        if isinstance(ph_meds, dict)
        else 0.0
    )
    if pb_cv > 0.0 or ph_sent > 0.0:
        cog_parts = [f"Verbatim rev {100.0 * verb_rate:.1f}%"]
        if pb_cv > 0.0:
            cog_parts.append(f"P-burst CV {pb_cv:.2f} (skew {pb_skew:.2f})")
        if isinstance(ph_meds, dict) and ph_sent > 0.0:
            ph_word = _clean_float(ph_meds.get("between_word"), 0.0)
            ph_clause = _clean_float(ph_meds.get("clause"), 0.0)
            cog_parts.append(
                f"Medians W/C/S {ph_word:.0f}/{ph_clause:.0f}/{ph_sent:.0f} ms"
            )
        lines.append(f"Cognitive:     {'  |  '.join(cog_parts)}")

    raw_emit_human = s.get("emit_duration_human")
    if raw_emit_human is None:
        raw_emit_human = format_duration_human(_clean_float(s.get("emit_duration_s"), 0.0))
    emit_duration_text = _sanitize_report_field(raw_emit_human)
    lines.append(
        f"Replay est.:   {emit_duration_text} ({', '.join(replay_notes)})"
    )
    return "\n".join(lines)
