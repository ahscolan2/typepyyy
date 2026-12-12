"""
Project Typepyyy - Pipeline

Joins the macro script (what happens) to the timing engine (when it happens)
on a single monotonic clock, and derives the output record.

Here there is one event list, one clock, and one invariant:

    reconstruct(build_timeline(...).events) == target_text
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
import inspect
from itertools import pairwise
import math
import secrets
from typing import Optional

import numpy as np

from typepyyy import macro_scripter as ms
from typepyyy import timing_engine as te
from typepyyy.emit_common import physical_key
from typepyyy.macro_scripter import MacroScripter, ScriptEvent
from typepyyy.timing_engine import BACKSPACE, TimingEngine, validate_seed

KIND_KEY = "key"
KIND_BACKSPACE = "backspace"

# Standard writing-process threshold (ms) for long pauses and P/R-bursts.
BURST_PAUSE_THRESHOLD_MS = 2000.0

_NEXT_KEYSTROKE_CONTEXT_KWARGS = frozenset(
    {"is_backspace", "role", "tag", "run_index", "run_length"}
)


def _round_ms(value: float) -> float:
    """Round a millisecond figure to 3 decimals and normalize -0.0 to 0.0."""
    return round(float(value), 3) + 0.0


def _supports_keystroke_context(next_keystroke) -> bool:
    """True if `next_keystroke` accepts the pipeline context keyword arguments."""
    try:
        params = inspect.signature(next_keystroke).parameters.values()
    except (TypeError, ValueError):
        return False
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        return True
    kw_names = {
        p.name
        for p in params
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    }
    return _NEXT_KEYSTROKE_CONTEXT_KWARGS <= kw_names


def _accepts_kwarg(fn, name: str) -> bool:
    """True if callable `fn` accepts keyword argument `name` (or `**kwargs`)."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    for p in params:
        if p.kind is inspect.Parameter.VAR_KEYWORD:
            return True
        if p.name == name and p.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


# Physical bounds for opt-in USB HID polling frequency (Hz); 0.0 disables.
MIN_POLLING_HZ = 1.0
MAX_POLLING_HZ = 100_000.0


def validate_polling_hz(polling_hz: object) -> float:
    """Validate optional USB HID polling frequency in Hz (0.0 disables)."""
    if isinstance(polling_hz, bool) or not isinstance(polling_hz, (int, float)):
        raise ValueError(
            f"polling_hz must be 0 or in [{MIN_POLLING_HZ}, {MAX_POLLING_HZ}], "
            f"got {polling_hz!r}"
        )
    val = float(polling_hz)
    if not math.isfinite(val):
        raise ValueError(
            f"polling_hz must be 0 or in [{MIN_POLLING_HZ}, {MAX_POLLING_HZ}], "
            f"got {polling_hz!r}"
        )
    if val == 0.0:
        return 0.0
    if not (MIN_POLLING_HZ <= val <= MAX_POLLING_HZ):
        raise ValueError(
            f"polling_hz must be 0 or in [{MIN_POLLING_HZ}, {MAX_POLLING_HZ}], "
            f"got {polling_hz!r}"
        )
    return val


def _surviving_indices(script: list[ScriptEvent]) -> list[int]:
    """Map final text offsets back to the strokes that produced them."""
    indices: list[int] = []
    for i, event in enumerate(script):
        if event.op == ms.OP_TYPE:
            indices.append(i)
        elif event.op == ms.OP_DELETE and event.count:
            del indices[-event.count:]
    return indices


def _extract_script_word_contexts(
    script: list[ScriptEvent], survivors: Optional[list[int]] = None,
) -> list[tuple[Optional[str], Optional[int]]]:
    """Preserve word positions through mid-word corrections and hesitations."""
    contexts: list[tuple[Optional[str], Optional[int]]] = [(None, None)] * len(script)

    def annotate(indices: Sequence[int]) -> None:
        token: list[int] = []

        def flush() -> None:
            if token:
                word = "".join(script[i].char for i in token)
                for pos, i in enumerate(token):
                    contexts[i] = (word, pos)
                token.clear()

        for i in indices:
            ev = script[i]
            if ev.op != ms.OP_TYPE or not ev.char or ev.char == BACKSPACE or ev.char.isspace():
                flush()
            else:
                token.append(i)
        flush()

    # Deleted drafts retain their own local context. Surviving characters
    # get the completed word, including any prefix typed before the repair.
    if any(ev.op == ms.OP_DELETE for ev in script):
        annotate(range(len(script)))
    annotate(_surviving_indices(script) if survivors is None else survivors)
    return contexts


def _quantize_timeline_hid(
    timeline: "Timeline",
    engine: TimingEngine,
    polling_hz: float,
    interval_slots: list[int],
) -> None:
    """Apply deterministic USB HID scan-clock quantization to events & intervals.

    Snaps keydowns and keyups onto a seeded scan-clock grid (`period = 1000/hz`)
    with bounded OS jitter while strictly preserving:
      - monotone keydown ordering,
      - `dwell_ms >= dwell_floor` (when original dwell >= floor),
      - zero same-key and zero same-finger overlap,
      - zero keystroke-vs-interval overlaps (re-anchoring leading, inter-key,
        session-gap, and trailing intervals with exact original durations).
    """
    events = timeline.events
    if not events or polling_hz <= 0.0:
        return
    period = 1000.0 / polling_hz
    raw_seed = getattr(engine, "_persona_seed", 0)
    hid_seed = (
        int(raw_seed)
        if isinstance(raw_seed, int)
        and not isinstance(raw_seed, bool)
        and raw_seed >= 0
        else 0
    )
    rng = np.random.Generator(np.random.PCG64(hid_seed ^ 0x48494450))
    phase = float(rng.uniform(0.0, period))
    engine_floor = getattr(engine, "_dwell_floor", te.DWELL_FLOOR)
    if not isinstance(engine_floor, (int, float)) or not math.isfinite(engine_floor):
        engine_floor = te.DWELL_FLOOR
    engine_floor_f = float(engine_floor)
    jitter_cap = 0.45 * period

    # Pre-draw all OS jitter values in one vectorized NumPy call (up to 4 draws
    # per event: snap + fallback for keydown and keyup).
    n_events = len(events)
    jitter_arr = np.clip(
        rng.normal(0.0, min(0.35, period * 0.15), size=4 * n_events + 16),
        -jitter_cap, jitter_cap
    )
    jitters = jitter_arr.tolist()
    j_idx = 0

    finger_map = getattr(engine, "_finger_map", None)
    if not isinstance(finger_map, dict):
        finger_map = None
    finger_of = (
        None
        if finger_map is not None
        else (getattr(engine, "finger_of", None) or getattr(engine, "_finger", None))
    )
    if finger_of is not None and not callable(finger_of):
        finger_of = None
    bs_finger = (
        finger_map.get(BACKSPACE, te.BACKSPACE_FINGER)
        if finger_map is not None
        else (finger_of(BACKSPACE) if finger_of is not None else te.BACKSPACE_FINGER)
    )

    # Group intervals by their exact event boundary slot (0 = leading,
    # 1..n-1 = between events[slot-1] and events[slot], n = trailing).
    intervals_by_slot: dict[int, list[Interval]] = {}
    for slot, iv in zip(interval_slots, timeline.intervals, strict=True):
        intervals_by_slot.setdefault(slot, []).append(iv)

    def _next_jitter() -> float:
        nonlocal j_idx
        val = jitters[j_idx]
        j_idx += 1
        return val

    def _snap(t_ms: float) -> float:
        tick = round((t_ms - phase) / period) * period + phase
        val = tick + _next_jitter()
        return _round_ms(val if val > 0.0 else 0.0)

    def _next_tick_at_or_after(min_ms: float) -> float:
        n_ticks = math.ceil((min_ms - phase) / period)
        tick = n_ticks * period + phase
        jit = _next_jitter()
        candidate = _round_ms(tick + jit)
        if candidate < min_ms:
            candidate = _round_ms(tick + period + abs(jit) * 0.25)
        min_r = _round_ms(min_ms)
        return candidate if candidate >= min_r else min_r

    last_keyup_by_key: dict[tuple[str, str], float] = {}
    last_keyup_by_finger: dict[int, float] = {}
    prev_keydown = 0.0
    max_release_so_far = 0.0
    clock_shift = 0.0
    phys_cache: dict[str, str] = {}

    for idx, ev in enumerate(events):
        orig_kd = ev.keydown_ms
        orig_iki = ev.iki_ms
        orig_motor = ev.motor_iki_ms
        orig_dwell = ev.dwell_ms
        eff_floor = (
            min(engine_floor_f, orig_dwell) if orig_dwell > 0.0 else 0.0
        )

        # Re-anchor any leading or inter-keystroke intervals at this boundary
        # strictly after all earlier quantized keyups and before this keydown.
        slot_intervals = intervals_by_slot.get(idx)
        silence_end = 0.0
        if slot_intervals:
            anchor = 0.0 if idx == 0 else max_release_so_far
            for iv in slot_intervals:
                iv.start_ms = _round_ms(anchor)
                anchor = _round_ms(anchor + iv.duration_ms)
            silence_end = anchor
            if silence_end > orig_kd + clock_shift:
                clock_shift = silence_end - orig_kd

        if ev.kind == KIND_BACKSPACE:
            identity: tuple[str, str] = ("backspace", "")
            finger = bs_finger
        else:
            ch = ev.char
            pk = phys_cache.get(ch)
            if pk is None:
                pk = physical_key(ch)
                phys_cache[ch] = pk
            identity = ("key", pk)
            if ch == BACKSPACE:
                finger = 0
            elif finger_map is not None:
                finger = finger_map.get(ch, 0)
            elif finger_of is not None:
                finger = finger_of(ch)
            else:
                finger = 0

        min_kd = prev_keydown if idx > 0 else 0.0
        if silence_end > min_kd:
            min_kd = silence_end
        prev_k_up = last_keyup_by_key.get(identity)
        if prev_k_up is not None and prev_k_up > min_kd:
            min_kd = prev_k_up
        if finger != 0:
            prev_f_up = last_keyup_by_finger.get(finger)
            if prev_f_up is not None and prev_f_up > min_kd:
                min_kd = prev_f_up

        # Propagate forced movement to subsequent targets, particularly
        # when coarse polling forces a same-finger release onto a later tick.
        clock_shift = max(clock_shift, min_kd - orig_kd)
        desired_kd = orig_kd + clock_shift
        new_kd = _snap(desired_kd)
        if (
            idx > 0 and min_kd == prev_keydown
            and round((desired_kd - phase) / period) == round((prev_keydown - phase) / period)
        ):
            # A single keyboard report has one arrival time. Independent
            # jitter must not reorder a chord or push it onto the next tick.
            new_kd = prev_keydown
        elif new_kd < min_kd:
            new_kd = _next_tick_at_or_after(min_kd)
        if new_kd > desired_kd + period:
            clock_shift = new_kd - orig_kd

        min_ku = _round_ms(new_kd + eff_floor)
        new_ku = _snap(new_kd + orig_dwell)
        if new_ku < min_ku:
            new_ku = _next_tick_at_or_after(min_ku)

        ev.keydown_ms = _round_ms(new_kd)
        ev.keyup_ms = _round_ms(new_ku)
        ev.dwell_ms = _round_ms(ev.keyup_ms - ev.keydown_ms)

        if idx == 0:
            ev.iki_ms = 0.0
            ev.motor_iki_ms = 0.0
        else:
            ev.iki_ms = _round_ms(max(0.0, ev.keydown_ms - prev_keydown))
            if orig_motor == 0.0:
                ev.motor_iki_ms = 0.0
            elif not slot_intervals and abs(orig_iki - orig_motor) <= 1e-6:
                ev.motor_iki_ms = ev.iki_ms
            else:
                ev.motor_iki_ms = min(orig_motor, ev.iki_ms)

        prev_keydown = ev.keydown_ms
        if ev.keyup_ms > max_release_so_far:
            max_release_so_far = ev.keyup_ms
        prev_key_rel = last_keyup_by_key.get(identity, 0.0)
        if ev.keyup_ms > prev_key_rel:
            last_keyup_by_key[identity] = ev.keyup_ms
        if finger != 0:
            prev_f_rel = last_keyup_by_finger.get(finger, 0.0)
            if ev.keyup_ms > prev_f_rel:
                last_keyup_by_finger[finger] = ev.keyup_ms

    # Re-anchor trailing intervals strictly after the final quantized release.
    trailing_intervals = intervals_by_slot.get(n_events)
    if trailing_intervals:
        anchor = max_release_so_far
        for iv in trailing_intervals:
            iv.start_ms = _round_ms(anchor)
            anchor = _round_ms(anchor + iv.duration_ms)

    for previous, current in pairwise(events):
        current.flight_ms = _round_ms(current.keydown_ms - previous.keyup_ms)


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile in [0, 1] over a pre-sorted sequence."""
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


def _std(values: Sequence[float]) -> float:
    """Population standard deviation using math.fsum. Returns 0.0 if < 2 values."""
    n = len(values)
    if n < 2:
        return 0.0
    if min(values) == max(values):
        return 0.0
    mean = math.fsum(values) / n
    variance = math.fsum((v - mean) ** 2 for v in values) / n
    return float(math.sqrt(max(0.0, variance)))


@dataclass(slots=True)
class KeyEvent:
    """One physical keystroke on the absolute timeline. Times in ms."""

    index: int
    kind: str
    char: Optional[str]
    keydown_ms: float
    keyup_ms: float
    dwell_ms: float
    iki_ms: float
    motor_iki_ms: float
    flight_ms: float
    role: str

    def to_dict(self) -> dict:
        keydown = _round_ms(self.keydown_ms)
        dwell = _round_ms(self.dwell_ms)
        return {
            "index": self.index,
            "kind": self.kind,
            "char": self.char,
            "keydown_ms": keydown,
            "keyup_ms": _round_ms(keydown + dwell),
            "dwell_ms": dwell,
            "iki_ms": _round_ms(self.iki_ms),
            "motor_iki_ms": _round_ms(self.motor_iki_ms),
            "flight_ms": _round_ms(self.flight_ms),
            "role": self.role,
        }


@dataclass(slots=True)
class Interval:
    """A pause or session gap on the absolute timeline."""

    kind: str  # "pause" | "session_gap"
    start_ms: float
    duration_ms: float
    role: str

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "start_ms": _round_ms(self.start_ms),
            "duration_ms": _round_ms(self.duration_ms),
            "role": self.role,
        }


@dataclass(slots=True)
class Timeline:
    events: list[KeyEvent] = field(default_factory=list)
    intervals: list[Interval] = field(default_factory=list)

    @property
    def total_time_ms(self) -> float:
        return max(
            max((event.keyup_ms for event in self.events), default=0.0),
            max(
                (interval.start_ms + interval.duration_ms for interval in self.intervals),
                default=0.0,
            ),
        )

    @property
    def session_gap_ms(self) -> float:
        return math.fsum(
            i.duration_ms for i in self.intervals if i.kind == "session_gap"
        )

    @property
    def active_time_ms(self) -> float:
        """Wall-clock time minus the gaps between writing sessions."""
        return max(0.0, self.total_time_ms - self.session_gap_ms)


def reconstruct(events: list[KeyEvent]) -> str:
    """Apply the keystroke stream to an empty buffer and return the text."""
    buffer: list[str] = []
    for event in events:
        if event.kind == KIND_BACKSPACE:
            if buffer:
                buffer.pop()
        else:
            buffer.append(event.char)
    return "".join(buffer)


def script_key_sequence(script: list[ScriptEvent]) -> list[str]:
    """The characters that will actually be struck, in order.

    Validates each operation and verifies DELETE counts never underflow the
    buffer (preventing corrupted timelines and unbounded allocation).
    """
    keys: list[str] = []
    buffer_len = 0
    for event in script:
        ms.validate_script_event(event)
        if event.op == ms.OP_TYPE:
            keys.append(event.char)
            buffer_len += 1
        elif event.op == ms.OP_DELETE:
            if event.count > buffer_len:
                raise ValueError(
                    f"DELETE of {event.count} exceeds buffer length {buffer_len}"
                )
            buffer_len -= event.count
            keys.extend(BACKSPACE * event.count)
    return keys


def build_timeline(
    script: list[ScriptEvent],
    engine: TimingEngine,
    *,
    polling_hz: float = 0.0,
) -> Timeline:
    """Place keys and silences on one clock, including leading/trailing waits."""
    polling_hz = validate_polling_hz(polling_hz)
    all_keys = script_key_sequence(script)
    survivors = _surviving_indices(script)
    # Calibrate on the typed character stream when long enough to form at least
    # MIN_CALIBRATION_DIGRAPHS digraphs so multi-char backspace bursts (which
    # execute in a separate burst/auto-repeat regime) do not distort the prose
    # digraph variance/autocorrelation estimate.
    min_typed_chars = te.MIN_CALIBRATION_DIGRAPHS + 1
    if len(survivors) >= min_typed_chars:
        # Never fuse abandoned drafts with replacements into phantom words.
        cal_seq = [script[i].char for i in survivors]
    else:
        typed_chars = [e.char for e in script if e.op == ms.OP_TYPE]
        cal_seq = typed_chars if len(typed_chars) >= min_typed_chars else all_keys
    pass_context = _supports_keystroke_context(engine.next_keystroke)
    pass_word_context = (
        pass_context
        and _accepts_kwarg(engine.next_keystroke, "word_context")
        and _accepts_kwarg(engine.next_keystroke, "word_pos")
    )
    if pass_word_context and _accepts_kwarg(engine.calibrate, "with_word_context"):
        engine.calibrate(cal_seq, with_word_context=True)
    else:
        engine.calibrate(cal_seq)

    word_contexts = (
        _extract_script_word_contexts(script, survivors) if pass_word_context else None
    )
    pass_pause_ms = _accepts_kwarg(engine.reset_context, "pause_ms")
    pass_gap_ms = _accepts_kwarg(engine.reset_speed, "gap_ms")

    timeline = Timeline()
    interval_slots: list[int] = []
    last_keydown: Optional[float] = None
    last_release_ms = 0.0
    pending_delay_ms = 0.0
    resuming_after_gap = False
    held_by_key: dict[tuple[str, str], KeyEvent] = {}
    held_by_finger: dict[int, KeyEvent] = {}
    finger_map = getattr(engine, "_finger_map", None)
    if not isinstance(finger_map, dict):
        finger_map = None
    finger_of = (
        None
        if finger_map is not None
        else (getattr(engine, "finger_of", None) or getattr(engine, "_finger", None))
    )
    if finger_of is not None and not callable(finger_of):
        finger_of = None
    phys_cache: dict[str, str] = {}

    for script_idx, event in enumerate(script):
        if event.op in (ms.OP_PAUSE, ms.OP_SESSION_GAP):
            duration_ms = _round_ms(event.duration_ms)
            if duration_ms > 0.0:
                start_ms = _round_ms(last_release_ms + pending_delay_ms)
                timeline.intervals.append(
                    Interval(
                        kind="pause" if event.op == ms.OP_PAUSE else "session_gap",
                        start_ms=start_ms,
                        duration_ms=duration_ms,
                        role=event.role,
                    )
                )
                if polling_hz > 0.0:
                    interval_slots.append(len(timeline.events))
                pending_delay_ms = _round_ms(pending_delay_ms + duration_ms)
                # Both pauses and session gaps break physical digraph continuity.
                if event.op == ms.OP_PAUSE and pass_pause_ms:
                    engine.reset_context(pause_ms=duration_ms)
                else:
                    engine.reset_context()
                if event.op == ms.OP_SESSION_GAP:
                    if pass_gap_ms:
                        engine.reset_speed(gap_ms=duration_ms)
                    else:
                        engine.reset_speed()
                    resuming_after_gap = True
            continue

        if event.op == ms.OP_TYPE:
            actions = [(event.char, KIND_KEY, 0, 1)]
        else:  # DELETE; script_key_sequence has validated every operation.
            actions = [
                (BACKSPACE, KIND_BACKSPACE, run_index, event.count)
                for run_index in range(event.count)
            ]

        word_ctx, word_pos = (
            word_contexts[script_idx]
            if word_contexts is not None
            else (None, None)
        )

        for char, kind, run_index, run_length in actions:
            if pass_context:
                if kind == KIND_BACKSPACE:
                    timing = engine.next_keystroke(
                        char,
                        is_backspace=True,
                        role=event.role,
                        tag=event.tag,
                        run_index=run_index,
                        run_length=run_length,
                    )
                elif pass_word_context:
                    timing = engine.next_keystroke(
                        char,
                        is_backspace=False,
                        role=event.role,
                        tag=event.tag,
                        word_context=word_ctx,
                        word_pos=word_pos,
                    )
                else:
                    timing = engine.next_keystroke(
                        char,
                        is_backspace=False,
                        role=event.role,
                        tag=event.tag,
                    )
            else:
                timing = engine.next_keystroke(char)
            if not (
                math.isfinite(timing.iki_ms)
                and math.isfinite(timing.dwell_ms)
                and math.isfinite(timing.prev_overlap_ms)
            ):
                raise ValueError("timing engine produced non-finite interval or dwell")
            if (
                timing.iki_ms < 0.0
                or timing.dwell_ms < 0.0
                or timing.prev_overlap_ms < 0.0
            ):
                raise ValueError(
                    "timing engine produced negative interval, dwell, or overlap"
                )

            followed_silence = pending_delay_ms > 0.0
            if last_keydown is None:
                keydown = _round_ms(pending_delay_ms)
                iki = 0.0
            elif resuming_after_gap:
                # Resuming after a session gap starts directly after the gap ends.
                keydown = _round_ms(last_release_ms + pending_delay_ms)
                iki = _round_ms(max(0.0, keydown - last_keydown))
            else:
                motor_step = _round_ms(timing.iki_ms)
                raw_keydown = _round_ms(last_keydown + motor_step)
                if followed_silence:
                    # A pause is a minimum idle interval after all releases.
                    # Motor preparation can occur during it. The slower clock
                    # determines the press (never shorten a required reach).
                    keydown = _round_ms(
                        max(raw_keydown, last_release_ms + pending_delay_ms)
                    )
                else:
                    keydown = raw_keydown
                iki = _round_ms(max(motor_step, keydown - last_keydown))
            pending_delay_ms = 0.0

            if (
                timing.prev_overlap_ms > 0.0
                and not followed_silence
                and timeline.events
            ):
                previous = timeline.events[-1]
                extended = _round_ms(keydown + timing.prev_overlap_ms)
                if extended > previous.keyup_ms:
                    previous.keyup_ms = extended
                    previous.dwell_ms = _round_ms(
                        previous.keyup_ms - previous.keydown_ms
                    )
                    last_release_ms = max(last_release_ms, previous.keyup_ms)

            # One physical key (and one physical finger) cannot hold two
            # overlapping presses simultaneously.
            if kind == KIND_BACKSPACE:
                identity = ("backspace", "")
            else:
                pk = phys_cache.get(char)
                if pk is None:
                    pk = physical_key(char)
                    phys_cache[char] = pk
                identity = ("key", pk)
            held_by_key = {
                key: held for key, held in held_by_key.items()
                if held.keyup_ms > keydown
            }
            held_by_finger = {
                f: held for f, held in held_by_finger.items()
                if held.keyup_ms > keydown
            }

            clipped = []
            previous_same_key = held_by_key.get(identity)
            if previous_same_key is not None:
                clipped.append(previous_same_key)
            if kind == KIND_KEY and char == BACKSPACE:
                finger = 0
            elif finger_map is not None:
                finger = finger_map.get(char, 0)
            else:
                finger = finger_of(char) if finger_of is not None else 0
            if finger != 0:
                previous_same_finger = held_by_finger.get(finger)
                if previous_same_finger is not None and previous_same_finger not in clipped:
                    clipped.append(previous_same_finger)

            for held in clipped:
                held.keyup_ms = keydown
                held.dwell_ms = _round_ms(keydown - held.keydown_ms)

            dwell = _round_ms(timing.dwell_ms)
            keyup = _round_ms(keydown + dwell)
            flight = (
                _round_ms(keydown - timeline.events[-1].keyup_ms)
                if timeline.events
                else 0.0
            )
            key_event = KeyEvent(
                index=len(timeline.events),
                kind=kind,
                char=None if kind == KIND_BACKSPACE else char,
                keydown_ms=keydown,
                keyup_ms=keyup,
                dwell_ms=dwell,
                iki_ms=iki,
                motor_iki_ms=(
                    0.0
                    if last_keydown is None or resuming_after_gap
                    else _round_ms(timing.iki_ms)
                ),
                flight_ms=flight,
                role=event.role,
            )
            timeline.events.append(key_event)
            last_keydown = keydown
            held_by_key[identity] = key_event
            if finger != 0:
                held_by_finger[finger] = key_event
            last_release_ms = max(held.keyup_ms for held in held_by_key.values())
            resuming_after_gap = False

    # A nonadjacent repeat or same-finger press can shorten an earlier dwell
    # after its immediate successor was added. Derive flights from final releases.
    for previous, current in pairwise(timeline.events):
        current.flight_ms = _round_ms(current.keydown_ms - previous.keyup_ms)
    if polling_hz > 0.0:
        _quantize_timeline_hid(timeline, engine, polling_hz, interval_slots)
    return timeline


def lag1_autocorrelation(values: Sequence[float]) -> float:
    """Lag-1 autocorrelation of log(values). Returns 0.0 if undefined."""
    return lag1_autocorrelation_segments([values])


def lag1_autocorrelation_segments(segments: Sequence[Sequence[float]]) -> float:
    """Pooled within-segment lag-1 autocorrelation of log(values).

    Splitting across session boundaries prevents pairing the end of one session
    with the start of an independent session. Computes exact Pearson correlation
    over pooled valid `(seg[i], seg[i + 1])` pairs so short segments (length <= 1)
    do not bias the denominator downward.
    """
    xs: list[float] = []
    ys: list[float] = []
    for segment in segments:
        logs = [math.log(v) for v in segment if math.isfinite(v) and v > 0.0]
        if len(logs) >= 2:
            xs.extend(logs[:-1])
            ys.extend(logs[1:])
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


def summarize(text: str, timeline: Timeline, script: list[ScriptEvent]) -> dict:
    """Derive the statistics block from the finished timeline."""
    key_events = [e for e in timeline.events if e.kind == KIND_KEY]
    backspaces = [e for e in timeline.events if e.kind == KIND_BACKSPACE]

    # Split prose motor intervals into per-session runs (excluding session-gap
    # resumes and backspace bursts, whose rapid tapping / OS key-repeat regime
    # follows hardware cadence rather than the stationary prose AR(1) state).
    acf_segments: list[list[float]] = []
    current_segment: list[float] = []
    for prev, e in pairwise(timeline.events):
        if (
            e.kind == KIND_KEY
            and prev.kind == KIND_KEY
            and math.isfinite(e.motor_iki_ms)
            and e.motor_iki_ms > 0.0
        ):
            current_segment.append(e.motor_iki_ms)
        elif current_segment:
            acf_segments.append(current_segment)
            current_segment = []
    if current_segment:
        acf_segments.append(current_segment)

    motor = [
        e.motor_iki_ms
        for e in timeline.events[1:]
        if math.isfinite(e.motor_iki_ms) and e.motor_iki_ms > 0.0
    ]
    ikis = [
        e.iki_ms
        for e in timeline.events[1:]
        if math.isfinite(e.iki_ms) and e.iki_ms > 0.0
    ]
    # Measure dwell on character keystrokes (falling back to all events when a
    # synthetic timeline has only backspaces) so OS key-repeat Backspace ticks
    # do not distort human finger key-press duration statistics.
    dwell_source = key_events if key_events else timeline.events
    dwells = [e.dwell_ms for e in dwell_source if math.isfinite(e.dwell_ms)]

    sorted_ikis = sorted(ikis)
    sorted_motor = sorted(motor)
    sorted_dwells = sorted(dwells)

    total_ms = _round_ms(timeline.total_time_ms)
    session_gap_ms = _round_ms(timeline.session_gap_ms)
    active_ms = _round_ms(max(0.0, total_ms - session_gap_ms))
    chars = len(text)

    def wpm(elapsed_ms: float) -> float:
        if elapsed_ms <= 0.0:
            return 0.0
        return (chars / 5.0) / (elapsed_ms / 60_000.0)

    typo_events = sum(1 for e in timeline.events if e.role == ms.ROLE_TYPO)
    revision_deletes = sum(
        e.count for e in script
        if e.op == ms.OP_DELETE and e.role == ms.ROLE_REVISION_DELETE
    )
    correction_backspaces = sum(
        1 for e in backspaces if e.role == ms.ROLE_CORRECTION
    )

    # Contiguous backspace bursts in the finished keystroke stream.
    backspace_burst_lens: list[int] = []
    current_bs_run = 0
    for e in timeline.events:
        if e.kind == KIND_BACKSPACE:
            current_bs_run += 1
        elif current_bs_run:
            backspace_burst_lens.append(current_bs_run)
            current_bs_run = 0
    if current_bs_run:
        backspace_burst_lens.append(current_bs_run)

    # Pause interval telemetry (strictly excludes session_gap intervals).
    pause_intervals = [i for i in timeline.intervals if i.kind == "pause"]
    pause_durations = [
        i.duration_ms for i in pause_intervals if math.isfinite(i.duration_ms)
    ]
    sorted_pauses = sorted(pause_durations)
    total_pause_raw = math.fsum(pause_durations) if pause_durations else 0.0
    total_pause_ms = _round_ms(total_pause_raw)
    thinking_pauses = sum(
        1 for i in pause_intervals if i.role in (ms.ROLE_TEXT, ms.ROLE_REVIEW)
    )
    typo_pauses = sum(
        1
        for i in pause_intervals
        if i.role in (ms.ROLE_TYPO, ms.ROLE_CORRECTION)
    )
    revision_pauses = sum(
        1
        for i in pause_intervals
        if i.role in ("revision", ms.ROLE_REVISION_DELETE, ms.ROLE_REVISION_RETYPE)
    )
    long_pauses_2s = sum(
        1 for d in pause_durations if d >= BURST_PAUSE_THRESHOLD_MS
    )
    pause_time_ratio = (
        round(min(1.0, total_pause_raw / active_ms), 4) + 0.0
        if active_ms > 0.0
        else 0.0
    )

    # Fluency P/R-bursts: contiguous character production terminated by a
    # deletion (R-burst) or a pause >= 2000 ms / session gap (P-burst).
    burst_lengths: list[int] = []
    current_burst_chars = 0
    for e in timeline.events:
        if e.kind == KIND_BACKSPACE:
            if current_burst_chars:
                burst_lengths.append(current_burst_chars)
                current_burst_chars = 0
        else:
            if current_burst_chars and (
                e.iki_ms >= BURST_PAUSE_THRESHOLD_MS
                or (e.motor_iki_ms == 0.0 and e.iki_ms > 0.0)
            ):
                burst_lengths.append(current_burst_chars)
                current_burst_chars = 0
            current_burst_chars += 1
    if current_burst_chars:
        burst_lengths.append(current_burst_chars)

    rollover_keystrokes = sum(
        1 for e in timeline.events if _round_ms(e.flight_ms) < 0.0
    )
    n_events = len(timeline.events)
    rollover_rate = (
        round(rollover_keystrokes / (n_events - 1), 4) + 0.0
        if n_events >= 2
        else 0.0
    )

    return {
        "total_time_ms": total_ms,
        "active_time_ms": active_ms,
        "session_gap_ms": session_gap_ms,
        "wpm_active": round(wpm(active_ms), 3) + 0.0,
        "wpm_wall_clock": round(wpm(total_ms), 3) + 0.0,
        "keystrokes": n_events,
        "character_keystrokes": len(key_events),
        "backspaces": len(backspaces),
        "pauses": len(pause_intervals),
        "session_gaps": sum(
            1 for i in timeline.intervals if i.kind == "session_gap"
        ),
        "typo_keystrokes": typo_events,
        "revision_deleted_chars": revision_deletes,
        "deletion_ratio": round(
            len(backspaces) / len(key_events) if key_events else 0.0, 4
        ) + 0.0,
        "mean_iki_ms": _round_ms(math.fsum(ikis) / len(ikis)) if ikis else 0.0,
        "mean_motor_iki_ms": (
            _round_ms(math.fsum(motor) / len(motor)) if motor else 0.0
        ),
        "mean_dwell_ms": (
            _round_ms(math.fsum(dwells) / len(dwells)) if dwells else 0.0
        ),
        "lag1_autocorrelation": round(
            lag1_autocorrelation_segments(acf_segments), 4
        ) + 0.0,
        "rollover_keystrokes": rollover_keystrokes,
        "rollover_rate": rollover_rate,
        "median_iki_ms": _round_ms(_quantile(sorted_ikis, 0.5)),
        "p90_iki_ms": _round_ms(_quantile(sorted_ikis, 0.9)),
        "p95_iki_ms": _round_ms(_quantile(sorted_ikis, 0.95)),
        "std_iki_ms": _round_ms(_std(ikis)),
        "median_motor_iki_ms": _round_ms(_quantile(sorted_motor, 0.5)),
        "p90_motor_iki_ms": _round_ms(_quantile(sorted_motor, 0.9)),
        "p95_motor_iki_ms": _round_ms(_quantile(sorted_motor, 0.95)),
        "median_dwell_ms": _round_ms(_quantile(sorted_dwells, 0.5)),
        "std_dwell_ms": _round_ms(_std(dwells)),
        "backspace_bursts": len(backspace_burst_lens),
        "mean_backspace_burst_len": (
            round(
                sum(backspace_burst_lens) / len(backspace_burst_lens), 3
            ) + 0.0
            if backspace_burst_lens
            else 0.0
        ),
        "max_backspace_burst_len": max(backspace_burst_lens, default=0),
        "correction_backspaces": correction_backspaces,
        "total_pause_ms": total_pause_ms,
        "mean_pause_ms": (
            _round_ms(total_pause_raw / len(pause_durations))
            if pause_durations
            else 0.0
        ),
        "median_pause_ms": _round_ms(_quantile(sorted_pauses, 0.5)),
        "p90_pause_ms": _round_ms(_quantile(sorted_pauses, 0.9)),
        "thinking_pauses": thinking_pauses,
        "typo_pauses": typo_pauses,
        "revision_pauses": revision_pauses,
        "long_pauses_2s": long_pauses_2s,
        "pause_time_ratio": pause_time_ratio,
        "burst_count": len(burst_lengths),
        "mean_burst_chars": (
            round(sum(burst_lengths) / len(burst_lengths), 3) + 0.0
            if burst_lengths
            else 0.0
        ),
    }


def generate(
    text: str,
    profile: str = "average",
    seed: Optional[int] = None,
    typo_rate: float = ms.TYPO_RATE,
    r_burst_probability: float = ms.R_BURST_PROBABILITY,
    session_chars: Optional[int] = None,
    target_autocorrelation: Optional[float] = None,
    structural_revision_rate: float = ms.STRUCTURAL_REVISION_RATE,
    fatigue_rate: float = te.FATIGUE_RATE,
    warmup_strength: float = te.WARMUP_STRENGTH,
    familiarity_boost: float = te.FAMILIARITY_BOOST,
    typo_model: str = ms.TYPO_MODEL_DEFAULT,
    polling_hz: float = 0.0,
    composition: str = ms.COMPOSITION_DEFAULT,
) -> dict:
    """Generate the full synthetic record for `text`."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")

    polling_hz = validate_polling_hz(polling_hz)
    seed = validate_seed(seed)
    if seed is None:
        seed = secrets.randbelow(2**32)

    scripter = MacroScripter(
        seed=seed,
        typo_rate=typo_rate,
        r_burst_probability=r_burst_probability,
        structural_revision_rate=structural_revision_rate,
        session_chars=session_chars,
        typo_model=typo_model,
        profile=profile,
        composition=composition,
    )
    engine_kwargs = {
        "profile": profile,
        "seed": seed,
        "fatigue_rate": fatigue_rate,
        "warmup_strength": warmup_strength,
        "familiarity_boost": familiarity_boost,
    }
    if target_autocorrelation is not None:
        engine_kwargs["target_autocorrelation"] = target_autocorrelation
    engine = TimingEngine(**engine_kwargs)

    script = scripter.generate_script(text)

    replayed = ms.replay(script)
    if replayed != text:
        raise ValueError(
            "macro script does not reproduce the target text "
            f"({len(replayed)} chars produced vs {len(text)} expected)"
        )

    timeline = build_timeline(script, engine, polling_hz=polling_hz)

    produced = reconstruct(timeline.events)
    if produced != text:
        raise ValueError(
            "keystroke timeline does not reproduce the target text "
            f"({len(produced)} chars produced vs {len(text)} expected)"
        )

    raw_error_kinds = getattr(scripter, "error_kinds", {})
    error_kinds = {str(k): int(v) for k, v in raw_error_kinds.items()}

    metadata: dict[str, object] = {
        "profile": profile,
        "seed": seed,
        "typo_rate": scripter.typo_rate,
        "typo_model": typo_model,
        "r_burst_probability": scripter.r_burst_probability,
        "structural_revision_rate": scripter.structural_revision_rate,
        "session_chars": session_chars,
        "target_autocorrelation": engine.target_autocorrelation,
        "fatigue_rate": engine.fatigue_rate,
        "warmup_strength": engine.warmup_strength,
        "familiarity_boost": engine.familiarity_boost,
        "input_chars": len(text),
        "input_words": len(text.split()),
    }
    if polling_hz > 0.0:
        metadata["polling_hz"] = polling_hz
    if composition != ms.COMPOSITION_DEFAULT:
        metadata["composition"] = composition

    return {
        "metadata": metadata,
        "statistics": summarize(text, timeline, script),
        "error_kinds": error_kinds,
        "macro_script": [e.to_dict() for e in script],
        "keystrokes": [e.to_dict() for e in timeline.events],
        "intervals": [i.to_dict() for i in timeline.intervals],
        "target_text": text,
    }
