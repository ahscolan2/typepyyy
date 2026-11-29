"""
Project Typepyyy - Pipeline

Joins the macro script (what happens) to the timing engine (when it happens)
on a single monotonic clock, and derives the output record.

Here there is one event list, one clock, and one invariant:

    reconstruct(build_timeline(...).events) == target_text
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
import math
import secrets
from typing import Optional

from typepyyy import macro_scripter as ms
from typepyyy import timing_engine as te
from typepyyy.emit_common import physical_key
from typepyyy.macro_scripter import MacroScripter, ScriptEvent
from typepyyy.timing_engine import BACKSPACE, TimingEngine, validate_seed

KIND_KEY = "key"
KIND_BACKSPACE = "backspace"


def _round_ms(value: float) -> float:
    """Round a millisecond figure to 3 decimals and normalize -0.0 to 0.0."""
    return round(value, 3) + 0.0


@dataclass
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


@dataclass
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


@dataclass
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
        return sum(i.duration_ms for i in self.intervals if i.kind == "session_gap")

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
    script: list[ScriptEvent], engine: TimingEngine
) -> Timeline:
    """Place keys and silences on one clock, including leading/trailing waits."""
    engine.calibrate(script_key_sequence(script))
    timeline = Timeline()
    last_keydown: Optional[float] = None
    last_release_ms = 0.0
    pending_delay_ms = 0.0
    resuming_after_gap = False
    held_by_key: dict[tuple[str, str], KeyEvent] = {}
    held_by_finger: dict[int, KeyEvent] = {}
    finger_of = getattr(engine, "_finger", None)

    for event in script:
        if event.op in (ms.OP_PAUSE, ms.OP_SESSION_GAP):
            if event.duration_ms > 0.0:
                start_ms = _round_ms(last_release_ms + pending_delay_ms)
                duration_ms = _round_ms(event.duration_ms)
                timeline.intervals.append(
                    Interval(
                        kind="pause" if event.op == ms.OP_PAUSE else "session_gap",
                        start_ms=start_ms,
                        duration_ms=duration_ms,
                        role=event.role,
                    )
                )
                pending_delay_ms = _round_ms(pending_delay_ms + duration_ms)
                # Both pauses and session gaps break physical digraph continuity.
                engine.reset_context()
                if event.op == ms.OP_SESSION_GAP:
                    engine.reset_speed()
                    resuming_after_gap = True
            continue

        if event.op == ms.OP_TYPE:
            actions = [(event.char, KIND_KEY)]
        else:  # DELETE; script_key_sequence has validated every operation.
            actions = [(BACKSPACE, KIND_BACKSPACE)] * event.count

        for char, kind in actions:
            timing = engine.next_keystroke(char)
            if not (
                math.isfinite(timing.iki_ms)
                and math.isfinite(timing.dwell_ms)
                and math.isfinite(timing.prev_overlap_ms)
            ):
                raise ValueError("timing engine produced non-finite interval or dwell")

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
                    keydown = _round_ms(
                        max(raw_keydown, last_release_ms) + pending_delay_ms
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
            identity = (
                ("backspace", "")
                if kind == KIND_BACKSPACE
                else ("key", physical_key(char))
            )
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
            finger = finger_of(char) if callable(finger_of) else 0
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
    return timeline


def lag1_autocorrelation(values: Sequence[float]) -> float:
    """Lag-1 autocorrelation of log(values). Returns 0.0 if undefined."""
    return lag1_autocorrelation_segments([values])


def lag1_autocorrelation_segments(segments: Sequence[Sequence[float]]) -> float:
    """Pooled within-segment lag-1 autocorrelation of log(values).

    Splitting across session boundaries prevents pairing the end of one session
    with the start of an independent session.
    """
    log_segments = [
        [math.log(v) for v in segment if math.isfinite(v) and v > 0.0]
        for segment in segments
    ]
    all_values = [x for seg in log_segments for x in seg]
    if len(all_values) < 3:
        return 0.0
    if min(all_values) == max(all_values):
        return 0.0
    mean = math.fsum(all_values) / len(all_values)
    denominator = math.fsum((x - mean) ** 2 for x in all_values)
    if denominator <= 0.0:
        return 0.0
    numerator = math.fsum(
        (seg[i] - mean) * (seg[i + 1] - mean)
        for seg in log_segments
        for i in range(len(seg) - 1)
    )
    return numerator / denominator


def summarize(text: str, timeline: Timeline, script: list[ScriptEvent]) -> dict:
    """Derive the statistics block from the finished timeline."""
    key_events = [e for e in timeline.events if e.kind == KIND_KEY]
    backspaces = [e for e in timeline.events if e.kind == KIND_BACKSPACE]

    # Split motor intervals into per-session runs at motor_iki_ms == 0.0
    # boundaries so autocorrelation never pairs across independent sessions.
    motor_segments: list[list[float]] = []
    current_segment: list[float] = []
    for e in timeline.events[1:]:
        if math.isfinite(e.motor_iki_ms) and e.motor_iki_ms > 0.0:
            current_segment.append(e.motor_iki_ms)
        elif current_segment:
            motor_segments.append(current_segment)
            current_segment = []
    if current_segment:
        motor_segments.append(current_segment)

    motor = [v for seg in motor_segments for v in seg]
    ikis = [
        e.iki_ms
        for e in timeline.events[1:]
        if math.isfinite(e.iki_ms) and e.iki_ms > 0.0
    ]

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

    return {
        "total_time_ms": total_ms,
        "active_time_ms": active_ms,
        "session_gap_ms": session_gap_ms,
        "wpm_active": round(wpm(active_ms), 3),
        "wpm_wall_clock": round(wpm(total_ms), 3),
        "keystrokes": len(timeline.events),
        "character_keystrokes": len(key_events),
        "backspaces": len(backspaces),
        "pauses": sum(1 for i in timeline.intervals if i.kind == "pause"),
        "session_gaps": sum(1 for i in timeline.intervals if i.kind == "session_gap"),
        "typo_keystrokes": typo_events,
        "revision_deleted_chars": revision_deletes,
        "deletion_ratio": round(
            len(backspaces) / len(key_events) if key_events else 0.0, 4
        ),
        "mean_iki_ms": _round_ms(sum(ikis) / len(ikis)) if ikis else 0.0,
        "mean_motor_iki_ms": _round_ms(sum(motor) / len(motor)) if motor else 0.0,
        "mean_dwell_ms": _round_ms(
            sum(e.dwell_ms for e in timeline.events) / len(timeline.events)
        ) if timeline.events else 0.0,
        "lag1_autocorrelation": round(
            lag1_autocorrelation_segments(motor_segments), 4
        ),
        "rollover_keystrokes": sum(
            1 for e in timeline.events if _round_ms(e.flight_ms) < 0.0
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
) -> dict:
    """Generate the full synthetic record for `text`."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")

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

    timeline = build_timeline(script, engine)

    produced = reconstruct(timeline.events)
    if produced != text:
        raise ValueError(
            "keystroke timeline does not reproduce the target text "
            f"({len(produced)} chars produced vs {len(text)} expected)"
        )

    return {
        "metadata": {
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
        },
        "statistics": summarize(text, timeline, script),
        "macro_script": [e.to_dict() for e in script],
        "keystrokes": [e.to_dict() for e in timeline.events],
        "intervals": [i.to_dict() for i in timeline.intervals],
        "target_text": text,
    }
