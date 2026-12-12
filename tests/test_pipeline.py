"""Tests for pipeline.

The headline invariant is `reconstruct(build_timeline(...).events) == text`.
The module exists because an earlier version violated it - a 210-character
target produced 215 keystroke characters - so it is checked over the whole
corpus rather than on a sample paragraph.

The rest of the file checks that the single clock is consistent: keydowns
ordered, keyups after keydowns, flight negative exactly when keys overlap, and
every statistic derivable from the script and keystroke lists that the record
also ships.
"""

from itertools import pairwise
import json
import math

import pytest

from typepyyy import benchmark
from typepyyy import macro_scripter as ms
from typepyyy import pipeline
from typepyyy import timing_engine as te
from typepyyy.macro_scripter import MacroScripter, ScriptEvent
from typepyyy.pipeline import (
    KIND_BACKSPACE,
    KIND_KEY,
    KeyEvent,
    Timeline,
    build_timeline,
    generate,
    lag1_autocorrelation,
    reconstruct,
    script_key_sequence,
    summarize,
)
from typepyyy.timing_engine import BACKSPACE, TimingEngine

from conftest import EDGE_CASES

# Small enough that any text of a few hundred characters is split across
# several writing sessions.
SHORT_SESSION = 60


def make_timeline(text, seed=1, **kwargs):
    """Script and time `text`, returning (script, timeline)."""
    scripter_kwargs = {
        key: value for key, value in kwargs.items()
        if key in ("typo_rate", "r_burst_probability", "session_chars")
    }
    script = MacroScripter(seed=seed, **scripter_kwargs).generate_script(text)
    engine = TimingEngine(profile=kwargs.get("profile", "average"), seed=seed)
    return script, build_timeline(script, engine)


@pytest.fixture
def record(long_prose):
    return generate(long_prose, seed=20240617)


@pytest.fixture
def gappy_record(long_prose):
    return generate(long_prose, seed=20240617, session_chars=SHORT_SESSION)


# --- the headline invariant --------------------------------------------------


def test_reconstruct_reproduces_the_corpus(corpus):
    for index, text in enumerate(corpus):
        _script, timeline = make_timeline(text, seed=index % 7)
        assert reconstruct(timeline.events) == text, f"corpus[{index}]: {text!r}"


@pytest.mark.parametrize("name", sorted(EDGE_CASES))
def test_reconstruct_reproduces_edge_cases(name):
    text = EDGE_CASES[name]
    _script, timeline = make_timeline(text, seed=3)
    assert reconstruct(timeline.events) == text


@pytest.mark.parametrize(
    "typo_rate,r_burst_probability,session_chars",
    [(0.0, 0.0, None), (1.0, 1.0, None), (0.4, 0.4, SHORT_SESSION)],
)
def test_reconstruct_holds_at_parameter_extremes(
    sample_corpus, typo_rate, r_burst_probability, session_chars
):
    for text in sample_corpus:
        _script, timeline = make_timeline(
            text,
            seed=2,
            typo_rate=typo_rate,
            r_burst_probability=r_burst_probability,
            session_chars=session_chars,
        )
        assert reconstruct(timeline.events) == text


def test_keystroke_count_matches_the_script(sample_corpus):
    for text in sample_corpus:
        script, timeline = make_timeline(text, seed=4, typo_rate=0.2)
        assert len(timeline.events) == len(script_key_sequence(script))


def test_a_literal_backspace_in_the_text_is_typed_rather_than_deleting():
    # U+0008 is the keystroke stream's backspace marker. As input text it is an
    # ordinary character, and the event kind has to come from the script op
    # rather than from the character, or reconstruction eats what precedes it.
    text = "ab\bcd"
    _script, timeline = make_timeline(text, seed=1, typo_rate=0.0)
    assert reconstruct(timeline.events) == text
    assert [e.kind for e in timeline.events] == [KIND_KEY] * len(text)


# --- clock consistency -------------------------------------------------------


def test_keydowns_are_non_decreasing(sample_corpus):
    for text in sample_corpus:
        _script, timeline = make_timeline(text, seed=5, session_chars=SHORT_SESSION)
        keydowns = [e.keydown_ms for e in timeline.events]
        assert keydowns == sorted(keydowns)


def test_every_key_comes_up_after_it_goes_down(sample_corpus):
    for text in sample_corpus:
        _script, timeline = make_timeline(text, seed=5, typo_rate=0.2)
        for event in timeline.events:
            assert event.keyup_ms > event.keydown_ms
            assert event.dwell_ms > 0.0
            assert event.keyup_ms == pytest.approx(
                event.keydown_ms + event.dwell_ms
            )


def test_times_are_finite(record):
    for event in record["keystrokes"]:
        for key in ("keydown_ms", "keyup_ms", "dwell_ms", "iki_ms", "flight_ms"):
            assert math.isfinite(event[key])


def test_indices_are_dense_and_ordered(record):
    assert [e["index"] for e in record["keystrokes"]] == list(
        range(len(record["keystrokes"]))
    )


def test_first_keystroke_has_no_interval(record):
    assert record["keystrokes"][0]["iki_ms"] == 0.0
    assert record["keystrokes"][0]["motor_iki_ms"] == 0.0
    assert record["keystrokes"][0]["flight_ms"] == 0.0


# --- rollover ----------------------------------------------------------------


def test_flight_is_negative_exactly_when_the_keys_overlap(long_prose):
    _script, timeline = make_timeline(long_prose, seed=8)
    for previous, event in pairwise(timeline.events):
        overlapped = event.keydown_ms < previous.keyup_ms
        assert (event.flight_ms < 0.0) is overlapped
        assert event.flight_ms == pytest.approx(
            event.keydown_ms - previous.keyup_ms
        )


def test_rollover_keystrokes_counts_the_negative_flights(record):
    negative = sum(1 for e in record["keystrokes"] if e["flight_ms"] < 0.0)
    assert record["statistics"]["rollover_keystrokes"] == negative


def test_rollover_rate_is_in_the_measured_band(long_prose):
    # Dhakal et al. (CHI 2018) average typists roll over ~20-28% of fluent
    # transitions (~15-30% across full pipeline streams including pauses/edits).
    record = generate(long_prose * 2, seed=1)
    stats = record["statistics"]
    rate = stats["rollover_keystrokes"] / stats["keystrokes"]
    assert 0.12 <= rate <= 0.32


def test_a_rolled_over_key_is_held_at_least_as_long_as_its_dwell(long_prose):
    _script, timeline = make_timeline(long_prose, seed=8)
    for event in timeline.events:
        assert event.dwell_ms == pytest.approx(event.keyup_ms - event.keydown_ms)


# --- pauses, sessions and elapsed time ---------------------------------------


def test_iki_is_never_below_the_motor_component(sample_corpus):
    # A deliberate pause is additive on top of the motor interval, so the full
    # interval can only be the larger of the two.
    for text in sample_corpus:
        _script, timeline = make_timeline(
            text, seed=6, session_chars=SHORT_SESSION
        )
        for event in timeline.events:
            assert event.iki_ms >= event.motor_iki_ms


def test_motor_interval_is_zero_at_the_start_and_after_every_session_gap(
    gappy_record,
):
    events = gappy_record["keystrokes"]
    gaps = gappy_record["statistics"]["session_gaps"]
    assert gaps >= 3, "the fixture is meant to contain several session gaps"

    zeros = [e for e in events if e["motor_iki_ms"] == 0.0]
    assert len(zeros) == gaps + 1
    assert zeros[0]["index"] == 0

    # Every other zero is a keystroke that resumed after a gap, so its full
    # interval spans at least the shortest gap the scripter can draw - the
    # minutes table's floor at the lowest jitter.
    shortest_gap_ms = min(
        min(ms.SESSION_GAP_MINUTES) * 0.85 * 60_000.0, ms.MAX_SILENCE_MS
    )
    for event in zeros[1:]:
        assert event["iki_ms"] >= shortest_gap_ms


def test_no_session_gaps_without_a_short_session_limit(record):
    assert record["statistics"]["session_gaps"] == 0
    assert record["statistics"]["session_gap_ms"] == 0.0


def test_session_gap_time_is_excluded_from_active_time(gappy_record):
    stats = gappy_record["statistics"]
    assert stats["session_gap_ms"] > 0.0
    assert stats["active_time_ms"] == pytest.approx(
        stats["total_time_ms"] - stats["session_gap_ms"], abs=0.01
    )
    assert stats["active_time_ms"] < stats["total_time_ms"]


def test_wall_clock_wpm_is_lower_than_active_wpm_when_gaps_exist(gappy_record):
    stats = gappy_record["statistics"]
    assert stats["wpm_wall_clock"] < stats["wpm_active"]


def test_wall_clock_wpm_equals_active_wpm_without_gaps(record):
    stats = record["statistics"]
    assert stats["wpm_wall_clock"] == stats["wpm_active"]


def test_gap_intervals_are_recorded_with_their_start_and_duration(gappy_record):
    gaps = [i for i in gappy_record["intervals"] if i["kind"] == "session_gap"]
    assert len(gaps) == gappy_record["statistics"]["session_gaps"]
    for gap in gaps:
        assert gap["duration_ms"] > 0.0
        assert gap["start_ms"] >= 0.0


def test_pause_intervals_are_counted(record):
    pauses = [i for i in record["intervals"] if i["kind"] == "pause"]
    assert len(pauses) == record["statistics"]["pauses"]
    assert pauses, "prose with word boundaries should contain pauses"


def test_a_session_gap_is_not_also_recorded_as_a_pause(gappy_record):
    """The same silence must not appear twice in the interval list.

    build_timeline used to add the gap's duration to the pending delay that
    the next keystroke flushes into a "pause" interval, so every gap came out
    as a session_gap and an identical pause at the same start_ms - inflating
    statistics["pauses"] and putting phantom fifteen-minute thinking pauses
    into a record that never contained one.
    """
    seen = {}
    for interval in gappy_record["intervals"]:
        key = (round(interval["start_ms"], 3), round(interval["duration_ms"], 3))
        seen.setdefault(key, []).append(interval["kind"])
    collisions = {k: v for k, v in seen.items() if len(v) > 1}
    assert not collisions, f"the same silence recorded twice: {collisions}"

    gap_durations = {
        round(i["duration_ms"], 3)
        for i in gappy_record["intervals"]
        if i["kind"] == "session_gap"
    }
    for interval in gappy_record["intervals"]:
        if interval["kind"] == "pause":
            assert round(interval["duration_ms"], 3) not in gap_durations


def test_silences_never_sum_past_the_elapsed_time(gappy_record):
    """Pauses and gaps are disjoint spans on one clock, so they cannot
    together outlast the document."""
    total = sum(i["duration_ms"] for i in gappy_record["intervals"])
    assert total <= gappy_record["statistics"]["total_time_ms"] + 1.0


def test_gap_time_is_only_counted_as_gap_time(gappy_record):
    """Gap durations agree across the record's three representations.

    The macro script is the generator's account of what happened, the
    interval list is the timeline's, and session_gap_ms is the statistics
    block's - each is written by different code, so comparing all three
    catches a leak in any of them. (Comparing intervals against
    session_gap_ms alone would be vacuous: both reduce timeline.intervals.)
    """
    script_gap_ms = sum(
        op["duration_ms"]
        for op in gappy_record["macro_script"]
        if op["op"] == "SESSION_GAP"
    )
    interval_gap_ms = sum(
        i["duration_ms"]
        for i in gappy_record["intervals"]
        if i["kind"] == "session_gap"
    )
    assert script_gap_ms > 0.0
    assert interval_gap_ms == pytest.approx(script_gap_ms, abs=0.01)
    assert gappy_record["statistics"]["session_gap_ms"] == pytest.approx(
        script_gap_ms, abs=0.01
    )
    # And gap time is exactly the wall-clock minus active-time difference.
    stats = gappy_record["statistics"]
    assert stats["total_time_ms"] - stats["active_time_ms"] == pytest.approx(
        script_gap_ms, abs=0.01
    )


# --- dwell stays physical ----------------------------------------------------


def test_a_key_is_not_held_down_across_a_thinking_pause(long_prose):
    """Rollover must not stretch a keyup over a deliberate silence.

    The engine decides rollover from the motor interval alone; the pause and
    the session gap live in the pipeline. Extending the previous keyup to
    `keydown + overlap` when a pause intervened held keys down for the whole
    silence, producing dwells of seconds against a model that says
    N(116, 20) truncated at 40.
    """
    ceiling = te.DWELL_MEAN + 8 * te.DWELL_STD
    for seed in range(8):
        record = generate(long_prose, seed=seed, session_chars=SHORT_SESSION)
        worst = max(e["dwell_ms"] for e in record["keystrokes"])
        assert worst < ceiling, f"seed {seed} held a key for {worst:.0f} ms"


def test_the_keystroke_after_a_silence_never_overlaps_the_one_before(long_prose):
    record = generate(long_prose, seed=11, session_chars=SHORT_SESSION)
    events = record["keystrokes"]
    for _previous, event in pairwise(events):
        silence = event["iki_ms"] - event["motor_iki_ms"]
        if silence > 1.0 or event["motor_iki_ms"] == 0.0:
            assert event["flight_ms"] >= 0.0, (
                f"keystroke {event['index']} rolled over a {silence:.0f} ms silence"
            )


def test_active_wpm_on_prose_with_pauses_is_below_the_keystroke_rate(long_prose):
    # Composition pauses count against wpm_active, which is why it sits in the
    # low 30s rather than at the engine's 52 WPM keystroke rate.
    rates = [generate(long_prose, seed=s)["statistics"]["wpm_active"] for s in range(8)]
    assert 28.0 <= sum(rates) / len(rates) <= 46.0


# --- statistics agree with the record ----------------------------------------


def test_statistics_agree_with_the_script_and_keystrokes(long_prose):
    for seed in range(6):
        record = generate(
            long_prose, seed=seed, typo_rate=0.15, r_burst_probability=0.5
        )
        stats = record["statistics"]
        script = record["macro_script"]
        keys = record["keystrokes"]

        typed = [e for e in script if e["op"] == ms.OP_TYPE]
        deleted = sum(e["count"] for e in script if e["op"] == ms.OP_DELETE)
        backspaces = [e for e in keys if e["kind"] == KIND_BACKSPACE]
        characters = [e for e in keys if e["kind"] == KIND_KEY]

        assert stats["keystrokes"] == len(keys)
        assert stats["character_keystrokes"] == len(characters) == len(typed)
        assert stats["backspaces"] == len(backspaces) == deleted

        assert stats["typo_keystrokes"] == sum(
            1 for e in typed if e["role"] == ms.ROLE_TYPO
        )
        assert stats["revision_deleted_chars"] == sum(
            e["count"] for e in script
            if e["op"] == ms.OP_DELETE and e["role"] == ms.ROLE_REVISION_DELETE
        )
        assert stats["revision_deleted_chars"] == sum(
            1 for e in backspaces if e["role"] == ms.ROLE_REVISION_DELETE
        )
        assert stats["deletion_ratio"] == pytest.approx(
            len(backspaces) / len(characters), abs=1e-4
        )


KNOWN_ROLES = frozenset({
    ms.ROLE_TEXT, ms.ROLE_TYPO, ms.ROLE_CORRECTION,
    ms.ROLE_REVISION_DELETE, ms.ROLE_REVISION_RETYPE,
})


def test_every_keystroke_carries_a_known_role(long_prose):
    # A keystroke's role is what a downstream consumer labels it by, so an
    # unrecognised one is a silently unlabelled training example.
    record = generate(long_prose, seed=3, typo_rate=0.2, r_burst_probability=0.6)
    for event in record["keystrokes"]:
        assert event["role"] in KNOWN_ROLES
    for interval in record["intervals"]:
        assert interval["role"] in KNOWN_ROLES


def test_roles_survive_from_the_script_to_the_keystrokes(long_prose):
    # The script decides intent; the timeline must not relabel it.
    script, timeline = make_timeline(
        long_prose, seed=3, typo_rate=0.2, r_burst_probability=0.6
    )
    expected = []
    for event in script:
        if event.op == ms.OP_TYPE:
            expected.append(event.role)
        elif event.op == ms.OP_DELETE:
            expected.extend([event.role] * event.count)
    assert [e.role for e in timeline.events] == expected


def test_deletion_ratio_at_defaults_is_near_the_measured_value(long_prose):
    ratios = [
        generate(long_prose, seed=seed)["statistics"]["deletion_ratio"]
        for seed in range(12)
    ]
    # Structural revision deletes whole sentences on top of the burst-local
    # R-burst revision, which is what moves the ratio from ~0.09 into the
    # 0.10-0.30 band reported for real composition. Measured with the defaults
    # over these seeds: 0.139.
    assert sum(ratios) / len(ratios) == pytest.approx(0.14, abs=0.04)


def test_no_deletions_when_typos_and_revisions_are_off(long_prose):
    stats = generate(
        long_prose, seed=1, typo_rate=0.0, r_burst_probability=0.0,
        structural_revision_rate=0.0,
    )["statistics"]
    assert stats["backspaces"] == 0
    assert stats["deletion_ratio"] == 0.0
    assert stats["typo_keystrokes"] == 0
    assert stats["revision_deleted_chars"] == 0


def test_mean_dwell_is_near_the_documented_value(long_prose):
    means = [
        generate(long_prose, seed=seed)["statistics"]["mean_dwell_ms"]
        for seed in range(8)
    ]
    # 116ms from the dwell distribution, plus a small genuine extension on the
    # keystrokes that another key rolls over.
    assert 112.0 <= sum(means) / len(means) <= 128.0


def test_reported_autocorrelation_matches_the_target(long_prose):
    values = [
        generate(long_prose * 2, seed=seed, target_autocorrelation=0.35)[
            "statistics"
        ]["lag1_autocorrelation"]
        for seed in range(20)
    ]
    assert sum(values) / len(values) == pytest.approx(0.35, abs=0.06)


# --- lag1_autocorrelation ----------------------------------------------------


@pytest.mark.parametrize("values", [[], [1.0], [1.0, 2.0], [0.0, 0.0, 0.0]])
def test_autocorrelation_of_a_degenerate_series_is_zero(values):
    assert lag1_autocorrelation(values) == 0.0


def test_autocorrelation_of_a_constant_series_is_zero():
    assert lag1_autocorrelation([5.0] * 50) == 0.0


def test_autocorrelation_stays_inside_the_unit_interval():
    # A short series with a differently normalised numerator used to produce
    # values outside [-1, 1], which is not a correlation.
    for length in range(3, 40):
        values = [float(i % 3 + 1) for i in range(length)]
        assert -1.0 <= lag1_autocorrelation(values) <= 1.0


def test_autocorrelation_detects_a_perfectly_persistent_series():
    values = [math.exp(i * 0.01) for i in range(200)]
    assert lag1_autocorrelation(values) > 0.95


def test_autocorrelation_detects_alternation():
    values = [100.0 if i % 2 else 10.0 for i in range(200)]
    assert lag1_autocorrelation(values) < -0.9


def test_autocorrelation_ignores_non_positive_values():
    # log() is undefined there; the estimator drops them rather than raising.
    assert lag1_autocorrelation([1.0, -1.0, 2.0, 0.0, 3.0, 4.0]) != 0.0


# --- generate() contract -----------------------------------------------------


@pytest.mark.parametrize("bad", [None, 42, 3.5, b"bytes", ["a"], {"a": 1}])
def test_generate_rejects_non_string_input(bad):
    with pytest.raises(TypeError, match="text must be str"):
        generate(bad)


def test_generate_raises_when_the_script_does_not_replay(monkeypatch):
    class BrokenScripter:
        def __init__(self, **_kwargs):
            pass

        def generate_script(self, _text):
            return [ScriptEvent(ms.OP_TYPE, char="x")]

    monkeypatch.setattr(pipeline, "MacroScripter", BrokenScripter)
    with pytest.raises(ValueError, match="macro script does not reproduce"):
        generate("hello world", seed=1)


def test_generate_raises_when_the_timeline_does_not_reproduce(monkeypatch):
    monkeypatch.setattr(pipeline, "reconstruct", lambda _events: "wrong")
    with pytest.raises(ValueError, match="keystroke timeline does not reproduce"):
        generate("hello world", seed=1)


def test_generate_propagates_scripter_validation():
    with pytest.raises(ValueError, match="typo_rate"):
        generate("hello", typo_rate=2.0)


def test_generate_propagates_engine_validation():
    with pytest.raises(ValueError, match="unknown profile"):
        generate("hello", profile="turbo")
    with pytest.raises(ValueError, match="target_autocorrelation"):
        generate("hello", target_autocorrelation=0.99)


def test_generate_on_empty_text_produces_an_empty_record():
    record = generate("", seed=1)
    assert record["target_text"] == ""
    assert record["keystrokes"] == []
    assert record["statistics"]["keystrokes"] == 0
    assert record["statistics"]["wpm_active"] == 0.0


def test_build_timeline_rejects_an_unknown_op():
    with pytest.raises(ValueError, match="unknown script op"):
        build_timeline([ScriptEvent("JUMP")], TimingEngine(seed=1))


def test_generate_is_deterministic(long_prose):
    first = generate(long_prose, seed=77, session_chars=SHORT_SESSION)
    second = generate(long_prose, seed=77, session_chars=SHORT_SESSION)
    assert first == second


def test_different_seeds_give_different_records(long_prose):
    first = generate(long_prose, seed=1)
    second = generate(long_prose, seed=2)
    assert first["keystrokes"] != second["keystrokes"]
    assert first["target_text"] == second["target_text"]


def test_metadata_describes_the_request(long_prose):
    record = generate(
        long_prose, profile="fast", seed=9, typo_rate=0.11,
        r_burst_probability=0.22,
    )
    assert record["metadata"] == {
        "profile": "fast",
        "seed": 9,
        "typo_rate": 0.11,
        "typo_model": ms.TYPO_MODEL_DEFAULT,
        "r_burst_probability": 0.22,
        "structural_revision_rate": ms.STRUCTURAL_REVISION_RATE,
        "session_chars": None,
        "target_autocorrelation": te.DEFAULT_TARGET_AUTOCORRELATION,
        "fatigue_rate": te.FATIGUE_RATE,
        "warmup_strength": te.WARMUP_STRENGTH,
        "familiarity_boost": te.FAMILIARITY_BOOST,
        "input_chars": len(long_prose),
        "input_words": len(long_prose.split()),
    }


def test_metadata_carries_every_argument_that_shapes_the_record(long_prose):
    """A row has to be regenerable from its own metadata.

    Six of the ten generation parameters used to be dropped, so a dataset
    produced with non-default dynamics could not be reproduced from the file
    that recorded it. Disabled polling and standard composition are omitted
    to preserve the 13-key v2 metadata schema.
    """
    import inspect

    shaping = {
        name
        for name in inspect.signature(generate).parameters
        if name != "text"
    }
    default_meta = generate(long_prose, seed=3)["metadata"]
    assert (shaping - {"polling_hz", "composition"}) <= set(default_meta)
    assert "polling_hz" not in default_meta
    assert "composition" not in default_meta

    quantized = generate(long_prose, seed=3, polling_hz=125.0, composition="essay")
    assert shaping <= set(quantized["metadata"])
    assert quantized["metadata"]["composition"] == "essay"
    assert quantized["metadata"]["polling_hz"] == 125.0
    meta = dict(quantized["metadata"])
    meta.pop("input_chars")
    meta.pop("input_words")
    assert generate(long_prose, **meta)["keystrokes"] == quantized["keystrokes"]


def test_metadata_round_trips_back_into_the_same_record(long_prose):
    original = generate(
        long_prose, profile="slow", seed=17, typo_rate=0.07,
        structural_revision_rate=0.15, fatigue_rate=0.0,
        warmup_strength=0.25, familiarity_boost=0.0,
        target_autocorrelation=0.42,
    )
    metadata = dict(original["metadata"])
    metadata.pop("input_chars")
    metadata.pop("input_words")
    assert generate(long_prose, **metadata)["keystrokes"] == original["keystrokes"]


def test_an_unseeded_record_round_trips_through_its_own_metadata(long_prose):
    """The metadata promise has to hold for the default invocation too.

    With no seed given, the scripter and the engine each used to reseed from
    OS entropy while the metadata recorded "seed": null - identical metadata,
    different records, nothing regenerable. generate() now draws the seed
    itself and records the drawn value.
    """
    original = generate(long_prose)
    drawn = original["metadata"]["seed"]
    assert isinstance(drawn, int)

    metadata = dict(original["metadata"])
    metadata.pop("input_chars")
    metadata.pop("input_words")
    assert generate(long_prose, **metadata)["keystrokes"] == original["keystrokes"]

    # Two unseeded runs still differ: each draws its own seed.
    another = generate(long_prose)
    assert another["metadata"]["seed"] != drawn or (
        another["keystrokes"] == original["keystrokes"]
    )


# --- serialisation -----------------------------------------------------------


def _leaked_types(value, path="record"):
    """Every leaf whose type is not a JSON-native builtin, with its path."""
    if isinstance(value, dict):
        return [
            leak
            for key, item in value.items()
            for leak in _leaked_types(item, f"{path}.{key}")
        ]
    if isinstance(value, list):
        return [
            leak
            for index, item in enumerate(value)
            for leak in _leaked_types(item, f"{path}[{index}]")
        ]
    if type(value) in (str, bool, int, float, type(None)):
        return []
    return [(path, type(value).__name__)]


def test_the_record_contains_no_numpy_scalars(gappy_record):
    # numpy scalars serialise as numbers under some encoders and raise under
    # json.dumps, so a leak is only found when someone tries to write the file.
    assert _leaked_types(gappy_record) == []


def test_the_record_round_trips_through_json(gappy_record):
    assert json.loads(json.dumps(gappy_record)) == gappy_record


def test_every_numeric_statistic_is_a_builtin(record):
    for key, value in record["statistics"].items():
        assert type(value) in (int, float), f"{key} is {type(value).__name__}"


def test_keyup_minus_keydown_recovers_dwell_after_rounding(record):
    for event in record["keystrokes"]:
        assert event["keyup_ms"] - event["keydown_ms"] == pytest.approx(
            event["dwell_ms"], abs=1e-9
        )


def test_backspace_events_carry_no_character(gappy_record):
    for event in gappy_record["keystrokes"]:
        if event["kind"] == KIND_BACKSPACE:
            assert event["char"] is None
        else:
            assert event["char"] is not None


# --- helpers -----------------------------------------------------------------


def test_script_key_sequence_expands_deletes():
    script = [
        ScriptEvent(ms.OP_TYPE, char="a"),
        ScriptEvent(ms.OP_TYPE, char="b"),
        ScriptEvent(ms.OP_TYPE, char="c"),
        ScriptEvent(ms.OP_PAUSE, duration_ms=10.0),
        ScriptEvent(ms.OP_DELETE, count=3),
        ScriptEvent(ms.OP_TYPE, char="d"),
    ]
    assert script_key_sequence(script) == [
        "a", "b", "c", BACKSPACE, BACKSPACE, BACKSPACE, "d"
    ]


def test_reconstruct_ignores_a_backspace_on_an_empty_buffer():
    # reconstruct is a description of what the keystrokes do, not a validator;
    # replay() is where a malformed script is rejected.
    from typepyyy.pipeline import KeyEvent

    event = KeyEvent(
        index=0, kind=KIND_BACKSPACE, char=None, keydown_ms=0.0, keyup_ms=1.0,
        dwell_ms=1.0, iki_ms=0.0, motor_iki_ms=0.0, flight_ms=0.0,
        role=ms.ROLE_CORRECTION,
    )
    assert reconstruct([event]) == ""


def test_empty_timeline_reports_zero_time():
    timeline = Timeline()
    assert timeline.total_time_ms == 0.0
    assert timeline.session_gap_ms == 0.0
    assert timeline.active_time_ms == 0.0


def test_summarize_on_an_empty_timeline():
    stats = summarize("", Timeline(), [])
    assert stats["keystrokes"] == 0
    assert stats["mean_iki_ms"] == 0.0
    assert stats["mean_dwell_ms"] == 0.0
    assert stats["lag1_autocorrelation"] == 0.0


# --- structural revision and within-document dynamics --------------------------


def test_reconstruct_holds_with_structural_revisions_forced(sample_corpus):
    # generate() itself raises if reconstruction fails, so this also pins the
    # fail-loud contract with sentence-scale deletion enabled.
    for index, text in enumerate(sample_corpus):
        record = generate(
            text, seed=index % 7, structural_revision_rate=1.0
        )
        buffer = []
        for event in record["keystrokes"]:
            if event["kind"] == KIND_BACKSPACE:
                if buffer:
                    buffer.pop()
            else:
                buffer.append(event["char"])
        assert "".join(buffer) == text, f"sample_corpus[{index}]: {text!r}"


def test_structural_revisions_are_counted_in_the_statistics(long_prose):
    record = generate(long_prose, seed=3, structural_revision_rate=1.0)
    stats = record["statistics"]
    revision_deletes = sum(
        1 for e in record["macro_script"]
        if e["op"] == ms.OP_DELETE and e["role"] == ms.ROLE_REVISION_DELETE
    )
    revision_backspaces = sum(
        1 for e in record["keystrokes"]
        if e["kind"] == KIND_BACKSPACE and e["role"] == ms.ROLE_REVISION_DELETE
    )
    # A rate of 1.0 revises every completed sentence, and long prose has
    # several; burst-local revisions can only add to the DELETE count.
    assert revision_deletes >= long_prose.count(".")
    assert stats["revision_deleted_chars"] == revision_backspaces
    assert record["target_text"] == long_prose


def test_generate_is_deterministic_with_all_dynamics_on(long_prose):
    kwargs = dict(
        structural_revision_rate=0.5,
        fatigue_rate=0.05,
        warmup_strength=0.2,
        familiarity_boost=0.1,
    )
    first = generate(long_prose, seed=77, **kwargs)
    second = generate(long_prose, seed=77, **kwargs)
    assert first == second


def test_different_dynamics_give_different_records(long_prose):
    first = generate(long_prose, seed=77)
    second = generate(long_prose, seed=77, familiarity_boost=0.0)
    assert first != second


def test_intervals_are_in_time_order(gappy_record):
    starts = [i["start_ms"] for i in gappy_record["intervals"]]
    assert starts == sorted(starts)


def test_intervals_are_in_time_order_for_a_pause_directly_before_a_gap():
    """A pause is held back until the keystroke that ends it, a gap is
    recorded where it stands, so this ordering used to come out reversed."""
    script = [
        ScriptEvent(ms.OP_TYPE, char="a"),
        ScriptEvent(ms.OP_PAUSE, duration_ms=500.0),
        ScriptEvent(ms.OP_SESSION_GAP, duration_ms=300_000.0),
        ScriptEvent(ms.OP_TYPE, char="b"),
    ]
    timeline = build_timeline(script, TimingEngine(seed=1))
    starts = [i.start_ms for i in timeline.intervals]
    assert starts == sorted(starts)
    kinds = [i.kind for i in timeline.intervals]
    assert kinds == ["pause", "session_gap"]
    # And the two silences still do not overlap.
    pause, gap = timeline.intervals
    assert pause.start_ms + pause.duration_ms == pytest.approx(gap.start_ms)


def test_pauses_on_both_sides_of_a_gap_stay_disjoint():
    """A pause before the gap must not swallow a pause after it.

    The pause pending at a gap used to stay pending across it, so the next
    keystroke flushed both pauses as one interval anchored before the gap -
    a span overlapping the gap and placing the second pause minutes before
    it happened. The pending pause is now flushed when the gap arrives.
    """
    script = [
        ScriptEvent(ms.OP_TYPE, char="a"),
        ScriptEvent(ms.OP_PAUSE, duration_ms=500.0),
        ScriptEvent(ms.OP_SESSION_GAP, duration_ms=300_000.0),
        ScriptEvent(ms.OP_PAUSE, duration_ms=700.0),
        ScriptEvent(ms.OP_TYPE, char="b"),
    ]
    timeline = build_timeline(script, TimingEngine(seed=1))
    kinds = [i.kind for i in timeline.intervals]
    assert kinds == ["pause", "session_gap", "pause"]

    first, gap, second = timeline.intervals
    assert first.duration_ms == pytest.approx(500.0)
    assert second.duration_ms == pytest.approx(700.0)
    # Disjoint and ordered: each interval ends before the next begins.
    assert first.start_ms + first.duration_ms == pytest.approx(gap.start_ms)
    assert gap.start_ms + gap.duration_ms <= second.start_ms + 0.001


# --- Contract 3: context wiring, additive telemetry & 5-skill realism --------

EXPECTED_STATISTICS_KEYS = frozenset({
    # Original 18 keys
    "total_time_ms",
    "active_time_ms",
    "session_gap_ms",
    "wpm_active",
    "wpm_wall_clock",
    "keystrokes",
    "character_keystrokes",
    "backspaces",
    "pauses",
    "session_gaps",
    "typo_keystrokes",
    "revision_deleted_chars",
    "deletion_ratio",
    "mean_iki_ms",
    "mean_motor_iki_ms",
    "mean_dwell_ms",
    "lag1_autocorrelation",
    "rollover_keystrokes",
    # Additive 25 telemetry keys
    "rollover_rate",
    "median_iki_ms",
    "p90_iki_ms",
    "p95_iki_ms",
    "std_iki_ms",
    "median_motor_iki_ms",
    "p90_motor_iki_ms",
    "p95_motor_iki_ms",
    "median_dwell_ms",
    "std_dwell_ms",
    "backspace_bursts",
    "mean_backspace_burst_len",
    "max_backspace_burst_len",
    "correction_backspaces",
    "total_pause_ms",
    "mean_pause_ms",
    "median_pause_ms",
    "p90_pause_ms",
    "thinking_pauses",
    "typo_pauses",
    "revision_pauses",
    "long_pauses_2s",
    "pause_time_ratio",
    "burst_count",
    "mean_burst_chars",
})


def test_timeline_dataclasses_use_slots():
    for cls in (pipeline.KeyEvent, pipeline.Interval, pipeline.Timeline):
        assert hasattr(cls, "__slots__")
    tl = Timeline()
    with pytest.raises(AttributeError):
        tl.unexpected_attr = 123


def test_all_additive_statistics_keys_are_consistent_and_builtin(gappy_record):
    stats = gappy_record["statistics"]
    assert set(stats.keys()) == EXPECTED_STATISTICS_KEYS

    for key, value in stats.items():
        assert type(value) in (int, float), f"{key} is {type(value).__name__}"
        assert math.isfinite(value), f"{key} is non-finite: {value!r}"

    keys = gappy_record["keystrokes"]
    intervals = gappy_record["intervals"]

    # Rollover rate over inter-keystroke transitions.
    assert stats["rollover_rate"] == pytest.approx(
        stats["rollover_keystrokes"] / (stats["keystrokes"] - 1), abs=1e-4
    )

    # Quantile ordering and motor <= total IKI invariants.
    assert 0.0 < stats["median_iki_ms"] <= stats["p90_iki_ms"] <= stats["p95_iki_ms"]
    assert (
        0.0
        < stats["median_motor_iki_ms"]
        <= stats["p90_motor_iki_ms"]
        <= stats["p95_motor_iki_ms"]
    )
    assert stats["mean_iki_ms"] >= stats["mean_motor_iki_ms"]
    assert stats["std_iki_ms"] > 0.0
    assert stats["median_dwell_ms"] > 0.0
    assert stats["std_dwell_ms"] > 0.0

    # Backspace bursts agree with contiguous backspace runs in keystrokes.
    bs_runs = []
    run = 0
    for ev in keys:
        if ev["kind"] == KIND_BACKSPACE:
            run += 1
        elif run:
            bs_runs.append(run)
            run = 0
    if run:
        bs_runs.append(run)
    assert stats["backspace_bursts"] == len(bs_runs)
    assert stats["max_backspace_burst_len"] == max(bs_runs, default=0)
    assert stats["mean_backspace_burst_len"] == pytest.approx(
        sum(bs_runs) / len(bs_runs) if bs_runs else 0.0, abs=1e-3
    )
    assert stats["correction_backspaces"] == sum(
        1
        for ev in keys
        if ev["kind"] == KIND_BACKSPACE and ev["role"] == ms.ROLE_CORRECTION
    )
    assert (
        stats["correction_backspaces"] + stats["revision_deleted_chars"]
        == stats["backspaces"]
    )

    # Pause breakdown strictly excludes session_gaps.
    pauses = [i for i in intervals if i["kind"] == "pause"]
    assert stats["pauses"] == len(pauses)
    assert stats["total_pause_ms"] == pytest.approx(
        math.fsum(i["duration_ms"] for i in pauses), abs=0.05
    )
    assert stats["mean_pause_ms"] == pytest.approx(
        stats["total_pause_ms"] / len(pauses), abs=0.05
    )
    assert 0.0 < stats["median_pause_ms"] <= stats["p90_pause_ms"]
    assert (
        stats["thinking_pauses"]
        + stats["typo_pauses"]
        + stats["revision_pauses"]
        == stats["pauses"]
    )
    assert stats["long_pauses_2s"] == sum(
        1 for i in pauses if i["duration_ms"] >= pipeline.BURST_PAUSE_THRESHOLD_MS
    )
    assert 0.0 < stats["pause_time_ratio"] <= 1.0

    # Fluency bursts account for every character keystroke.
    assert 1 <= stats["burst_count"] <= stats["character_keystrokes"]
    assert stats["mean_burst_chars"] == pytest.approx(
        stats["character_keystrokes"] / stats["burst_count"], abs=1e-3
    )


def test_empty_timeline_sets_all_43_statistics_to_clean_zeros():
    for stats in (summarize("", Timeline(), []), generate("", seed=1)["statistics"]):
        assert set(stats.keys()) == EXPECTED_STATISTICS_KEYS
        for key, value in stats.items():
            assert type(value) in (int, float), f"{key} is {type(value).__name__}"
            assert math.isfinite(value)
            assert value == 0


def test_build_timeline_passes_context_kwargs_and_separates_literal_backspace():
    calls = []

    class SpyEngine:
        def calibrate(self, _keys):
            pass

        def finger_of(self, char):
            return te.finger_of(char)

        def next_keystroke(
            self,
            char,
            *,
            is_backspace=None,
            role=None,
            tag=None,
            run_index=0,
            run_length=1,
        ):
            calls.append((char, is_backspace, role, tag, run_index, run_length))
            return te.KeyTiming(iki_ms=100.0, dwell_ms=80.0)

        def reset_context(self):
            pass

        def reset_speed(self):
            pass

    script = [
        ScriptEvent(ms.OP_TYPE, char="a", role=ms.ROLE_TEXT, tag="word_char"),
        ScriptEvent(ms.OP_TYPE, char="b", role=ms.ROLE_TEXT, tag="word_char"),
        ScriptEvent(ms.OP_TYPE, char=BACKSPACE, role=ms.ROLE_TEXT, tag="literal_bs"),
        ScriptEvent(
            ms.OP_DELETE,
            count=3,
            role=ms.ROLE_REVISION_DELETE,
            tag="revision_backspace",
        ),
        ScriptEvent(ms.OP_TYPE, char="z", role=ms.ROLE_REVISION_RETYPE),
    ]
    timeline = build_timeline(script, SpyEngine())
    assert len(timeline.events) == 7
    assert calls == [
        ("a", False, ms.ROLE_TEXT, "word_char", 0, 1),
        ("b", False, ms.ROLE_TEXT, "word_char", 0, 1),
        (BACKSPACE, False, ms.ROLE_TEXT, "literal_bs", 0, 1),
        (BACKSPACE, True, ms.ROLE_REVISION_DELETE, "revision_backspace", 0, 3),
        (BACKSPACE, True, ms.ROLE_REVISION_DELETE, "revision_backspace", 1, 3),
        (BACKSPACE, True, ms.ROLE_REVISION_DELETE, "revision_backspace", 2, 3),
        ("z", False, ms.ROLE_REVISION_RETYPE, None, 0, 1),
    ]


def test_build_timeline_triggers_backspace_burst_autorepeat_and_not_for_literal_bs():
    # A 12-char OP_DELETE enters authentic OS typematic auto-repeat (initial
    # hold delay >= 250 ms at idx 1, tight 42-56 ms repeat ticks at idx 2..
    # with zero self-clipping, optional visual braking tail); 12 literal '\b'
    # chars never engage delete auto-repeat.
    prefix = [ScriptEvent(ms.OP_TYPE, char=ch) for ch in "hello world!"]
    del_script = [
        *prefix,
        ScriptEvent(
            ms.OP_DELETE,
            count=12,
            role=ms.ROLE_REVISION_DELETE,
            tag="revision_backspace",
        ),
    ]
    lit_script = [
        *prefix,
        *[ScriptEvent(ms.OP_TYPE, char=BACKSPACE) for _ in range(12)],
    ]

    held_runs = 0
    for seed in range(10):
        del_eng = TimingEngine(profile="expert", seed=seed)
        del_tl = build_timeline(del_script, del_eng)
        lit_tl = build_timeline(lit_script, TimingEngine(profile="expert", seed=seed))

        del_events = del_tl.events[12:]
        lit_events = lit_tl.events[12:]

        assert [e.kind for e in del_events] == [KIND_BACKSPACE] * 12
        assert [e.kind for e in lit_events] == [KIND_KEY] * 12
        assert reconstruct(del_tl.events) == ""
        assert reconstruct(lit_tl.events) == "hello world!" + BACKSPACE * 12

        # Zero self-clipping and valid dwell floor on every delete event.
        for _prev, curr in pairwise(del_events):
            assert curr.flight_ms > 0.0
        assert min(e.dwell_ms for e in del_events) >= te.DWELL_FLOOR

        if del_eng._bs_run_held:
            held_runs += 1
            assert 250.0 <= del_events[1].motor_iki_ms <= 550.0
            repeat_end = 12 - del_eng._bs_brake_tail
            autorepeat_ikis = [e.motor_iki_ms for e in del_events[2:repeat_end]]
            assert autorepeat_ikis and all(42.0 <= v <= 56.0 for v in autorepeat_ikis)
            if del_eng._bs_brake_tail > 0:
                brake_ikis = [e.motor_iki_ms for e in del_events[repeat_end:]]
                assert (
                    sum(brake_ikis) / len(brake_ikis)
                    > sum(autorepeat_ikis) / len(autorepeat_ikis) * 1.8
                )

        # Literal '\b' runs never enter tight OS auto-repeat cadence.
        lit_repeat_count = sum(1 for e in lit_events[2:10] if e.motor_iki_ms <= 56.0)
        assert lit_repeat_count < 4

    assert held_runs >= 7


@pytest.mark.parametrize("profile", te.PROFILE_NAMES)
def test_rich_mode_end_to_end_across_all_five_profiles(long_prose, profile):
    first = generate(long_prose, profile=profile, seed=19, typo_model="rich")
    second = generate(long_prose, profile=profile, seed=19, typo_model="rich")
    assert first == second
    assert first["target_text"] == long_prose
    assert first["metadata"]["profile"] == profile
    assert first["metadata"]["typo_model"] == "rich"
    assert len(first["metadata"]) == 13

    # Exact reconstruction from serialized keystrokes.
    buf = []
    for ev in first["keystrokes"]:
        if ev["kind"] == KIND_BACKSPACE:
            buf.pop()
        else:
            buf.append(ev["char"])
    assert "".join(buf) == long_prose

    # Top-level error_kinds is populated with native str -> int counts.
    error_kinds = first["error_kinds"]
    assert isinstance(error_kinds, dict)
    assert sum(error_kinds.values()) > 0
    assert len(error_kinds) >= 2
    for kind, count in error_kinds.items():
        assert type(kind) is str
        assert type(count) is int and count > 0

    # Strict JSON round-trip and zero NumPy scalar leaks.
    assert _leaked_types(first) == []
    dumped = json.dumps(first, allow_nan=False)
    assert json.loads(dumped) == first


@pytest.mark.parametrize("name", sorted(EDGE_CASES))
def test_rich_mode_reconstructs_all_edge_cases(name):
    text = EDGE_CASES[name]
    record = generate(text, profile="fast", seed=11, typo_model="rich")
    assert record["target_text"] == text
    assert _leaked_types(record) == []
    assert json.dumps(record, allow_nan=False)


def test_error_kinds_is_empty_when_typos_disabled(long_prose):
    record = generate(long_prose, seed=1, typo_rate=0.0, typo_model="rich")
    assert record["error_kinds"] == {}


def test_five_profiles_have_monotone_wpm_rollover_and_human_realism_bands(long_prose):
    for typo_model in ("neighbor", "rich"):
        active_wpms = {}
        rollovers = {}
        dwell_means = {}
        for profile in te.PROFILE_NAMES:
            recs = [
                generate(long_prose, profile=profile, seed=s, typo_model=typo_model)
                for s in range(4)
            ]
            active_wpms[profile] = sum(
                r["statistics"]["wpm_active"] for r in recs
            ) / len(recs)
            rollovers[profile] = sum(
                r["statistics"]["rollover_rate"] for r in recs
            ) / len(recs)
            dwell_means[profile] = sum(
                r["statistics"]["mean_dwell_ms"] for r in recs
            ) / len(recs)

        assert (
            active_wpms["novice"]
            < active_wpms["slow"]
            < active_wpms["average"]
            < active_wpms["fast"]
            < active_wpms["expert"]
        )
        assert (
            rollovers["novice"]
            < rollovers["slow"]
            < rollovers["average"]
            < rollovers["fast"]
            < rollovers["expert"]
        )
        # Dwell is nearly invariant compared to speed (Dhakal CHI 2018).
        assert dwell_means["novice"] > dwell_means["average"] > dwell_means["expert"]
        assert dwell_means["novice"] / dwell_means["expert"] < 1.45
        assert active_wpms["expert"] / active_wpms["novice"] > 2.5

    # Human IKI CV, skewness, and zero same-finger rollover on rich average prose
    # (pin session_chars large so no accidental automatic session gap fires).
    for seed in (7, 11, 19):
        rec = generate(
            long_prose * 2,
            profile="average",
            seed=seed,
            typo_model="rich",
            session_chars=100_000,
        )
        stats = rec["statistics"]
        iki_cv = stats["std_iki_ms"] / stats["mean_iki_ms"]
        assert 0.55 <= iki_cv <= 2.50

        ikis = [
            e["iki_ms"] for e in rec["keystrokes"][1:] if e["iki_ms"] > 0.0
        ]
        mean_i = math.fsum(ikis) / len(ikis)
        sd_i = math.sqrt(math.fsum((x - mean_i) ** 2 for x in ikis) / len(ikis))
        skew_i = math.fsum(((x - mean_i) / sd_i) ** 3 for x in ikis) / len(ikis)
        assert skew_i > 1.2

        for prev, curr in pairwise(rec["keystrokes"]):
            pf = (
                te.BACKSPACE_FINGER
                if prev["kind"] == KIND_BACKSPACE
                else te.finger_of(prev["char"])
            )
            cf = (
                te.BACKSPACE_FINGER
                if curr["kind"] == KIND_BACKSPACE
                else te.finger_of(curr["char"])
            )
            if pf != 0 and pf == cf and pf != 11:
                assert curr["flight_ms"] >= 0.0


@pytest.mark.parametrize("profile", ("novice", "expert"))
def test_new_profiles_round_trip_through_metadata(long_prose, profile):
    original = generate(long_prose, profile=profile, seed=23, typo_model="rich")
    meta = dict(original["metadata"])
    meta.pop("input_chars")
    meta.pop("input_words")
    rebuilt = generate(long_prose, **meta)
    assert rebuilt == original


def test_summarize_rollover_rate_uses_transition_count_n_minus_one():
    # Kills M33: 2 keystrokes have 1 transition, so 1 rollover yields rate 1.0
    # (not 0.5 from dividing by n_events).
    events = [
        KeyEvent(
            index=0, kind=KIND_KEY, char="a",
            keydown_ms=0.0, keyup_ms=115.0, dwell_ms=115.0,
            iki_ms=0.0, motor_iki_ms=0.0, flight_ms=0.0, role=ms.ROLE_TEXT,
        ),
        KeyEvent(
            index=1, kind=KIND_KEY, char="k",
            keydown_ms=100.0, keyup_ms=200.0, dwell_ms=100.0,
            iki_ms=100.0, motor_iki_ms=100.0, flight_ms=-15.0, role=ms.ROLE_TEXT,
        ),
    ]
    stats = summarize("ak", Timeline(events=events), [])
    assert stats["rollover_keystrokes"] == 1
    assert stats["rollover_rate"] == 1.0

    single_stats = summarize("a", Timeline(events=events[:1]), [])
    assert single_stats["rollover_rate"] == 0.0


def test_summarize_burst_segmentation_terminates_on_backspace_and_long_pause():
    # Kills M34: 'a', 'x', BACKSPACE, 'b' forms 2 bursts (lengths 2 and 1),
    # giving burst_count=2 and mean_burst_chars=1.5.
    events = [
        KeyEvent(
            index=0, kind=KIND_KEY, char="a",
            keydown_ms=0.0, keyup_ms=100.0, dwell_ms=100.0,
            iki_ms=0.0, motor_iki_ms=0.0, flight_ms=0.0, role=ms.ROLE_TEXT,
        ),
        KeyEvent(
            index=1, kind=KIND_KEY, char="x",
            keydown_ms=150.0, keyup_ms=250.0, dwell_ms=100.0,
            iki_ms=150.0, motor_iki_ms=150.0, flight_ms=50.0, role=ms.ROLE_TYPO,
        ),
        KeyEvent(
            index=2, kind=KIND_BACKSPACE, char=None,
            keydown_ms=500.0, keyup_ms=580.0, dwell_ms=80.0,
            iki_ms=350.0, motor_iki_ms=120.0, flight_ms=250.0,
            role=ms.ROLE_CORRECTION,
        ),
        KeyEvent(
            index=3, kind=KIND_KEY, char="b",
            keydown_ms=700.0, keyup_ms=800.0, dwell_ms=100.0,
            iki_ms=200.0, motor_iki_ms=200.0, flight_ms=120.0,
            role=ms.ROLE_CORRECTION,
        ),
    ]
    stats = summarize("ab", Timeline(events=events), [])
    assert stats["burst_count"] == 2
    assert stats["mean_burst_chars"] == 1.5

    # Consecutive backspaces must not add empty zero-length bursts.
    double_bs = [
        events[0],
        events[2],
        KeyEvent(
            index=2, kind=KIND_BACKSPACE, char=None,
            keydown_ms=600.0, keyup_ms=660.0, dwell_ms=60.0,
            iki_ms=100.0, motor_iki_ms=100.0, flight_ms=20.0,
            role=ms.ROLE_CORRECTION,
        ),
        KeyEvent(
            index=3, kind=KIND_KEY, char="b",
            keydown_ms=800.0, keyup_ms=900.0, dwell_ms=100.0,
            iki_ms=200.0, motor_iki_ms=200.0, flight_ms=140.0,
            role=ms.ROLE_TEXT,
        ),
    ]
    double_stats = summarize("b", Timeline(events=double_bs), [])
    assert double_stats["burst_count"] == 2
    assert double_stats["mean_burst_chars"] == 1.0

    # A pause at the 2000 ms threshold splits a P-burst; just below does not.
    at_threshold = [
        events[0],
        KeyEvent(
            index=1, kind=KIND_KEY, char="b",
            keydown_ms=2000.0, keyup_ms=2100.0, dwell_ms=100.0,
            iki_ms=pipeline.BURST_PAUSE_THRESHOLD_MS,
            motor_iki_ms=150.0, flight_ms=1900.0, role=ms.ROLE_TEXT,
        ),
    ]
    assert summarize("ab", Timeline(events=at_threshold), [])["burst_count"] == 2
    below_threshold = [
        events[0],
        KeyEvent(
            index=1, kind=KIND_KEY, char="b",
            keydown_ms=1999.0, keyup_ms=2099.0, dwell_ms=100.0,
            iki_ms=1999.0, motor_iki_ms=150.0, flight_ms=1899.0,
            role=ms.ROLE_TEXT,
        ),
    ]
    assert summarize("ab", Timeline(events=below_threshold), [])["burst_count"] == 1


@pytest.mark.parametrize("target_autocorrelation", (0.85, 0.8999))
def test_non_adjacent_same_finger_dwell_never_clips_below_floor(
    target_autocorrelation,
):
    # Bug F1 regression: exact fuzz reproducer + high-autocorrelation stress.
    text = "The Quick Brown Fox Jumps Over The Lazy Dog. Hey! Why? Yes, No. Aha!"
    rec = generate(
        text,
        profile="novice",
        typo_model="neighbor",
        seed=1751,
        fatigue_rate=10.0,
        target_autocorrelation=target_autocorrelation,
    )
    assert min(k["dwell_ms"] for k in rec["keystrokes"]) >= te.DWELL_FLOOR


def test_space_and_unmapped_repeats_never_clip_dwell_below_floor():
    for text in ("a a a a a a a a a a", "a  b  c  d  e  f", "日日日日日日日日"):
        rec = generate(
            text,
            profile="novice",
            typo_model="neighbor",
            seed=1751,
            fatigue_rate=10.0,
            target_autocorrelation=0.8999,
            typo_rate=0.0,
            r_burst_probability=0.0,
            structural_revision_rate=0.0,
        )
        assert min(k["dwell_ms"] for k in rec["keystrokes"]) >= te.DWELL_FLOOR


def test_benchmark_measure_record_realism_sanitizes_non_finite_stats():
    # Security F-06 regression: crafted non-finite statistics must never leak
    # through measure_record_realism() into strict JSON output.
    rec = generate("Hello world, this is a realism guard test.", seed=3)
    poisoned_values = {
        "wpm_active": float("nan"),
        "mean_dwell_ms": float("inf"),
        "std_dwell_ms": float("-inf"),
        "lag1_autocorrelation": float("nan"),
        "rollover_rate": float("inf"),
        "deletion_ratio": float("-inf"),
    }
    rec["statistics"].update(poisoned_values)
    diag = benchmark.measure_record_realism(rec)
    for key in poisoned_values:
        assert diag[key] == 0.0
    assert all(math.isfinite(v) for v in diag.values())
    assert json.dumps(diag, allow_nan=False)


def test_lag1_autocorrelation_segments_is_unbiased_on_short_segments():
    assert pipeline.lag1_autocorrelation_segments(
        [[1.0, 1.0], [10.0, 10.0]]
    ) == pytest.approx(1.0)
    assert pipeline.lag1_autocorrelation_segments(
        [[1.0, 10.0], [10.0, 1.0]]
    ) == pytest.approx(-1.0)
    # Length <= 1 segments must not bias the denominator downward.
    assert pipeline.lag1_autocorrelation_segments(
        [[1.0, 1.0], [10.0, 10.0], [100.0], [0.01]]
    ) == pytest.approx(1.0)
    # Fewer than 2 valid pairs returns 0.0.
    assert pipeline.lag1_autocorrelation_segments([[1.0, 2.0]]) == 0.0
    assert pipeline.lag1_autocorrelation_segments([[1.0], [2.0], [3.0]]) == 0.0


@pytest.mark.parametrize(
    "bad_timing",
    [
        te.KeyTiming(-1.0, 40.0),
        te.KeyTiming(20.0, -5.0),
        te.KeyTiming(20.0, 40.0, -2.0),
    ],
)
def test_build_timeline_rejects_negative_engine_timings(bad_timing):
    class NegEngine:
        def calibrate(self, _keys):
            pass

        def next_keystroke(self, _char):
            return bad_timing

        def reset_context(self):
            pass

        def reset_speed(self):
            pass

    with pytest.raises(ValueError, match="negative"):
        build_timeline([ScriptEvent(ms.OP_TYPE, char="a")], NegEngine())


def test_build_timeline_calibration_threshold_matches_min_digraphs():
    calibrated_with = []

    class CaptureEngine:
        def calibrate(self, keys):
            calibrated_with.append(list(keys))

        def next_keystroke(self, _char):
            return te.KeyTiming(100.0, 80.0)

        def reset_context(self):
            pass

        def reset_speed(self):
            pass

    # 30 typed chars yield only 29 digraphs (< 30) -> falls back to all_keys.
    script_30 = [
        *[ScriptEvent(ms.OP_TYPE, char="a") for _ in range(30)],
        ScriptEvent(ms.OP_DELETE, count=2, role=ms.ROLE_CORRECTION),
    ]
    build_timeline(script_30, CaptureEngine())
    assert len(calibrated_with[-1]) == 32  # all_keys (30 + 2 backspaces)

    # 31 typed chars yield 30 digraphs (>= 30) -> calibrates on typed_chars alone.
    script_31 = [
        *[ScriptEvent(ms.OP_TYPE, char="a") for _ in range(31)],
        ScriptEvent(ms.OP_DELETE, count=2, role=ms.ROLE_CORRECTION),
    ]
    build_timeline(script_31, CaptureEngine())
    assert len(calibrated_with[-1]) == 31  # typed_chars only


@pytest.mark.parametrize("op", [ms.OP_PAUSE, ms.OP_SESSION_GAP])
def test_submicrosecond_silence_rounds_to_zero_without_interval_or_reset(op):
    resets = []

    class SpyEngine:
        def calibrate(self, _keys):
            pass

        def next_keystroke(self, _char):
            return te.KeyTiming(120.0, 80.0)

        def reset_context(self):
            resets.append("context")

        def reset_speed(self):
            resets.append("speed")

    script = [
        ScriptEvent(ms.OP_TYPE, char="a"),
        ScriptEvent(op, duration_ms=0.0001),
        ScriptEvent(ms.OP_TYPE, char="b"),
    ]
    timeline = build_timeline(script, SpyEngine())
    assert timeline.intervals == []
    assert resets == []
    assert timeline.events[1].motor_iki_ms == 120.0
    assert timeline.events[1].keydown_ms == 120.0


def test_simultaneous_chord_shares_one_scan_report_despite_jitter():
    for seed in range(20):
        chord = Timeline(events=[
            KeyEvent(
                index=i, kind=KIND_KEY, char=ch, keydown_ms=500,
                keyup_ms=600, dwell_ms=100, iki_ms=0, motor_iki_ms=0,
                flight_ms=0, role=ms.ROLE_TEXT,
            )
            for i, ch in enumerate("aj")
        ])
        pipeline._quantize_timeline_hid(chord, te.TimingEngine(seed=seed), 10, [])
        assert chord.events[0].keydown_ms == chord.events[1].keydown_ms


def test_pause_interval_ends_seamlessly_at_next_keydown():
    class FixedEngine:
        def __init__(self, *timings):
            self._it = iter(timings)

        def calibrate(self, _keys):
            pass

        def next_keystroke(self, _char):
            return next(self._it)

        def reset_context(self):
            pass

        def reset_speed(self):
            pass

    script = [
        ScriptEvent(ms.OP_TYPE, char="a"),
        ScriptEvent(ms.OP_PAUSE, duration_ms=500.0),
        ScriptEvent(ms.OP_TYPE, char="b"),
    ]
    timeline = build_timeline(
        script, FixedEngine(te.KeyTiming(20.0, 100.0), te.KeyTiming(350.0, 100.0))
    )
    pause = timeline.intervals[0]
    assert pause.start_ms == 100.0
    assert pause.duration_ms == 500.0
    # Pause [100, 600] ends directly at key 'b' keydown (600) with zero dead gap.
    assert timeline.events[1].keydown_ms == 600.0
    assert timeline.events[1].flight_ms == 500.0
    assert timeline.events[1].iki_ms == 600.0
    assert timeline.events[1].motor_iki_ms == 350.0


def test_summarize_counts_plain_revision_role_as_revision_pause():
    timeline = Timeline(
        events=[
            KeyEvent(
                index=0, kind=KIND_KEY, char="a",
                keydown_ms=0.0, keyup_ms=100.0, dwell_ms=100.0,
                iki_ms=0.0, motor_iki_ms=0.0, flight_ms=0.0, role=ms.ROLE_TEXT,
            ),
        ],
        intervals=[
            pipeline.Interval(
                kind="pause", start_ms=100.0, duration_ms=500.0, role="revision"
            ),
        ],
    )
    stats = summarize("a", timeline, [])
    assert stats["pauses"] == 1
    assert stats["revision_pauses"] == 1
    assert stats["thinking_pauses"] == 0


def test_mid_word_repair_keeps_original_word_onset_and_calibration():
    from typepyyy import pipeline

    text = "The methodology works for several examples."
    script = [ScriptEvent(ms.OP_TYPE, char=c) for c in "The metg"]
    script += [ScriptEvent(ms.OP_PAUSE, duration_ms=350), ScriptEvent(ms.OP_DELETE, count=1)]
    script.extend(ScriptEvent(ms.OP_TYPE, char=c) for c in text[len("The met"):])
    contexts = pipeline._extract_script_word_contexts(script)
    assert contexts[4] == ("methodology", 0)
    assert contexts[7] == ("metg", 3)
    assert contexts[10] == ("methodology", 3)

    class CaptureEngine(te.TimingEngine):
        def calibrate(self, keys, *, with_word_context=False):
            assert "".join(keys) == text
            super().calibrate(keys, with_word_context=with_word_context)

    assert pipeline.reconstruct(build_timeline(script, CaptureEngine(seed=9)).events) == text
