"""Tests for timing_engine.

The engine's job is to emit intervals whose *distribution* is right, so most of
what follows is statistical. Every such test either fixes a seed or averages
over a fixed range of seeds, and states the tolerance it uses, so that a
failure means the model moved rather than that the dice fell badly.

The reference values come from the lead's measurements: 34.7 / 51.98 / 74.3 WPM
for the three profiles, achieved autocorrelation 0.21 / 0.34 / 0.49 against
targets of 0.20 / 0.35 / 0.50 with a per-seed sd of about 0.05, and a mean
dwell near 116ms.
"""

from itertools import pairwise
import math
import random
import statistics

import numpy as np
import pytest

from typepyyy import timing_engine as te
from typepyyy.pipeline import lag1_autocorrelation
from typepyyy.timing_engine import BACKSPACE, KeyTiming, TimingEngine

SEEDS = tuple(range(20))


def type_out(engine: TimingEngine, text: str) -> list:
    """Every KeyTiming the engine emits for `text`, after calibrating on it."""
    engine.calibrate(text)
    return [engine.next_keystroke(char) for char in text]


def keystroke_wpm(timings: list, chars: int) -> float:
    """WPM on the keystroke clock: chars/5 over the summed intervals.

    The first keystroke has no predecessor, so its interval is not elapsed
    time; the final dwell is, because the last key has to come back up.
    """
    elapsed = sum(t.iki_ms for t in timings[1:]) + timings[-1].dwell_ms
    return (chars / 5.0) / (elapsed / 60_000.0)


def profile_wpm(profile: str, text: str, seed: int) -> float:
    engine = TimingEngine(profile=profile, seed=seed)
    return keystroke_wpm(type_out(engine, text), len(text))


def digraph_intervals(first: str, second: str, seed: int, repeats: int) -> list:
    """Intervals for the digraph (first, second), sampled in isolation.

    Alternating the two characters means every other interval is the digraph
    under test; the intervening ones are its reverse and are discarded. Feeding
    the pair repeatedly rather than resetting the engine keeps the latent speed
    process running, which is what the engine is designed to do.
    """
    engine = TimingEngine(seed=seed)
    stream = (first + second) * repeats
    intervals = [
        engine.next_keystroke(char).iki_ms for char in stream
    ]
    # Index 1 is the first (first -> second) digraph; drop it along with index
    # 0 so the latent process has warmed up.
    return intervals[3::2]


def mean_digraph_interval(first: str, second: str, repeats: int = 300) -> float:
    return statistics.mean(
        statistics.mean(digraph_intervals(first, second, seed, repeats))
        for seed in SEEDS
    )


# --- construction and validation ---------------------------------------------


@pytest.mark.parametrize(
    "profile", ["", "medium", "AVERAGE", "quick", None, "slow ",]
)
def test_unknown_profile_is_rejected(profile):
    with pytest.raises(ValueError, match="unknown profile"):
        TimingEngine(profile=profile)


@pytest.mark.parametrize("profile", sorted(te.PROFILE_MULTIPLIERS))
def test_known_profiles_are_accepted(profile):
    engine = TimingEngine(profile=profile)
    assert engine.profile == profile
    assert engine.multiplier == te.PROFILE_MULTIPLIERS[profile]


@pytest.mark.parametrize(
    "target", [te.AR1_PHI, te.AR1_PHI + 0.01, 0.95, 1.0, 2.0, -0.01, -1.0]
)
def test_target_autocorrelation_outside_the_range_is_rejected(target):
    # The emitted autocorrelation is a fraction of the latent persistence, so a
    # target at or above phi is unreachable and asking for it is a bug in the
    # caller, not something to silently clamp.
    with pytest.raises(ValueError, match="target_autocorrelation"):
        TimingEngine(target_autocorrelation=target)


@pytest.mark.parametrize("target", [0.0, 0.1, 0.5, 0.89])
def test_reachable_targets_are_accepted(target):
    assert TimingEngine(target_autocorrelation=target).target_autocorrelation == target


@pytest.mark.parametrize("target", [0.8999, math.nextafter(te.AR1_PHI, 0.0)])
def test_near_persistence_targets_preserve_motor_variation(target):
    from typepyyy import benchmark, pipeline

    # Before bounding latent variance, the drift correction forced over 60%
    # of the intervals onto the 15 ms floor and made the ACF negative.
    record = pipeline.generate(
        benchmark.PROSE * 2,
        seed=42,
        target_autocorrelation=target,
        typo_rate=0,
        r_burst_probability=0,
        structural_revision_rate=0,
    )
    assert record["metadata"]["target_autocorrelation"] == target
    assert record["statistics"]["lag1_autocorrelation"] > 0.3
    assert 25 < record["statistics"]["wpm_active"] < 90
    motor = [event["motor_iki_ms"] for event in record["keystrokes"][1:]]
    assert motor.count(te.MIN_IKI_MS) < 0.05 * len(motor)


def test_a_target_below_the_digraph_floor_needs_no_latent_process():
    # Ordinary text supplies some autocorrelation on its own through the shared
    # key between consecutive digraphs, so asking for zero leaves var_a at zero
    # rather than going negative.
    engine = TimingEngine(seed=0, target_autocorrelation=0.0)
    assert engine.var_a == 0.0
    assert engine.sigma_a == 0.0


# --- determinism and RNG isolation -------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 42, 20240617])
def test_same_seed_gives_identical_timings(seed, prose):
    first = type_out(TimingEngine(seed=seed), prose)
    second = type_out(TimingEngine(seed=seed), prose)
    assert first == second


def test_different_seeds_give_different_timings(prose):
    first = type_out(TimingEngine(seed=1), prose)
    second = type_out(TimingEngine(seed=2), prose)
    assert first != second


def test_interleaving_another_engine_does_not_change_the_output(prose):
    baseline = type_out(TimingEngine(seed=5), prose)

    subject = TimingEngine(seed=5)
    type_out(TimingEngine(seed=6), prose)
    assert type_out(subject, prose) == baseline


def test_churning_the_global_rngs_does_not_change_the_output(prose):
    baseline = type_out(TimingEngine(seed=5), prose)

    np.random.seed(123)
    np.random.normal(size=1000)
    random.seed(123)
    for _ in range(1000):
        random.random()

    subject = TimingEngine(seed=5)

    np.random.seed(456)
    np.random.normal(size=1000)
    random.seed(456)

    assert type_out(subject, prose) == baseline


def test_generating_does_not_disturb_the_global_rngs(prose):
    np.random.seed(7)
    random.seed(7)
    numpy_before = np.random.get_state()
    random_before = random.getstate()

    type_out(TimingEngine(seed=5), prose)

    after = np.random.get_state()
    assert after[0] == numpy_before[0]
    assert np.array_equal(after[1], numpy_before[1])
    assert after[2:] == numpy_before[2:]
    assert random.getstate() == random_before


# --- dwell -------------------------------------------------------------------

# 200000 draws puts the standard error of the mean at 20/sqrt(200000) = 0.045ms,
# so a 1ms tolerance on the mean is more than twenty standard errors. The sd
# tolerance is 1ms against an analytic 20ms, likewise far outside the sampling
# noise. The truncation at 40ms is 3.8 sigma out and shifts the mean by well
# under 0.01ms, which is why the nominal values are used rather than the
# truncated-normal moments.
DWELL_SAMPLES = 200_000


@pytest.mark.slow
def test_dwell_distribution_matches_the_documented_normal():
    engine = TimingEngine(seed=20240617)
    dwells = [engine._sample_dwell() for _ in range(DWELL_SAMPLES)]

    assert statistics.mean(dwells) == pytest.approx(te.DWELL_MEAN, abs=1.0)
    assert statistics.stdev(dwells) == pytest.approx(te.DWELL_STD, abs=1.0)


@pytest.mark.slow
def test_no_dwell_falls_below_the_floor():
    engine = TimingEngine(seed=99)
    dwells = [engine._sample_dwell() for _ in range(DWELL_SAMPLES)]
    assert min(dwells) >= te.DWELL_FLOOR
    # And the floor is not a point mass: resampling, not clamping.
    assert sum(1 for d in dwells if d == te.DWELL_FLOOR) == 0


def test_emitted_dwell_respects_the_floor_on_every_profile(prose):
    for profile in te.PROFILE_NAMES:
        spec = te.get_profile(profile)
        engine = TimingEngine(profile=profile, seed=1)
        for timing in type_out(engine, prose):
            assert timing.dwell_ms >= spec.dwell_floor_ms


# --- autocorrelation ---------------------------------------------------------

# Averaged over 20 seeds the per-seed sd of ~0.05 becomes ~0.011 on the mean,
# so a tolerance of 0.04 on the average is well over three standard errors
# while still being tight enough to catch a model that has stopped controlling
# the quantity at all.
AUTOCORRELATION_TOLERANCE = 0.04


@pytest.mark.slow
@pytest.mark.parametrize("target", [0.20, 0.35, 0.50])
def test_achieved_autocorrelation_matches_the_target(target, prose):
    text = prose * 6
    achieved = []
    for seed in SEEDS:
        engine = TimingEngine(seed=seed, target_autocorrelation=target)
        timings = type_out(engine, text)
        # Drop the first interval: it has no digraph predecessor, so it is not
        # part of the rhythm the target describes.
        achieved.append(lag1_autocorrelation([t.iki_ms for t in timings[1:]]))

    assert statistics.mean(achieved) == pytest.approx(
        target, abs=AUTOCORRELATION_TOLERANCE
    )


@pytest.mark.slow
def test_a_higher_target_gives_a_higher_achieved_autocorrelation(prose):
    text = prose * 6

    def achieved(target: float) -> float:
        return statistics.mean(
            lag1_autocorrelation(
                [
                    t.iki_ms
                    for t in type_out(
                        TimingEngine(seed=seed, target_autocorrelation=target),
                        text,
                    )[1:]
                ]
            )
            for seed in SEEDS
        )

    low, middle, high = achieved(0.20), achieved(0.35), achieved(0.50)
    assert low < middle < high


def test_calibrate_ignores_a_sequence_too_short_to_estimate_from():
    engine = TimingEngine(seed=1)
    before = engine.var_a
    engine.calibrate("abc")
    assert engine.var_a == before


def test_calibrate_handles_a_single_repeated_digraph():
    # Every digraph the same class means the base sequence has no variance;
    # the solve has to cope rather than divide by zero.
    engine = TimingEngine(seed=1)
    engine.calibrate("ab" * 40)
    assert math.isfinite(engine.var_a)
    assert engine.var_a >= 0.0

    # Strictly constant base sequence (same char repeated, familiarity off)
    # directly exercises the min_x == max_x zero-variance branch.
    const_engine = TimingEngine(seed=1, familiarity_boost=0.0, target_autocorrelation=0.35)
    const_engine.calibrate("a" * 50)
    expected_var_a = (0.35 * const_engine._var_e) / (const_engine.phi - 0.35)
    assert const_engine._calibrated is True
    assert const_engine.var_a == pytest.approx(expected_var_a, rel=1e-9)


# --- typing speed ------------------------------------------------------------

# The lead measured 51.98 WPM for `average` on English prose. Across the 20
# seeds here the per-seed sd is about 1.9 WPM, so the mean has a standard error
# near 0.4; a tolerance of 4 WPM is ten standard errors and still tight enough
# that a mis-calibrated engine fails.
WPM_TOLERANCE = 4.0


@pytest.mark.slow
def test_average_profile_types_at_the_target_rate(prose):
    text = prose * 4
    rates = [profile_wpm("average", text, seed) for seed in SEEDS]
    assert statistics.mean(rates) == pytest.approx(
        te.TARGET_WPM_AVERAGE, abs=WPM_TOLERANCE
    )


@pytest.mark.slow
def test_profiles_are_ordered_slow_average_fast(prose):
    text = prose * 4
    rates = {
        profile: statistics.mean(profile_wpm(profile, text, seed) for seed in SEEDS)
        for profile in ("slow", "average", "fast")
    }
    assert rates["slow"] < rates["average"] < rates["fast"]
    # And by roughly the amounts the profile multipliers promise.
    assert rates["slow"] == pytest.approx(35.0, abs=WPM_TOLERANCE)
    assert rates["fast"] == pytest.approx(74.0, abs=WPM_TOLERANCE + 2.0)


def test_no_interval_falls_below_the_physical_floor(prose):
    for profile in te.PROFILE_MULTIPLIERS:
        engine = TimingEngine(profile=profile, seed=3)
        for timing in type_out(engine, prose * 2):
            assert timing.iki_ms >= te.MIN_IKI_MS


def test_intervals_are_finite_and_positive_for_unmapped_characters():
    engine = TimingEngine(seed=1)
    for timing in type_out(engine, "日本語のテキスト \U0001f642 привет"):
        assert math.isfinite(timing.iki_ms) and timing.iki_ms > 0.0
        assert math.isfinite(timing.dwell_ms) and timing.dwell_ms > 0.0


# --- keyboard structure ------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize(
    "bigram,control",
    [
        # Each pair is the same digraph class (opposite hands, so the only
        # difference is whether the pair is in COMMON_BIGRAMS) with the same
        # leading key, which keeps everything but the bigram effect equal.
        ("th", "tj"),
        ("he", "hw"),
        ("in", "ib"),
        ("er", "ec"),
    ],
)
def test_common_bigrams_are_faster_than_matched_non_bigrams(bigram, control):
    assert bigram in te.COMMON_BIGRAMS
    assert control not in te.COMMON_BIGRAMS

    fast = mean_digraph_interval(*bigram)
    slow = mean_digraph_interval(*control)
    assert fast < slow, f"{bigram} ({fast:.1f}ms) not faster than {control} ({slow:.1f}ms)"


# Same-finger pairs, avoiding anything in COMMON_BIGRAMS so the bigram speedup
# does not confound the comparison.
SAME_FINGER_DIGRAPHS = [("d", "e"), ("f", "r"), ("j", "u"), ("k", "i"), ("l", "o")]
ALTERNATE_HAND_DIGRAPHS = [("d", "k"), ("f", "j"), ("s", "l"), ("a", "p"), ("v", "m")]


@pytest.mark.slow
def test_same_finger_digraphs_are_slower_than_alternate_hand_ones():
    same_finger = statistics.mean(
        mean_digraph_interval(a, b) for a, b in SAME_FINGER_DIGRAPHS
    )
    alternate = statistics.mean(
        mean_digraph_interval(a, b) for a, b in ALTERNATE_HAND_DIGRAPHS
    )
    assert same_finger > alternate


@pytest.mark.parametrize("pair", SAME_FINGER_DIGRAPHS)
def test_same_finger_pairs_really_are_same_finger(pair):
    engine = TimingEngine(seed=0)
    first, second = pair
    assert engine._finger(first) == engine._finger(second)
    assert engine._hand(first) == engine._hand(second)
    assert engine._base_delay(first, second) == te.BASE_DELAY_SAME_FINGER
    assert first + second not in te.COMMON_BIGRAMS


@pytest.mark.parametrize("pair", ALTERNATE_HAND_DIGRAPHS)
def test_alternate_hand_pairs_really_alternate(pair):
    engine = TimingEngine(seed=0)
    first, second = pair
    assert engine._hand(first) != engine._hand(second)
    assert engine._base_delay(first, second) == te.BASE_DELAY_ALTERNATE_HAND
    assert first + second not in te.COMMON_BIGRAMS


def test_base_delays_are_ordered_by_difficulty():
    assert (
        te.BASE_DELAY_SPACE
        < te.BASE_DELAY_ALTERNATE_HAND
        < te.BASE_DELAY_SAME_HAND_DIFF_FINGER
        < te.BASE_DELAY_SAME_FINGER
    )


def test_shifted_characters_cost_more_than_unshifted_ones():
    engine = TimingEngine(seed=0)
    assert engine._effective_base("a", "K") > engine._effective_base("a", "k")
    assert engine._effective_base("a", ":") > engine._effective_base("a", ";")


@pytest.mark.parametrize("char", list("!@#$%^&*()_+{}|:\"<>?~"))
def test_shifted_punctuation_is_recognised(char):
    assert TimingEngine._needs_shift(char)
    assert TimingEngine._base_key(char) in te.SHIFTED_CHARS.values()


def test_a_character_with_no_finger_mapping_gets_the_neutral_baseline():
    engine = TimingEngine(seed=0)
    assert engine._hand("日") == "unknown"
    assert engine._base_delay("日", "a") == te.BASE_DELAY_SAME_HAND_DIFF_FINGER


# --- backspace ---------------------------------------------------------------


def test_backspace_is_accepted_and_produces_a_plausible_interval():
    engine = TimingEngine(seed=1)
    engine.next_keystroke("a")
    timing = engine.next_keystroke(BACKSPACE)

    assert isinstance(timing, KeyTiming)
    assert te.MIN_IKI_MS <= timing.iki_ms < 5000.0
    assert timing.dwell_ms >= te.DWELL_FLOOR
    assert math.isfinite(timing.iki_ms)


def test_backspace_is_a_right_hand_pinky_reach():
    assert te.finger_of(BACKSPACE) == te.BACKSPACE_FINGER
    engine = TimingEngine(profile="expert", seed=1)
    assert engine._hand(BACKSPACE) == "right"
    assert engine._finger(BACKSPACE) == te.BACKSPACE_FINGER
    assert not engine._needs_shift(BACKSPACE)
    # Every skill tier keeps Backspace on the right hand without Shift.
    for profile in te.PROFILE_NAMES:
        eng = TimingEngine(profile=profile, seed=1)
        assert eng._hand(BACKSPACE) == "right"
        assert 7 <= eng._finger(BACKSPACE) <= 10


def test_a_run_of_backspaces_is_a_same_finger_sequence():
    engine = TimingEngine(seed=1)
    assert engine._base_delay(BACKSPACE, BACKSPACE) == te.BASE_DELAY_SAME_FINGER


def test_newline_is_handled_like_a_key():
    assert te.finger_of("\n") == te.ENTER_FINGER
    engine = TimingEngine(profile="expert", seed=1)
    assert engine._hand("\n") == "right"
    assert engine._finger("\n") == te.ENTER_FINGER
    timing = type_out(engine, "a\nb")[-1]
    assert timing.iki_ms > 0.0


# --- rollover ----------------------------------------------------------------


def test_rollover_only_happens_between_opposite_hands(prose):
    # Novice/slow only roll over on opposite-hand or thumb transitions;
    # average/fast/expert also permit same-hand different-finger rolls,
    # while NEVER rolling over same-finger or unknown-hand transitions.
    for profile in ("novice", "slow"):
        engine = TimingEngine(profile=profile, seed=2)
        engine.calibrate(prose * 4)
        previous = None
        for char in prose * 4:
            timing = engine.next_keystroke(char)
            if timing.rollover:
                assert previous is not None
                hands = {engine._hand(previous), engine._hand(char)}
                assert len(hands) == 2
                assert "unknown" not in hands
            previous = char

    for profile in ("average", "fast", "expert"):
        engine = TimingEngine(profile=profile, seed=2)
        engine.calibrate(prose * 4)
        previous = None
        for char in prose * 4:
            timing = engine.next_keystroke(char)
            if timing.rollover:
                assert previous is not None
                assert "unknown" not in {engine._hand(previous), engine._hand(char)}
                pf, cf = engine._finger(previous), engine._finger(char)
                assert pf != 0 and cf != 0 and pf != cf
            previous = char


def test_rollover_overlap_stays_within_the_documented_range(prose):
    # Mechanistic co-articulation rollover extends previous dwell by at most
    # a tiny bounded inertial lag (<= _MAX_INERTIAL_OVERLAP_MS) and never
    # stretches previous dwell past engine._dwell_cap.
    engine = TimingEngine(seed=2)
    prev_dwell = None
    saw_rollover = False
    for timing in type_out(engine, prose * 4):
        if timing.rollover and prev_dwell is not None:
            saw_rollover = True
            assert timing.iki_ms < prev_dwell
            natural = prev_dwell - timing.iki_ms
            inertia = timing.prev_overlap_ms - natural
            assert -1e-9 <= inertia <= te._MAX_INERTIAL_OVERLAP_MS + 1e-9
            assert prev_dwell + inertia <= engine._dwell_cap + 1e-6
        prev_dwell = timing.dwell_ms
    assert saw_rollover


def test_key_timing_rollover_property():
    assert not KeyTiming(iki_ms=100.0, dwell_ms=100.0).rollover
    assert KeyTiming(iki_ms=100.0, dwell_ms=100.0, prev_overlap_ms=5.0).rollover


# --- state resets ------------------------------------------------------------


def test_reset_context_forgets_the_previous_key():
    engine = TimingEngine(seed=1)
    engine.next_keystroke("a")
    assert engine.prev_key == "a"
    engine.reset_context()
    assert engine.prev_key is None
    # And the next keystroke cannot roll over something it has forgotten.
    assert engine.next_keystroke("k").prev_overlap_ms == 0.0


def test_reset_context_keeps_the_latent_speed():
    # Typing speed persists across a think pause; only the digraph context is
    # lost. Resetting it would flatten the rhythm at every sentence boundary.
    engine = TimingEngine(seed=1, target_autocorrelation=0.5)
    for char in "hello there":
        engine.next_keystroke(char)
    before = engine._a
    engine.reset_context()
    assert engine._a == before


def test_reset_speed_redraws_the_latent_speed():
    engine = TimingEngine(seed=1, target_autocorrelation=0.5)
    for char in "hello there":
        engine.next_keystroke(char)
    before = engine._a
    engine.reset_speed()
    assert engine._a != before


def test_reset_speed_is_a_no_op_when_there_is_no_latent_process():
    engine = TimingEngine(seed=1, target_autocorrelation=0.0)
    engine.reset_speed()
    assert engine._a == 0.0


# --- within-document dynamics --------------------------------------------------

# Prose long enough that the clocks get somewhere: prose * 30 is roughly forty
# minutes of active typing, so the fatigue drift (~3% per ten minutes) amounts
# to ~12% by the end - far above the sampling noise of a few percent on a
# windowed mean.
LONG_STREAM_REPEATS = 30


@pytest.mark.parametrize(
    "kwarg,bad",
    [
        ("fatigue_rate", -0.001),
        ("fatigue_rate", float("nan")),
        ("warmup_strength", -0.001),
        ("warmup_strength", 1.0),
        ("familiarity_boost", -0.001),
        ("familiarity_boost", 1.0),
    ],
)
def test_invalid_within_document_dynamics_are_rejected(kwarg, bad):
    with pytest.raises(ValueError, match=kwarg):
        TimingEngine(**{kwarg: bad})


@pytest.mark.parametrize("value", [0.0, 0.05, 0.999])
def test_valid_within_document_dynamics_are_accepted(value):
    engine = TimingEngine(
        fatigue_rate=value, warmup_strength=value, familiarity_boost=value
    )
    assert engine.fatigue_rate == value
    assert engine.warmup_strength == value
    assert engine.familiarity_boost == value


def test_within_document_factor_at_the_clock():
    engine = TimingEngine(seed=0, warmup_strength=0.10, fatigue_rate=0.03)
    # At time zero the warmup is fully present and fatigue absent.
    assert engine._within_document_factor() == pytest.approx(1.10)
    engine._active_ms = 600_000.0  # ten minutes of active typing
    engine._fatigue_ms = 600_000.0
    expected_fatigue = 1.0 + (te._FATIGUE_SATURATION_MULT * 0.03) * (
        1.0 - math.exp(-600_000.0 / te._FATIGUE_TAU_MS)
    )
    assert engine._within_document_factor() == pytest.approx(
        expected_fatigue * (1.0 + 0.10 * math.exp(-24.0))
    )
    # Over multi-hour typing fatigue saturates smoothly at 1 + cap.
    engine._fatigue_ms = 1e9
    assert engine._within_document_factor() == pytest.approx(
        1.0 + te._FATIGUE_SATURATION_MULT * 0.03, abs=1e-4
    )
    # Both disabled: no factor and no clock dependence at all.
    plain = TimingEngine(
        seed=0, warmup_strength=0.0, fatigue_rate=0.0
    )
    plain._active_ms = 600_000.0
    plain._fatigue_ms = 600_000.0
    assert plain._within_document_factor() == 1.0


def test_familiarity_speeds_a_repeated_digraph_base():
    engine = TimingEngine(seed=0, familiarity_boost=0.25)
    plain = engine._effective_base("x", "j")
    first_time = engine._effective_base("x", "j", {"ab"})
    repeated = engine._effective_base("x", "j", {"xj"})
    assert first_time == plain
    assert repeated == pytest.approx(plain * 0.75)


@pytest.mark.slow
def test_fatigue_makes_later_intervals_longer(prose):
    # Warmup and familiarity off, so the drift is the only index-dependent
    # effect in the stream. The drift is a document-scale trend and can be
    # masked by a swing of the latent speed in any one seed, so the direction
    # is asserted on the cross-seed mean with a majority cross-check.
    text = prose * LONG_STREAM_REPEATS
    early_means, late_means = [], []
    for seed in SEEDS:
        engine = TimingEngine(seed=seed, warmup_strength=0.0, familiarity_boost=0.0)
        ikis = [t.iki_ms for t in type_out(engine, text)[1:]]
        window = len(ikis) // 10
        early_means.append(statistics.mean(ikis[:window]))
        late_means.append(statistics.mean(ikis[-window:]))

    assert statistics.mean(late_means) > statistics.mean(early_means)
    rising = sum(1 for early, late in zip(early_means, late_means, strict=True) if late > early)
    assert rising >= len(SEEDS) * 3 // 4


@pytest.mark.slow
def test_warmup_makes_the_first_minute_slower(prose):
    # Fatigue and familiarity off; the first fifteen seconds are then slower
    # than the steady state reached a couple of minutes in. A single seed's
    # early window is short enough for the latent process to drown the
    # effect, so - as with fatigue - the direction is asserted across seeds.
    text = prose * 8
    early_means, steady_means = [], []
    for seed in SEEDS:
        engine = TimingEngine(seed=seed, fatigue_rate=0.0, familiarity_boost=0.0)
        clock = 0.0
        early, steady = [], []
        for timing in type_out(engine, text)[1:]:
            if clock < 15_000.0:
                early.append(timing.iki_ms)
            elif 120_000.0 <= clock < 180_000.0:
                steady.append(timing.iki_ms)
            clock += timing.iki_ms
        early_means.append(statistics.mean(early))
        assert steady, f"seed {seed}: stream never reached the steady window"
        steady_means.append(statistics.mean(steady))

    assert statistics.mean(early_means) > statistics.mean(steady_means)
    slower = sum(
        1 for early, steady in zip(early_means, steady_means, strict=True) if early > steady
    )
    assert slower >= len(SEEDS) // 2


@pytest.mark.slow
def test_a_repeated_word_gets_faster_with_familiarity(prose):
    # The word's digraphs are unfamiliar on its first occurrence and cached
    # for every later one. The boost is exaggerated so the direction stands
    # far above the per-window noise.
    word = "quetzal"
    block = len(word) + 1
    ratios = []
    for seed in SEEDS:
        engine = TimingEngine(
            seed=seed, familiarity_boost=0.3,
            warmup_strength=0.0, fatigue_rate=0.0,
        )
        timings = [engine.next_keystroke(c) for c in (word + " ") * 40]
        first = [t.iki_ms for t in timings[1:block]]
        later = [
            t.iki_ms
            for i in range(5, 40)
            for t in timings[i * block + 1:(i + 1) * block]
        ]
        ratios.append(statistics.mean(later) / statistics.mean(first))
    assert statistics.mean(ratios) < 0.85


def test_reset_speed_restarts_the_fatigue_and_warmup_clock(prose):
    engine = TimingEngine(seed=1)
    for char in prose:
        engine.next_keystroke(char)
    assert engine._active_ms > 0.0
    engine.reset_speed()
    assert engine._active_ms == 0.0


def test_reset_speed_keeps_the_familiarity_cache(prose):
    # Familiarity belongs to the document, not the sitting: a rest resets the
    # clock but not the memory of what has been typed.
    engine = TimingEngine(seed=1)
    for char in prose:
        engine.next_keystroke(char)
    assert engine._digraph_counts
    engine.reset_speed()
    assert engine._digraph_counts


def test_disabling_every_dynamic_leaves_first_occurrences_untouched(prose):
    # With all three effects at zero the within-document factor is exactly 1
    # and no digraph is cached, so the stream is the stationary model alone.
    for seed in (0, 1):
        engine = TimingEngine(
            seed=seed, fatigue_rate=0.0, warmup_strength=0.0,
            familiarity_boost=0.0,
        )
        type_out(engine, prose)
        assert engine._digraph_counts == {}
        assert engine._within_document_factor() == 1.0


# --- keyboard geometry stays self-consistent ---------------------------------


def test_no_key_is_on_both_hands():
    assert not (te.LEFT_HAND_KEYS & te.RIGHT_HAND_KEYS)


def test_hand_and_finger_agree_about_every_mapped_key():
    """FINGER_MAP numbers 1-5 left, 6-10 right, 11 thumb.

    'b' used to sit in RIGHT_HAND_KEYS while FINGER_MAP gave it finger 5, a
    left-hand finger. The two disagreeing made the same-finger branch of
    _base_delay unreachable for it, so 'gb' and 'tb' - one finger travelling,
    the slowest digraph class there is - were priced as alternate-hand, the
    fastest.
    """
    engine = TimingEngine(seed=1)
    for key, finger in te.FINGER_MAP.items():
        hand = engine._hand(key)
        if finger == 11:
            expected = "thumb"
        elif 1 <= finger <= 5:
            expected = "left"
        else:
            expected = "right"
        assert hand == expected, (
            f"{key!r} is finger {finger} but _hand says {hand!r}"
        )


def test_same_finger_digraphs_are_priced_as_same_finger():
    """The slowest class has to be reachable for every finger on the board."""
    engine = TimingEngine(seed=1)
    by_finger = {}
    for key, finger in te.FINGER_MAP.items():
        if finger != 11 and key.isalnum():
            by_finger.setdefault(finger, []).append(key)

    for finger, keys in sorted(by_finger.items()):
        if len(keys) < 2:
            continue
        first, second = keys[0], keys[1]
        assert engine._base_delay(first, second) == te.BASE_DELAY_SAME_FINGER, (
            f"{first!r}{second!r} share finger {finger} but are not priced as one"
        )


def test_b_is_a_left_index_key():
    engine = TimingEngine(seed=1)
    assert engine._hand("b") == "left"
    assert te.FINGER_MAP["b"] == te.FINGER_MAP["g"] == te.FINGER_MAP["t"]
    assert engine._base_delay("g", "b") == te.BASE_DELAY_SAME_FINGER
    assert engine._base_delay("b", "n") == te.BASE_DELAY_ALTERNATE_HAND


# --- 5 skill profiles & TypingProfile contract ------------------------------


def test_profile_catalog_and_multipliers_contract():
    assert te.PROFILE_NAMES == ("novice", "slow", "average", "fast", "expert")
    assert te.PROFILE_ORDER == te.PROFILE_NAMES
    assert tuple(te.PROFILES.keys()) == te.PROFILE_NAMES
    assert te.PROFILE_MULTIPLIERS == {
        name: te.PROFILES[name].iki_multiplier for name in te.PROFILE_NAMES
    }
    assert te.PROFILE_MULTIPLIERS["slow"] == 1.5
    assert te.PROFILE_MULTIPLIERS["average"] == 1.0
    assert te.PROFILE_MULTIPLIERS["fast"] == 0.7

    for name in te.PROFILE_NAMES:
        spec = te.get_profile(name)
        assert isinstance(spec, te.TypingProfile)
        assert spec.name == name
        assert spec.label.isascii()
        assert spec.description.isascii()
        assert spec.dwell_floor_ms == te.DWELL_FLOOR

    # Monotonic progression across skill tiers.
    specs = [te.get_profile(n) for n in te.PROFILE_NAMES]
    assert [s.target_wpm for s in specs] == sorted(s.target_wpm for s in specs)
    assert [s.iki_multiplier for s in specs] == sorted(
        (s.iki_multiplier for s in specs), reverse=True
    )
    assert [s.rollover_prob for s in specs] == sorted(s.rollover_prob for s in specs)
    assert [s.dwell_mean_ms for s in specs] == sorted(
        (s.dwell_mean_ms for s in specs), reverse=True
    )


@pytest.mark.parametrize("bad", ["", "pro", "NOVICE", None, 42])
def test_get_profile_rejects_unknown_names(bad):
    with pytest.raises(ValueError, match="unknown profile"):
        te.get_profile(bad)


@pytest.mark.slow
def test_all_five_profiles_are_ordered_and_hit_target_wpm(prose):
    text = prose * 4
    rates = {
        profile: statistics.mean(profile_wpm(profile, text, seed) for seed in SEEDS)
        for profile in te.PROFILE_NAMES
    }
    assert (
        rates["novice"]
        < rates["slow"]
        < rates["average"]
        < rates["fast"]
        < rates["expert"]
    )
    assert rates["novice"] == pytest.approx(26.0, abs=3.5)
    assert rates["slow"] == pytest.approx(35.0, abs=4.0)
    assert rates["average"] == pytest.approx(52.0, abs=2.5)
    assert rates["fast"] == pytest.approx(74.0, abs=5.0)
    assert rates["expert"] == pytest.approx(100.0, abs=10.0)


def test_dwell_is_decoupled_from_iki_multiplier_across_profiles(prose):
    # Dhakal et al. (CHI 2018): dwell shifts only modestly across skill tiers
    # (128 ms novice -> 96 ms expert), never proportionally to iki_multiplier.
    means = {}
    for profile in te.PROFILE_NAMES:
        engine = TimingEngine(profile=profile, seed=7)
        timings = type_out(engine, prose * 4)
        means[profile] = statistics.mean(t.dwell_ms for t in timings)
    assert 118.0 <= means["novice"] <= 142.0
    assert 108.0 <= means["average"] <= 126.0
    assert 86.0 <= means["expert"] <= 108.0
    assert means["novice"] > means["average"] > means["expert"]


def test_rollover_rate_scales_monotonically_with_skill(prose):
    text = prose * 4
    rates = {}
    for profile in te.PROFILE_NAMES:
        engine = TimingEngine(profile=profile, seed=11)
        timings = type_out(engine, text)
        overlaps = sum(
            1
            for prev, curr in pairwise(timings)
            if curr.rollover or curr.iki_ms < prev.dwell_ms
        )
        rates[profile] = overlaps / len(timings)
    assert (
        rates["novice"]
        <= rates["slow"]
        < rates["average"]
        < rates["fast"]
        < rates["expert"]
    )


# --- WPM invariance & two-timescale AR(1) -----------------------------------


@pytest.mark.slow
def test_wpm_is_invariant_across_target_autocorrelation(prose):
    # Exact -0.5 * var_a lognormal mean-drift compensation keeps WPM stable
    # regardless of target_autocorrelation.
    text = prose * 6
    wpms = []
    for target in (0.0, 0.20, 0.35, 0.50):
        rates = []
        for seed in SEEDS:
            engine = TimingEngine(seed=seed, target_autocorrelation=target)
            timings = type_out(engine, text)
            rates.append(keystroke_wpm(timings, len(text)))
        wpms.append(statistics.mean(rates))
    assert max(wpms) - min(wpms) < 2.5


def test_calibrate_mid_stream_does_not_mutate_latent_speed(prose):
    engine = TimingEngine(seed=5, target_autocorrelation=0.4)
    engine.calibrate(prose * 2)
    for ch in prose[:40]:
        engine.next_keystroke(ch)
    before_a = engine._a
    engine.calibrate(prose * 3)
    assert engine._a == before_a


def test_streaming_calibrate_matches_direct_log_base_moments(prose):
    # Verify the O(1)-memory streaming accumulator matches the exact
    # two-pass variance and lag-1 autocorrelation of log(_effective_base).
    engine = TimingEngine(seed=3, target_autocorrelation=0.35)
    text = prose * 2
    logs = []
    prev = None
    prev_prev = None
    prev_shifted = False
    counts: dict[str, int] = {}
    for ch in text:
        if prev is not None:
            logs.append(
                math.log(
                    engine._effective_base(
                        prev,
                        ch,
                        counts,
                        prev_prev_char=prev_prev,
                        prev_shifted=prev_shifted,
                    )
                )
            )
            dg = engine._base_key(prev) + engine._base_key(ch)
            counts[dg] = counts.get(dg, 0) + 1
        prev_prev = prev
        prev = ch
        prev_shifted = engine._needs_shift(ch)

    mean_l = math.fsum(logs) / len(logs)
    ss = math.fsum((x - mean_l) ** 2 for x in logs)
    var_base = ss / len(logs)
    rho_base = (
        math.fsum(
            (logs[i] - mean_l) * (logs[i + 1] - mean_l)
            for i in range(len(logs) - 1)
        )
        / ss
    )
    expected_var_a = max(
        0.0,
        (0.35 * (engine._var_e + var_base) - rho_base * var_base)
        / (engine.phi - 0.35),
    )

    engine.calibrate(text)
    assert engine.var_a == pytest.approx(expected_var_a, rel=1e-9, abs=1e-12)


# --- shifted-Gamma dwell, skewness, autocorrelation & key classes -----------


@pytest.mark.slow
def test_shifted_gamma_dwell_is_positively_skewed():
    engine = TimingEngine(seed=42)
    samples = np.array([engine._sample_dwell() for _ in range(100_000)])
    centered = (samples - samples.mean()) / samples.std()
    skewness = float(np.mean(centered ** 3))
    # Analytic skewness of shifted Gamma(k=14.44) is 2 / sqrt(14.44) ~= 0.526.
    assert skewness == pytest.approx(0.526, abs=0.05)


def test_emitted_dwell_has_positive_autocorrelation_and_pace_coupling(prose):
    text = prose * 6
    acfs = []
    corrs = []
    max_dwell = 0.0
    for seed in range(10):
        engine = TimingEngine(seed=seed)
        timings = type_out(engine, text)
        dwells = np.array([t.dwell_ms for t in timings[1:]])
        ikis = np.array([t.iki_ms for t in timings[1:]])
        acfs.append(float(np.corrcoef(dwells[:-1], dwells[1:])[0, 1]))
        corrs.append(float(np.corrcoef(dwells, ikis)[0, 1]))
        max_dwell = max(max_dwell, float(dwells.max()))
    assert statistics.mean(acfs) > 0.05
    assert statistics.mean(corrs) > 0.05
    assert max_dwell < te.DWELL_MEAN + 8 * te.DWELL_STD


def test_key_class_dwell_ordering():
    engine = TimingEngine(seed=7)
    home_dwells = [engine.next_keystroke("f").dwell_ms for _ in range(400)]
    engine2 = TimingEngine(seed=7)
    enter_dwells = [engine2.next_keystroke("\n").dwell_ms for _ in range(400)]
    assert statistics.mean(home_dwells) < statistics.mean(enter_dwells)


# --- QWERTY biomechanics, spacebar asymmetry, bigrams/trigrams --------------


def test_same_key_repeat_is_faster_than_same_finger_different_key():
    engine = TimingEngine(seed=0)
    # Same finger (left middle): 'e'->'e' repeat vs 'd'->'e' 1-row vs 'c'->'e' 2-row vs 'c'->'3' 3-row.
    repeat = engine._effective_base("e", "e")
    one_row = engine._effective_base("d", "e")
    two_row = engine._effective_base("c", "e")
    three_row = engine._effective_base("c", "3")
    assert repeat < one_row < two_row < three_row


def test_inward_same_hand_roll_is_faster_than_outward_roll():
    engine = TimingEngine(seed=0)
    # Left hand: s(ring)->f(index) inward vs f(index)->s(ring) outward (home row).
    # Right hand: l(ring)->j(index) inward vs j(index)->l(ring) outward (home row).
    assert engine._effective_base("s", "f") < engine._effective_base("f", "s")
    assert engine._effective_base("l", "j") < engine._effective_base("j", "l")


def test_spacebar_word_onset_asymmetry():
    engine = TimingEngine(seed=0)
    to_space = engine._effective_base("d", " ")
    from_space = engine._effective_base(" ", "d")
    assert to_space < from_space


def test_digit_run_adaptation_reduces_number_row_reach_penalty():
    engine = TimingEngine(seed=0)
    # Entering number row ('f' -> '7', alt hands) vs staying in a digit run ('4' -> '7', alt hands).
    entering = engine._effective_base("f", "7")
    continuing = engine._effective_base("4", "7")
    assert continuing < entering


def test_pinky_and_ring_penalties_and_skill_hand_alternation():
    avg = TimingEngine(profile="average", seed=0)
    # Home row opposite hand from 'f': 'j'(index) < 'l'(ring) < ';'(pinky).
    assert (
        avg._effective_base("f", "j")
        < avg._effective_base("f", "l")
        < avg._effective_base("f", ";")
    )

    novice = TimingEngine(profile="novice", seed=0)
    expert = TimingEngine(profile="expert", seed=0)
    # Relative to same-hand diff-finger ('d'->'f'), expert gains more from
    # hand alternation ('f'->'j') than novice does.
    novice_ratio = novice._effective_base("f", "j") / novice._effective_base("d", "f")
    expert_ratio = expert._effective_base("f", "j") / expert._effective_base("d", "f")
    assert expert_ratio < novice_ratio


def test_trigram_boost_and_graded_familiarity():
    engine = TimingEngine(profile="average", seed=0, familiarity_boost=0.20)
    without_trigram = engine._effective_base("h", "e", prev_prev_char="z")
    with_trigram = engine._effective_base("h", "e", prev_prev_char="t")
    assert with_trigram < without_trigram

    # Graded repetition familiarity via count dict approaches full boost smoothly.
    c0 = engine._effective_base("x", "j", {})
    c1 = engine._effective_base("x", "j", {"xj": 1})
    c3 = engine._effective_base("x", "j", {"xj": 3})
    full_set = engine._effective_base("x", "j", {"xj"})
    assert c0 > c1 > c3 > full_set
    assert full_set == pytest.approx(c0 * 0.80)


# --- Shift continuity and lead/lag ------------------------------------------


def test_shift_continuity_and_lead_lag_timings():
    engine = TimingEngine(profile="average", seed=4)
    lead_lo, lead_hi = te.get_profile("average").shift_lead_range_ms
    lag_lo, lag_hi = te.get_profile("average").shift_lag_range_ms

    # Base delay ordering: acquisition > continuous hold > plain, and release > plain.
    plain = engine._effective_base("a", "k")
    acquire = engine._effective_base("a", "K")
    cont_hold = engine._effective_base("A", "K")
    release = engine._effective_base("A", "k")
    assert acquire > cont_hold > plain
    assert release > plain

    # Streaming Shift lead/lag on "aTHEb".
    t_a = engine.next_keystroke("a")
    t_t = engine.next_keystroke("T")
    t_h = engine.next_keystroke("H")
    t_e = engine.next_keystroke("E")
    t_b = engine.next_keystroke("b")

    assert t_a.shift_lead_ms == 0.0 and t_a.shift_lag_ms == 0.0
    assert lead_lo <= t_t.shift_lead_ms <= lead_hi
    assert lag_lo <= t_t.shift_lag_ms <= lag_hi
    # Continuing held Shift run emits zero fresh lead, positive release lag.
    assert t_h.shift_lead_ms == 0.0
    assert lag_lo <= t_h.shift_lag_ms <= lag_hi
    assert t_e.shift_lead_ms == 0.0
    assert lag_lo <= t_e.shift_lag_ms <= lag_hi
    # Unshifted after Shift emits zero lead/lag.
    assert t_b.shift_lead_ms == 0.0 and t_b.shift_lag_ms == 0.0


# --- Backspace burst mechanics & literal '\b' separation --------------------


def test_backspace_burst_acceleration_autorepeat_braking_and_resume():
    initial_ikis = []
    tap_burst_ikis = []
    hold_delay_ikis = []
    autorepeat_ikis = []
    brake_ikis = []
    initial_dwells = []
    tap_burst_dwells = []
    resume_ikis = []
    normal_ikis = []

    for seed in range(25):
        # Short 4-char tap-mode burst: verifies manual tap acceleration & lighter burst dwell.
        tap_eng = TimingEngine(profile="average", seed=seed, warmup_strength=0.0, fatigue_rate=0.0)
        for ch in "hello world ":
            tap_eng.next_keystroke(ch)
        for idx in range(4):
            t = tap_eng.next_keystroke(
                BACKSPACE,
                is_backspace=True,
                role="correction",
                tag="typo_backspace",
                run_index=idx,
                run_length=4,
            )
            if idx == 0:
                initial_ikis.append(t.iki_ms)
                initial_dwells.append(t.dwell_ms)
            else:
                tap_burst_ikis.append(t.iki_ms)
                tap_burst_dwells.append(t.dwell_ms)

        # 12-char revision wipe on expert (90%+ held-repeat): idx 0 reach,
        # idx 1 OS initial typematic delay (300-480ms), idx 2.. repeat ticks
        # (42-55ms), optional visual braking tail, then post-correction resume.
        eng = TimingEngine(profile="expert", seed=seed, warmup_strength=0.0, fatigue_rate=0.0)
        for ch in "hello world ":
            eng.next_keystroke(ch)
        run_len = 12
        run_timings = []
        for idx in range(run_len):
            t = eng.next_keystroke(
                BACKSPACE,
                is_backspace=True,
                role="revision_delete",
                tag="revision_backspace",
                run_index=idx,
                run_length=run_len,
            )
            assert t.dwell_ms >= te.DWELL_FLOOR
            run_timings.append(t)

        if eng._bs_run_held:
            hold_delay_ikis.append(run_timings[1].iki_ms)
            repeat_end = run_len - eng._bs_brake_tail
            for idx in range(2, repeat_end):
                autorepeat_ikis.append(run_timings[idx].iki_ms)
                # Zero self-clipping: repeat tick strictly exceeds prior dwell.
                assert run_timings[idx].iki_ms > run_timings[idx - 1].dwell_ms
            for idx in range(repeat_end, run_len):
                brake_ikis.append(run_timings[idx].iki_ms)

        # First resumed char gets post-correction return-to-home slowing.
        t_resume = eng.next_keystroke("t")
        resume_ikis.append(t_resume.iki_ms)

        # Compare against a matched engine that never backspaced.
        ctrl = TimingEngine(profile="expert", seed=seed, warmup_strength=0.0, fatigue_rate=0.0)
        for ch in "hello world ":
            ctrl.next_keystroke(ch)
        normal_ikis.append(ctrl.next_keystroke("t").iki_ms)

    assert statistics.mean(tap_burst_ikis) < statistics.mean(initial_ikis)
    assert statistics.mean(tap_burst_dwells) < statistics.mean(initial_dwells)
    assert len(hold_delay_ikis) >= 15
    assert all(250.0 <= v <= 550.0 for v in hold_delay_ikis)
    assert all(42.0 <= v <= 56.0 for v in autorepeat_ikis)
    assert brake_ikis and statistics.mean(brake_ikis) > statistics.mean(autorepeat_ikis) * 2.0
    assert statistics.mean(resume_ikis) > statistics.mean(normal_ikis) * 1.15


def test_literal_backspace_character_is_separated_from_delete_burst():
    # Passing is_backspace=False for literal '\b' must NOT engage delete-burst
    # acceleration, OS auto-repeat, or post-correction resume slowing.
    lit_ikis = []
    del_ikis = []
    for seed in range(20):
        e_lit = TimingEngine(profile="average", seed=seed, warmup_strength=0.0, fatigue_rate=0.0)
        e_del = TimingEngine(profile="average", seed=seed, warmup_strength=0.0, fatigue_rate=0.0)
        e_lit.next_keystroke("a")
        e_del.next_keystroke("a")
        for idx in range(8):
            lit_ikis.append(
                e_lit.next_keystroke(
                    BACKSPACE, is_backspace=False, run_index=idx, run_length=8
                ).iki_ms
            )
            del_ikis.append(
                e_del.next_keystroke(
                    BACKSPACE, is_backspace=True, run_index=idx, run_length=8
                ).iki_ms
            )
    assert statistics.mean(lit_ikis) > statistics.mean(del_ikis) * 1.5
    assert min(lit_ikis) > 50.0


# --- Same-finger physical flight floor & public finger_of -------------------


def test_same_finger_non_repeat_enforces_physical_flight_floor():
    # Use expert profile (fastest IKIs) on dense same-finger non-repeat pairs.
    stream = "dededefrfrujukiklolodededefrfrjuju" * 10
    for profile in te.PROFILE_NAMES:
        spec = te.get_profile(profile)
        engine = TimingEngine(profile=profile, seed=3)
        prev_char = None
        prev_dwell = None
        for ch in stream:
            timing = engine.next_keystroke(ch)
            if prev_char is not None and prev_dwell is not None:
                pf, cf = te.finger_of(prev_char), te.finger_of(ch)
                if pf == cf and pf not in (0, 11) and prev_char != ch:
                    assert timing.iki_ms >= prev_dwell + spec.min_same_finger_flight_ms - 1e-9
                    assert not timing.rollover
            prev_char = ch
            prev_dwell = timing.dwell_ms


def test_public_finger_of_matches_engine_methods():
    samples = ["a", "A", "!", " ", "\t", "\n", "\r", BACKSPACE, "b", "n", "日"]
    # Touch-typing profiles (fast/expert) match the canonical 10-finger map exactly.
    for prof in ("fast", "expert"):
        engine = TimingEngine(profile=prof, seed=0)
        for ch in samples:
            assert te.finger_of(ch) == engine.finger_of(ch) == engine._finger(ch)
    # Every profile agrees between engine.finger_of and engine._finger.
    for prof in te.PROFILE_NAMES:
        engine = TimingEngine(profile=prof, seed=0)
        for ch in samples:
            assert engine.finger_of(ch) == engine._finger(ch)


# --- Additional validation edge cases ---------------------------------------


@pytest.mark.parametrize("bad_seed", [-1, -100, True, False, 1.5, "42"])
def test_validate_seed_rejects_invalid_values(bad_seed):
    with pytest.raises(ValueError, match="seed"):
        te.validate_seed(bad_seed)
    with pytest.raises(ValueError, match="seed"):
        TimingEngine(seed=bad_seed)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"phi": 0.0}, "phi"),
        ({"phi": 1.0}, "phi"),
        ({"phi": True}, "phi"),
        ({"phi": float("nan")}, "phi"),
        ({"target_autocorrelation": float("nan")}, "target_autocorrelation"),
        ({"target_autocorrelation": float("inf")}, "target_autocorrelation"),
        ({"target_autocorrelation": True}, "target_autocorrelation"),
        ({"fatigue_rate": te.MAX_FATIGUE_RATE + 0.1}, "fatigue_rate"),
        ({"warmup_strength": float("inf")}, "warmup_strength"),
        ({"familiarity_boost": float("nan")}, "familiarity_boost"),
    ],
)
def test_timing_engine_validation_edge_cases(kwargs, match):
    with pytest.raises(ValueError, match=match):
        TimingEngine(**kwargs)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"run_index": -1}, "run_index"),
        ({"run_index": True}, "run_index"),
        ({"run_length": 0}, "run_length"),
        ({"run_length": -2}, "run_length"),
        ({"run_length": False}, "run_length"),
    ],
)
def test_next_keystroke_rejects_invalid_run_bounds(kwargs, match):
    engine = TimingEngine(seed=0)
    with pytest.raises(ValueError, match=match):
        engine.next_keystroke("a", **kwargs)


def test_non_adjacent_same_finger_presses_clear_earlier_release():
    # Extreme autocorrelation + fatigue can drive intervening opposite-hand IKIs
    # down to MIN_IKI_MS (15 ms); per-finger release tracking ensures the later
    # same-finger keydown still clears the earlier key's scheduled release.
    text = "The Quick Brown Fox Jumps Over The Lazy Dog. Hey! Why? Yes, No. Aha!"
    for target in (0.85, 0.8999):
        engine = TimingEngine(
            profile="novice",
            seed=1751,
            fatigue_rate=10.0,
            target_autocorrelation=target,
        )
        engine.calibrate(text)
        spec = engine.profile_spec
        clock = 0.0
        last_release_by_finger: dict[int, tuple[float, str]] = {}
        prev_finger = 0
        prev_key = ""
        for idx, ch in enumerate(text):
            timing = engine.next_keystroke(ch)
            if idx > 0:
                clock += timing.iki_ms
            if timing.prev_overlap_ms > 0.0 and prev_finger > 0:
                prev_rel, prev_k = last_release_by_finger[prev_finger]
                last_release_by_finger[prev_finger] = (
                    max(prev_rel, clock + timing.prev_overlap_ms),
                    prev_k,
                )
            finger = te.finger_of(ch)
            base_k = te._base_key_of(ch)
            if finger > 0 and finger in last_release_by_finger:
                prev_rel, prev_k = last_release_by_finger[finger]
                min_flight = (
                    spec.min_same_finger_flight_ms
                    if prev_k != base_k
                    else 0.5 * spec.min_same_finger_flight_ms
                )
                assert clock >= prev_rel + min_flight - 1e-9
            if finger > 0:
                last_release_by_finger[finger] = (clock + timing.dwell_ms, base_k)
            prev_finger = finger
            prev_key = base_k
        assert prev_key


def test_reset_context_and_reset_speed_clear_finger_release_tracking():
    engine = TimingEngine(profile="average", seed=5)
    for ch in "hello world":
        engine.next_keystroke(ch)
    assert engine._finger_release_ms
    assert engine._key_release_ms

    engine.reset_context()
    assert engine._finger_release_ms == {}
    assert engine._key_release_ms == {}

    for ch in "hello world":
        engine.next_keystroke(ch)
    assert engine._finger_release_ms
    assert engine._active_ms > 0.0

    engine.reset_speed()
    assert engine._active_ms == 0.0
    assert engine._finger_release_ms == {}
    assert engine._key_release_ms == {}
    # Next same-finger keystroke must not inflate from stale pre-reset release times.
    after_reset = engine.next_keystroke("d")
    assert after_reset.iki_ms < 5_000.0


def test_literal_backspace_does_not_poison_prev_key_or_calibrate():
    engine = TimingEngine(profile="average", seed=3)
    engine.next_keystroke("a", is_backspace=False)
    engine.next_keystroke(BACKSPACE, is_backspace=False)
    assert engine.prev_key is None
    assert engine._prev_prev_key is None
    # Typing right-pinky 'p' next must not inherit a Backspace->'p' digraph.
    engine.next_keystroke("p", is_backspace=False)
    assert f"{BACKSPACE}p" not in engine._digraph_counts

    # calibrate() handles literal '\b' safely in both mixed and pure streams.
    mixed = TimingEngine(seed=5)
    mixed.calibrate("hello world \b hello world " * 4)
    assert math.isfinite(mixed.var_a) and mixed.var_a >= 0.0

    pure = TimingEngine(seed=5)
    before = pure.var_a
    pure.calibrate(BACKSPACE * 50)
    assert pure.var_a == before


def test_crlf_avoids_same_finger_enter_to_enter_penalty():
    engine = TimingEngine(profile="novice", seed=1)
    crlf_base = engine._effective_base("\r", "\n")
    enter_repeat_base = engine._effective_base("\n", "\n")
    assert crlf_base < enter_repeat_base * 0.5

    # Across novice profile (slowest), '\r' -> '\n' must not suffer ~700ms penalty.
    crlf_ikis = []
    for seed in range(20):
        eng = TimingEngine(profile="novice", seed=seed, warmup_strength=0.0, fatigue_rate=0.0)
        t_cr = eng.next_keystroke("\r", is_backspace=False)
        t_lf = eng.next_keystroke("\n", is_backspace=False)
        assert t_lf.iki_ms >= t_cr.dwell_ms
        crlf_ikis.append(t_lf.iki_ms)
    assert statistics.mean(crlf_ikis) < 300.0


def test_needs_shift_is_ascii_only_us_qwerty():
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        assert TimingEngine._needs_shift(ch)
    for ch in te.SHIFTED_CHARS:
        assert TimingEngine._needs_shift(ch)
    for ch in ("É", "Ü", "Б", "Ω", "a", "1", "", "AB"):
        assert not TimingEngine._needs_shift(ch)

    engine = TimingEngine(profile="average", seed=2)
    t_unicode_upper = engine.next_keystroke("É")
    assert t_unicode_upper.shift_lead_ms == 0.0
    assert t_unicode_upper.shift_lag_ms == 0.0


def test_backspace_burst_gumbel_cumulant_is_unbiased():
    engine = TimingEngine(profile="novice", seed=42)
    expected_mu = engine._noise_cumulant(0.45)
    assert engine._mu_e_burst == pytest.approx(expected_mu, rel=1e-12)
    assert engine._mu_e == pytest.approx(engine._noise_cumulant(1.0), rel=1e-12)

    # Monte Carlo verification: E[exp(0.45 * e - _mu_e_burst)] == 1.0 and E[exp(e - _mu_e)] == 1.0.
    raw_draws = [engine._sample_noise() for _ in range(50_000)]
    burst_draws = [math.exp(0.45 * e - engine._mu_e_burst) for e in raw_draws]
    full_draws = [math.exp(e - engine._mu_e) for e in raw_draws]
    assert statistics.mean(burst_draws) == pytest.approx(1.0, abs=0.015)
    assert statistics.mean(full_draws) == pytest.approx(1.0, abs=0.015)


def test_dead_write_only_attributes_are_removed():
    engine = TimingEngine(seed=1)
    assert not hasattr(engine, "_familiar_digraphs")
    assert not hasattr(engine, "_innovation_sd")
