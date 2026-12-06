"""Forensic motor, spectral (1/f LRTC), biometric, rollover, OS auto-repeat,
post-error slowing, lexical/syllable, fatigue, and HID polling realism tests.
"""

from itertools import pairwise
import math
import statistics

import numpy as np
import pytest

from typepyyy import benchmark
from typepyyy import macro_scripter as ms
from typepyyy import pipeline
from typepyyy import timing_engine as te
from typepyyy.macro_scripter import ScriptEvent
from typepyyy.pipeline import build_timeline, generate, reconstruct
from typepyyy.timing_engine import TimingEngine

from conftest import EDGE_CASES


VARIED_LONG_PROSE = (
    "Academic integrity depends on evidence that a piece of writing was "
    "actually composed by the person who submitted it. The process leaves "
    "traces that a finished document does not: the pauses where the writer "
    "was thinking, the sentences that were written and then taken back, the "
    "gaps where they stopped for a while and came back to it. "
    "The scientist carefully examined the experimental protocol before "
    "writing her detailed summary of the findings. Human motor control "
    "relies on parallel preparation across fingers while higher-level "
    "cognitive planning pauses at phrase and clause boundaries. Over "
    "extended sessions, fatigue gradually accumulates and slows motor "
    "execution, whereas brief breaks allow partial exponential recovery. "
    "Each individual typist develops an idiosyncratic biomechanical "
    "signature reflected in finger-specific hold durations and preferred "
    "digraph rhythms. When an accidental slip occurs during rapid text "
    "production, implicit monitoring slows the immediate subsequent "
    "keystrokes before conscious repair begins. "
) * 4


def _dfa1(series) -> float:
    """First-order Detrended Fluctuation Analysis (DFA-1) scaling exponent."""
    x = np.asarray(series, dtype=float)
    x = x - x.mean()
    y = np.cumsum(x)
    n = len(y)
    sizes = np.unique(np.geomspace(12, max(24, n // 4), num=20).astype(int))
    sizes = sizes[sizes >= 12]
    flucts: list[float] = []
    valid: list[int] = []
    for s in sizes:
        n_seg = n // s
        if n_seg < 2:
            continue
        segs = y[:n_seg * s].reshape(n_seg, s)
        t = np.arange(s, dtype=float)
        t_mean = t.mean()
        t_var = float(np.sum((t - t_mean) ** 2))
        y_mean = segs.mean(axis=1, keepdims=True)
        slope = np.sum((segs - y_mean) * (t - t_mean), axis=1, keepdims=True) / t_var
        trend = y_mean + slope * (t - t_mean)
        rms = float(np.sqrt(np.mean((segs - trend) ** 2)))
        if rms > 0.0:
            flucts.append(rms)
            valid.append(int(s))
    slope_fit, _ = np.polyfit(np.log(valid), np.log(flucts), 1)
    return float(slope_fit)


def _hand_from_canon_finger(finger: int) -> str:
    if finger == 11:
        return "thumb"
    if 1 <= finger <= 4:
        return "left"
    if 7 <= finger <= 10:
        return "right"
    return "unknown"


# --- 1. 4-Pole 1/f^alpha LRTC Cascade & Slow Dwell Pole ---------------------


def test_lrtc_four_pole_exact_persistence_across_phi_range():
    for phi in (0.30, 0.65, 0.80, 0.90, 0.96, 0.99):
        engine = TimingEngine(seed=1, phi=phi, target_autocorrelation=phi * 0.4)
        assert len(engine._pole_phis) == 4
        assert len(engine._pole_weights) == 4
        assert math.fsum(engine._pole_weights) == pytest.approx(1.0, abs=1e-12)
        eff_phi = math.fsum(
            w * p
            for w, p in zip(engine._pole_weights, engine._pole_phis, strict=True)
        )
        assert eff_phi == pytest.approx(phi, abs=1e-9)
        assert list(engine._pole_phis) == sorted(engine._pole_phis)


@pytest.mark.slow
def test_lrtc_cascade_achieves_pink_noise_dfa_and_long_range_acf():
    long_essay = VARIED_LONG_PROSE * 2
    dfas = []
    acf1s, acf2s, acf5s, acf20s, acf50s = [], [], [], [], []
    for seed in range(15):
        rec = generate(
            long_essay,
            profile="average",
            seed=seed,
            typo_rate=0.0,
            r_burst_probability=0.0,
            structural_revision_rate=0.0,
            session_chars=100_000,
        )
        motor = [
            k["motor_iki_ms"]
            for k in rec["keystrokes"][1:]
            if k["motor_iki_ms"] > 0.0
        ]
        segs = [motor]
        dfas.append(_dfa1([math.log(v) for v in motor]))
        acf1s.append(benchmark.lag_autocorrelation_segments(segs, 1))
        acf2s.append(benchmark.lag_autocorrelation_segments(segs, 2))
        acf5s.append(benchmark.lag_autocorrelation_segments(segs, 5))
        acf20s.append(benchmark.lag_autocorrelation_segments(segs, 20))
        acf50s.append(benchmark.lag_autocorrelation_segments(segs, 50))

    mean_dfa = statistics.mean(dfas)
    m1 = statistics.mean(acf1s)
    m2 = statistics.mean(acf2s)
    m5 = statistics.mean(acf5s)
    m20 = statistics.mean(acf20s)
    m50 = statistics.mean(acf50s)

    assert 0.68 <= mean_dfa <= 0.88, f"DFA-1 out of band: {mean_dfa:.3f}"
    assert m1 > m2 > m5 > m20 > m50
    assert m20 > 0.05, f"lag-20 ACF too weak: {m20:.3f}"
    assert m50 > 0.02, f"lag-50 ACF too weak: {m50:.3f}"


def test_slow_dwell_pole_produces_gentle_long_range_dwell_drift():
    lag1s, lag5s = [], []
    means, stds = [], []
    for seed in range(10):
        rec = generate(
            VARIED_LONG_PROSE[:2200],
            profile="average",
            seed=seed,
            typo_rate=0.0,
            r_burst_probability=0.0,
            structural_revision_rate=0.0,
            session_chars=100_000,
        )
        dwells = [k["dwell_ms"] for k in rec["keystrokes"]]
        means.append(statistics.mean(dwells))
        stds.append(statistics.stdev(dwells))
        arr = np.asarray(dwells, dtype=float)
        lag1s.append(float(np.corrcoef(arr[:-1], arr[1:])[0, 1]))
        lag5s.append(float(np.corrcoef(arr[:-5], arr[5:])[0, 1]))

    assert statistics.mean(lag1s) > 0.08
    assert statistics.mean(lag5s) > 0.02
    assert 112.0 <= statistics.mean(means) <= 122.0
    assert 17.0 <= statistics.mean(stds) <= 28.0


# --- 2. Mechanistic Cliff-Free Co-Articulation Rollover ---------------------


@pytest.mark.slow
def test_cliff_free_coarticulation_rollover_and_same_hand_rolls():
    rollover_by_profile: dict[str, float] = {}
    sh_df_ro_by_profile: dict[str, float] = {}

    for prof in te.PROFILE_NAMES:
        spec = te.get_profile(prof)
        dwell_cap = spec.dwell_mean_ms + 4.2 * spec.dwell_std_ms
        b15_40 = 0
        b40_65 = 0
        tot_ro, sh_ro, sf_ro = [], [], []
        for seed in range(6):
            rec = generate(
                VARIED_LONG_PROSE,
                profile=prof,
                seed=seed,
                typo_rate=0.0,
                r_burst_probability=0.0,
                structural_revision_rate=0.0,
                session_chars=100_000,
            )
            ks = rec["keystrokes"]
            # No dwell ever stretched past _dwell_cap or clipped below floor.
            assert min(k["dwell_ms"] for k in ks) >= spec.dwell_floor_ms
            assert max(k["dwell_ms"] for k in ks) <= dwell_cap + 1e-2

            ro_n = tr_n = sh_r = sh_t = sf_r = sf_t = 0
            for prev, curr in pairwise(ks):
                if (
                    curr["motor_iki_ms"] <= 0.0
                    or curr["iki_ms"] - curr["motor_iki_ms"] > 1.0
                ):
                    continue
                tr_n += 1
                fl = curr["flight_ms"]
                if fl < 0.0:
                    ro_n += 1
                if 15.0 < fl <= 40.0:
                    b15_40 += 1
                elif 40.0 < fl <= 65.0:
                    b40_65 += 1

                pf = te.finger_of(prev["char"])
                cf = te.finger_of(curr["char"])
                ph = _hand_from_canon_finger(pf)
                ch = _hand_from_canon_finger(cf)
                if pf > 0 and cf > 0:
                    if pf == cf:
                        sf_t += 1
                        if fl < 0.0:
                            sf_r += 1
                    elif ph == ch and ph in ("left", "right"):
                        sh_t += 1
                        if fl < 0.0:
                            sh_r += 1
            tot_ro.append(ro_n / tr_n)
            sh_ro.append(sh_r / sh_t if sh_t else 0.0)
            sf_ro.append(sf_r / sf_t if sf_t else 0.0)

        cliff_ratio = b15_40 / max(1, b40_65)
        assert 0.65 <= cliff_ratio <= 1.50, (
            f"{prof} flight cliff ratio {cliff_ratio:.3f} out of [0.65, 1.50]"
        )
        assert max(sf_ro) == 0.0, f"{prof} had same-finger rollover"
        rollover_by_profile[prof] = statistics.mean(tot_ro)
        sh_df_ro_by_profile[prof] = statistics.mean(sh_ro)

    # Monotone rollover scaling across all 5 skill tiers.
    assert (
        rollover_by_profile["novice"]
        < rollover_by_profile["slow"]
        < rollover_by_profile["average"]
        < rollover_by_profile["fast"]
        < rollover_by_profile["expert"]
    )
    # Dhakal et al. (CHI 2018) average band & positive same-hand rolls on fast/expert.
    assert 0.18 <= rollover_by_profile["average"] <= 0.32
    assert rollover_by_profile["fast"] >= 0.35
    assert rollover_by_profile["expert"] >= 0.50
    assert sh_df_ro_by_profile["fast"] >= 0.08
    assert sh_df_ro_by_profile["expert"] >= 0.12
    assert sh_df_ro_by_profile["novice"] < 0.03


# --- 3. Finite-Moment Motor Noise & Stochastic Jittered Clearances ----------


def test_finite_moment_motor_noise_no_freak_glitches_on_novice_and_slow():
    for prof in ("novice", "slow"):
        engine = TimingEngine(profile=prof, seed=42)
        draws = [engine._sample_noise() for _ in range(50_000)]
        assert statistics.mean(draws) == pytest.approx(0.0, abs=0.01)
        assert statistics.pvariance(draws) == pytest.approx(engine._var_e, rel=0.05)

        exp_draws = np.exp(np.asarray(draws) - engine._mu_e)
        assert float(exp_draws.mean()) == pytest.approx(1.0, abs=0.015)
        centered = (exp_draws - exp_draws.mean()) / exp_draws.std()
        skew = float(np.mean(centered ** 3))
        kurt = float(np.mean(centered ** 4))
        assert 1.0 <= skew <= 3.2
        assert 4.5 <= kurt <= 25.0

        # No multi-second freak intra-word glitches on fluent prose.
        rec = generate(
            VARIED_LONG_PROSE[:2000],
            profile=prof,
            seed=7,
            typo_rate=0.0,
            r_burst_probability=0.0,
            structural_revision_rate=0.0,
            session_chars=100_000,
        )
        max_motor = max(k["motor_iki_ms"] for k in rec["keystrokes"][1:])
        assert max_motor < 6_000.0


def test_same_finger_clearance_is_stochastically_jittered_without_dirac_spike():
    stream = "dededefrfrujukiklolodededefrfrjuju" * 15
    spec = te.get_profile("expert")
    engine = TimingEngine(profile="expert", seed=13)
    flights = []
    prev_ch = None
    prev_dwell = None
    for ch in stream:
        t = engine.next_keystroke(ch)
        if prev_ch is not None and prev_dwell is not None:
            pf, cf = engine.finger_of(prev_ch), engine.finger_of(ch)
            if pf == cf and pf not in (0, 11) and prev_ch != ch:
                fl = t.iki_ms - prev_dwell
                assert fl >= spec.min_same_finger_flight_ms - 1e-9
                flights.append(fl)
        prev_ch = ch
        prev_dwell = t.dwell_ms

    # Zero Dirac-delta point mass at exact min_same_finger_flight_ms.
    exact_hits = sum(
        1 for fl in flights if abs(fl - spec.min_same_finger_flight_ms) < 1e-6
    )
    assert exact_hits == 0
    # Smooth spread above the floor.
    near_floor = [fl for fl in flights if fl < spec.min_same_finger_flight_ms + 15.0]
    if len(near_floor) >= 10:
        assert len({round(fl, 2) for fl in near_floor}) >= len(near_floor) * 0.7


# --- 4. Authentic OS Backspace Auto-Repeat Mechanics ------------------------


def test_authentic_os_autorepeat_has_initial_typematic_delay_and_zero_self_clipping():
    held_runs_observed = 0
    prefix = [ScriptEvent(ms.OP_TYPE, char=ch) for ch in "hello world today!"]
    run_len = 12

    for seed in range(20):
        script = [
            *prefix,
            ScriptEvent(
                ms.OP_DELETE,
                count=run_len,
                role=ms.ROLE_REVISION_DELETE,
                tag="revision_backspace",
            ),
        ]
        engine = TimingEngine(profile="expert", seed=seed)
        tl = build_timeline(script, engine)
        bs_events = tl.events[len(prefix):]
        assert len(bs_events) == run_len
        assert reconstruct(tl.events) == "hello "

        # Every backspace keystroke strictly obeys dwell >= floor and flight > 0.
        for ev in bs_events:
            assert ev.dwell_ms >= te.DWELL_FLOOR
        for _prev, curr in pairwise(bs_events):
            assert curr.flight_ms > 0.0, f"seed {seed}: self-clipped backspace!"

        # Check held-repeat runs: idx 1 has >= 250 ms OS typematic hold delay,
        # idx 2.. has tight repeat ticks ~42-55 ms with zero self-clipping.
        if bs_events[1].motor_iki_ms >= 250.0:
            held_runs_observed += 1
            assert 250.0 <= bs_events[1].motor_iki_ms <= 550.0
            # Tap #0 dwell was never clipped by tap #1.
            assert bs_events[0].dwell_ms >= 60.0
            repeat_ticks = [
                ev.motor_iki_ms for ev in bs_events[2:run_len - 2]
            ]
            assert all(42.0 <= v <= 56.0 for v in repeat_ticks)

    # Expert hold probability is 0.90+ on 12-char runs, so most seeds hold.
    assert held_runs_observed >= 14


def test_short_backspace_runs_use_manual_tapping_not_os_typematic_delay():
    prefix = [ScriptEvent(ms.OP_TYPE, char=ch) for ch in "hello world"]
    for seed in range(15):
        script = [
            *prefix,
            ScriptEvent(ms.OP_DELETE, count=4, role=ms.ROLE_CORRECTION),
        ]
        tl = build_timeline(script, TimingEngine(profile="expert", seed=seed))
        bs_events = tl.events[len(prefix):]
        # Manual tap #1 on expert should never exhibit a >= 280 ms OS hold delay.
        assert bs_events[1].motor_iki_ms < 260.0


# --- 5. Per-Writer Biometric Persona & Skill-Authentic Finger Maps ----------


def test_biometric_persona_produces_high_split_half_dwell_correlation():
    same_writer_rs = []
    writer_profiles: list[dict[str, float]] = []

    for seed in range(10):
        rec = generate(
            VARIED_LONG_PROSE,
            profile="average",
            seed=seed,
            typo_rate=0.0,
            r_burst_probability=0.0,
            structural_revision_rate=0.0,
            session_chars=100_000,
        )
        ks = rec["keystrokes"]
        mid = len(ks) // 2
        h1: dict[str, list[float]] = {}
        h2: dict[str, list[float]] = {}
        full: dict[str, list[float]] = {}
        for ev in ks[:mid]:
            ch = (ev["char"] or "").lower()
            if "a" <= ch <= "z":
                h1.setdefault(ch, []).append(ev["dwell_ms"])
                full.setdefault(ch, []).append(ev["dwell_ms"])
        for ev in ks[mid:]:
            ch = (ev["char"] or "").lower()
            if "a" <= ch <= "z":
                h2.setdefault(ch, []).append(ev["dwell_ms"])
                full.setdefault(ch, []).append(ev["dwell_ms"])
        common = [c for c in h1 if c in h2 and len(h1[c]) >= 10 and len(h2[c]) >= 10]
        assert len(common) >= 15
        r = float(
            np.corrcoef(
                [statistics.mean(h1[c]) for c in common],
                [statistics.mean(h2[c]) for c in common],
            )[0, 1]
        )
        same_writer_rs.append(r)
        writer_profiles.append(
            {c: statistics.mean(v) for c, v in full.items() if len(v) >= 20}
        )

    assert 0.55 <= statistics.mean(same_writer_rs) <= 0.90
    assert sum(1 for r in same_writer_rs if r >= 0.45) >= 8
    assert min(same_writer_rs) >= 0.35

    # Cross-writer per-letter dwell correlation is much lower than same-writer.
    cross_rs = []
    for i in range(len(writer_profiles)):
        for j in range(i + 1, len(writer_profiles)):
            common = sorted(set(writer_profiles[i]) & set(writer_profiles[j]))
            r = float(
                np.corrcoef(
                    [writer_profiles[i][c] for c in common],
                    [writer_profiles[j][c] for c in common],
                )[0, 1]
            )
            cross_rs.append(r)
    assert statistics.mean(same_writer_rs) > statistics.mean(cross_rs) + 0.25


def test_skill_authentic_finger_maps_are_coarsenings_of_canonical_map():
    letters = "abcdefghijklmnopqrstuvwxyz"
    novice_strategies = set()
    average_strategies = set()

    for seed in range(30):
        nov = TimingEngine(profile="novice", seed=seed)
        slw = TimingEngine(profile="slow", seed=seed)
        avg = TimingEngine(profile="average", seed=seed)
        fst = TimingEngine(profile="fast", seed=seed)
        exp = TimingEngine(profile="expert", seed=seed)

        novice_strategies.add(nov.finger_strategy)
        average_strategies.add(avg.finger_strategy)
        assert slw.finger_strategy == "6-finger"
        assert fst.finger_strategy == "10-finger"
        assert exp.finger_strategy == "10-finger"

        # Novice uses strictly fewer distinct letter fingers than expert.
        nov_fingers = {nov.finger_of(c) for c in letters}
        exp_fingers = {exp.finger_of(c) for c in letters}
        assert len(nov_fingers) <= 4
        assert len(exp_fingers) == 8

        # Novice classifies adjacent same-hand letters like 'a'->'s' as same-finger.
        assert nov._base_delay("a", "s") == te.BASE_DELAY_SAME_FINGER
        assert exp._base_delay("a", "s") == te.BASE_DELAY_SAME_HAND_DIFF_FINGER

        # Strict coarsening: canonical same-finger ALWAYS stays same-finger.
        for eng in (nov, slw, avg, fst, exp):
            for k1, f1 in te.FINGER_MAP.items():
                for k2, f2 in te.FINGER_MAP.items():
                    if f1 == f2:
                        assert eng.finger_of(k1) == eng.finger_of(k2)

    assert novice_strategies == {"2-finger", "4-finger"}
    assert average_strategies == {"8-finger", "10-finger"}


def test_hand_dominance_population_ratio_is_right_dominant():
    right_count = sum(
        1 for seed in range(200) if TimingEngine(seed=seed)._dominant_hand == "right"
    )
    assert 150 <= right_count <= 192  # ~88% right-handed


# --- 6. Active role & tag Context (Post-Error Slowing & Error Kinematics) ---


def test_post_error_slowing_on_correction_spillover_and_rapid_slip_surge():
    baseline_ikis = []
    corr1_ikis, corr2_ikis, corr3_ikis = [], [], []
    spill1_ikis, spill2_ikis = [], []
    slip_ikis, slip_dwells, base_dwells = [], [], []

    for seed in range(80):
        # Baseline fluent "the" after "hello "
        e_base = TimingEngine(profile="average", seed=seed, warmup_strength=0.0, fatigue_rate=0.0)
        for ch in "hello ":
            e_base.next_keystroke(ch, role="text")
        t_b1 = e_base.next_keystroke("t", role="text")
        t_b2 = e_base.next_keystroke("h", role="text")
        t_b3 = e_base.next_keystroke("e", role="text")
        baseline_ikis.append(t_b1.iki_ms)
        base_dwells.append(t_b1.dwell_ms)

        # Post-correction retype "the"
        e_corr = TimingEngine(profile="average", seed=seed, warmup_strength=0.0, fatigue_rate=0.0)
        for ch in "hello ":
            e_corr.next_keystroke(ch, role="text")
        c1 = e_corr.next_keystroke("t", role="correction")
        c2 = e_corr.next_keystroke("h", role="correction")
        c3 = e_corr.next_keystroke("e", role="correction")
        corr1_ikis.append(c1.iki_ms)
        corr2_ikis.append(c2.iki_ms)
        corr3_ikis.append(c3.iki_ms)
        # Rollover suppressed on first 2 correction chars.
        assert not c1.rollover
        assert not c2.rollover

        # Rapid motor slip ("insertion") + inner-loop spillover PES
        e_slip = TimingEngine(profile="average", seed=seed, warmup_strength=0.0, fatigue_rate=0.0)
        for ch in "hello ":
            e_slip.next_keystroke(ch, role="text")
        ts = e_slip.next_keystroke("t", role="typo", tag="insertion")
        sp1 = e_slip.next_keystroke("h", role="text")
        sp2 = e_slip.next_keystroke("e", role="text")
        slip_ikis.append(ts.iki_ms)
        slip_dwells.append(ts.dwell_ms)
        spill1_ikis.append(sp1.iki_ms)
        spill2_ikis.append(sp2.iki_ms)

        assert t_b2.iki_ms > 0 and t_b3.iki_ms > 0

    assert statistics.mean(corr1_ikis) > statistics.mean(baseline_ikis) * 1.12
    assert statistics.mean(slip_ikis) < statistics.mean(baseline_ikis) * 0.96
    assert statistics.mean(slip_dwells) < statistics.mean(base_dwells) * 0.96

    # Also verify spillover PES against matched fluent chars 'h' and 'e'.
    fluent_h, fluent_e = [], []
    for seed in range(80):
        e_fl = TimingEngine(profile="average", seed=seed, warmup_strength=0.0, fatigue_rate=0.0)
        for ch in "hello t":
            e_fl.next_keystroke(ch, role="text")
        fluent_h.append(e_fl.next_keystroke("h", role="text").iki_ms)
        fluent_e.append(e_fl.next_keystroke("e", role="text").iki_ms)
    assert statistics.mean(spill1_ikis) > statistics.mean(fluent_h) * 1.10
    assert statistics.mean(spill2_ikis) > statistics.mean(fluent_e) * 1.04
    assert statistics.mean(corr2_ikis) > statistics.mean(fluent_h) * 1.05


# --- 7. Lexical Complexity Onset & Syllable/Morpheme Boundary Slowing -------


def test_lexical_complexity_onset_contrast_and_novelty_decay():
    func_onsets, content_onsets = [], []
    first_occ, repeat_occ = [], []

    # Same starting letter 'e' after space to eliminate biomechanical confounds!
    for seed in range(25):
        e = TimingEngine(profile="average", seed=seed, warmup_strength=0.0, fatigue_rate=0.0, familiarity_boost=0.0)
        for _ in range(10):
            e.next_keystroke(" ")
            func_onsets.append(
                e.next_keystroke("e", word_context="each", word_pos=0).iki_ms
            )
        e2 = TimingEngine(profile="average", seed=seed, warmup_strength=0.0, fatigue_rate=0.0, familiarity_boost=0.0)
        for rep in range(6):
            e2.next_keystroke(" ")
            iki = e2.next_keystroke("e", word_context="epistemology", word_pos=0).iki_ms
            content_onsets.append(iki)
            if rep == 0:
                first_occ.append(iki)
            elif rep >= 4:
                repeat_occ.append(iki)

    # Complex content word launches substantially slower than function word (+20 to +90 ms).
    delta = statistics.mean(content_onsets) - statistics.mean(func_onsets)
    assert delta >= 20.0, f"lexical onset contrast too small: {delta:.1f} ms"
    # First occurrence of novel content word is slower than later repeats.
    assert statistics.mean(first_occ) > statistics.mean(repeat_occ) + 5.0


def test_syllable_and_morpheme_boundaries_slow_internal_transitions():
    morph_b, _syll_b = te._word_boundaries("understanding")
    assert 5 in morph_b  # under-stand
    assert 10 in morph_b  # stand-ing

    morph_b2, syll_b2 = te._word_boundaries("epistemology")
    assert morph_b2 or syll_b2

    # Compare exact same digraph ('r'->'s' in "understanding" at morpheme boundary
    # index 5 vs non-boundary intra-word position) in _effective_base.
    eng = TimingEngine(profile="average", seed=0)
    at_morph = eng._effective_base(
        "r", "s", word_context="understanding", word_pos=5, include_persona=False
    )
    non_bound = eng._effective_base(
        "r", "s", word_context="person", word_pos=2, include_persona=False
    )
    # "person": per-son has syllable boundary at 3, NOT at 2 ('e'->'r').
    assert at_morph > non_bound * 1.10

    # End-to-end prose test: syllable/morpheme boundary IKIs vs non-boundary IKIs.
    bound_ikis, non_bound_ikis = [], []
    for seed in range(15):
        rec = generate(
            VARIED_LONG_PROSE[:1800],
            profile="average",
            seed=seed,
            typo_rate=0.0,
            r_burst_probability=0.0,
            structural_revision_rate=0.0,
            session_chars=100_000,
        )
        ks = rec["keystrokes"]
        # Reconstruct words from keystrokes
        idx = 0
        while idx < len(ks):
            ch = ks[idx]["char"] or ""
            if ch.isspace():
                idx += 1
                continue
            start = idx
            while idx < len(ks) and not (ks[idx]["char"] or "").isspace():
                idx += 1
            word = "".join(ks[k]["char"] for k in range(start, idx))
            core, offset = te._extract_word_core(word)
            if len(core) >= 6 and core.isascii() and core.isalpha():
                mb, sb = te._word_boundaries(core.lower())
                all_b = mb | sb
                for k in range(start + offset + 1, start + offset + len(core) - 1):
                    cpos = k - (start + offset)
                    m_iki = ks[k]["motor_iki_ms"]
                    if m_iki > 0.0:
                        if cpos in all_b:
                            bound_ikis.append(m_iki)
                        else:
                            non_bound_ikis.append(m_iki)

    assert bound_ikis and non_bound_ikis
    diff_ms = statistics.mean(bound_ikis) - statistics.mean(non_bound_ikis)
    assert diff_ms >= 5.0, f"boundary slowing too weak: {diff_ms:.1f} ms"


# --- 8. Saturating Fatigue, Exponential Break Recovery & Burst Warmup -------


def test_saturating_fatigue_exponential_break_recovery_and_burst_warmup():
    eng = TimingEngine(seed=1, warmup_strength=0.0, fatigue_rate=0.04)
    # Near 10 min, saturating curve closely matches linear initial slope.
    eng._fatigue_ms = 600_000.0
    f_10m = eng._within_document_factor()
    assert 1.030 < f_10m < 1.041
    # Over multi-hour typing (10 hours), saturates cleanly at 1 + cap.
    eng._fatigue_ms = 36_000_000.0
    f_10h = eng._within_document_factor()
    expected_cap = 1.0 + te._FATIGUE_SATURATION_MULT * 0.04
    assert f_10h == pytest.approx(expected_cap, abs=1e-3)
    assert f_10h < 1.25  # Linear model would have exploded to 3.40!

    # Partial exponential recovery across a 15-min break (tau = 900_000 ms).
    eng._fatigue_ms = 1_000_000.0
    eng.reset_fatigue(gap_ms=900_000.0)
    assert eng._fatigue_ms == pytest.approx(1_000_000.0 * math.exp(-1.0), rel=1e-9)
    # Backwards-compatible full reset when gap_ms is None.
    eng.reset_fatigue()
    assert eng._fatigue_ms == 0.0

    # Pipeline passes gap_ms across OP_SESSION_GAP for partial break recovery.
    long_text = "word " * 120
    script = [
        *[ScriptEvent(ms.OP_TYPE, char=c) for c in long_text],
        ScriptEvent(ms.OP_SESSION_GAP, duration_ms=300_000.0),
        ScriptEvent(ms.OP_TYPE, char="a"),
    ]
    eng_pipe = TimingEngine(seed=3, fatigue_rate=0.05)
    build_timeline(script, eng_pipe)
    # 5-min gap retains exp(-300/900) ~= 71.7% of pre-gap fatigue (> 0!).
    assert eng_pipe._fatigue_ms > 10_000.0

    # Burst-onset warmup after pauses >= 1000 ms vs short pauses < 1000 ms.
    long_p_k1, long_p_k2, short_p_k1, short_p_k2 = [], [], [], []
    for seed in range(25):
        e_long = TimingEngine(seed=seed, warmup_strength=0.0, fatigue_rate=0.0)
        e_short = TimingEngine(seed=seed, warmup_strength=0.0, fatigue_rate=0.0)
        e_long.next_keystroke("a")
        e_short.next_keystroke("a")
        e_long.reset_context(pause_ms=1500.0)
        e_short.reset_context(pause_ms=400.0)
        long_p_k1.append(e_long.next_keystroke("t").iki_ms)
        long_p_k2.append(e_long.next_keystroke("h").iki_ms)
        short_p_k1.append(e_short.next_keystroke("t").iki_ms)
        short_p_k2.append(e_short.next_keystroke("h").iki_ms)

    assert statistics.mean(long_p_k1) > statistics.mean(short_p_k1) * 1.09
    assert statistics.mean(long_p_k2) > statistics.mean(short_p_k2) * 1.03


# --- 9. Opt-In USB HID Polling Quantization ---------------------------------


@pytest.mark.parametrize(
    "bad_hz",
    [
        -1.0,
        -125.0,
        1e-306,
        1e-300,
        1e-10,
        0.5,
        100_001.0,
        200_000.0,
        1e308,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        "125",
    ],
)
def test_polling_hz_rejects_invalid_values(bad_hz):
    with pytest.raises(ValueError, match="polling_hz"):
        generate("hello world", seed=1, polling_hz=bad_hz)
    with pytest.raises(ValueError, match="polling_hz"):
        build_timeline([ScriptEvent(ms.OP_TYPE, char="a")], TimingEngine(seed=1), polling_hz=bad_hz)


@pytest.mark.parametrize("polling_hz", [1.0, 125.0, 100_000.0])
def test_polling_hz_reanchors_intervals_with_zero_keystroke_overlaps(polling_hz):
    # Explicit script exercising leading pause, mid-text pause, consecutive
    # pause + session_gap + pause, and trailing pause.
    script = [
        ScriptEvent(ms.OP_PAUSE, duration_ms=180.0, role=ms.ROLE_TEXT),
        *[ScriptEvent(ms.OP_TYPE, char=c) for c in "Hello "],
        ScriptEvent(ms.OP_PAUSE, duration_ms=420.0, role=ms.ROLE_TEXT),
        *[ScriptEvent(ms.OP_TYPE, char=c) for c in "world!"],
        ScriptEvent(ms.OP_PAUSE, duration_ms=250.0, role=ms.ROLE_TEXT),
        ScriptEvent(ms.OP_SESSION_GAP, duration_ms=180_000.0, role=ms.ROLE_TEXT),
        ScriptEvent(ms.OP_PAUSE, duration_ms=310.0, role=ms.ROLE_TEXT),
        *[ScriptEvent(ms.OP_TYPE, char=c) for c in " Again."],
        ScriptEvent(ms.OP_PAUSE, duration_ms=500.0, role=ms.ROLE_TEXT),
    ]
    tl = build_timeline(script, TimingEngine(profile="average", seed=9), polling_hz=polling_hz)
    assert reconstruct(tl.events) == "Hello world! Again."
    assert len(tl.intervals) == 6

    # Leading interval ends at or before the first keydown.
    assert tl.intervals[0].start_ms == 0.0
    assert tl.intervals[0].start_ms + tl.intervals[0].duration_ms <= tl.events[0].keydown_ms + 1e-6

    # Trailing interval starts at or after the final release.
    max_ku = max(e.keyup_ms for e in tl.events)
    assert tl.intervals[-1].start_ms >= max_ku - 1e-6
    assert tl.total_time_ms >= tl.intervals[-1].start_ms + tl.intervals[-1].duration_ms - 1e-6

    # Exact durations preserved and intervals strictly ordered & disjoint.
    assert [iv.duration_ms for iv in tl.intervals] == [
        180.0, 420.0, 250.0, 180_000.0, 310.0, 500.0
    ]
    for prev_iv, curr_iv in pairwise(tl.intervals):
        assert prev_iv.start_ms + prev_iv.duration_ms <= curr_iv.start_ms + 1e-6

    # Zero keystroke-vs-interval overlaps anywhere.
    for iv in tl.intervals:
        iv_s = iv.start_ms
        iv_e = iv_s + iv.duration_ms
        for ev in tl.events:
            assert not (ev.keydown_ms < iv_e - 1e-6 and ev.keyup_ms > iv_s + 1e-6)
    assert min(e.dwell_ms for e in tl.events) >= te.DWELL_FLOOR

    # End-to-end multi-session prose across all 5 profiles at 125 Hz and 1 Hz.
    if polling_hz in (1.0, 125.0):
        sample = benchmark.PROSE * 2
        for prof in te.PROFILE_NAMES:
            rec = generate(
                sample,
                profile=prof,
                seed=4,
                session_chars=180,
                polling_hz=polling_hz,
            )
            ks = rec["keystrokes"]
            ivs = rec["intervals"]
            assert ivs
            for iv in ivs:
                iv_s = iv["start_ms"]
                iv_e = iv_s + iv["duration_ms"]
                for k in ks:
                    assert not (k["keydown_ms"] < iv_e - 1e-6 and k["keyup_ms"] > iv_s + 1e-6)
            for prev_iv, curr_iv in pairwise(ivs):
                assert prev_iv["start_ms"] + prev_iv["duration_ms"] <= curr_iv["start_ms"] + 1e-6
            assert min(k["dwell_ms"] for k in ks) >= te.DWELL_FLOOR
            assert rec["statistics"]["active_time_ms"] == pytest.approx(
                rec["statistics"]["total_time_ms"] - rec["statistics"]["session_gap_ms"],
                abs=0.01,
            )


def test_capitalized_post_pause_word_start_applies_both_shift_and_lexical_scaling():
    cap_func, cap_complex, low_complex = [], [], []
    for seed in range(40):
        e1 = TimingEngine(profile="average", seed=seed, warmup_strength=0.0, fatigue_rate=0.0)
        e2 = TimingEngine(profile="average", seed=seed, warmup_strength=0.0, fatigue_rate=0.0)
        e3 = TimingEngine(profile="average", seed=seed, warmup_strength=0.0, fatigue_rate=0.0)
        e1.reset_context(pause_ms=500.0)
        e2.reset_context(pause_ms=500.0)
        e3.reset_context(pause_ms=500.0)
        cap_func.append(e1.next_keystroke("E", word_context="Each", word_pos=0).iki_ms)
        cap_complex.append(e2.next_keystroke("E", word_context="Epistemology", word_pos=0).iki_ms)
        low_complex.append(e3.next_keystroke("e", word_context="epistemology", word_pos=0).iki_ms)

    assert statistics.mean(cap_complex) > statistics.mean(cap_func) * 1.12
    assert statistics.mean(cap_complex) > statistics.mean(low_complex) * 1.10


def test_polling_hz_125_quantizes_timestamps_and_preserves_all_invariants():
    text = (
        "The quick brown fox jumps over the lazy dog! "
        "Academic integrity depends on process traces.\n\nSecond paragraph."
    )
    rec_raw = generate(text, profile="fast", seed=17, typo_model="rich")
    rec_125 = generate(text, profile="fast", seed=17, typo_model="rich", polling_hz=125.0)
    rec_125_repeat = generate(text, profile="fast", seed=17, typo_model="rich", polling_hz=125.0)

    # Strict determinism & metadata round-trip.
    assert rec_125 == rec_125_repeat
    assert "polling_hz" not in rec_raw["metadata"]
    assert rec_125["metadata"]["polling_hz"] == 125.0

    # Quantized timestamps cluster tightly around the 8.0 ms (125 Hz) grid!
    period = 1000.0 / 125.0
    def _circular_concentration(times_ms: list[float]) -> float:
        angles = [2.0 * math.pi * (t % period) / period for t in times_ms]
        cx = statistics.mean(math.cos(a) for a in angles)
        cy = statistics.mean(math.sin(a) for a in angles)
        return math.hypot(cx, cy)

    r_raw = _circular_concentration([k["keydown_ms"] for k in rec_raw["keystrokes"]])
    r_125 = _circular_concentration([k["keydown_ms"] for k in rec_125["keystrokes"]])
    assert r_125 > 0.85, f"125Hz quantization concentration too low: {r_125:.3f}"
    assert r_125 > r_raw + 0.50

    # Strict physical & reconstruction invariants across quantized stream.
    ks = rec_125["keystrokes"]
    for prev, curr in pairwise(ks):
        assert curr["keydown_ms"] >= prev["keydown_ms"]
        assert curr["flight_ms"] == pytest.approx(
            curr["keydown_ms"] - prev["keyup_ms"], abs=1e-6
        )
    for k in ks:
        assert k["dwell_ms"] >= te.DWELL_FLOOR
        assert k["keyup_ms"] >= k["keydown_ms"]
        assert k["keyup_ms"] - k["keydown_ms"] == pytest.approx(k["dwell_ms"], abs=1e-6)
        assert k["iki_ms"] >= k["motor_iki_ms"] >= 0.0

    assert benchmark.measure_record_realism(rec_125)["same_finger_rollover_rate"] == 0.0

    # Exact reconstruction across tricky Unicode/edge cases under HID quantization.
    for name in ("empty", "crlf", "emoji_zwj", "combining_marks", "literal_backspace"):
        sample = EDGE_CASES[name]
        rec = generate(sample, profile="average", seed=5, polling_hz=125.0)
        buf = []
        for ev in rec["keystrokes"]:
            if ev["kind"] == pipeline.KIND_BACKSPACE:
                buf.pop()
            else:
                buf.append(ev["char"])
        assert "".join(buf) == sample
