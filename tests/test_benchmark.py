"""Tests for typepyyy.benchmark CLI and measurement helpers."""

import json
import math

import pytest

from typepyyy import benchmark
from typepyyy import timing_engine as te


def test_benchmark_rejects_non_positive_repeat():
    with pytest.raises(SystemExit) as excinfo:
        benchmark.main(["--seeds", "1", "--repeat", "0", "--skip-tracking"])
    assert excinfo.value.code == 2


def test_benchmark_rejects_non_positive_seeds():
    with pytest.raises(SystemExit) as excinfo:
        benchmark.main(["--seeds", "0", "--repeat", "1", "--skip-tracking"])
    assert excinfo.value.code == 2


def test_benchmark_help_has_non_empty_description(capsys):
    with pytest.raises(SystemExit) as excinfo:
        benchmark.main(["--help"])
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    assert "Project Typepyyy" in out
    assert "--json" in out


def test_keystroke_wpm_handles_empty_text_cleanly():
    assert benchmark.keystroke_wpm("", "average", 1) == 0.0


def test_achieved_rejects_empty_text_and_invalid_seeds():
    with pytest.raises(ValueError, match="must not be empty"):
        benchmark.achieved(2, "")
    with pytest.raises(ValueError, match="seeds"):
        benchmark.achieved(0, "hello")
    with pytest.raises(ValueError, match="seeds"):
        benchmark.tracking(0)


def test_benchmark_smoke_run_succeeds(capsys):
    rc = benchmark.main(["--seeds", "2", "--repeat", "1", "--skip-tracking"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Typepyyy benchmark" in out
    assert "average profile, keystroke clock" in out
    assert "Per-profile kinematics" in out
    assert "Realism Diagnostics" in out
    for profile in te.PROFILE_NAMES:
        assert profile in out


def _assert_all_numbers_finite(obj, path="root"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_numbers_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_numbers_finite(v, f"{path}[{i}]")
    elif isinstance(obj, bool):
        pass
    elif isinstance(obj, (int, float)):
        assert type(obj) in (int, float), f"{path} leaked {type(obj).__name__}"
        assert math.isfinite(obj), f"{path} is non-finite: {obj!r}"


def test_benchmark_json_output_contains_all_five_profiles_and_digits_corpus(capsys):
    rc = benchmark.main(["--seeds", "2", "--repeat", "1", "--json"])
    assert rc == 0
    raw = capsys.readouterr().out
    payload = json.loads(raw)
    # Strict RFC-8259 JSON round-trip (rejects NaN / Infinity).
    assert json.dumps(payload, allow_nan=False)
    _assert_all_numbers_finite(payload)

    assert payload["profiles_order"] == list(te.PROFILE_NAMES)
    profiles = payload["achieved"]["profiles"]
    assert list(profiles.keys()) == list(te.PROFILE_NAMES)

    expected_profile_fields = {
        "target_wpm",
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
        "dwell_iki_correlation",
        "rollover_rate",
        "deletion_ratio",
        "floor_bin_density",
        "same_finger_rollover_rate",
    }
    for name in te.PROFILE_NAMES:
        assert expected_profile_fields <= set(profiles[name].keys())
        assert profiles[name]["same_finger_rollover_rate"] == 0.0

    # --seeds 2 must run 2 tracking seeds per cell (not 4!).
    tracking_data = payload["tracking"]
    assert tracking_data["seeds"] == 2
    assert "Digits/code heavy" in tracking_data["texts"]
    for target in benchmark.TARGETS:
        row = tracking_data["matrix"][f"{target:.2f}"]
        assert set(row.keys()) == set(benchmark.TEXT_KINDS.keys())
        for val in row.values():
            assert -1.0 <= val <= 1.0


def test_benchmark_small_seeds_respect_tracking_count(capsys):
    assert benchmark._tracking_seed_count(1) == 1
    assert benchmark._tracking_seed_count(2) == 2
    assert benchmark._tracking_seed_count(3) == 3
    assert benchmark._tracking_seed_count(4) == 4
    assert benchmark._tracking_seed_count(8) == 4
    assert benchmark._tracking_seed_count(40) == 10

    rc = benchmark.main(["--seeds", "1", "--repeat", "1", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["tracking"]["seeds"] == 1


def test_benchmark_skip_tracking_sets_json_tracking_to_none_and_supports_rich(capsys):
    rc = benchmark.main(
        ["--seeds", "1", "--repeat", "1", "--typo-model", "rich", "--skip-tracking", "--json"]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["typo_model"] == "rich"
    assert payload["tracking"] is None
    assert list(payload["achieved"]["profiles"].keys()) == list(te.PROFILE_NAMES)
    _assert_all_numbers_finite(payload)


def test_tracking_prints_all_five_text_kinds(capsys):
    data = benchmark.tracking(1)
    out = capsys.readouterr().out
    assert "Autocorrelation tracking, 1 seeds per cell" in out
    for name in benchmark.TEXT_KINDS:
        assert name in out
    assert "Digits/code heavy" in data["texts"]


def test_lag_autocorrelation_segments_edge_cases():
    with pytest.raises(ValueError, match="lag"):
        benchmark.lag_autocorrelation_segments([[100.0, 120.0]], 0)
    with pytest.raises(ValueError, match="lag"):
        benchmark.lag_autocorrelation_segments([[100.0, 120.0]], True)
    assert benchmark.lag_autocorrelation_segments([], 2) == 0.0
    assert benchmark.lag_autocorrelation_segments([[100.0] * 10], 2) == 0.0
    assert benchmark.lag_autocorrelation_segments([[100.0, 110.0, 120.0]], 5) == 0.0

    # Unbiased pooled Pearson across short segments for lag 1 and lag 5.
    assert benchmark.lag_autocorrelation_segments(
        [[1.0, 1.0], [10.0, 10.0]], 1
    ) == pytest.approx(1.0)
    assert benchmark.lag_autocorrelation_segments(
        [[1.0] * 6, [10.0] * 6, [50.0] * 3, [2.0]], 5
    ) == pytest.approx(1.0)


def test_measure_record_realism_excludes_session_gaps_from_iki_shape():
    from typepyyy import pipeline

    rec = pipeline.generate(
        benchmark.PROSE * 2, profile="average", seed=3, session_chars=80
    )
    assert rec["statistics"]["session_gaps"] >= 5
    diag = benchmark.measure_record_realism(rec)
    assert diag["iki_cv"] < 3.0


def test_keystroke_wpm_uses_literal_char_mode_and_prev_overlap(monkeypatch):
    # Literal '\b' must not be timed as a backspace delete burst.
    wpm_lit = benchmark.keystroke_wpm("a" + te.BACKSPACE * 10, "average", 1)
    assert wpm_lit > 0.0

    # When the final keystroke rolls over the previous key with prev_overlap_ms
    # larger than the final dwell_ms, max_release must include prev_overlap_ms.
    class FakeEngine:
        def __init__(self, **_kwargs):
            self._it = iter([
                te.KeyTiming(iki_ms=0.0, dwell_ms=100.0, prev_overlap_ms=0.0),
                te.KeyTiming(iki_ms=100.0, dwell_ms=50.0, prev_overlap_ms=400.0),
            ])

        def calibrate(self, _text):
            pass

        def next_keystroke(self, _char, *, is_backspace=None):
            assert is_backspace is False
            return next(self._it)

    monkeypatch.setattr(te, "TimingEngine", FakeEngine)
    # 2 chars over 500 ms (100 + 400 prev_overlap) -> (2/5)/(0.5/60) = 48.0 WPM.
    assert benchmark.keystroke_wpm("ab", "average", 1) == pytest.approx(48.0)


def test_floor_bin_density_anchored_at_min_iki_ms():
    assert benchmark._floor_bin_density([200.0] * 50) == 0.0
    assert benchmark._floor_bin_density(
        [15.0, 18.0, 20.0, 50.0, 100.0]
    ) == pytest.approx(0.6)


def test_same_finger_rollover_rate_detects_non_adjacent_and_thumb_overlaps():
    base_stats = {
        "wpm_active": 50.0,
        "mean_dwell_ms": 100.0,
        "std_dwell_ms": 10.0,
        "lag1_autocorrelation": 0.3,
        "rollover_rate": 0.2,
        "deletion_ratio": 0.0,
    }
    # Non-adjacent left-middle finger overlap: 'e' (0..200), 'j' (20..60), 'd' (40..80).
    non_adj = {
        "statistics": base_stats,
        "keystrokes": [
            {"kind": "key", "char": "e", "keydown_ms": 0.0, "keyup_ms": 200.0, "dwell_ms": 200.0, "iki_ms": 0.0, "motor_iki_ms": 0.0, "flight_ms": 0.0},
            {"kind": "key", "char": "j", "keydown_ms": 20.0, "keyup_ms": 60.0, "dwell_ms": 40.0, "iki_ms": 20.0, "motor_iki_ms": 20.0, "flight_ms": -180.0},
            {"kind": "key", "char": "d", "keydown_ms": 40.0, "keyup_ms": 80.0, "dwell_ms": 40.0, "iki_ms": 20.0, "motor_iki_ms": 20.0, "flight_ms": -20.0},
        ],
    }
    assert benchmark.measure_record_realism(non_adj)["same_finger_rollover_rate"] == 1.0

    # Non-adjacent thumb (finger 11) overlap: ' ' (0..200), 'a' (20..60), ' ' (40..80).
    thumb_overlap = {
        "statistics": base_stats,
        "keystrokes": [
            {"kind": "key", "char": " ", "keydown_ms": 0.0, "keyup_ms": 200.0, "dwell_ms": 200.0, "iki_ms": 0.0, "motor_iki_ms": 0.0, "flight_ms": 0.0},
            {"kind": "key", "char": "a", "keydown_ms": 20.0, "keyup_ms": 60.0, "dwell_ms": 40.0, "iki_ms": 20.0, "motor_iki_ms": 20.0, "flight_ms": -180.0},
            {"kind": "key", "char": " ", "keydown_ms": 40.0, "keyup_ms": 80.0, "dwell_ms": 40.0, "iki_ms": 20.0, "motor_iki_ms": 20.0, "flight_ms": -20.0},
        ],
    }
    assert benchmark.measure_record_realism(thumb_overlap)["same_finger_rollover_rate"] == 1.0


def test_unused_interval_helper_is_removed():
    assert not hasattr(benchmark, "interval")


@pytest.mark.parametrize(
    ("meta", "same_finger"),
    [
        ({"profile": "novice", "seed": 0}, True),   # 2 fingers
        ({"profile": "novice", "seed": 2}, False),  # 4 fingers
        ({"profile": "novice", "seed": False}, False),
        ({}, False),
    ],
)
def test_record_rollovers_follow_seeded_finger_strategy(meta, same_finger):
    # The a/f overlap is only possible with separate fingers. Legacy records
    # without a usable seed fall back to canonical ten-finger typing.
    events = [
        {"kind": "key", "char": "a", "keydown_ms": 0.0, "keyup_ms": 100.0},
        {
            "kind": "key", "char": "f", "keydown_ms": 80.0, "keyup_ms": 150.0,
            "motor_iki_ms": 80.0, "flight_ms": -20.0,
        },
    ]
    record = {"metadata": meta, "keystrokes": events}
    flat = benchmark.measure_record_realism(record)
    nested = benchmark.measure_forensic_realism(record)
    assert flat["same_finger_rollover_rate"] == float(same_finger)
    for result in (flat, nested):
        assert result["same_hand_diff_finger_rollover_rate"] == float(not same_finger)
    assert benchmark.same_hand_diff_finger_rollover_rate(events) == 1.0


@pytest.mark.parametrize("profile", ["novice", "expert"])
def test_shift_metrics_match_seeded_execution_timeline(profile):
    from typepyyy import emit_common, pipeline

    record = pipeline.generate(
        "A kB cJ mY zN gE xR", profile=profile, seed=42,
        typo_rate=0, r_burst_probability=0, structural_revision_rate=0,
    )
    downs = [
        (offset, payload)
        for offset, edge, payload in emit_common.iter_execution_timeline(record)
        if edge == "down"
    ]
    leads = [
        (downs[i + 1][0] - offset) * 1000
        for i, (offset, payload) in enumerate(downs)
        if payload["kind"] == "modifier"
    ]
    assert len(leads) == 7
    assert benchmark._collect_shift_samples(record)[2] == pytest.approx(leads)
    expected = benchmark._skewness(leads)
    assert benchmark.measure_shift_kinematics(record)[1] == pytest.approx(expected)
    assert benchmark.measure_forensic_realism(record)["shift_lead_skew"] == round(expected, 4)
    assert benchmark.measure_record_realism(record)["shift_lead_skew"] == round(expected, 4)


def test_benchmark_stdout_and_json_include_forensic_telemetry(capsys):
    rc = benchmark.main(
        ["--seeds", "2", "--repeat", "2", "--typo-model", "rich", "--skip-tracking"]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Forensic Realism Telemetry" in out
    assert "Verbatim revision rate" in out
    assert "P-burst word-length shape" in out
    assert "Pause-location hierarchy" in out
    assert "DFA-1 alpha" in out

    rc_json = benchmark.main(
        ["--seeds", "2", "--repeat", "2", "--typo-model", "rich", "--skip-tracking", "--json"]
    )
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert json.dumps(payload, allow_nan=False)
    _assert_all_numbers_finite(payload)

    forensic = payload["achieved"]["forensic"]
    expected_keys = {
        "dfa_alpha",
        "lag20_acf",
        "lag50_acf",
        "flight_cliff_ratio_40ms",
        "same_hand_diff_finger_rollover_rate",
        "verbatim_revision_rate",
        "pause_hierarchy_medians_ms",
        "pause_pct_over_2s",
        "p_burst_cv",
        "p_burst_skew",
        "split_half_key_dwell_r",
        "post_error_slowing_ms",
        "lexical_onset_contrast_ms",
        "autorepeat_delay_valid",
        "shift_side_consistency",
        "shift_lead_skew",
    }
    assert expected_keys <= set(forensic.keys())
    assert set(forensic["pause_hierarchy_medians_ms"].keys()) == {
        "within_word", "between_word", "clause", "sentence", "paragraph",
    }
    assert set(forensic["pause_pct_over_2s"].keys()) == {
        "between_word", "clause", "sentence", "paragraph",
    }


def test_measure_forensic_realism_and_flat_record_realism_contract():
    from typepyyy import pipeline

    text = f"{benchmark.PROSE}\n\n{benchmark.PROSE}"
    rec = pipeline.generate(text, profile="average", typo_model="rich", seed=7)
    flat = benchmark.measure_record_realism(rec)
    assert all(isinstance(v, float) and math.isfinite(v) for v in flat.values())
    for key in (
        "dfa_alpha",
        "lag20_acf",
        "lag50_acf",
        "flight_cliff_ratio_40ms",
        "same_hand_diff_finger_rollover_rate",
        "verbatim_revision_rate",
        "p_burst_cv",
        "p_burst_skew",
        "split_half_key_dwell_r",
        "post_error_slowing_ms",
        "lexical_onset_contrast_ms",
        "autorepeat_delay_valid",
        "shift_side_consistency",
        "shift_lead_skew",
    ):
        assert key in flat

    nested = benchmark.measure_forensic_realism(rec)
    assert isinstance(nested["autorepeat_delay_valid"], bool)
    assert isinstance(nested["pause_hierarchy_medians_ms"], dict)
    assert isinstance(nested["pause_pct_over_2s"], dict)
    # Empty record degrades cleanly without raising.
    empty_forensic = benchmark.measure_forensic_realism({"keystrokes": []})
    assert empty_forensic["dfa_alpha"] == 0.0
    assert empty_forensic["verbatim_revision_rate"] == 0.0
    assert empty_forensic["autorepeat_delay_valid"] is True


def test_forensic_calculators_sanitize_malformed_legacy_and_non_finite_inputs():
    malformed_events = [
        None,
        "bad",
        123,
        {"kind": "key", "char": "a", "iki_ms": None, "motor_iki_ms": None, "role": "text"},
        {"kind": "key", "char": " ", "iki_ms": "bad", "motor_iki_ms": "bad", "role": "text"},
        {
            "kind": "key",
            "char": "b",
            "iki_ms": True,
            "motor_iki_ms": False,
            "dwell_ms": "bad",
            "flight_ms": None,
            "role": "text",
        },
        {
            "kind": "key",
            "char": "c",
            "iki_ms": float("nan"),
            "motor_iki_ms": float("inf"),
            "dwell_ms": float("-inf"),
            "flight_ms": float("nan"),
            "role": "text",
        },
        {"kind": "backspace", "char": None, "iki_ms": None, "motor_iki_ms": "bad"},
    ]
    bad_records = [
        {"keystrokes": None},
        {"keystrokes": "not-a-list"},
        {"keystrokes": [{
            "kind": "key", "char": "A", "keydown_ms": 0,
            "keyup_ms": 10**400, "dwell_ms": 10**400,
        }]},
        {"keystrokes": malformed_events},
        {"keystrokes": malformed_events, "statistics": {"wpm_active": "bad", "mean_dwell_ms": None}},
        None,
        "not-a-dict",
    ]
    for rec in bad_records:
        forensic = benchmark.measure_forensic_realism(rec)
        assert json.dumps(forensic, allow_nan=False)
        _assert_all_numbers_finite(forensic)
        flat = benchmark.measure_record_realism(rec)
        assert json.dumps(flat, allow_nan=False)
        _assert_all_numbers_finite(flat)

    for bad_seq in (None, "bad", 42, malformed_events):
        assert math.isfinite(benchmark.dfa_alpha(bad_seq))
        assert math.isfinite(benchmark.flight_cliff_ratio_40ms(bad_seq))
        assert math.isfinite(benchmark.same_hand_diff_finger_rollover_rate(bad_seq))
        assert math.isfinite(benchmark.verbatim_revision_rate(bad_seq))
        hier = benchmark.measure_pause_hierarchy(bad_seq)
        _assert_all_numbers_finite(hier)
        cv, sk = benchmark.measure_p_burst_shape(bad_seq)
        assert math.isfinite(cv) and math.isfinite(sk)
        assert math.isfinite(benchmark.split_half_key_dwell_r(bad_seq))
        assert math.isfinite(benchmark.post_error_slowing_ms(bad_seq))
        assert math.isfinite(benchmark.lexical_onset_contrast_ms(bad_seq))
        assert isinstance(benchmark.autorepeat_delay_valid(bad_seq), bool)
        sc, sl = benchmark.measure_shift_kinematics(bad_seq)
        assert math.isfinite(sc) and math.isfinite(sl)


def test_pause_hierarchy_backward_scan_matches_reference_and_scales_linearly():
    import time

    sample_text = (
        "Dr. Smith wrote carefully, pausing at clauses; then finished. "
        "Another word  follows.\n\nNext paragraph starts here. "
    )
    events: list[dict] = []
    for idx, ch in enumerate(sample_text):
        events.append({
            "kind": "key",
            "char": ch,
            "role": "text",
            "iki_ms": 120.0 + (idx % 7) * 40.0,
            "motor_iki_ms": 120.0,
        })
    samples = benchmark._collect_pause_hierarchy_samples(events)
    # "Dr." is an abbreviation -> between_word, not sentence.
    assert len(samples["sentence"]) == 1
    assert len(samples["clause"]) == 2
    assert len(samples["paragraph"]) == 1
    assert len(samples["between_word"]) >= 8

    # Linear-time scaling check on ~25k events (must finish well under 0.5 s).
    big_events = events * 220
    t0 = time.perf_counter()
    res = benchmark.measure_pause_hierarchy(big_events)
    elapsed_s = time.perf_counter() - t0
    assert elapsed_s < 0.5, f"pause hierarchy took {elapsed_s:.3f}s (expected O(N))"
    assert res["medians_ms"]["paragraph"] > 0.0


@pytest.mark.parametrize("separator", ["\n\n", "\n \n", "\r\n\r\n", "\u2028\u2028", "\u2029"])
def test_paragraph_latency_is_measured_before_indentation(separator):
    events = [
        {"kind": "key", "char": ch, "role": "text", "iki_ms": 120, "motor_iki_ms": 120}
        for ch in f"A.{separator}\t  B"
    ]
    events[2 + len(separator)]["iki_ms"] = 2700
    result = benchmark.measure_pause_hierarchy(events)
    assert result["medians_ms"]["paragraph"] == 2700
    assert result["pct_over_2s"]["paragraph"] == 100

    # A line break inside a paragraph must not be counted twice on Windows.
    single = events[:2] + [dict(events[0], char=ch) for ch in "\r\n"] + events[-4:]
    assert benchmark.measure_pause_hierarchy(single)["medians_ms"]["paragraph"] == 0


def test_pause_hierarchy_skips_non_key_whitespace_and_keeps_scanning():
    from typepyyy import diagnostics

    events = [
        {"char": " "},
        {"kind": "other", "char": "\n"},
        {"kind": "key", "char": "a", "role": "text"},
        {"kind": "key", "char": " ", "role": "text", "iki_ms": 150, "motor_iki_ms": 150},
        {"kind": "key", "char": "b", "role": "text", "iki_ms": 220, "motor_iki_ms": 200},
    ]
    hierarchy = benchmark.measure_pause_hierarchy(events)
    assert hierarchy["medians_ms"]["between_word"] == 220
    summary = diagnostics.summarize_realism({"keystrokes": events})
    assert summary["pause_hierarchy_medians_ms"]["between_word"] == 220


def test_collect_achieved_does_not_duplicate_forensic_passes(monkeypatch):
    pause_calls = 0
    shift_calls = 0
    orig_pause = benchmark._collect_pause_hierarchy_samples
    orig_shift = benchmark._collect_shift_samples

    def count_pause(events):
        nonlocal pause_calls
        pause_calls += 1
        return orig_pause(events)

    def count_shift(record):
        nonlocal shift_calls
        shift_calls += 1
        return orig_shift(record)

    monkeypatch.setattr(benchmark, "_collect_pause_hierarchy_samples", count_pause)
    monkeypatch.setattr(benchmark, "_collect_shift_samples", count_shift)

    seeds = 2
    data = benchmark.collect_achieved(seeds, f"{benchmark.PROSE}\n\n{benchmark.PROSE}")
    expected_calls = seeds * len(te.PROFILE_NAMES)
    assert pause_calls == expected_calls
    assert shift_calls == expected_calls
    assert "paragraph_pause_over_2s_ok" in data["diagnostics"]

