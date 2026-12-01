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
    assert benchmark.lag_autocorrelation_segments([], 2) == 0.0
    assert benchmark.lag_autocorrelation_segments([[100.0] * 10], 2) == 0.0
    assert benchmark.lag_autocorrelation_segments([[100.0, 110.0, 120.0]], 5) == 0.0

