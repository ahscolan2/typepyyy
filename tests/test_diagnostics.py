"""Tests for diagnostics - Tk-free duration estimators and realism summaries."""

import ast
from itertools import pairwise
import json
from pathlib import Path
import random
import subprocess
import sys

import pytest

from typepyyy import diagnostics
from typepyyy import main
from typepyyy import pipeline
from typepyyy import presets
from typepyyy import timing_engine as te
from typepyyy.emit_common import iter_execution_timeline


def _timeline_end_s(record, *, speed=1.0, max_gap_s=None):
    events = list(iter_execution_timeline(record, speed=speed, max_gap_s=max_gap_s))
    return events[-1][0] if events else 0.0


# --- isolation & hygiene -----------------------------------------------------


def test_diagnostics_module_is_strictly_tk_and_emitter_free():
    source_path = Path(diagnostics.__file__)
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported.isdisjoint({"tkinter", "playwright", "pynput"})

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, typepyyy.diagnostics; "
                "assert 'tkinter' not in sys.modules; "
                "assert 'typepyyy.docs_emitter' not in sys.modules; "
                "assert 'typepyyy.desktop_emitter' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


# --- format_duration_human ---------------------------------------------------


@pytest.mark.parametrize(
    "seconds, expected",
    [
        (0.0, "0.0s"),
        (-5.0, "0.0s"),
        (float("nan"), "0.0s"),
        (float("inf"), "0.0s"),
        (float("-inf"), "0.0s"),
        (True, "0.0s"),
        (0.4, "0.4s"),
        (12.4, "12.4s"),
        (59.94, "59.9s"),
        (59.96, "1m 00s"),
        (65.0, "1m 05s"),
        (135.0, "2m 15s"),
        (3599.6, "1h 00m"),
        (3840.0, "1h 04m"),
        (90000.0, "1d 01h"),
    ],
)
def test_format_duration_human_formats_scales_and_boundaries(seconds, expected):
    rendered = diagnostics.format_duration_human(seconds)
    assert rendered == expected
    assert rendered.isascii()


# --- estimate_replay_duration_s ----------------------------------------------


@pytest.mark.parametrize("profile", te.PROFILE_NAMES)
@pytest.mark.parametrize("speed", [0.5, 1.0, 2.5])
@pytest.mark.parametrize("max_gap_s", [None, 0.0, 0.25, 2.0])
def test_estimate_replay_duration_matches_iter_execution_timeline_across_profiles(
    profile, speed, max_gap_s
):
    record = pipeline.generate(
        "The quick brown fox jumps over the lazy dog.\nSecond line!",
        profile=profile,
        seed=17,
        typo_model="rich",
    )
    expected = _timeline_end_s(record, speed=speed, max_gap_s=max_gap_s)
    actual = diagnostics.estimate_replay_duration_s(
        record, speed=speed, max_gap_s=max_gap_s
    )
    assert actual == pytest.approx(expected, abs=1e-12)

    with_delay = diagnostics.estimate_replay_duration_s(
        record, speed=speed, max_gap_s=max_gap_s, initial_delay_s=5.0
    )
    assert with_delay == pytest.approx(expected + 5.0, abs=1e-12)


@pytest.mark.parametrize("preset", presets.list_presets(), ids=lambda p: p.slug)
def test_estimate_replay_duration_matches_iter_execution_timeline_for_all_presets(preset):
    from typepyyy import gui_state

    record = main.generate_full_output(
        preset.sample_text,
        **gui_state.collect_parameters(preset.to_gui_parameters()),
    )
    expected = _timeline_end_s(
        record, speed=preset.emit_speed, max_gap_s=preset.emit_max_gap_s
    )
    actual = diagnostics.estimate_replay_duration_s(
        record, speed=preset.emit_speed, max_gap_s=preset.emit_max_gap_s
    )
    assert actual == pytest.approx(expected, abs=1e-12)


def test_estimate_replay_duration_edge_cases():
    assert diagnostics.estimate_replay_duration_s({"keystrokes": []}) == 0.0
    assert (
        diagnostics.estimate_replay_duration_s({"keystrokes": []}, initial_delay_s=5.0)
        == 0.0
    )
    assert diagnostics.estimate_replay_duration_s({}, initial_delay_s=5.0) == 0.0

    # Nonzero leading pause + single keystroke.
    single = {
        "keystrokes": [
            {"kind": "key", "char": "a", "keydown_ms": 2500.0, "keyup_ms": 2620.0}
        ]
    }
    assert diagnostics.estimate_replay_duration_s(single) == pytest.approx(
        _timeline_end_s(single), abs=1e-12
    )

    # Overlapping physical repeat where later 'a' clamps earlier 'a' before a gap.
    tricky_repeat = {
        "keystrokes": [
            {"kind": "key", "char": "a", "keydown_ms": 0.0, "keyup_ms": 1000.0},
            {"kind": "key", "char": "b", "keydown_ms": 100.0, "keyup_ms": 200.0},
            {"kind": "key", "char": "A", "keydown_ms": 300.0, "keyup_ms": 350.0},
            {"kind": "key", "char": "c", "keydown_ms": 1000.0, "keyup_ms": 1100.0},
        ]
    }
    for gap in (None, 0.0, 0.05, 0.1, 0.5):
        for speed in (1.0, 2.0):
            assert diagnostics.estimate_replay_duration_s(
                tricky_repeat, speed=speed, max_gap_s=gap
            ) == pytest.approx(
                _timeline_end_s(tricky_repeat, speed=speed, max_gap_s=gap),
                abs=1e-12,
            )

    # Overlapping shifted/unshifted symbol ('!' and '1') + zero-dwell + backspaces.
    shifted_and_zero = {
        "keystrokes": [
            {"kind": "key", "char": "!", "keydown_ms": 10.0, "keyup_ms": 400.0},
            {"kind": "key", "char": "1", "keydown_ms": 50.0, "keyup_ms": 50.0},
            {"kind": "backspace", "char": None, "keydown_ms": 50.0, "keyup_ms": 300.0},
            {"kind": "backspace", "char": None, "keydown_ms": 90.0, "keyup_ms": 120.0},
            {"kind": "key", "char": "z", "keydown_ms": 900.0, "keyup_ms": 950.0},
        ]
    }
    for gap in (None, 0.0, 0.02, 0.2):
        assert diagnostics.estimate_replay_duration_s(
            shifted_and_zero, max_gap_s=gap
        ) == pytest.approx(_timeline_end_s(shifted_and_zero, max_gap_s=gap), abs=1e-12)


def test_estimate_replay_duration_matches_iter_execution_timeline_on_random_streams():
    rng = random.Random(2026)
    alphabet = ["a", "A", "b", "c", "1", "!", " ", None]
    for _ in range(25):
        t = rng.choice([0.0, 50.0, 1200.0])
        ks = []
        for _ in range(rng.randint(1, 30)):
            step = rng.choice([0.0, 15.0, 40.0, 120.0, 600.0, 3000.0])
            t += step
            dwell = rng.choice([0.0, 40.0, 120.0, 500.0, 1200.0])
            ch = rng.choice(alphabet)
            if ch is None:
                ks.append(
                    {"kind": "backspace", "char": None, "keydown_ms": t, "keyup_ms": t + dwell}
                )
            else:
                ks.append(
                    {"kind": "key", "char": ch, "keydown_ms": t, "keyup_ms": t + dwell}
                )
        rec = {"keystrokes": ks}
        for gap in (None, 0.0, 0.08, 0.5):
            speed = rng.choice([0.5, 1.0, 1.75, 3.0])
            assert diagnostics.estimate_replay_duration_s(
                rec, speed=speed, max_gap_s=gap
            ) == pytest.approx(
                _timeline_end_s(rec, speed=speed, max_gap_s=gap), abs=1e-12
            )


def test_estimate_replay_duration_rejects_invalid_inputs():
    rec = {"keystrokes": [{"kind": "key", "char": "a", "keydown_ms": 0.0, "keyup_ms": 50.0}]}
    with pytest.raises(ValueError):
        diagnostics.estimate_replay_duration_s(rec, speed=0.0)
    with pytest.raises(ValueError):
        diagnostics.estimate_replay_duration_s(rec, speed=float("nan"))
    with pytest.raises(ValueError):
        diagnostics.estimate_replay_duration_s(rec, max_gap_s=-0.1)
    with pytest.raises(ValueError):
        diagnostics.estimate_replay_duration_s(rec, initial_delay_s=-1.0)
    with pytest.raises(ValueError):
        diagnostics.estimate_replay_duration_s("not a dict")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        diagnostics.estimate_replay_duration_s({"keystrokes": "bad"})


# --- estimate_typing_duration_s ----------------------------------------------


def test_estimate_typing_duration_monotonic_across_all_five_skills():
    assert diagnostics.estimate_typing_duration_s(0, "average") == 0.0
    with pytest.raises(ValueError, match="char_count"):
        diagnostics.estimate_typing_duration_s(-10, "average")

    durations = [
        diagnostics.estimate_typing_duration_s(500, profile)
        for profile in te.PROFILE_NAMES
    ]
    assert durations == sorted(durations, reverse=True)
    # Strictly decreasing from novice -> slow -> average -> fast -> expert.
    for slower, faster in pairwise(durations):
        assert slower > faster


def test_estimate_typing_duration_responds_to_parameters_and_speed():
    base = diagnostics.estimate_typing_duration_s(500, "average")
    more_typos = diagnostics.estimate_typing_duration_s(500, "average", typo_rate=0.12)
    more_rburst = diagnostics.estimate_typing_duration_s(
        500, "average", r_burst_probability=0.5
    )
    more_struct = diagnostics.estimate_typing_duration_s(
        500, "average", structural_revision_rate=0.25
    )
    capped_zero = diagnostics.estimate_typing_duration_s(
        500, "average", emit_max_gap_s=0.0
    )
    capped_mid = diagnostics.estimate_typing_duration_s(
        500, "average", emit_max_gap_s=0.4
    )
    twice_fast = diagnostics.estimate_typing_duration_s(
        500, "average", emit_speed=2.0
    )
    with_countdown = diagnostics.estimate_typing_duration_s(
        500, "average", emit_speed=2.0, initial_delay_s=5.0
    )

    assert more_typos > base
    assert more_rburst > base
    assert more_struct > base
    assert capped_zero < capped_mid < base
    assert twice_fast == pytest.approx(base / 2.0)
    assert with_countdown == pytest.approx(base / 2.0 + 5.0)

    with pytest.raises(ValueError):
        diagnostics.estimate_typing_duration_s(500, "turbo")
    with pytest.raises(ValueError):
        diagnostics.estimate_typing_duration_s(500, "average", emit_speed=0.0)


# --- summarize_realism & format_realism_report -------------------------------


def test_summarize_realism_and_report_on_rich_record():
    record = main.generate_full_output(
        presets.PARAGRAPH,
        profile="fast",
        seed=42,
        typo_rate=0.08,
        typo_model="rich",
    )
    summary = diagnostics.summarize_realism(
        record, emit_speed=2.0, emit_max_gap_s=3.0, emit_target="desktop"
    )
    # Strict RFC-8259 JSON with zero NaN/Inf or NumPy scalar leaks.
    encoded = json.dumps(summary, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["profile"] == "fast"
    assert decoded["seed"] == 42
    assert decoded["typo_model"] == "rich"
    assert decoded["wpm_active"] > 0.0
    assert decoded["mean_dwell_ms"] > 0.0
    assert decoded["median_dwell_ms"] > 0.0
    assert decoded["mean_iki_ms"] > 0.0
    assert decoded["median_iki_ms"] > 0.0
    assert decoded["mean_motor_iki_ms"] > 0.0
    assert decoded["median_motor_iki_ms"] > 0.0
    assert decoded["burst_count"] >= 1
    assert decoded["initial_delay_s"] == 5.0
    assert isinstance(decoded["error_kinds"], dict)
    assert sum(decoded["error_kinds"].values()) > 0

    expected_dur = diagnostics.estimate_replay_duration_s(
        record, speed=2.0, max_gap_s=3.0, initial_delay_s=5.0
    )
    assert summary["emit_duration_s"] == pytest.approx(round(expected_dur, 3), abs=1e-3)

    docs_summary = diagnostics.summarize_realism(
        record, emit_speed=2.0, emit_max_gap_s=3.0, emit_target="docs"
    )
    assert docs_summary["initial_delay_s"] == 0.0
    assert summary["emit_duration_s"] == pytest.approx(
        docs_summary["emit_duration_s"] + 5.0, abs=0.002
    )

    report_from_record = diagnostics.format_realism_report(
        record, emit_speed=2.0, emit_max_gap_s=3.0, emit_target="desktop"
    )
    report_from_summary = diagnostics.format_realism_report(summary)
    assert report_from_record == report_from_summary
    assert report_from_record.isascii()
    assert "Fast (~74 WPM)" in report_from_record
    assert "Seed: 42" in report_from_record
    assert "Typo model: rich" in report_from_record
    assert "Error kinds:" in report_from_record
    assert "desktop +5s countdown" in report_from_record


def test_summarize_realism_safe_on_empty_minimal_legacy_and_nan_records():
    # Completely empty dict
    empty_summary = diagnostics.summarize_realism({})
    json.dumps(empty_summary, allow_nan=False)
    empty_report = diagnostics.format_realism_report({})
    assert empty_report.isascii()
    assert "Error kinds:" not in empty_report

    # Legacy v1-like record with only original scalar stats and no error_kinds
    legacy_record = {
        "metadata": {"profile": "average", "seed": 7, "input_chars": 2, "input_words": 1},
        "statistics": {
            "total_time_ms": 500.0,
            "active_time_ms": 500.0,
            "session_gap_ms": 0.0,
            "wpm_active": 48.0,
            "wpm_wall_clock": 48.0,
            "keystrokes": 2,
            "character_keystrokes": 2,
            "backspaces": 0,
            "pauses": 1,
            "session_gaps": 0,
            "typo_keystrokes": 0,
            "revision_deleted_chars": 0,
            "deletion_ratio": 0.0,
            "mean_iki_ms": 180.0,
            "mean_motor_iki_ms": 180.0,
            "mean_dwell_ms": 110.0,
            "lag1_autocorrelation": 0.25,
            "rollover_keystrokes": 1,
        },
        "keystrokes": [
            {
                "kind": "key",
                "char": "h",
                "keydown_ms": 0.0,
                "keyup_ms": 120.0,
                "dwell_ms": 120.0,
                "iki_ms": 0.0,
                "motor_iki_ms": 0.0,
                "flight_ms": 0.0,
                "role": "text",
            },
            {
                "kind": "key",
                "char": "i",
                "keydown_ms": 100.0,
                "keyup_ms": 200.0,
                "dwell_ms": 100.0,
                "iki_ms": 100.0,
                "motor_iki_ms": 100.0,
                "flight_ms": -20.0,
                "role": "text",
            },
        ],
        "intervals": [
            {"kind": "pause", "start_ms": 200.0, "duration_ms": 300.0, "role": "text"}
        ],
        "target_text": "hi",
    }
    legacy_summary = diagnostics.summarize_realism(legacy_record)
    json.dumps(legacy_summary, allow_nan=False)
    assert legacy_summary["median_dwell_ms"] == 110.0
    assert legacy_summary["rollover_pct"] == 100.0
    assert legacy_summary["thinking_pauses"] == 1
    assert legacy_summary["burst_count"] == 1
    assert legacy_summary["emit_duration_s"] == pytest.approx(0.2)

    # Corrupted NaN/Infinity values inside statistics are sanitized cleanly.
    nan_record = {
        "metadata": {"profile": "average", "target_autocorrelation": float("nan")},
        "statistics": {
            "wpm_active": float("inf"),
            "mean_dwell_ms": float("nan"),
            "lag1_autocorrelation": float("-inf"),
        },
    }
    sanitized = diagnostics.summarize_realism(nan_record)
    json.dumps(sanitized, allow_nan=False)
    assert sanitized["wpm_active"] == 0.0
    assert sanitized["mean_dwell_ms"] == 0.0
    assert sanitized["target_autocorrelation"] is None


def test_format_realism_report_sanitizes_terminal_escapes_in_all_string_fields():
    forbidden = ("\x1b", "\x07", "\r", "\x9b", "\u202e", "\u2028", "\u2029")

    crafted_record = {
        "metadata": {
            "profile": "evil\x1b[31mred\r\nFAKE: line",
            "typo_model": "rich\x1b]0;title\x07\u202ebidi",
            "seed": "\x1b[2J123",
            "input_chars": 5,
            "input_words": 1,
        },
        "error_kinds": {
            "\x9b31mslip\r\ninjected": 3,
            "osc\x1b]52;c;ZGF0YQ==\x07\u202e": 1,
        },
        "keystrokes": [],
        "intervals": [],
    }
    report_from_record = diagnostics.format_realism_report(crafted_record)
    for bad in forbidden:
        assert bad not in report_from_record
    # Report with Error kinds must have exactly 9 lines (no injected newlines).
    assert len(report_from_record.splitlines()) == 9
    assert "Profile:" in report_from_record
    assert "Error kinds:" in report_from_record

    # Crafted pre-built summary dict (including adversarial string `seed`).
    crafted_summary = diagnostics.summarize_realism({})
    crafted_summary.update(
        {
            "profile": "p\x1b[31m",
            "profile_label": "Evil\x1b[31m\r\nProfile",
            "seed": "42\x1b]0;pwn\x07\u202e",
            "typo_model": "rich\x9b2J\r",
            "error_kinds": {"\x1b[32mkind\r\n": 2},
            "emit_duration_human": "1.0s\x1b[0m",
        }
    )
    report_from_summary = diagnostics.format_realism_report(crafted_summary)
    for bad in forbidden:
        assert bad not in report_from_summary
    assert len(report_from_summary.splitlines()) == 9
    assert "Seed: 42" in report_from_summary


def test_summarize_realism_falls_back_total_time_ms_from_max_keyup_when_statistics_absent():
    no_stats_record = {
        "metadata": {"profile": "average", "seed": 5},
        "keystrokes": [
            {
                "kind": "key",
                "char": "a",
                "keydown_ms": 0.0,
                "keyup_ms": 120.0,
                "dwell_ms": 120.0,
                "iki_ms": 0.0,
                "motor_iki_ms": 0.0,
                "flight_ms": 0.0,
                "role": "text",
            },
            {
                "kind": "key",
                "char": "b",
                "keydown_ms": 2380.0,
                "keyup_ms": 2500.0,
                "dwell_ms": 120.0,
                "iki_ms": 2380.0,
                "motor_iki_ms": 180.0,
                "flight_ms": 2260.0,
                "role": "text",
            },
        ],
        "intervals": [
            {"kind": "pause", "start_ms": 120.0, "duration_ms": 2200.0, "role": "text"},
            {"kind": "session_gap", "start_ms": 1000.0, "duration_ms": 500.0, "role": "text"},
        ],
        "target_text": "ab",
    }
    summary = diagnostics.summarize_realism(no_stats_record)
    json.dumps(summary, allow_nan=False)
    assert summary["total_time_ms"] == 2500.0
    assert summary["session_gap_ms"] == 500.0
    assert summary["active_time_ms"] == 2000.0
    assert summary["pause_time_ratio"] == 1.0
    report = diagnostics.format_realism_report(no_stats_record)
    assert "Active: 2.0s (Wall: 2.5s)" in report

    # Non-finite total_time_ms inside statistics also falls back cleanly.
    nan_total = dict(no_stats_record, statistics={"total_time_ms": float("nan")})
    assert diagnostics.summarize_realism(nan_total)["total_time_ms"] == 2500.0


def test_estimate_replay_duration_matches_iter_execution_timeline_on_1ulp_max_gap_edge_cases():
    # Exact HIGH-2 generated reproducer (novice + rich + session_chars + max_gap_s=0.05).
    rec = pipeline.generate(
        presets.PARAGRAPH,
        profile="novice",
        seed=12,
        typo_model="rich",
        typo_rate=0.06,
        session_chars=120,
    )
    for max_gap_s in (None, 0.0, 0.05, 0.5):
        for speed in (1.0, 2.5):
            assert diagnostics.estimate_replay_duration_s(
                rec, speed=speed, max_gap_s=max_gap_s
            ) == pytest.approx(
                _timeline_end_s(rec, speed=speed, max_gap_s=max_gap_s),
                abs=1e-12,
            )

    # Synthetic 1-ULP boundary: gap-cap followed by same-key repeat & zero-IKI simultaneous key.
    boundary = {
        "keystrokes": [
            {"kind": "key", "char": "x", "keydown_ms": 0.0, "keyup_ms": 100.0},
            {"kind": "key", "char": "y", "keydown_ms": 120.0, "keyup_ms": 87203.1590000015},
            {"kind": "backspace", "char": None, "keydown_ms": 1475641.858, "keyup_ms": 1475686.972},
            {"kind": "backspace", "char": None, "keydown_ms": 1475686.972, "keyup_ms": 1475729.802},
            {"kind": "key", "char": "A", "keydown_ms": 1475686.972, "keyup_ms": 1475750.000},
        ]
    }
    for max_gap_s in (None, 0.0, 0.05, 0.5):
        assert diagnostics.estimate_replay_duration_s(
            boundary, max_gap_s=max_gap_s
        ) == pytest.approx(_timeline_end_s(boundary, max_gap_s=max_gap_s), abs=1e-12)

    # Extreme 1e9/1e12-scale IEEE-754 1-ULP monotonic guard & post-subtraction repeat clamp.
    monotonic_1ulp = {
        "keystrokes": [
            {"kind": "key", "char": "a", "keydown_ms": 0.0, "keyup_ms": 50.0},
            {"kind": "key", "char": "b", "keydown_ms": 1e9 + 0.123, "keyup_ms": 1e9 + 0.123},
            {"kind": "key", "char": "c", "keydown_ms": 1e9 + 0.123, "keyup_ms": 1e9 + 10.123},
        ]
    }
    assert diagnostics.estimate_replay_duration_s(
        monotonic_1ulp, max_gap_s=0.1003
    ) == pytest.approx(_timeline_end_s(monotonic_1ulp, max_gap_s=0.1003), abs=1e-12)

    repeat_1ulp = {
        "keystrokes": [
            {"kind": "key", "char": "x", "keydown_ms": 0.0, "keyup_ms": 50.73},
            {"kind": "key", "char": "a", "keydown_ms": 1e12 + 0.123, "keyup_ms": 1e12 + 50.493},
            {"kind": "key", "char": "a", "keydown_ms": 1e12 + 50.493, "keyup_ms": 1e12 + 50.493},
        ]
    }
    assert diagnostics.estimate_replay_duration_s(
        repeat_1ulp, max_gap_s=0.1
    ) == pytest.approx(_timeline_end_s(repeat_1ulp, max_gap_s=0.1), abs=1e-12)


def test_summarize_realism_computes_fallbacks_lazily_on_complete_v2_records(monkeypatch):
    record = pipeline.generate(
        presets.PARAGRAPH, profile="average", seed=17, typo_model="rich"
    )

    def _fail(*_args, **_kwargs):
        raise AssertionError("fallback scan should not run on complete v2 records")

    monkeypatch.setattr(diagnostics, "_fallback_keystroke_metrics", _fail)
    monkeypatch.setattr(diagnostics, "_fallback_pause_metrics", _fail)

    summary = diagnostics.summarize_realism(record)
    assert summary["keystrokes"] == record["statistics"]["keystrokes"]
    assert summary["wpm_active"] == record["statistics"]["wpm_active"]
    assert summary["lag1_autocorrelation"] == record["statistics"]["lag1_autocorrelation"]


def test_summarize_realism_partial_record_computes_wpm_acf_revision_and_trailing_interval():
    full = pipeline.generate(
        presets.PARAGRAPH,
        profile="average",
        seed=9,
        typo_model="rich",
        r_burst_probability=0.8,
        structural_revision_rate=0.5,
    )
    partial = {
        "metadata": dict(full["metadata"]),
        "keystrokes": list(full["keystrokes"]),
        "intervals": [
            *full["intervals"],
            {
                "kind": "pause",
                "start_ms": full["statistics"]["total_time_ms"],
                "duration_ms": 2000.0,
                "role": "revision",
            },
        ],
        "target_text": full["target_text"],
    }
    summary = diagnostics.summarize_realism(partial)
    assert summary["total_time_ms"] == pytest.approx(
        full["statistics"]["total_time_ms"] + 2000.0, abs=0.01
    )
    assert summary["wpm_active"] > 0.0
    assert summary["wpm_wall_clock"] > 0.0
    assert summary["lag1_autocorrelation"] == pytest.approx(
        full["statistics"]["lag1_autocorrelation"], abs=1e-4
    )
    assert summary["revision_deleted_chars"] == full["statistics"]["revision_deleted_chars"]
    assert summary["revision_deleted_chars"] > 0
    assert summary["revision_pauses"] == full["statistics"]["revision_pauses"] + 1


def test_fallback_keystroke_metrics_guards_rollover_on_idx0_and_invalid_kind():
    fb = diagnostics._fallback_keystroke_metrics(
        [
            {"kind": "modifier", "flight_ms": -50.0, "dwell_ms": 999.0, "keyup_ms": 9999.0},
            {
                "kind": "key",
                "char": "a",
                "keydown_ms": 0.0,
                "keyup_ms": 100.0,
                "dwell_ms": 100.0,
                "iki_ms": 0.0,
                "motor_iki_ms": 0.0,
                "flight_ms": -20.0,
                "role": "text",
            },
            {
                "kind": "key",
                "char": "b",
                "keydown_ms": 85.0,
                "keyup_ms": 185.0,
                "dwell_ms": 100.0,
                "iki_ms": 85.0,
                "motor_iki_ms": 85.0,
                "flight_ms": -15.0,
                "role": "text",
            },
        ]
    )
    assert fb["keystrokes"] == 2
    assert fb["rollover_keystrokes"] == 1
    assert fb["max_keyup_ms"] == 185.0


def test_is_summary_dict_excludes_bool_and_format_report_honors_overrides():
    assert not diagnostics._is_summary_dict(
        {"emit_duration_s": 1.0, "wpm_active": 50.0, "keystrokes": True}
    )

    # Partial summary dict missing optional keys formats cleanly without KeyError.
    partial_summary = {"emit_duration_s": 10.0, "wpm_active": 50.0, "keystrokes": 100}
    partial_report = diagnostics.format_realism_report(partial_summary)
    assert "50.0 WPM active" in partial_report
    assert "10.0s" in partial_report

    # Explicit overrides on a pre-built summary dict must be honored without mutation.
    record = pipeline.generate(presets.PARAGRAPH, profile="average", seed=5)
    summary = diagnostics.summarize_realism(
        record, emit_speed=1.0, emit_max_gap_s=3.0, emit_target="desktop"
    )
    before = dict(summary)
    overridden = diagnostics.format_realism_report(
        summary, emit_speed=4.0, emit_max_gap_s=1.5, emit_target="docs"
    )
    assert summary == before
    assert "4x" in overridden
    assert "max gap 1.5s" in overridden
    assert "docs" in overridden
    assert "desktop" not in overridden


def test_overflow_and_negative_zero_guards():
    rec = {
        "keystrokes": [
            {"kind": "key", "char": "a", "keydown_ms": 0.0, "keyup_ms": 100.0},
            {"kind": "key", "char": "b", "keydown_ms": 1000.0, "keyup_ms": 1100.0},
        ]
    }
    with pytest.raises(ValueError, match="overflow"):
        diagnostics.estimate_replay_duration_s(rec, speed=1e-310)

    summary = diagnostics.summarize_realism(rec, emit_speed=1e-310)
    assert summary["emit_duration_s"] == 0.0
    assert json.dumps(summary, allow_nan=False)

    report = diagnostics.format_realism_report(rec, emit_max_gap_s=-0.0)
    assert "max gap 0s" in report
    assert "-0s" not in report
    assert diagnostics.format_duration_human(-0.0) == "0.0s"

    # Subnormal / tiny elapsed_ms in fallback WPM must neither ZeroDivisionError
    # nor emit non-finite Infinity into strict JSON.
    for tiny_ms in (1e-320, 1e-308):
        tiny_rec = {
            "target_text": "hello world",
            "statistics": {
                "total_time_ms": tiny_ms,
                "active_time_ms": tiny_ms,
                "session_gap_ms": 0.0,
            },
        }
        tiny_summary = diagnostics.summarize_realism(tiny_rec)
        assert tiny_summary["wpm_active"] == 0.0
        assert tiny_summary["wpm_wall_clock"] == 0.0
        assert json.dumps(tiny_summary, allow_nan=False)

    # Fallback active_time_ms rounds to 3 decimals without float subtraction dust.
    dust_rec = {
        "target_text": "ab",
        "statistics": {
            "total_time_ms": 1000.3,
            "session_gap_ms": 100.1,
        },
    }
    dust_summary = diagnostics.summarize_realism(dust_rec)
    assert dust_summary["active_time_ms"] == 900.2


def test_estimate_typing_duration_validation_session_chars_and_max_gap_above_1s():
    for bad_prob in (-0.01, 1.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            diagnostics.estimate_typing_duration_s(500, typo_rate=bad_prob)
        with pytest.raises(ValueError):
            diagnostics.estimate_typing_duration_s(500, r_burst_probability=bad_prob)
        with pytest.raises(ValueError):
            diagnostics.estimate_typing_duration_s(
                500, structural_revision_rate=bad_prob
            )

    for bad_session in (0, -10, True, 1.5):
        with pytest.raises(ValueError, match="session_chars"):
            diagnostics.estimate_typing_duration_s(500, session_chars=bad_session)

    # Smooth lognormal pause capping differentiates emit_max_gap_s >= 1.0 too.
    gaps = [0.0, 0.4, 1.0, 2.0, 5.0, None]
    estimates = [
        diagnostics.estimate_typing_duration_s(500, "average", emit_max_gap_s=g)
        for g in gaps
    ]
    for lo, hi in pairwise(estimates):
        assert lo < hi

    # Explicit session_chars adds expected session-gap overhead, capped by emit_max_gap_s.
    no_sessions = diagnostics.estimate_typing_duration_s(500, "average")
    with_sessions = diagnostics.estimate_typing_duration_s(
        500, "average", session_chars=150
    )
    with_capped_sessions = diagnostics.estimate_typing_duration_s(
        500, "average", session_chars=150, emit_max_gap_s=2.0
    )
    assert with_sessions > no_sessions + 1000.0
    assert with_capped_sessions < with_sessions
    assert with_capped_sessions > diagnostics.estimate_typing_duration_s(
        500, "average", emit_max_gap_s=2.0
    )


def test_summarize_realism_exposes_cognitive_forensic_fields_and_report_line():
    prose = f"{presets.PARAGRAPH}\n\n{presets.PARAGRAPH}"
    record = main.generate_full_output(
        prose,
        profile="average",
        seed=17,
        typo_rate=0.05,
        typo_model="rich",
    )
    summary = diagnostics.summarize_realism(record)
    encoded = json.dumps(summary, allow_nan=False)
    decoded = json.loads(encoded)

    for key in (
        "verbatim_revision_rate",
        "p_burst_cv",
        "p_burst_skew",
        "pause_hierarchy_medians_ms",
        "pause_pct_over_2s",
        "dfa_alpha",
    ):
        assert key in decoded

    assert 0.0 <= decoded["verbatim_revision_rate"] <= 1.0
    assert decoded["p_burst_cv"] > 0.0
    assert set(decoded["pause_hierarchy_medians_ms"].keys()) == {
        "between_word", "clause", "sentence", "paragraph",
    }
    assert set(decoded["pause_pct_over_2s"].keys()) == {
        "between_word", "clause", "sentence", "paragraph",
    }
    assert decoded["pause_hierarchy_medians_ms"]["paragraph"] > 0.0

    report = diagnostics.format_realism_report(record)
    assert "Cognitive:" in report
    assert "Verbatim rev" in report
    assert "P-burst CV" in report
    assert diagnostics.format_realism_report(summary) == report

    # Empty / minimal records omit the Cognitive line and stay finite JSON.
    empty_summary = diagnostics.summarize_realism({})
    assert empty_summary["verbatim_revision_rate"] == 0.0
    assert empty_summary["p_burst_cv"] == 0.0
    assert empty_summary["dfa_alpha"] == 0.0
    assert "Cognitive:" not in diagnostics.format_realism_report({})


def test_estimate_typing_duration_uses_profile_scaled_automatic_sessions():
    # For a long document where novice crosses its lower automatic session budget
    # while expert stays in a single session, novice accumulates session gaps earlier.
    # Novice effective CPM = 71.5 -> mean budget ~3932 chars; expert CPM = 275 -> ~15125 chars.
    novice_long = diagnostics.estimate_typing_duration_s(8_000, "novice")
    expert_long = diagnostics.estimate_typing_duration_s(8_000, "expert")
    assert novice_long > expert_long * 3.0


def test_summarize_realism_handles_malformed_and_legacy_keystroke_fields():
    malformed_cases = [
        {"keystrokes": [{"kind": "key", "char": "a", "keydown_ms": 0, "keyup_ms": 10**400}]},
        {
            "keystrokes": [
                {"kind": "key", "char": "a", "iki_ms": None, "motor_iki_ms": None, "role": "text"}
            ]
        },
        {
            "keystrokes": [
                {
                    "kind": "key",
                    "char": "a",
                    "iki_ms": "bad",
                    "motor_iki_ms": "bad",
                    "dwell_ms": "bad",
                    "role": "text",
                }
            ]
        },
        {"keystrokes": None},
        {
            "keystrokes": [
                None,
                "bad",
                {"kind": "key", "char": "a", "iki_ms": True, "motor_iki_ms": False, "role": "text"},
                {"kind": "key", "char": " ", "iki_ms": float("nan"), "motor_iki_ms": float("inf"), "role": "text"},
                {"kind": "key", "char": "b", "iki_ms": None, "motor_iki_ms": "bad", "role": "text"},
            ]
        },
    ]
    for rec in malformed_cases:
        summary = diagnostics.summarize_realism(rec)
        encoded = json.dumps(summary, allow_nan=False)
        decoded = json.loads(encoded)
        assert decoded["verbatim_revision_rate"] == 0.0
        assert decoded["p_burst_cv"] == 0.0
        assert decoded["dfa_alpha"] == 0.0
        report = diagnostics.format_realism_report(summary)
        assert report.isascii()


def test_legacy_summary_infers_only_idle_time_and_respects_explicit_intervals():
    record = {
        "target_text": "abc",
        "keystrokes": [
            {"kind": "key", "char": "a", "keydown_ms": 0, "keyup_ms": 190},
            {"kind": "key", "char": "b", "keydown_ms": 50, "keyup_ms": 140,
             "iki_ms": 50, "motor_iki_ms": 50},
            {"kind": "key", "char": "c", "keydown_ms": 10190, "keyup_ms": 10300,
             "iki_ms": 10140, "motor_iki_ms": 0},
        ],
    }
    summary = diagnostics.summarize_realism(record)
    assert summary["session_gaps"] == 1
    assert summary["session_gap_ms"] == 10000
    assert summary["active_time_ms"] == 300
    assert summary["wpm_active"] == 120
    assert summary["pauses"] == 0
    assert "intervals" not in record

    record["keystrokes"][-1]["motor_iki_ms"] = 140
    summary = diagnostics.summarize_realism(record)
    assert summary["thinking_pauses"] == 1
    assert summary["total_pause_ms"] == 10000
    assert summary["session_gaps"] == 0
    assert diagnostics.summarize_realism({**record, "intervals": []})["pauses"] == 0


@pytest.mark.parametrize("text", ["A", "Aaa", "end!", "NASA?", "aA!"])
@pytest.mark.parametrize("profile", ["novice", "expert"])
def test_summary_uses_the_seeded_modifier_schedule(text, profile):
    record = pipeline.generate(text, profile=profile, seed=42, typo_rate=0)
    actual = _timeline_end_s(record, speed=2.5, max_gap_s=0.0)
    summary = diagnostics.summarize_realism(
        record, emit_target="desktop", emit_speed=2.5, emit_max_gap_s=0.0
    )
    assert summary["emit_duration_s"] == pytest.approx(5 + actual, abs=0.00051)
