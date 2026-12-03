"""Schema contract tests for Typepyyy v2 output records.

Pins the full record structure emitted by `pipeline.generate()` across both
`neighbor` and `rich` typo models (and empty / multi-session edge cases) so
downstream consumers can rely on exact keys, builtin JSON types, ordering, and
replay/reconstruction invariants.
"""

from itertools import pairwise
import json
import math

import pytest

from typepyyy import macro_scripter as ms
from typepyyy import pipeline
from typepyyy import timing_engine as te

TOP_LEVEL_KEYS = frozenset({
    "metadata",
    "statistics",
    "error_kinds",
    "macro_script",
    "keystrokes",
    "intervals",
    "target_text",
})

METADATA_KEYS = frozenset({
    "profile",
    "seed",
    "typo_rate",
    "typo_model",
    "r_burst_probability",
    "structural_revision_rate",
    "session_chars",
    "target_autocorrelation",
    "fatigue_rate",
    "warmup_strength",
    "familiarity_boost",
    "input_chars",
    "input_words",
})

STATISTICS_INT_KEYS = frozenset({
    "keystrokes",
    "character_keystrokes",
    "backspaces",
    "pauses",
    "session_gaps",
    "typo_keystrokes",
    "revision_deleted_chars",
    "rollover_keystrokes",
    "backspace_bursts",
    "max_backspace_burst_len",
    "correction_backspaces",
    "thinking_pauses",
    "typo_pauses",
    "revision_pauses",
    "long_pauses_2s",
    "burst_count",
})

STATISTICS_FLOAT_KEYS = frozenset({
    "total_time_ms",
    "active_time_ms",
    "session_gap_ms",
    "wpm_active",
    "wpm_wall_clock",
    "deletion_ratio",
    "mean_iki_ms",
    "mean_motor_iki_ms",
    "mean_dwell_ms",
    "lag1_autocorrelation",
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
    "mean_backspace_burst_len",
    "total_pause_ms",
    "mean_pause_ms",
    "median_pause_ms",
    "p90_pause_ms",
    "pause_time_ratio",
    "mean_burst_chars",
})

STATISTICS_KEYS = STATISTICS_INT_KEYS | STATISTICS_FLOAT_KEYS

KEYSTROKE_KEYS = frozenset({
    "index",
    "kind",
    "char",
    "keydown_ms",
    "keyup_ms",
    "dwell_ms",
    "iki_ms",
    "motor_iki_ms",
    "flight_ms",
    "role",
})

INTERVAL_KEYS = frozenset({"kind", "start_ms", "duration_ms", "role"})

KNOWN_ROLES = frozenset({
    ms.ROLE_TEXT,
    ms.ROLE_TYPO,
    ms.ROLE_CORRECTION,
    ms.ROLE_REVISION_DELETE,
    ms.ROLE_REVISION_RETYPE,
})

SAMPLE_TEXT = (
    "Their professor asked whether the students know where to write the "
    "principal conclusions, and most of them did so with real care.\n\n"
    "Here it is clear that its effect will break the loose pattern. "
    "The process leaves traces that a finished document does not."
)


def _assert_json_native(value, path="record"):
    if isinstance(value, dict):
        for k, v in value.items():
            assert type(k) is str, f"{path}: non-str dict key {type(k).__name__}"
            _assert_json_native(v, f"{path}.{k}")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            _assert_json_native(item, f"{path}[{i}]")
    else:
        assert type(value) in (str, bool, int, float, type(None)), (
            f"{path} leaked non-JSON type {type(value).__name__}"
        )
        if type(value) is float:
            assert math.isfinite(value), f"{path} is non-finite: {value!r}"


def _assert_valid_v2_record(record: dict, expected_text: str) -> None:
    # 1. Exact top-level keys & strict JSON round-trip.
    assert set(record.keys()) == TOP_LEVEL_KEYS
    _assert_json_native(record)
    dumped = json.dumps(record, allow_nan=False)
    assert json.loads(dumped) == record

    # 2. Target text.
    assert record["target_text"] == expected_text

    # 3. Exact 13 metadata keys & types.
    meta = record["metadata"]
    assert len(METADATA_KEYS) == 13
    assert set(meta.keys()) == METADATA_KEYS
    assert meta["profile"] in te.PROFILE_NAMES
    assert type(meta["seed"]) is int and meta["seed"] >= 0
    assert type(meta["typo_model"]) is str and meta["typo_model"] in ms.TYPO_MODELS
    assert type(meta["typo_rate"]) is float and 0.0 <= meta["typo_rate"] <= 1.0
    assert type(meta["r_burst_probability"]) is float and 0.0 <= meta["r_burst_probability"] <= 1.0
    assert (
        type(meta["structural_revision_rate"]) is float
        and 0.0 <= meta["structural_revision_rate"] <= 1.0
    )
    assert meta["session_chars"] is None or (
        type(meta["session_chars"]) is int and meta["session_chars"] > 0
    )
    assert type(meta["target_autocorrelation"]) is float
    assert type(meta["fatigue_rate"]) is float and meta["fatigue_rate"] >= 0.0
    assert type(meta["warmup_strength"]) is float and 0.0 <= meta["warmup_strength"] < 1.0
    assert type(meta["familiarity_boost"]) is float and 0.0 <= meta["familiarity_boost"] < 1.0
    assert type(meta["input_chars"]) is int and meta["input_chars"] == len(expected_text)
    assert type(meta["input_words"]) is int and meta["input_words"] == len(expected_text.split())

    # 4. Exact 43 statistics keys & strict int/float types.
    stats = record["statistics"]
    assert len(STATISTICS_KEYS) == 43
    assert set(stats.keys()) == STATISTICS_KEYS
    for key in STATISTICS_INT_KEYS:
        assert type(stats[key]) is int and stats[key] >= 0, (key, stats[key])
    for key in STATISTICS_FLOAT_KEYS:
        assert type(stats[key]) is float and math.isfinite(stats[key]), (key, stats[key])
    assert -1.0 <= stats["lag1_autocorrelation"] <= 1.0
    assert 0.0 <= stats["rollover_rate"] <= 1.0
    assert 0.0 <= stats["pause_time_ratio"] <= 1.0

    # 5. error_kinds mapping.
    error_kinds = record["error_kinds"]
    assert isinstance(error_kinds, dict)
    for kind, count in error_kinds.items():
        assert type(kind) is str and kind
        assert type(count) is int and count > 0

    # 6. macro_script schema, no tag leakage, exact replay == target_text.
    script_buf: list[str] = []
    for idx, op in enumerate(record["macro_script"]):
        assert "tag" not in op, f"internal tag leaked at macro_script[{idx}]"
        assert op["role"] in KNOWN_ROLES
        kind = op["op"]
        if kind == ms.OP_TYPE:
            assert set(op.keys()) == {"op", "role", "char"}
            assert type(op["char"]) is str and len(op["char"]) == 1
            script_buf.append(op["char"])
        elif kind == ms.OP_DELETE:
            assert set(op.keys()) == {"op", "role", "count"}
            assert type(op["count"]) is int and op["count"] >= 0
            assert op["count"] <= len(script_buf)
            if op["count"]:
                del script_buf[-op["count"]:]
        elif kind in (ms.OP_PAUSE, ms.OP_SESSION_GAP):
            assert set(op.keys()) == {"op", "role", "duration_ms"}
            assert type(op["duration_ms"]) in (int, float) and op["duration_ms"] >= 0.0
        else:
            pytest.fail(f"unknown macro_script op {kind!r}")
    assert "".join(script_buf) == expected_text

    # 7. keystrokes schema, dense ordering, keyup >= keydown, exact reconstruct.
    ks_buf: list[str] = []
    keystrokes = record["keystrokes"]
    for idx, ev in enumerate(keystrokes):
        assert set(ev.keys()) == KEYSTROKE_KEYS
        assert type(ev["index"]) is int and ev["index"] == idx
        assert ev["role"] in KNOWN_ROLES
        assert ev["kind"] in (pipeline.KIND_KEY, pipeline.KIND_BACKSPACE)
        for num_key in (
            "keydown_ms",
            "keyup_ms",
            "dwell_ms",
            "iki_ms",
            "motor_iki_ms",
            "flight_ms",
        ):
            assert type(ev[num_key]) is float and math.isfinite(ev[num_key])
        assert ev["keydown_ms"] >= 0.0
        assert ev["dwell_ms"] >= 0.0
        assert ev["keyup_ms"] >= ev["keydown_ms"]
        assert ev["keyup_ms"] - ev["keydown_ms"] == pytest.approx(ev["dwell_ms"], abs=1e-6)
        assert ev["iki_ms"] >= 0.0
        assert ev["motor_iki_ms"] >= 0.0
        assert ev["iki_ms"] >= ev["motor_iki_ms"]
        if ev["kind"] == pipeline.KIND_BACKSPACE:
            assert ev["char"] is None
            assert ks_buf
            ks_buf.pop()
        else:
            assert type(ev["char"]) is str and len(ev["char"]) == 1
            ks_buf.append(ev["char"])
    for prev, curr in pairwise(keystrokes):
        assert curr["keydown_ms"] >= prev["keydown_ms"]
        assert curr["flight_ms"] == pytest.approx(
            curr["keydown_ms"] - prev["keyup_ms"], abs=1e-6
        )
    assert "".join(ks_buf) == expected_text

    # 8. intervals schema, chronological ordering, valid kinds & positive durations.
    intervals = record["intervals"]
    for iv in intervals:
        assert set(iv.keys()) == INTERVAL_KEYS
        assert iv["kind"] in ("pause", "session_gap")
        assert iv["role"] in KNOWN_ROLES
        assert type(iv["start_ms"]) is float and iv["start_ms"] >= 0.0
        assert type(iv["duration_ms"]) is float and iv["duration_ms"] > 0.0
    for prev, curr in pairwise(intervals):
        assert curr["start_ms"] >= prev["start_ms"]


@pytest.mark.parametrize("typo_model", ms.TYPO_MODELS)
@pytest.mark.parametrize("profile", te.PROFILE_NAMES)
def test_v2_schema_contract_across_models_and_profiles(typo_model, profile):
    rec = pipeline.generate(
        SAMPLE_TEXT,
        profile=profile,
        seed=42,
        typo_model=typo_model,
        typo_rate=0.08,
        session_chars=90,
    )
    _assert_valid_v2_record(rec, SAMPLE_TEXT)
    assert rec["statistics"]["session_gaps"] >= 1
    assert sum(rec["error_kinds"].values()) > 0
    if typo_model == "neighbor":
        assert set(rec["error_kinds"]) <= {ms.KIND_NEIGHBOR}


@pytest.mark.parametrize("typo_model", ms.TYPO_MODELS)
def test_v2_schema_contract_on_empty_text(typo_model):
    rec = pipeline.generate("", profile="average", seed=1, typo_model=typo_model)
    _assert_valid_v2_record(rec, "")
    assert rec["error_kinds"] == {}
    assert rec["macro_script"] == []
    assert rec["keystrokes"] == []
    assert rec["intervals"] == []
