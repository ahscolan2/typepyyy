"""
Project Typepyyy - 5-skill statistical realism and autocorrelation benchmark.

Measures keystroke WPM, active WPM, dwell distribution, motor inter-key
intervals, IKI CV/skewness/kurtosis, multi-lag autocorrelation (lag-1/2/5),
dwell-IKI correlation, rollover rate, deletion ratio, floor-bin density, and
how closely emitted autocorrelation tracks `--target-autocorrelation` across
five digraph mixes.

    python benchmark.py            # full 5-profile + tracking tables
    python benchmark.py --seeds 80 # steadier means, slower; bracketed bands are
                                   # observed min-max ranges
    python benchmark.py --json     # structured RFC-8259 JSON export

Everything here is measured through typepyyy.pipeline.generate, so what it
reports is what the CLI produces. It writes nothing.
"""

import argparse
from collections.abc import Sequence
from itertools import pairwise
import json
import math
import sys

from typepyyy import macro_scripter as ms
from typepyyy import pipeline
from typepyyy import timing_engine as te

DEFAULT_SEEDS = 40

PROSE = (
    "Academic integrity depends on evidence that a piece of writing was "
    "actually composed by the person who submitted it. The process leaves "
    "traces that a finished document does not: the pauses where the writer "
    "was thinking, the sentences that were written and then taken back, the "
    "gaps where they stopped for a while and came back to it. A finished "
    "essay records none of that. Process data records all of it, and that "
    "asymmetry is what makes it worth collecting. "
)

TEXT_KINDS = {
    "English prose": PROSE,
    "Same-finger heavy": (
        "deed feed greed breed freed treed decreed agreed exceed proceed "
        "kimono minimum unmimicked lollipop pupil bubble juju numb humdrum "
    ) * 4,
    "Alternation heavy": (
        "the them then they their theme there thence rhythm eighth height "
        "problem penalty auditor turkey dormant island signal profit "
    ) * 4,
    "Punctuation/caps heavy": (
        'He said, "Why NOW?" - and (again) asked: "WHO, exactly?" '
        "A.B.C.; D.E.F.! G/H\\I? J-K_L. M+N=O. P*Q&R^S. "
    ) * 4,
    "Digits/code heavy": (
        "def parse_v2(x0=1024, y1=2048): return (x0 * 37 + y1) % 9973\n"
        "for idx in range(128): total += items[idx] * 0.25 + 42\n"
    ) * 4,
}

TARGETS = (0.35, 0.50, 0.65)


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values) if values else 0.0


def _std(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2 or min(values) == max(values):
        return 0.0
    mu = math.fsum(values) / n
    var = math.fsum((x - mu) ** 2 for x in values) / n
    return math.sqrt(max(0.0, var))


def _quantile(sorted_values: Sequence[float], q: float) -> float:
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


def _skewness(values: Sequence[float]) -> float:
    n = len(values)
    if n < 3:
        return 0.0
    sd = _std(values)
    if sd <= 0.0:
        return 0.0
    mu = math.fsum(values) / n
    return float(math.fsum(((x - mu) / sd) ** 3 for x in values) / n)


def _kurtosis(values: Sequence[float]) -> float:
    """Non-excess kurtosis (Gaussian = 3.0). Returns 0.0 if undefined."""
    n = len(values)
    if n < 4:
        return 0.0
    sd = _std(values)
    if sd <= 0.0:
        return 0.0
    mu = math.fsum(values) / n
    return float(math.fsum(((x - mu) / sd) ** 4 for x in values) / n)


def _pearson_correlation(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = min(len(xs), len(ys))
    if n < 3:
        return 0.0
    mx = math.fsum(xs[:n]) / n
    my = math.fsum(ys[:n]) / n
    vx = math.fsum((x - mx) ** 2 for x in xs[:n])
    vy = math.fsum((y - my) ** 2 for y in ys[:n])
    if vx <= 0.0 or vy <= 0.0:
        return 0.0
    cov = math.fsum((x - mx) * (y - my) for x, y in zip(xs[:n], ys[:n], strict=True))
    return float(max(-1.0, min(1.0, cov / math.sqrt(vx * vy))))


def lag_autocorrelation_segments(
    segments: Sequence[Sequence[float]], lag: int
) -> float:
    """Pooled within-segment lag-k autocorrelation of log(values)."""
    if isinstance(lag, bool) or not isinstance(lag, int) or lag < 1:
        raise ValueError(f"lag must be >= 1, got {lag}")
    xs: list[float] = []
    ys: list[float] = []
    for seg in segments:
        logs = [math.log(v) for v in seg if math.isfinite(v) and v > 0.0]
        if len(logs) > lag:
            xs.extend(logs[:-lag])
            ys.extend(logs[lag:])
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


def _floor_bin_density(
    values: Sequence[float],
    bin_width_ms: float = 5.0,
    *,
    floor_ms: float = te.MIN_IKI_MS,
) -> float:
    """Fraction of values landing within `bin_width_ms` of `floor_ms`."""
    if len(values) < 2:
        return 0.0
    ceiling = floor_ms + bin_width_ms
    count = sum(1 for v in values if v <= ceiling)
    return float(count / len(values))


def _event_finger(event: dict) -> int:
    if event.get("kind") == pipeline.KIND_BACKSPACE:
        return te.BACKSPACE_FINGER
    char = event.get("char")
    if not isinstance(char, str) or not char or char == te.BACKSPACE:
        return 0
    return te.finger_of(char)


def _round_finite(value: float, digits: int = 4) -> float:
    if not math.isfinite(value):
        return 0.0
    return round(float(value), digits) + 0.0


def keystroke_wpm(text: str, profile: str, seed: int) -> float:
    """WPM on the keystroke clock: transcription through the engine alone."""
    if not text:
        return 0.0
    engine = te.TimingEngine(profile=profile, seed=seed)
    engine.calibrate(text)
    timings = [engine.next_keystroke(char, is_backspace=False) for char in text]
    keydown = 0.0
    max_release = 0.0
    for idx, timing in enumerate(timings):
        if idx > 0:
            keydown += timing.iki_ms
            if timing.prev_overlap_ms > 0.0:
                max_release = max(max_release, keydown + timing.prev_overlap_ms)
        max_release = max(max_release, keydown + timing.dwell_ms)
    if max_release <= 0.0:
        return 0.0
    return (len(text) / 5.0) / (max_release / 60_000.0)


def measure_record_realism(record: dict) -> dict[str, float]:
    """Compute per-record statistical realism diagnostics as finite floats."""
    stats = record["statistics"]
    events = record["keystrokes"]

    key_events = [e for e in events if e["kind"] == pipeline.KIND_KEY]
    dwell_source = key_events if key_events else events
    dwells = [
        float(e["dwell_ms"])
        for e in dwell_source
        if math.isfinite(e["dwell_ms"])
    ]

    # Exclude session-gap resume IKIs (motor_iki_ms == 0.0) so multi-minute
    # inter-session breaks do not distort within-session IKI CV/skew/kurtosis.
    ikis = [
        float(e["iki_ms"])
        for e in events[1:]
        if (
            math.isfinite(e["iki_ms"])
            and e["iki_ms"] > 0.0
            and math.isfinite(e["motor_iki_ms"])
            and e["motor_iki_ms"] > 0.0
        )
    ]

    # Track active release per finger across both adjacent and non-adjacent
    # events (including thumb finger 11) to detect any physical same-finger overlap.
    same_finger_transitions = 0
    same_finger_rollovers = 0
    last_release_by_finger: dict[int, float] = {}
    for ev in events:
        cf = _event_finger(ev)
        keydown = float(ev["keydown_ms"])
        keyup = float(ev["keyup_ms"])
        if cf != 0 and math.isfinite(keydown) and math.isfinite(keyup):
            prev_rel = last_release_by_finger.get(cf)
            if prev_rel is not None:
                same_finger_transitions += 1
                if keydown < prev_rel:
                    same_finger_rollovers += 1
            last_release_by_finger[cf] = (
                keyup if prev_rel is None else max(prev_rel, keyup)
            )

    # Prose motor segments (character-to-character motor runs, matching
    # pipeline.summarize's lag1_autocorrelation segmentation).
    prose_segments: list[list[float]] = []
    current_segment: list[float] = []
    dwell_pairs_d: list[float] = []
    dwell_pairs_m: list[float] = []

    for prev, curr in pairwise(events):
        motor = float(curr["motor_iki_ms"])
        if (
            prev["kind"] == pipeline.KIND_KEY
            and curr["kind"] == pipeline.KIND_KEY
            and math.isfinite(motor)
            and motor > 0.0
        ):
            current_segment.append(motor)
            if math.isfinite(curr["dwell_ms"]):
                dwell_pairs_d.append(float(curr["dwell_ms"]))
                dwell_pairs_m.append(motor)
        elif current_segment:
            prose_segments.append(current_segment)
            current_segment = []
    if current_segment:
        prose_segments.append(current_segment)

    prose_motor = [v for seg in prose_segments for v in seg]
    sorted_motor = sorted(prose_motor)

    mean_iki = _mean(ikis)
    iki_cv = _std(ikis) / mean_iki if mean_iki > 0.0 else 0.0
    mean_motor = _mean(prose_motor)
    motor_cv = _std(prose_motor) / mean_motor if mean_motor > 0.0 else 0.0

    return {
        "wpm_active": _round_finite(float(stats["wpm_active"])),
        "mean_dwell_ms": _round_finite(float(stats["mean_dwell_ms"])),
        "std_dwell_ms": _round_finite(float(stats["std_dwell_ms"])),
        "dwell_skew": _skewness(dwells),
        "mean_motor_iki_ms": mean_motor,
        "median_motor_iki_ms": _quantile(sorted_motor, 0.5),
        "p90_motor_iki_ms": _quantile(sorted_motor, 0.9),
        "motor_iki_skew": _skewness(prose_motor),
        "motor_iki_cv": motor_cv,
        "iki_cv": iki_cv,
        "iki_skew": _skewness(ikis),
        "iki_kurtosis": _kurtosis(ikis),
        "lag1_autocorrelation": _round_finite(float(stats["lag1_autocorrelation"])),
        "lag2_autocorrelation": lag_autocorrelation_segments(prose_segments, 2),
        "lag5_autocorrelation": lag_autocorrelation_segments(prose_segments, 5),
        "dwell_iki_correlation": _pearson_correlation(dwell_pairs_d, dwell_pairs_m),
        "rollover_rate": _round_finite(float(stats["rollover_rate"])),
        "deletion_ratio": _round_finite(float(stats["deletion_ratio"])),
        "floor_bin_density": _floor_bin_density(prose_motor, bin_width_ms=5.0),
        "same_finger_rollover_rate": (
            same_finger_rollovers / same_finger_transitions
            if same_finger_transitions
            else 0.0
        ),
    }


def collect_achieved(
    seeds: int,
    text: str,
    *,
    typo_model: str = ms.TYPO_MODEL_DEFAULT,
) -> dict:
    """Collect 5-profile benchmark statistics and realism diagnostics."""
    if not text:
        raise ValueError("benchmark text must not be empty")
    if isinstance(seeds, bool) or not isinstance(seeds, int) or seeds < 1:
        raise ValueError(f"seeds must be at least 1, got {seeds!r}")

    metric_names = (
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
    )
    banded_metrics = (
        "keystroke_wpm",
        "wpm_active",
        "mean_dwell_ms",
        "mean_motor_iki_ms",
        "lag1_autocorrelation",
        "deletion_ratio",
    )

    profiles_summary: dict[str, dict] = {}
    for profile in te.PROFILE_NAMES:
        rows: dict[str, list[float]] = {name: [] for name in metric_names}
        for seed in range(seeds):
            record = pipeline.generate(
                text, profile=profile, seed=seed, typo_model=typo_model
            )
            diag = measure_record_realism(record)
            rows["keystroke_wpm"].append(keystroke_wpm(text, profile, seed))
            for name in metric_names:
                if name != "keystroke_wpm":
                    rows[name].append(diag[name])

        entry: dict[str, object] = {
            "target_wpm": float(te.PROFILES[profile].target_wpm),
        }
        for name in metric_names:
            digits = 3 if name.endswith("_ms") or "wpm" in name else 4
            entry[name] = _round_finite(_mean(rows[name]), digits)
            if name in banded_metrics:
                entry[f"{name}_band"] = [
                    _round_finite(min(rows[name]), digits),
                    _round_finite(max(rows[name]), digits),
                ]
        profiles_summary[profile] = entry

    ks_wpms = [profiles_summary[p]["keystroke_wpm"] for p in te.PROFILE_NAMES]
    act_wpms = [profiles_summary[p]["wpm_active"] for p in te.PROFILE_NAMES]
    rollovers = [profiles_summary[p]["rollover_rate"] for p in te.PROFILE_NAMES]

    monotone_ks = all(a < b for a, b in pairwise(ks_wpms))
    monotone_act = all(a < b for a, b in pairwise(act_wpms))
    monotone_rollover = all(a <= b for a, b in pairwise(rollovers)) and (
        rollovers[-1] > rollovers[0]
    )

    novice_dwell = profiles_summary["novice"]["mean_dwell_ms"]
    expert_dwell = profiles_summary["expert"]["mean_dwell_ms"]
    dwell_ratio = novice_dwell / expert_dwell if expert_dwell > 0.0 else 0.0
    wpm_ratio = ks_wpms[-1] / ks_wpms[0] if ks_wpms[0] > 0.0 else 0.0

    avg = profiles_summary["average"]
    max_floor = max(
        profiles_summary[p]["floor_bin_density"] for p in te.PROFILE_NAMES
    )
    max_sf_ro = max(
        profiles_summary[p]["same_finger_rollover_rate"]
        for p in te.PROFILE_NAMES
    )

    diagnostics = {
        "monotone_keystroke_wpm": bool(monotone_ks),
        "monotone_active_wpm": bool(monotone_act),
        "monotone_rollover": bool(monotone_rollover),
        "dwell_ratio_novice_to_expert": _round_finite(dwell_ratio, 3),
        "wpm_ratio_expert_to_novice": _round_finite(wpm_ratio, 3),
        "dwell_invariance_ok": bool(0.9 <= dwell_ratio <= 1.5 and wpm_ratio >= 2.5),
        "average_iki_cv": avg["iki_cv"],
        "average_iki_cv_in_band": bool(0.55 <= avg["iki_cv"] <= 2.50),
        "average_iki_skew": avg["iki_skew"],
        "average_iki_kurtosis": avg["iki_kurtosis"],
        "average_acf_monotone_decay": bool(
            avg["lag1_autocorrelation"]
            > avg["lag2_autocorrelation"]
            > avg["lag5_autocorrelation"]
        ),
        "average_dwell_iki_corr": avg["dwell_iki_correlation"],
        "max_floor_bin_density": _round_finite(max_floor, 4),
        "floor_bin_density_ok": bool(max_floor < 0.02),
        "max_same_finger_rollover_rate": _round_finite(max_sf_ro, 4),
        "same_finger_rollover_ok": bool(max_sf_ro == 0.0),
    }

    return {
        "seeds": seeds,
        "chars": len(text),
        "typo_model": typo_model,
        "profiles": profiles_summary,
        "diagnostics": diagnostics,
    }


def _fmt_band(mean_val: float, band: Sequence[float], digits: int = 1) -> str:
    return (
        f"{mean_val:.{digits}f} "
        f"[{band[0]:.{digits}f}, {band[1]:.{digits}f}]"
    )


def achieved(
    seeds: int,
    text: str,
    *,
    typo_model: str = ms.TYPO_MODEL_DEFAULT,
) -> dict:
    """Measure and print 5-profile typing metrics and realism diagnostics."""
    data = collect_achieved(seeds, text, typo_model=typo_model)
    profiles = data["profiles"]
    avg = profiles["average"]
    diag = data["diagnostics"]

    print(
        f"Achieved, {seeds} seeds, {len(text)} chars of English prose, "
        f"typo_model={typo_model}"
    )
    print(f"{'-' * 76}")
    print(
        f"  {'average profile, keystroke clock':<34} "
        f"{_fmt_band(avg['keystroke_wpm'], avg['keystroke_wpm_band'], 1)} WPM"
    )
    wpm_strip = " | ".join(
        f"{name} {profiles[name]['keystroke_wpm']:.1f}"
        for name in te.PROFILE_NAMES
    )
    print(f"  {'all 5 profiles (keystroke WPM)':<34} {wpm_strip}")
    print(
        f"  {'wpm_active, whole pipeline':<34} "
        f"{_fmt_band(avg['wpm_active'], avg['wpm_active_band'], 1)}"
    )
    print(
        f"  {'mean dwell':<34} "
        f"{_fmt_band(avg['mean_dwell_ms'], avg['mean_dwell_ms_band'], 1)} ms"
    )
    print(
        f"  {'mean motor interval':<34} "
        f"{_fmt_band(avg['mean_motor_iki_ms'], avg['mean_motor_iki_ms_band'], 1)} ms"
    )
    print(
        f"  {'lag-1 autocorrelation':<34} "
        f"{_fmt_band(avg['lag1_autocorrelation'], avg['lag1_autocorrelation_band'], 3)}"
    )
    print(
        f"  {'deletion ratio':<34} "
        f"{_fmt_band(avg['deletion_ratio'], avg['deletion_ratio_band'], 3)}"
    )
    print(
        f"  {'rollover':<34} "
        f"{100.0 * avg['rollover_rate']:.1f}% of transitions"
    )
    print()

    print("Per-profile kinematics (5 skill tiers)")
    print(f"{'-' * 98}")
    print(
        f"  {'profile':<8} {'ksWPM':>6} {'actWPM':>7} "
        f"{'dwlMu':>6} {'dwlSD':>6} {'dwlSk':>6} "
        f"{'mIKI':>7} {'mP50':>7} {'mP90':>7} {'mSkew':>6} {'mCV':>5}"
    )
    for name in te.PROFILE_NAMES:
        p = profiles[name]
        print(
            f"  {name:<8} {p['keystroke_wpm']:>6.1f} {p['wpm_active']:>7.1f} "
            f"{p['mean_dwell_ms']:>6.1f} {p['std_dwell_ms']:>6.1f} "
            f"{p['dwell_skew']:>6.2f} {p['mean_motor_iki_ms']:>7.1f} "
            f"{p['median_motor_iki_ms']:>7.1f} {p['p90_motor_iki_ms']:>7.1f} "
            f"{p['motor_iki_skew']:>6.2f} {p['motor_iki_cv']:>5.2f}"
        )
    print()

    print("Per-profile temporal and behavioral realism")
    print(f"{'-' * 98}")
    print(
        f"  {'profile':<8} {'ACF1':>6} {'ACF2':>6} {'ACF5':>6} "
        f"{'r(d,m)':>7} {'roll%':>6} {'delR':>6} {'flr5%':>6} "
        f"{'ikiCV':>6} {'ikiSk':>6} {'ikiKt':>6}"
    )
    for name in te.PROFILE_NAMES:
        p = profiles[name]
        print(
            f"  {name:<8} {p['lag1_autocorrelation']:>6.3f} "
            f"{p['lag2_autocorrelation']:>6.3f} {p['lag5_autocorrelation']:>6.3f} "
            f"{p['dwell_iki_correlation']:>7.3f} "
            f"{100.0 * p['rollover_rate']:>5.1f}% "
            f"{p['deletion_ratio']:>6.3f} "
            f"{100.0 * p['floor_bin_density']:>5.2f}% "
            f"{p['iki_cv']:>6.2f} {p['iki_skew']:>6.2f} "
            f"{p['iki_kurtosis']:>6.1f}"
        )
    print()

    def _status(ok: bool) -> str:
        return "PASS" if ok else "WARN"

    print("Realism Diagnostics")
    print(f"{'-' * 76}")
    print(
        f"  [{_status(diag['monotone_keystroke_wpm'])}] "
        f"Monotone keystroke WPM across 5 profiles "
        f"({profiles['novice']['keystroke_wpm']:.1f} -> "
        f"{profiles['expert']['keystroke_wpm']:.1f} WPM)"
    )
    print(
        f"  [{_status(diag['monotone_rollover'])}] "
        f"Monotone rollover scaling "
        f"({100.0 * profiles['novice']['rollover_rate']:.1f}% -> "
        f"{100.0 * profiles['expert']['rollover_rate']:.1f}%)"
    )
    print(
        f"  [{_status(diag['dwell_invariance_ok'])}] "
        f"Dwell invariance vs WPM "
        f"(dwell ratio {diag['dwell_ratio_novice_to_expert']:.2f}x vs "
        f"WPM ratio {diag['wpm_ratio_expert_to_novice']:.2f}x)"
    )
    print(
        f"  [{_status(diag['average_iki_cv_in_band'])}] "
        f"Average session IKI shape "
        f"(CV={diag['average_iki_cv']:.2f}, skew={diag['average_iki_skew']:.2f}, "
        f"kurt={diag['average_iki_kurtosis']:.1f})"
    )
    print(
        f"  [{_status(diag['average_acf_monotone_decay'])}] "
        f"Average ACF decay "
        f"(lag1={avg['lag1_autocorrelation']:.3f}, "
        f"lag2={avg['lag2_autocorrelation']:.3f}, "
        f"lag5={avg['lag5_autocorrelation']:.3f}; "
        f"r(dwell,IKI)={diag['average_dwell_iki_corr']:.3f})"
    )
    print(
        f"  [{_status(diag['floor_bin_density_ok'] and diag['same_finger_rollover_ok'])}] "
        f"Floor & biomechanical guards "
        f"(max 5ms floor bin={100.0 * diag['max_floor_bin_density']:.2f}%, "
        f"same-finger rollover={100.0 * diag['max_same_finger_rollover_rate']:.2f}%)"
    )
    print()
    return data


def collect_tracking(
    seeds: int,
    *,
    typo_model: str = ms.TYPO_MODEL_DEFAULT,
) -> dict:
    """Measure autocorrelation tracking across all TARGETS x TEXT_KINDS."""
    if isinstance(seeds, bool) or not isinstance(seeds, int) or seeds < 1:
        raise ValueError(f"seeds must be at least 1, got {seeds!r}")

    matrix: dict[str, dict[str, float]] = {}
    for target in TARGETS:
        row: dict[str, float] = {}
        for name, text in TEXT_KINDS.items():
            values = [
                pipeline.generate(
                    text,
                    seed=seed,
                    target_autocorrelation=target,
                    typo_model=typo_model,
                )["statistics"]["lag1_autocorrelation"]
                for seed in range(seeds)
            ]
            row[name] = _round_finite(_mean(values), 4)
        matrix[f"{target:.2f}"] = row

    return {
        "seeds": seeds,
        "targets": [float(t) for t in TARGETS],
        "texts": list(TEXT_KINDS),
        "matrix": matrix,
    }


def tracking(
    seeds: int,
    *,
    typo_model: str = ms.TYPO_MODEL_DEFAULT,
) -> dict:
    """Measure and print autocorrelation tracking across digraph corpora."""
    data = collect_tracking(seeds, typo_model=typo_model)
    print(f"Autocorrelation tracking, {seeds} seeds per cell")
    print(f"{'-' * 124}")
    header = f"  {'target':<8}" + "".join(f"{name:>23}" for name in TEXT_KINDS)
    print(header)
    for target in TARGETS:
        row = data["matrix"][f"{target:.2f}"]
        cells = [f"{row[name]:>23.3f}" for name in TEXT_KINDS]
        print(f"  {target:<8.2f}" + "".join(cells))
    print()
    return data


def _tracking_seed_count(seeds: int) -> int:
    """Respect small `--seeds` (1..3) while sampling ~seeds/4 for large runs."""
    return min(seeds, max(seeds // 4, 4))


def main(argv=None) -> int:
    description = __doc__.strip().splitlines()[0]
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS)
    parser.add_argument(
        "--repeat",
        type=int,
        default=3,
        help="how many times to repeat the prose sample (default 3)",
    )
    parser.add_argument(
        "--skip-tracking",
        action="store_true",
        help="only measure the Achieved tables",
    )
    parser.add_argument(
        "--typo-model",
        choices=ms.TYPO_MODELS,
        default=ms.TYPO_MODEL_DEFAULT,
        help=f"typo model to benchmark (default {ms.TYPO_MODEL_DEFAULT})",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="emit structured benchmark results as strict JSON",
    )
    args = parser.parse_args(argv)

    if args.seeds < 1:
        parser.error("--seeds must be at least 1")
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")

    text = PROSE * args.repeat
    tracking_seeds = _tracking_seed_count(args.seeds)

    if args.json_output:
        payload = {
            "benchmark": "typepyyy",
            "python": sys.version.split()[0],
            "numpy": str(getattr(te.np, "__version__", "?")),
            "seeds": args.seeds,
            "repeat": args.repeat,
            "typo_model": args.typo_model,
            "profiles_order": list(te.PROFILE_NAMES),
            "achieved": collect_achieved(
                args.seeds, text, typo_model=args.typo_model
            ),
            "tracking": (
                None
                if args.skip_tracking
                else collect_tracking(
                    tracking_seeds, typo_model=args.typo_model
                )
            ),
        }
        print(json.dumps(payload, indent=2, allow_nan=False))
        return 0

    print(
        f"Typepyyy benchmark - numpy {getattr(te.np, '__version__', '?')}, "
        f"python {sys.version.split()[0]}"
    )
    print()
    achieved(args.seeds, text, typo_model=args.typo_model)
    if not args.skip_tracking:
        tracking(tracking_seeds, typo_model=args.typo_model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
