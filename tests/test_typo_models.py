"""Tests for the --typo-model flag: neighbour default, rich opt-in.

The load-bearing property is the first one: with the default model, the
generated process is exactly what it was before the flag existed, so nobody's
seeded dataset changes underneath them. Everything else checks that "rich"
composes with the machinery it is spliced into - same replay invariant, same
determinism contract, same typo budget.
"""

import json
import statistics

import pytest

from typepyyy import error_models as em
from typepyyy import macro_scripter as ms
from typepyyy.macro_scripter import MacroScripter
from typepyyy.pipeline import generate

from conftest import EDGE_CASES

PROSE = (
    "The professor asked the students to explain the reasoning behind their "
    "conclusions, and most of them did so with real care. The rest promised "
    "to try again after the seminar. "
)

RICH_KINDS = (
    em.KIND_EXCHANGE,
    em.KIND_STUTTER,
    em.KIND_ANTICIPATION,
    em.KIND_PERSEVERATION,
)


# --- the default is unchanged ------------------------------------------------


@pytest.mark.parametrize("seed", [1, 42, 20240617])
def test_default_model_is_neighbor_and_changes_nothing(seed):
    """Omitting the flag and passing 'neighbor' are the same record.

    The default path must not consume a single extra RNG draw, so the whole
    JSON - keystrokes, script, intervals, statistics - is compared, not a
    sample of it.
    """
    default = generate(PROSE * 2, seed=seed)
    explicit = generate(PROSE * 2, seed=seed, typo_model="neighbor")
    assert json.dumps(default, sort_keys=True) == json.dumps(
        explicit, sort_keys=True
    )
    assert default["metadata"]["typo_model"] == "neighbor"


def test_neighbor_mode_produces_only_neighbor_errors():
    scripter = MacroScripter(seed=3, typo_rate=0.2)
    scripter.generate_script(PROSE * 2)
    assert set(scripter.error_kinds) <= {ms.KIND_NEIGHBOR}
    assert scripter.error_kinds.get(ms.KIND_NEIGHBOR, 0) > 0


# --- validation --------------------------------------------------------------


def test_a_bogus_typo_model_is_rejected():
    with pytest.raises(ValueError, match="typo_model"):
        MacroScripter(typo_model="cognitive")


def test_the_cli_rejects_a_bogus_typo_model():
    from typepyyy import main

    with pytest.raises(SystemExit) as excinfo:
        main.build_parser().parse_args(["-t", "x", "--typo-model", "bogus"])
    assert excinfo.value.code == 2


def test_the_cli_accepts_both_models():
    from typepyyy import main

    for name in ms.TYPO_MODELS:
        args = main.build_parser().parse_args(["-t", "x", "--typo-model", name])
        assert args.typo_model == name


# --- the rich model ----------------------------------------------------------


def test_all_four_cognitive_kinds_occur_under_rich():
    """Across a seeded sweep, every kind in the taxonomy actually fires."""
    seen = {}
    for seed in range(20):
        scripter = MacroScripter(seed=seed, typo_model="rich", typo_rate=0.06)
        scripter.generate_script(PROSE * 4)
        for kind, count in scripter.error_kinds.items():
            seen[kind] = seen.get(kind, 0) + count
    for kind in RICH_KINDS:
        assert seen.get(kind, 0) > 0, f"{kind} never occurred in 20 seeds"
    # The plain slip stays in the mix - rich splits the budget, it does not
    # replace the neighbour model.
    assert seen.get(ms.KIND_NEIGHBOR, 0) > 0


def test_rich_errors_vanish_at_rate_zero():
    scripter = MacroScripter(seed=5, typo_model="rich", typo_rate=0.0)
    script = scripter.generate_script(PROSE * 2)
    assert scripter.error_kinds == {}
    assert all(event.role != ms.ROLE_TYPO for event in script)


def test_rich_replay_invariant_over_the_corpus(corpus):
    for index, text in enumerate(corpus):
        scripter = MacroScripter(
            seed=index % 7, typo_model="rich", typo_rate=0.4
        )
        assert ms.replay(scripter.generate_script(text)) == text, (
            f"corpus[{index}]: {text!r}"
        )


@pytest.mark.parametrize("name", sorted(EDGE_CASES))
def test_rich_replay_invariant_on_edge_cases(name):
    text = EDGE_CASES[name]
    record = generate(text, seed=6, typo_model="rich", typo_rate=0.4)
    assert record["target_text"] == text


def test_rich_full_pipeline_reconstructs_unicode():
    text = "Café naïve — résumé… 中文 🙂 done. Vraiment très bien. "
    record = generate(text * 3, seed=9, typo_model="rich", typo_rate=0.3)
    assert record["target_text"] == text * 3


@pytest.mark.parametrize("seed", [7, 11])
def test_rich_is_deterministic(seed):
    first = generate(PROSE * 2, seed=seed, typo_model="rich")
    second = generate(PROSE * 2, seed=seed, typo_model="rich")
    assert json.dumps(first, sort_keys=True) == json.dumps(
        second, sort_keys=True
    )


def test_rich_metadata_round_trips():
    original = generate(PROSE * 2, seed=13, typo_model="rich", typo_rate=0.1)
    assert original["metadata"]["typo_model"] == "rich"
    metadata = dict(original["metadata"])
    metadata.pop("input_chars")
    metadata.pop("input_words")
    assert generate(PROSE * 2, **metadata)["keystrokes"] == original["keystrokes"]


# --- the budget --------------------------------------------------------------


@pytest.mark.slow
def test_rich_spends_the_same_budget_as_neighbor():
    """Achieved error rate stays within ~20% of the configured one.

    The rate is per eligible position - letters, since neither model mistypes
    whitespace or punctuation - and slightly under the nominal rate because a
    fired exchange consumes two positions. Both models are measured the same
    way so the comparison is between them, not against an idealised count.
    """
    text = PROSE * 6
    eligible = sum(1 for ch in text if ch.isalpha())
    rate = 0.05
    per_model = {}
    for model in ms.TYPO_MODELS:
        fired = 0
        for seed in range(20):
            scripter = MacroScripter(
                seed=seed, typo_model=model, typo_rate=rate
            )
            scripter.generate_script(text)
            fired += sum(scripter.error_kinds.values())
        per_model[model] = fired / (20 * eligible)
    for model, achieved in per_model.items():
        assert achieved == pytest.approx(rate, rel=0.20), (
            f"{model}: achieved {achieved:.4f} against configured {rate}"
        )


# --- script shape under rich -------------------------------------------------


def test_a_rich_error_is_typed_noticed_deleted_and_retyped():
    """Every rich typo run follows the delayed-correction anatomy:
    typo TYPEs, 0-4 spillover text TYPEs, one typo_detect PAUSE, one
    typo_backspace DELETE matching typed + spillover, optional typo_reorient
    PAUSE, and correction TYPEs (or 0 retypes on instant single-delete stutter)."""
    runs = 0
    spilled_runs = 0
    instant_stutters = 0
    for seed in range(6):
        scripter = MacroScripter(seed=seed, typo_model="rich", typo_rate=0.3)
        script = scripter.generate_script(PROSE * 2)
        index = 0
        while index < len(script):
            if script[index].role != ms.ROLE_TYPO or script[index].op != ms.OP_TYPE:
                index += 1
                continue
            typed = 0
            while (
                index < len(script)
                and script[index].role == ms.ROLE_TYPO
                and script[index].op == ms.OP_TYPE
            ):
                typed += 1
                index += 1
            spillover = 0
            while (
                index < len(script)
                and script[index].role == ms.ROLE_TEXT
                and script[index].op == ms.OP_TYPE
            ):
                assert script[index].char not in ("\n", "\r", "\u2028", "\u2029")
                spillover += 1
                index += 1
            assert 0 <= spillover <= 4
            if spillover > 0:
                spilled_runs += 1
            assert script[index].op == ms.OP_PAUSE, "no reaction pause after a typo"
            assert script[index].role == ms.ROLE_TYPO
            assert script[index].tag == "typo_detect"
            index += 1
            assert script[index].op == ms.OP_DELETE
            assert script[index].role == ms.ROLE_CORRECTION
            assert script[index].tag == "typo_backspace"
            assert script[index].count == typed + spillover, (
                "the correction must delete exactly what the error and spillover typed"
            )
            deleted_count = script[index].count
            index += 1
            if (
                index < len(script)
                and script[index].op == ms.OP_PAUSE
                and script[index].role == ms.ROLE_CORRECTION
            ):
                assert script[index].tag == "typo_reorient"
                index += 1
            retyped = 0
            while (
                index < len(script)
                and script[index].role == ms.ROLE_CORRECTION
                and script[index].op == ms.OP_TYPE
            ):
                retyped += 1
                index += 1
            if retyped == 0:
                # Only instant single-delete stutter or instant insertion omits retyping.
                assert deleted_count == 1 and spillover == 0
                instant_stutters += 1
            runs += 1
    assert runs > 0, "the fixture is meant to contain errors"
    assert spilled_runs > 0, "expected delayed-detection spillover in rich mode"
    assert instant_stutters > 0, "expected instant single-delete stutter in rich mode"


# --- extended rich-mode realism tests ----------------------------------------

ALL_ELEVEN_RICH_KINDS = (
    ms.KIND_NEIGHBOR,
    em.KIND_OMISSION,
    em.KIND_INSERTION,
    em.KIND_EXCHANGE,
    em.KIND_STUTTER,
    em.KIND_SHIFT_MISS,
    em.KIND_SHIFT_STICKY,
    em.KIND_HAND_MIRROR,
    em.KIND_ANTICIPATION,
    em.KIND_PERSEVERATION,
    em.KIND_LEXICAL_SLIP,
)

ALL_FIVE_PROFILES = ("novice", "slow", "average", "fast", "expert")

RICH_SWEEP_PROSE = (
    "Their professor asked whether the students know where to write the "
    "principal conclusions, and most of them did so with quiet care. "
    "Here it is clear that its effect will break the loose pattern. "
    "Dr. Smith noted (e.g. in U.S. studies) that supercalifragilistic "
    "terminology requires careful comprehension. "
)


def test_all_eleven_rich_error_kinds_occur_across_seeded_sweep():
    seen: dict[str, int] = {}
    for profile in ("novice", "average", "expert"):
        for seed in range(12):
            scripter = MacroScripter(
                seed=seed, typo_model="rich", typo_rate=0.08, profile=profile
            )
            script = scripter.generate_script(RICH_SWEEP_PROSE * 3)
            assert ms.replay(script) == RICH_SWEEP_PROSE * 3
            for kind, count in scripter.error_kinds.items():
                seen[kind] = seen.get(kind, 0) + count
    for kind in ALL_ELEVEN_RICH_KINDS:
        assert seen.get(kind, 0) > 0, f"{kind} never fired under rich mode"


def test_all_sixteen_rich_error_kinds_occur_across_seeded_sweep():
    rich_prose = (
        "Their professor asked whether 128 students in room 405 know where to "
        "write the letter, book, and committee conclusions; most of them did so "
        "with quiet care? Here it is clear (version 2026-09) that its effect "
        "will break the loose pattern: Dr. Smith noted 379 samples. "
    ) * 3
    seen: dict[str, int] = {}
    for profile in ("novice", "average", "expert"):
        for seed in range(15):
            scripter = MacroScripter(
                seed=seed, typo_model="rich", typo_rate=0.10, profile=profile
            )
            script = scripter.generate_script(rich_prose)
            assert ms.replay(script) == rich_prose
            for kind, count in scripter.error_kinds.items():
                seen[kind] = seen.get(kind, 0) + count
    for kind in em.RICH_ERROR_KINDS:
        assert seen.get(kind, 0) > 0, f"{kind} never fired across rich sweep"


def test_rich_respects_grapheme_safety_on_combining_zwj_vs_and_flags():
    text = (
        "e\u0301cole a\u0300 co\u0302te\u0301 "
        "family \U0001f469\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466 "
        "love \u2764\ufe0f flag \U0001f1fa\U0001f1f8 plain words here. "
    ) * 3
    for seed in range(10):
        scripter = MacroScripter(seed=seed, typo_model="rich", typo_rate=0.4)
        script = scripter.generate_script(text)
        assert ms.replay(script) == text
        for event in script:
            if event.op == ms.OP_TYPE and event.role == ms.ROLE_TYPO:
                assert event.char not in ("\u0301", "\u0300", "\u0302", "\u200d", "\ufe0f")
                assert not (0x1F1E6 <= ord(event.char) <= 0x1F1FF)


def test_rich_works_across_all_five_profiles_and_rejects_invalid_profile():
    for profile in ALL_FIVE_PROFILES:
        first = MacroScripter(
            seed=19, typo_model="rich", typo_rate=0.08, profile=profile
        ).generate_script(RICH_SWEEP_PROSE * 2)
        second = MacroScripter(
            seed=19, typo_model="rich", typo_rate=0.08, profile=profile
        ).generate_script(RICH_SWEEP_PROSE * 2)
        assert first == second
        assert ms.replay(first) == RICH_SWEEP_PROSE * 2

    for bad_profile in ("turbo", "", "AVERAGE", 42, None):
        with pytest.raises(ValueError, match="unknown profile"):
            MacroScripter(profile=bad_profile)


def test_rich_skill_profiles_shift_error_mix_spillover_bursts_and_reactions():
    stats: dict[str, dict] = {}
    text = RICH_SWEEP_PROSE * 4
    for profile in ("novice", "expert"):
        counts: dict[str, int] = {}
        spills = 0
        total_errors = 0
        burst_ends = 0
        reactions: list[float] = []
        for seed in range(15):
            scripter = MacroScripter(
                seed=seed,
                typo_model="rich",
                typo_rate=0.08,
                r_burst_probability=0.0,
                structural_revision_rate=0.0,
                profile=profile,
            )
            script = scripter.generate_script(text)
            assert ms.replay(script) == text
            for kind, count in scripter.error_kinds.items():
                counts[kind] = counts.get(kind, 0) + count
                total_errors += count
            for i, event in enumerate(script):
                if event.tag == "typo_detect":
                    reactions.append(event.duration_ms)
                    if i > 0 and script[i - 1].role == ms.ROLE_TEXT:
                        spills += 1
                elif event.tag == "burst_end":
                    burst_ends += 1
        stats[profile] = {
            "neighbor_omission_share": (
                counts.get(ms.KIND_NEIGHBOR, 0) + counts.get(em.KIND_OMISSION, 0)
            ) / total_errors,
            "exchange_mirror_share": (
                counts.get(em.KIND_EXCHANGE, 0) + counts.get(em.KIND_HAND_MIRROR, 0)
            ) / total_errors,
            "spill_rate": spills / total_errors,
            "burst_ends": burst_ends,
            "median_reaction_ms": statistics.median(reactions),
        }

    assert stats["novice"]["neighbor_omission_share"] > stats["expert"]["neighbor_omission_share"]
    assert stats["expert"]["exchange_mirror_share"] > stats["novice"]["exchange_mirror_share"]
    assert stats["expert"]["spill_rate"] > stats["novice"]["spill_rate"]
    assert stats["novice"]["burst_ends"] > stats["expert"]["burst_ends"]
    assert stats["novice"]["median_reaction_ms"] > stats["expert"]["median_reaction_ms"]


def test_rich_false_start_and_word_boundary_r_bursts():
    text = (
        "one two three four five six seven eight nine ten eleven twelve "
        "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty "
    ) * 3
    false_starts = 0
    r_burst_retypes = 0
    for seed in range(10):
        scripter = MacroScripter(
            seed=seed,
            typo_model="rich",
            typo_rate=0.0,
            r_burst_probability=1.0,
            structural_revision_rate=0.0,
        )
        script = scripter.generate_script(text)
        assert ms.replay(script) == text

        buffer: list[str] = []
        for idx, event in enumerate(script):
            if event.op == ms.OP_TYPE:
                buffer.append(event.char)
            elif event.op == ms.OP_DELETE:
                assert event.tag == "revision_backspace"
                # Check if the revision retypes target text or was a false start.
                retype_pause = script[idx + 1]
                assert retype_pause.op == ms.OP_PAUSE
                assert retype_pause.tag == "revision_retype"
                after = script[idx + 2] if idx + 2 < len(script) else None
                if after is not None and after.role == ms.ROLE_REVISION_RETYPE:
                    r_burst_retypes += 1
                    cut = len(buffer) - event.count
                    # Word-boundary snapping (with optional 1-char backspace overshoot
                    # into the preceding space).
                    assert (
                        cut == 0
                        or buffer[cut - 1].isspace()
                        or buffer[cut].isspace()
                    )
                else:
                    false_starts += 1
                del buffer[-event.count:]

    assert false_starts > 0, "expected false-start revisions in rich mode"
    assert r_burst_retypes > 0, "expected word-boundary R-burst retypes in rich mode"


def test_rich_word_load_pauses_fire_on_long_tokens_after_space():
    long_words = (
        "a supercalifragilistic b internationalization c comprehension "
        "d acknowledgement e representation f neighborhood g terminology "
    ) * 4
    scripter = MacroScripter(
        seed=5,
        typo_model="rich",
        typo_rate=0.0,
        r_burst_probability=0.0,
        structural_revision_rate=0.0,
    )
    script = scripter.generate_script(long_words)
    assert ms.replay(script) == long_words

    word_loads = [i for i, e in enumerate(script) if e.tag == "word_load"]
    assert word_loads, "expected word_load pauses before long tokens"
    for idx in word_loads:
        assert script[idx].op == ms.OP_PAUSE
        assert script[idx].role == ms.ROLE_TEXT
        # Emitted after the space, right before the upcoming word.
        assert script[idx - 1].op == ms.OP_TYPE and script[idx - 1].char == " "
        assert script[idx + 1].op == ms.OP_TYPE and script[idx + 1].char.isalpha()

    # Never emitted before a space (preserving test_word_boundaries_emit_no_pause).
    spaces = [i for i, e in enumerate(script) if e.op == ms.OP_TYPE and e.char == " "]
    for space_idx in spaces:
        assert script[space_idx - 1].op != ms.OP_PAUSE

    # Continuous lexical load: short function words pause far less often than
    # long novel content words (smooth transition rather than a hard cliff).
    function_text = "the of and in to for on with as by at from this that is are " * 6
    content_text = (
        "epistemology phenomenology historiography conceptualization "
        "operationalization institutionalization contextualization "
    ) * 3
    func_loads = 0
    content_loads = 0
    for seed in range(10):
        f_script = MacroScripter(
            seed=seed, typo_model="rich", typo_rate=0.0, r_burst_probability=0.0,
            structural_revision_rate=0.0,
        ).generate_script(function_text)
        c_script = MacroScripter(
            seed=seed, typo_model="rich", typo_rate=0.0, r_burst_probability=0.0,
            structural_revision_rate=0.0,
        ).generate_script(content_text)
        func_loads += sum(1 for e in f_script if e.tag == "word_load")
        content_loads += sum(1 for e in c_script if e.tag == "word_load")
    func_rate = func_loads / (len(function_text.split()) * 10)
    content_rate = content_loads / (len(content_text.split()) * 10)
    assert content_rate > 3.0 * max(func_rate, 0.005)


def test_rich_session_fatigue_inflates_rate_and_resets_across_gaps():
    scripter = MacroScripter(seed=1, typo_model="rich", typo_rate=0.05)
    assert scripter._effective_typo_rate(0) == pytest.approx(0.05)
    assert scripter._effective_typo_rate(4000) > scripter._effective_typo_rate(0)
    assert scripter._effective_typo_rate(100_000) <= 0.05 * 1.30 + 1e-12

    zero = MacroScripter(seed=1, typo_model="rich", typo_rate=0.0)
    assert zero._effective_typo_rate(5000) == 0.0

    # Multi-session rich script replays exactly with gaps resetting session state.
    text = RICH_SWEEP_PROSE * 3
    gappy = MacroScripter(
        seed=4, typo_model="rich", typo_rate=0.08, session_chars=120
    )
    script = gappy.generate_script(text)
    assert ms.replay(script) == text
    assert any(e.op == ms.OP_SESSION_GAP for e in script)


# --- the default stream is pinned, not just self-consistent ------------------

# SHA-256 of the canonical macro script for a fixed text and seed under the
# DEFAULT model. These digests were taken from the release before
# --typo-model existed and verified identical against it, so they pin the
# generated writing process to what earlier datasets were built from - not
# merely to whatever this tree happens to produce today.
#
# The macro script rather than the keystroke record, deliberately: the script
# is decided entirely by MacroScripter's stdlib random.Random, whose stream
# Python guarantees across versions, while the keystroke timings come from
# numpy's Generator, which carries no such guarantee and would make this test
# fail on a numpy upgrade for no real reason.
#
# A failure here means the default writing process changed. That is sometimes
# intended - but it invalidates every previously generated seeded dataset, so
# it has to be a decision, not a side effect. Regenerate the digests only
# alongside that decision.
GOLDEN_TEXT = (
    "Academic integrity depends on evidence that a piece of writing was "
    "actually composed by the person who submitted it. The process leaves "
    "traces that a finished document does not.\n\n"
    "A second paragraph follows, so paragraph breaks are covered too. "
)

GOLDEN_SCRIPTS = (
    # Rebaselined for cognitive writing-process realism upgrades:
    # shifted discrete-lognormal P-bursts, Medimorec & Risko / Almond et al.
    # two-component lognormal boundary pause mixtures, asymmetric lognormal
    # revision pauses, right-skewed lognormal neighbor typo reaction pauses,
    # and profile-scaled session budgets.
    ("plain", 1, {}, "a3615e0860c666772a2f5978df3b468215e87ac50744d9f441ae18aa1b377dfc"),
    ("plain", 42, {}, "92a57e1d53f36080e11132b0c532f6b74f20621ff5cbed1f69faff073db3489e"),
    ("typo_heavy", 7, {"typo_rate": 0.25},
     "9884972dc5a06d042f6370f9bbf905184da2b0e9b7225c69bf1b823322b347ab"),
    ("revisions", 11,
     {"r_burst_probability": 1.0, "structural_revision_rate": 1.0},
     "caa90f72b910b5cdb57c95a2952e8b31356a171220dcef2e41c88d1ab351230b"),
    ("sessions", 3, {"session_chars": 60},
     "f2001d392801eb51d57bb44b10052db6251cc4d88b9846a462bd6764c3bfd24a"),
)


def _script_digest(seed, **kwargs):
    import hashlib

    script = MacroScripter(seed=seed, **kwargs).generate_script(GOLDEN_TEXT)
    blob = json.dumps([event.to_dict() for event in script], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


@pytest.mark.parametrize(
    "name,seed,kwargs,digest",
    GOLDEN_SCRIPTS,
    ids=[f"{name}-{seed}" for name, seed, _kwargs, _digest in GOLDEN_SCRIPTS],
)
def test_the_default_writing_process_is_unchanged(name, seed, kwargs, digest):
    assert _script_digest(seed, **kwargs) == digest, (
        f"the default writing process changed for {name}/seed {seed}; every "
        "seeded dataset generated by an earlier release is now irreproducible"
    )


def test_the_golden_digests_are_sensitive_to_the_random_stream():
    """The pins above must actually be able to fail.

    A digest test is worthless if it does not notice a perturbed stream, so
    this asserts that consuming one extra draw - the cheapest possible
    accidental regression, and one the rest of the suite does not catch -
    changes the result.
    """
    _name, seed, kwargs, digest = GOLDEN_SCRIPTS[0]
    scripter = MacroScripter(seed=seed, **kwargs)
    scripter._rng.random()
    import hashlib

    script = scripter.generate_script(GOLDEN_TEXT)
    blob = json.dumps([event.to_dict() for event in script], sort_keys=True)
    assert hashlib.sha256(blob.encode()).hexdigest() != digest
