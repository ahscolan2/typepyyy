"""Tests for error_models.

The module is an optional extra - nothing else in the project imports it - but
it emits macro_scripter events, so it inherits the project's one invariant:
`replay(build_error_script(text)) == text`.

Most of the rest of this file pins down the defects the rewrite fixed, because
each of them produced plausible-looking output rather than an error:

  * an error edit has to describe exactly the characters it mutates, or
    applying it silently corrupts a neighbouring character;
  * a correction can only be expressed as backspaces when the difference
    reaches the end of both strings, since the op vocabulary has no cursor
    movement;
  * a lexical substitution has to rewrite the occurrence it selected, not the
    first substring that matches, which used to rewrite the middle of "bits"
    when it meant to replace the word "its";
  * the confusion table lists lexical confusions only, and no longer contains
    the "public" -> "pubic" entry that was neither a homophone nor a typo
    anyone makes on purpose.
"""

import random
import statistics

import pytest

from typepyyy import macro_scripter as ms
from typepyyy.error_models import (
    ALL_ERROR_KINDS,
    ANTICIPATION_DISTANCES,
    COGNITIVE_ERROR_KINDS,
    CONFUSION_SETS,
    CONFUSIONS,
    DEFAULT_ERROR_RATE,
    DIGIT_NEIGHBOR_MAP,
    DRAFT_SYNONYM_GROUPS,
    DRAFT_SYNONYMS,
    ERROR_KINDS,
    EXTENDED_STUTTER_KEYS,
    HAND_MIRROR_MAP,
    KIND_ANTICIPATION,
    KIND_DIGIT_NEIGHBOR,
    KIND_DOUBLING_SHIFT,
    KIND_EXCHANGE,
    KIND_HAND_MIRROR,
    KIND_INSERTION,
    KIND_LEXICAL_SLIP,
    KIND_OMISSION,
    KIND_PERSEVERATION,
    KIND_PUNCT_NEIGHBOR,
    KIND_SHIFT_MISS,
    KIND_SHIFT_STICKY,
    KIND_SPACE_OMIT,
    KIND_SPACE_SWAP,
    KIND_STUTTER,
    PERSEVERATION_DISTANCES,
    PUNCT_NEIGHBOR_MAP,
    RICH_ERROR_KINDS,
    STUTTER_KEYS,
    CognitiveErrorModel,
    ErrorEdit,
    SemanticSubstitution,
    Substitution,
    delayed_correction_events,
    draft_synonym_for,
    extended_candidate_edits,
    is_grapheme_safe_span,
    is_suffix_edit,
    lexical_slip_candidate,
    minimal_correction_prefix_len,
)
from typepyyy.macro_scripter import replay

from conftest import EDGE_CASES

# Fixed, so a failure is reproducible from the test name alone.
SEEDS = (0, 1, 7, 42, 12345)

KINDS = (KIND_ANTICIPATION, KIND_PERSEVERATION, KIND_EXCHANGE, KIND_STUTTER)

# Ordinary prose with plenty of eligible positions, used wherever a test needs
# enough errors to say something about their distribution.
LETTERS = (
    "Academic integrity depends on evidence that a piece of writing was "
    "actually composed by the person who submitted it, and the writing "
    "process leaves traces that a finished document does not. "
)

# Texts that each contain at least one word from the confusion table. The
# shared corpus does not - its vocabulary was chosen for keystroke coverage,
# not for homophones - so the substitution tests bring their own.
CONFUSABLE_TEXTS = (
    "The book lost its cover.",
    "Their house is over there.",
    "It is easier to accept the effect than to affect the cause.",
    "You're going to lose the thread if the argument is too loose.",
    "The principal complained about the weather, whether or not it mattered.",
)


@pytest.fixture
def model() -> CognitiveErrorModel:
    return CognitiveErrorModel(error_rate=0.15, seed=20240617)


def covered_positions(edits) -> set:
    """Every character index the edits describe."""
    return {
        index
        for edit in edits
        for index in range(edit.index, edit.index + len(edit.intended))
    }


# --- the composition invariant -----------------------------------------------


def test_build_error_script_reproduces_the_corpus(corpus):
    model = CognitiveErrorModel(error_rate=0.1, seed=99)
    for index, text in enumerate(corpus):
        script = model.build_error_script(text)
        assert replay(script) == text, f"corpus[{index}]: {text!r}"


@pytest.mark.parametrize("error_rate", [0.0, 0.5, 1.0])
def test_build_error_script_holds_at_rate_extremes(sample_corpus, error_rate):
    model = CognitiveErrorModel(error_rate=error_rate, seed=5)
    for text in sample_corpus:
        assert replay(model.build_error_script(text)) == text


@pytest.mark.parametrize("name", sorted(EDGE_CASES))
def test_build_error_script_reproduces_edge_cases(name):
    text = EDGE_CASES[name]
    model = CognitiveErrorModel(error_rate=1.0, seed=3)
    assert replay(model.build_error_script(text)) == text


def test_an_empty_text_produces_an_empty_script(model):
    assert model.build_error_script("") == []


def test_no_errors_at_rate_zero():
    model = CognitiveErrorModel(error_rate=0.0, seed=1)
    script = model.build_error_script(LETTERS)
    assert [event.char for event in script] == list(LETTERS)
    assert {event.op for event in script} == {ms.OP_TYPE}
    assert {event.role for event in script} == {ms.ROLE_TEXT}


def test_the_script_uses_only_known_ops_and_roles(sample_corpus):
    model = CognitiveErrorModel(error_rate=0.4, seed=8)
    ops = {ms.OP_TYPE, ms.OP_DELETE, ms.OP_PAUSE}
    roles = {ms.ROLE_TEXT, ms.ROLE_TYPO, ms.ROLE_CORRECTION}
    for text in sample_corpus:
        for event in model.build_error_script(text):
            assert event.op in ops
            assert event.role in roles


def test_every_error_in_the_script_is_fixed_before_typing_continues():
    # The error is corrected immediately, which is what keeps the deletion at
    # the end of the buffer where a backspace can reach it.
    model = CognitiveErrorModel(error_rate=1.0, seed=4)
    script = model.build_error_script(LETTERS)
    typo_runs = [
        index for index, event in enumerate(script)
        if event.role == ms.ROLE_TYPO and event.op == ms.OP_TYPE
        and (index == 0 or script[index - 1].role != ms.ROLE_TYPO)
    ]
    assert len(typo_runs) > 20, "not enough errors to test the structure"

    for start in typo_runs:
        typed = []
        index = start
        while script[index].op == ms.OP_TYPE and script[index].role == ms.ROLE_TYPO:
            typed.append(script[index].char)
            index += 1

        pause = script[index]
        assert pause.op == ms.OP_PAUSE and pause.role == ms.ROLE_TYPO
        assert (
            ms.TYPO_REACTION_RANGE[0] <= pause.duration_ms <= ms.TYPO_REACTION_RANGE[1]
        )

        delete = script[index + 1]
        assert delete.op == ms.OP_DELETE and delete.role == ms.ROLE_CORRECTION
        # Exactly what was typed comes back off, no more and no less.
        assert delete.count == len(typed)

        retyped = []
        cursor = index + 2
        while (
            cursor < len(script)
            and script[cursor].op == ms.OP_TYPE
            and script[cursor].role == ms.ROLE_CORRECTION
        ):
            retyped.append(script[cursor].char)
            cursor += 1
        assert retyped and "".join(retyped) != "".join(typed)


# --- error planning ----------------------------------------------------------


def test_edits_are_sorted_and_never_overlap(sample_corpus):
    model = CognitiveErrorModel(error_rate=0.5, seed=6)
    for text in sample_corpus:
        edits = model.plan_errors(text)
        assert [edit.index for edit in edits] == sorted(edit.index for edit in edits)
        cursor = -1
        for edit in edits:
            assert edit.index > cursor
            cursor = edit.index + len(edit.intended) - 1


def test_every_edit_describes_the_text_it_sits_on(sample_corpus):
    # An edit that misdescribes its own span mutates a character it never
    # looked at, which is how a "corrected" error can corrupt the text.
    model = CognitiveErrorModel(error_rate=0.5, seed=6)
    checked = 0
    for text in sample_corpus:
        for edit in model.plan_errors(text):
            checked += 1
            span = text[edit.index:edit.index + len(edit.intended)]
            assert span == edit.intended
            assert edit.typed != edit.intended
            assert edit.kind in KINDS
    assert checked > 500, "too few errors planned to have tested anything"


def test_introduce_errors_is_apply_edits_of_plan_errors():
    first = CognitiveErrorModel(error_rate=0.2, seed=11)
    second = CognitiveErrorModel(error_rate=0.2, seed=11)
    assert first.introduce_errors(LETTERS) == second.apply_edits(
        LETTERS, second.plan_errors(LETTERS)
    )


def test_errors_never_land_on_a_non_letter(sample_corpus):
    # A space is struck by the thumb and is not part of a letter sequence.
    model = CognitiveErrorModel(error_rate=1.0, seed=2)
    for text in sample_corpus:
        for edit in model.plan_errors(text):
            assert text[edit.index].isalpha()


def test_a_text_of_digits_and_punctuation_gets_no_errors():
    model = CognitiveErrorModel(error_rate=1.0, seed=3)
    assert model.plan_errors("1234 !!! ... 5678 @#$%") == []
    assert model.introduce_errors("1234 !!! ... 5678 @#$%") == "1234 !!! ... 5678 @#$%"


def test_rate_zero_plans_nothing(sample_corpus):
    model = CognitiveErrorModel(error_rate=0.0, seed=1)
    for text in sample_corpus:
        assert model.plan_errors(text) == []
        assert model.introduce_errors(text) == text


def test_rate_one_uses_every_eligible_position(sample_corpus):
    # At rate 1.0 the Bernoulli trial always fires, so a position is left alone
    # only when no error kind is physically applicable there. The previous
    # version chose a kind first and gave up silently when it did not fit, which
    # is what made the achieved rate unrelated to the configured one.
    saturated = CognitiveErrorModel(error_rate=1.0, seed=2)
    for text in sample_corpus:
        covered = covered_positions(saturated.plan_errors(text))
        for index in range(len(text)):
            if index not in covered:
                assert saturated._candidates(text, index) == []


# --- error kinds -------------------------------------------------------------


def candidates_by_kind(model, text, index) -> dict:
    return {edit.kind: edit for edit in model._candidates(text, index)}


def test_no_candidates_at_a_non_letter(model):
    for index, char in enumerate("ab cd,ef"):
        if not char.isalpha():
            assert model._candidates("ab cd,ef", index) == []


def test_an_exchange_swaps_two_adjacent_letters(model):
    edit = candidates_by_kind(model, "the", 0)[KIND_EXCHANGE]
    assert edit.index == 0
    assert edit.intended == "th"
    assert edit.typed == "ht"
    assert model.apply_edits("the", [edit]) == "hte"


def test_an_exchange_needs_two_different_letters(model):
    # "ll" exchanged with itself is not an error anyone can observe.
    assert KIND_EXCHANGE not in candidates_by_kind(model, "ll ", 0)
    assert KIND_EXCHANGE not in candidates_by_kind(model, "a b", 0)


def test_a_stutter_doubles_the_key(model):
    edit = candidates_by_kind(model, "to", 0)[KIND_STUTTER]
    assert edit.intended == "t"
    assert edit.typed == "tt"
    assert model.apply_edits("to", [edit]) == "tto"


def test_a_stutter_only_happens_on_the_documented_keys(sample_corpus):
    model = CognitiveErrorModel(error_rate=1.0, seed=9)
    for text in sample_corpus:
        for edit in model.plan_errors(text):
            if edit.kind == KIND_STUTTER:
                assert edit.intended.lower() in STUTTER_KEYS


def test_an_anticipation_pulls_a_character_from_ahead(model):
    text = "abcde"
    edits = [
        edit for edit in model._candidates(text, 0)
        if edit.kind == KIND_ANTICIPATION
    ]
    assert {edit.typed for edit in edits} == {
        text[distance] for distance in ANTICIPATION_DISTANCES
    }


def test_a_perseveration_repeats_a_character_from_behind(model):
    text = "abcde"
    edits = [
        edit for edit in model._candidates(text, 3)
        if edit.kind == KIND_PERSEVERATION
    ]
    assert {edit.typed for edit in edits} == {
        text[3 - distance] for distance in PERSEVERATION_DISTANCES
    }


def test_an_anticipation_validates_the_index_it_actually_mutates(model):
    # The edit replaces one character, so it has to describe one character.
    # Describing a longer span would make apply_edits check - and overwrite -
    # characters the error never touched.
    text = "abcde"
    for index in range(len(text)):
        for edit in model._candidates(text, index):
            if edit.kind != KIND_ANTICIPATION:
                continue
            assert len(edit.intended) == 1
            assert edit.intended == text[edit.index]
            flawed = model.apply_edits(text, [edit])
            assert flawed == text[:index] + edit.typed + text[index + 1:]
            # The character it was anticipated from is still where it was.
            assert len(flawed) == len(text)


def test_an_anticipation_never_looks_past_the_end(model):
    # "abc" is shorter than the longest anticipation distance, so only the first
    # position has anything to anticipate from.
    def anticipations(index):
        return [
            edit.typed for edit in model._candidates("abc", index)
            if edit.kind == KIND_ANTICIPATION
        ]

    assert anticipations(0) == ["c"]
    assert anticipations(1) == []
    assert anticipations(2) == []


def test_kinds_are_only_offered_where_they_apply(model):
    # A lone letter between spaces has no neighbour to exchange with, nothing
    # ahead to anticipate and nothing behind to perseverate.
    assert model._candidates(" a ", 1) == []
    assert [edit.kind for edit in model._candidates(" t ", 1)] == [KIND_STUTTER]


# --- apply_edits validation --------------------------------------------------


def test_apply_edits_of_nothing_returns_the_text(model):
    assert model.apply_edits(LETTERS, []) == LETTERS


def test_apply_edits_rejects_an_edit_that_misdescribes_the_text(model):
    wrong = ErrorEdit(KIND_ANTICIPATION, 0, "zz", "xx")
    with pytest.raises(ValueError, match="does not match the text it describes"):
        model.apply_edits("abcdef", [wrong])


def test_apply_edits_rejects_overlapping_edits(model):
    edits = [
        ErrorEdit(KIND_EXCHANGE, 0, "ab", "ba"),
        ErrorEdit(KIND_STUTTER, 1, "b", "bb"),
    ]
    with pytest.raises(ValueError, match="overlap"):
        model.apply_edits("abcdef", edits)


def test_apply_edits_applies_several_edits_left_to_right(model):
    edits = [
        ErrorEdit(KIND_EXCHANGE, 0, "ab", "ba"),
        ErrorEdit(KIND_STUTTER, 4, "e", "ee"),
    ]
    assert model.apply_edits("abcdef", edits) == "bacdeef"


# --- correction: is_suffix_edit ----------------------------------------------


@pytest.mark.parametrize(
    "original,flawed",
    [
        ("hello", "helol"),      # transposition of the last two characters
        ("hello", "hellp"),      # the final character is wrong
        ("hello", "hell"),       # one short: type the rest
        ("hello", "helloo"),     # one too many: delete it
        ("ab", "ba"),
        ("", ""),
        ("a", ""),
        ("", "a"),
        ("abc", "abcdef"),
    ],
)
def test_is_suffix_edit_accepts_an_edit_that_reaches_the_end(original, flawed):
    assert is_suffix_edit(original, flawed)


@pytest.mark.parametrize(
    "original,flawed",
    [
        ("hello world", "helol world"),  # the transposition is behind " world"
        ("abc", "axc"),
        ("cat", "cot"),
        ("the cat sat", "teh cat sat"),
        ("hello", "hell0o"),  # a stray character before a shared final "o"
        ("aab", "ab"),
    ],
)
def test_is_suffix_edit_rejects_an_interior_edit(original, flawed):
    # A DELETE is a backspace at the end of the buffer; reaching an interior
    # difference would mean destroying the shared suffix and retyping it, which
    # is not what a writer does and not what the op vocabulary models.
    assert not is_suffix_edit(original, flawed)


def test_is_suffix_edit_is_true_when_nothing_differs():
    assert is_suffix_edit("hello", "hello")


# --- correction: scripts -----------------------------------------------------


def type_out(text: str):
    """The events that type `text` from an empty buffer."""
    return [ms.ScriptEvent(ms.OP_TYPE, char=char) for char in text]


@pytest.mark.parametrize(
    "original,flawed",
    [
        ("hello", "helol"),
        ("hello", "hellp"),
        ("hello", "hell"),
        ("hello", "helloo"),
        ("writing", "writign"),
        ("a", ""),
    ],
)
def test_a_correction_script_turns_the_flawed_buffer_into_the_original(
    original, flawed
):
    model = CognitiveErrorModel(seed=1)
    events = model.generate_correction_script(original, flawed)
    assert replay(type_out(flawed) + events) == original


def test_a_correction_script_is_empty_when_nothing_is_wrong():
    assert CognitiveErrorModel(seed=1).generate_correction_script("same", "same") == []


@pytest.mark.parametrize("original,flawed", [("e\u0301", "e\u0302"), ("a\r\n", "a\r")])
def test_suffix_repair_rejects_splitting_a_grapheme(original, flawed):
    with pytest.raises(ValueError, match="grapheme"):
        CognitiveErrorModel(seed=1).generate_correction_script(original, flawed)


def test_repeated_letter_error_waits_for_a_visible_divergence():
    edits = extended_candidate_edits("letter", 2, neighbor_keys=ms.NEIGHBOR_KEYS)
    assert not any(edit.kind == KIND_OMISSION for edit in edits)
    assert any(edit.kind == KIND_DOUBLING_SHIFT and edit.typed == "te" for edit in edits)


def test_a_correction_script_deletes_only_back_to_the_divergence():
    model = CognitiveErrorModel(seed=1)
    events = model.generate_correction_script("hello", "helol")
    deletes = [event for event in events if event.op == ms.OP_DELETE]
    assert [event.count for event in deletes] == [2]
    assert [event.char for event in events if event.op == ms.OP_TYPE] == ["l", "o"]
    assert {event.role for event in events} == {ms.ROLE_CORRECTION}


def test_a_correction_script_only_types_when_the_buffer_is_short():
    model = CognitiveErrorModel(seed=1)
    events = model.generate_correction_script("hello", "hel")
    assert [event.op for event in events] == [ms.OP_PAUSE] + [ms.OP_TYPE] * 2


def test_a_correction_script_opens_with_a_reaction_pause():
    model = CognitiveErrorModel(seed=1)
    events = model.generate_correction_script("hello", "helol")
    assert events[0].op == ms.OP_PAUSE
    assert (
        ms.TYPO_REACTION_RANGE[0]
        <= events[0].duration_ms
        <= ms.TYPO_REACTION_RANGE[1]
    )


@pytest.mark.parametrize(
    "original,flawed",
    [
        ("hello world", "helol world"),
        ("the cat sat", "teh cat sat"),
        ("abc", "axc"),
    ],
)
def test_an_interior_correction_is_refused_with_an_explanation(original, flawed):
    model = CognitiveErrorModel(seed=1)
    with pytest.raises(ValueError, match="not expressible as backspaces"):
        model.generate_correction_script(original, flawed)


def test_the_refusal_names_both_strings():
    model = CognitiveErrorModel(seed=1)
    with pytest.raises(ValueError) as excinfo:
        model.generate_correction_script("hello world", "helol world")
    message = str(excinfo.value)
    assert "helol world" in message and "hello world" in message
    assert "DELETE" in message


def test_correction_events_type_notice_delete_and_retype():
    model = CognitiveErrorModel(seed=1)
    edit = ErrorEdit(KIND_EXCHANGE, 0, "th", "ht")
    events = model.correction_events(edit)

    assert [event.op for event in events] == [
        ms.OP_TYPE, ms.OP_TYPE, ms.OP_PAUSE, ms.OP_DELETE, ms.OP_TYPE, ms.OP_TYPE,
    ]
    assert [event.char for event in events[:2]] == ["h", "t"]
    assert events[3].count == 2
    assert [event.char for event in events[4:]] == ["t", "h"]
    assert [event.role for event in events] == [
        ms.ROLE_TYPO, ms.ROLE_TYPO, ms.ROLE_TYPO,
        ms.ROLE_CORRECTION, ms.ROLE_CORRECTION, ms.ROLE_CORRECTION,
    ]


def test_correction_events_delete_exactly_what_was_typed(sample_corpus):
    model = CognitiveErrorModel(error_rate=0.4, seed=13)
    checked = 0
    for text in sample_corpus:
        for edit in model.plan_errors(text):
            checked += 1
            events = model.correction_events(edit)
            typed = [e for e in events if e.op == ms.OP_TYPE and e.role == ms.ROLE_TYPO]
            deleted = sum(e.count for e in events if e.op == ms.OP_DELETE)
            assert deleted == len(typed) == len(edit.typed)
    assert checked > 500, "too few errors planned to have tested anything"


def test_every_planned_error_is_correctable_by_backspacing(sample_corpus):
    # This is the property that lets correction_events use a bare DELETE: the
    # error is at the end of the buffer at the moment it is noticed, so the
    # backspace can reach it without any cursor movement.
    model = CognitiveErrorModel(error_rate=0.5, seed=17)
    checked = 0
    for text in sample_corpus:
        for edit in model.plan_errors(text):
            checked += 1
            prefix = text[:edit.index]
            assert is_suffix_edit(prefix + edit.intended, prefix + edit.typed)
    assert checked > 500, "too few errors planned to have tested anything"


def test_a_correction_script_can_fix_any_planned_error():
    model = CognitiveErrorModel(error_rate=0.5, seed=19)
    edits = model.plan_errors(LETTERS)
    assert edits
    for edit in edits:
        prefix = LETTERS[:edit.index]
        original = prefix + edit.intended
        flawed = prefix + edit.typed
        events = model.generate_correction_script(original, flawed)
        assert replay(type_out(flawed) + events) == original


# --- determinism -------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_the_same_seed_plans_the_same_errors(seed):
    first = CognitiveErrorModel(error_rate=0.2, seed=seed).plan_errors(LETTERS)
    second = CognitiveErrorModel(error_rate=0.2, seed=seed).plan_errors(LETTERS)
    assert first == second


@pytest.mark.parametrize("seed", SEEDS)
def test_introduce_errors_is_deterministic_under_a_fixed_seed(seed):
    text = LETTERS * 3
    first = CognitiveErrorModel(error_rate=0.08, seed=seed).introduce_errors(text)
    second = CognitiveErrorModel(error_rate=0.08, seed=seed).introduce_errors(text)
    assert first == second
    assert first != text, "no error was introduced, so nothing was tested"


def test_different_seeds_give_different_errors():
    results = [
        CognitiveErrorModel(error_rate=0.15, seed=seed).introduce_errors(LETTERS * 2)
        for seed in SEEDS
    ]
    for index, other in enumerate(results[1:], start=1):
        assert other != results[0], f"seed {SEEDS[index]} matched seed {SEEDS[0]}"


def test_the_same_seed_builds_the_same_script():
    first = CognitiveErrorModel(error_rate=0.2, seed=3).build_error_script(LETTERS)
    second = CognitiveErrorModel(error_rate=0.2, seed=3).build_error_script(LETTERS)
    assert first == second


def test_churning_the_global_rng_does_not_change_the_output():
    baseline = CognitiveErrorModel(error_rate=0.2, seed=7).plan_errors(LETTERS)

    random.seed(1)
    for _ in range(1000):
        random.random()
    subject = CognitiveErrorModel(error_rate=0.2, seed=7)
    random.seed(2)
    for _ in range(500):
        random.gauss(0.0, 1.0)

    assert subject.plan_errors(LETTERS) == baseline


def test_planning_does_not_disturb_the_global_rng():
    random.seed(4242)
    before = random.getstate()
    CognitiveErrorModel(error_rate=0.3, seed=7).build_error_script(LETTERS)
    SemanticSubstitution(seed=7).maybe_substitute("its their to then")
    assert random.getstate() == before


def test_interleaving_another_model_does_not_change_the_output():
    baseline = CognitiveErrorModel(error_rate=0.2, seed=7).plan_errors(LETTERS)

    subject = CognitiveErrorModel(error_rate=0.2, seed=7)
    noise = CognitiveErrorModel(error_rate=0.2, seed=8)
    noise.plan_errors(LETTERS)
    assert subject.plan_errors(LETTERS) == baseline


# --- the achieved error rate -------------------------------------------------

# The rate is per *eligible* position, so the achieved rate is measured against
# the positions where some error kind applies (about 1256 of the 1520 characters
# below) rather than against len(text).
#
# Each figure is averaged over 40 fixed seeds, so the test is deterministic
# rather than a sampling experiment. The Bernoulli standard error at p = 0.08
# over 1256 positions is 0.0077, which the average over 40 seeds brings down to
# 0.0012, so the tolerance below is between three and five standard errors
# depending on the rate. Measured deviations at these seeds are all under
# 0.0007.
RATE_SEEDS = range(40)
RATE_TOLERANCE = 0.004
RATE_TEXT = LETTERS * 8


def achieved_rate(model: CognitiveErrorModel, text: str) -> float:
    eligible = sum(1 for index in range(len(text)) if model._candidates(text, index))
    assert eligible, "the text has no eligible positions"
    return len(model.plan_errors(text)) / eligible


@pytest.mark.slow
@pytest.mark.parametrize("error_rate", [0.01, 0.03, 0.08])
def test_the_achieved_error_rate_matches_the_configured_one(error_rate):
    rates = [
        achieved_rate(CognitiveErrorModel(error_rate=error_rate, seed=seed), RATE_TEXT)
        for seed in RATE_SEEDS
    ]
    assert statistics.mean(rates) == pytest.approx(error_rate, abs=RATE_TOLERANCE)


@pytest.mark.slow
def test_a_high_rate_falls_slightly_short_of_the_configured_one():
    # A position consumed by an error is not tried again, so the achieved rate
    # sits just under the configured one and the gap grows with the rate. At
    # 0.25 it is about 5%; anything larger means errors are being dropped.
    rates = [
        achieved_rate(CognitiveErrorModel(error_rate=0.25, seed=seed), RATE_TEXT)
        for seed in RATE_SEEDS
    ]
    mean = statistics.mean(rates)
    assert 0.9 * 0.25 <= mean < 0.25


def test_the_error_count_scales_with_the_rate():
    counts = [
        len(CognitiveErrorModel(error_rate=rate, seed=21).plan_errors(RATE_TEXT))
        for rate in (0.0, 0.02, 0.05, 0.1, 0.2)
    ]
    assert counts == sorted(counts)
    assert counts[0] == 0 and counts[-1] > counts[1]


@pytest.mark.parametrize("error_rate", [-0.001, 1.001, -1.0, 2.0, float("nan")])
def test_an_out_of_range_error_rate_is_rejected(error_rate):
    with pytest.raises(ValueError, match="error_rate must be in"):
        CognitiveErrorModel(error_rate=error_rate)


@pytest.mark.parametrize("error_rate", [0.0, 0.5, 1.0])
def test_boundary_rates_are_accepted(error_rate):
    assert CognitiveErrorModel(error_rate=error_rate).error_rate == error_rate


def test_the_default_rate_is_the_documented_one():
    assert CognitiveErrorModel().error_rate == DEFAULT_ERROR_RATE == 0.03


def test_an_error_edit_serialises():
    edit = ErrorEdit(KIND_STUTTER, 4, "t", "tt")
    assert edit.to_dict() == {
        "kind": KIND_STUTTER, "index": 4, "intended": "t", "typed": "tt",
    }


# --- the confusion table -----------------------------------------------------


def test_the_public_entry_is_gone():
    # "public" -> "pubic" is a keyboard slip, not a lexical confusion, and it
    # made the table's output unusable in anything anyone would read.
    assert "public" not in CONFUSIONS
    assert "pubic" not in CONFUSIONS
    for word, replacements in CONFUSIONS.items():
        assert "pubic" not in replacements, word


@pytest.mark.parametrize(
    "motor_error", [("form", "from"), ("expert", "erpert"), ("public", "pubic")]
)
def test_motor_errors_are_not_in_the_lexical_table(motor_error):
    # Keyboard slips and transpositions belong to CognitiveErrorModel or to
    # macro_scripter's neighbour-key model, not to a table of word confusions.
    word, slip = motor_error
    assert slip not in CONFUSIONS.get(word, ())


def test_every_set_is_symmetric():
    # An asymmetric mapping is what produced pairs no writer makes; each set is
    # unordered, so every member has to reach every other.
    for group in CONFUSION_SETS:
        for word in group:
            assert set(CONFUSIONS[word]) == set(group) - {word}


def test_no_word_is_confused_with_itself():
    for word, replacements in CONFUSIONS.items():
        assert word not in replacements


def test_no_word_appears_in_two_sets():
    # The table is built by flattening the sets, so a word in two of them would
    # silently keep only the last.
    seen = set()
    for group in CONFUSION_SETS:
        for word in group:
            assert word not in seen, word
            seen.add(word)


def test_every_set_has_at_least_two_members():
    for group in CONFUSION_SETS:
        assert len(group) >= 2


def test_the_table_is_lower_case():
    for word in CONFUSIONS:
        assert word == word.lower()


# --- SemanticSubstitution ----------------------------------------------------


def test_a_text_without_confusable_words_is_returned_unchanged():
    text = "Nothing inside this sentence can be mistaken for another word."
    assert SemanticSubstitution(seed=1).maybe_substitute(text) == (text, None)


def test_a_confusable_word_is_replaced():
    text, substitution = SemanticSubstitution(seed=1).maybe_substitute(
        "The book lost its cover."
    )
    assert substitution == Substitution(14, "its", "it's")
    assert text == "The book lost it's cover."


def test_its_is_not_matched_inside_bits():
    # The previous version called str.replace(word, replacement, 1), which
    # rewrote the first substring anywhere in the text: substituting "its"
    # rewrote the middle of "bits".
    substituter = SemanticSubstitution(seed=1)
    assert substituter.candidates("bits and bits") == []
    assert substituter.maybe_substitute("bits and bits") == ("bits and bits", None)

    text, substitution = substituter.maybe_substitute("bits and its parts")
    assert substitution.index == 9
    assert text == "bits and it's parts"
    assert text.startswith("bits and ")


@pytest.mark.parametrize("word", ["bits", "pits", "itself", "fits", "orbits"])
def test_a_confusable_word_inside_a_longer_word_is_not_a_candidate(word):
    assert SemanticSubstitution(seed=1).candidates(f"one {word} two") == []


def test_the_occurrence_that_was_selected_is_the_one_replaced():
    # Spliced in by position, so whichever occurrence the model chose is the one
    # that changes and the rest of the text is untouched.
    text = "its cover and its spine"
    chosen = set()
    for seed in range(50):
        new_text, substitution = SemanticSubstitution(seed=seed).maybe_substitute(text)
        chosen.add(substitution.index)
        assert new_text == (
            text[:substitution.index]
            + substitution.replacement
            + text[substitution.index + len(substitution.original):]
        )
        assert text[
            substitution.index:substitution.index + len(substitution.original)
        ] == substitution.original
    # Both occurrences come up over the seed range, so the test is not passing
    # merely because the first one is always chosen.
    assert chosen == {0, 14}


def test_the_substitution_is_spliced_by_position():
    substituted = 0
    for seed in range(12):
        substituter = SemanticSubstitution(seed=seed)
        for text in CONFUSABLE_TEXTS:
            new_text, substitution = substituter.maybe_substitute(text)
            assert substitution is not None, text
            substituted += 1
            assert new_text == (
                text[:substitution.index]
                + substitution.replacement
                + text[substitution.index + len(substitution.original):]
            )
    assert substituted == 12 * len(CONFUSABLE_TEXTS)


def test_maybe_substitute_is_safe_on_any_text(sample_corpus):
    # A caller augmenting a corpus feeds it whatever the corpus holds, so emoji,
    # RTL, CJK, lone whitespace and the empty string all reach this unfiltered.
    substituter = SemanticSubstitution(seed=5)
    for text in sample_corpus:
        new_text, substitution = substituter.maybe_substitute(text)
        if substitution is None:
            assert new_text == text
        else:
            assert new_text == (
                text[:substitution.index]
                + substitution.replacement
                + text[substitution.index + len(substitution.original):]
            )


def test_the_replacement_is_never_the_word_it_replaced():
    for seed in range(30):
        _text, substitution = SemanticSubstitution(seed=seed).maybe_substitute(
            "their there its it's then than to too"
        )
        assert substitution.replacement.lower() != substitution.original.lower()


@pytest.mark.parametrize(
    "text,expected",
    [
        ("its cover", "it's"),
        ("Its cover", "It's"),
        ("ITS COVER", "IT'S"),
    ],
)
def test_the_replacement_takes_the_case_of_the_word_it_replaces(text, expected):
    new_text, substitution = SemanticSubstitution(seed=1).maybe_substitute(text)
    assert substitution.replacement == expected
    assert new_text.startswith(expected)


def test_a_single_upper_case_letter_is_not_treated_as_shouting():
    # len(source) > 1 guards the all-caps branch, so "A" keeps title case.
    _text, substitution = SemanticSubstitution(seed=1).maybe_substitute("To the point")
    assert substitution.original == "To"
    assert substitution.replacement == "Too"


def test_a_word_with_a_typographic_apostrophe_is_recognised():
    # \w+ would split "it’s" into two tokens and never match the table.
    text, substitution = SemanticSubstitution(seed=1).maybe_substitute("It’s a test")
    assert substitution.original == "It’s"
    assert substitution.replacement == "Its"
    assert text == "Its a test"


def test_candidates_finds_every_confusable_word():
    words = [
        match.group(0)
        for match in SemanticSubstitution(seed=1).candidates(
            "their book is over there and its cover is loose"
        )
    ]
    assert words == ["their", "there", "its", "loose"]


def test_substitution_is_deterministic():
    text = "their book is over there and its cover is loose"
    for seed in SEEDS:
        first = SemanticSubstitution(seed=seed).maybe_substitute(text)
        second = SemanticSubstitution(seed=seed).maybe_substitute(text)
        assert first == second


def test_different_seeds_choose_different_substitutions():
    text = "their book is over there and its cover is loose"
    results = {
        SemanticSubstitution(seed=seed).maybe_substitute(text)[0]
        for seed in range(20)
    }
    assert len(results) > 1


def test_a_substitution_serialises():
    substitution = Substitution(3, "its", "it's")
    assert substitution.to_dict() == {
        "kind": "lexical_confusion",
        "index": 3,
        "original": "its",
        "replacement": "it's",
    }


def test_substitution_leaves_the_text_a_valid_target(sample_corpus):
    # The result is a different text, not a mistyping of the same one, so it has
    # to be scriptable in its own right - it is the target the generator records.
    substituter = SemanticSubstitution(seed=2)
    scripter = ms.MacroScripter(seed=2)
    for text in sample_corpus[::4]:
        new_text, _substitution = substituter.maybe_substitute(text)
        assert replay(scripter.generate_script(new_text)) == new_text


# --- extended rich error models, grapheme safety, and delayed correction -----


def test_error_edit_and_substitution_use_slots():
    edit = ErrorEdit(KIND_STUTTER, 0, "t", "tt")
    sub = Substitution(0, "its", "it's")
    assert hasattr(ErrorEdit, "__slots__")
    assert hasattr(Substitution, "__slots__")
    assert not hasattr(edit, "__dict__")
    assert not hasattr(sub, "__dict__")


def test_apply_edits_rejects_negative_index_with_clear_message(model):
    bad = ErrorEdit(KIND_STUTTER, -1, "a", "aa")
    with pytest.raises(ValueError, match="edit index must be >= 0"):
        model.apply_edits("abc", [bad])


def test_expanded_confusion_sets_preserve_originals_and_add_pairs():
    for expected_pair in (
        ("their", "there", "they're"),
        ("its", "it's"),
        ("led", "lead"),
        ("where", "were"),
        ("here", "hear"),
        ("know", "no"),
        ("right", "write"),
        ("piece", "peace"),
        ("break", "brake"),
        ("quiet", "quite"),
    ):
        assert expected_pair in CONFUSION_SETS
        for word in expected_pair:
            assert word in CONFUSIONS


def test_extended_stutter_keys_and_hand_mirror_invariants():
    assert STUTTER_KEYS <= EXTENDED_STUTTER_KEYS
    assert len(EXTENDED_STUTTER_KEYS) > len(STUTTER_KEYS)
    assert HAND_MIRROR_MAP
    for key, mirror in HAND_MIRROR_MAP.items():
        assert key != mirror
        assert HAND_MIRROR_MAP[mirror] == key


def test_is_grapheme_safe_span_guards_combining_zwj_vs_and_flags():
    assert is_grapheme_safe_span("hello world", 0, 5)
    assert is_grapheme_safe_span("hello world", 2, 2)

    # Combining mark (e + combining acute accent)
    combining = "e\u0301cole"
    assert not is_grapheme_safe_span(combining, 0, 1)
    assert not is_grapheme_safe_span(combining, 1, 2)
    assert not is_grapheme_safe_span(combining, 0, 2)
    assert not is_grapheme_safe_span(combining, 1, 1)
    assert is_grapheme_safe_span(combining, 2, 2)
    assert is_grapheme_safe_span(combining, 2, 6)

    # ZWJ family emoji
    zwj = "a\U0001f469\u200d\U0001f467b"
    assert is_grapheme_safe_span(zwj, 0, 1)
    assert not is_grapheme_safe_span(zwj, 1, 2)
    assert not is_grapheme_safe_span(zwj, 2, 3)
    assert not is_grapheme_safe_span(zwj, 3, 4)
    assert is_grapheme_safe_span(zwj, 4, 5)

    # Variation selector (heart + VS16)
    vs = "\u2764\ufe0f!"
    assert not is_grapheme_safe_span(vs, 0, 1)
    assert not is_grapheme_safe_span(vs, 1, 2)
    assert is_grapheme_safe_span(vs, 2, 3)

    # Regional indicators (flag)
    flag = "x\U0001f1fa\U0001f1f8y"
    assert is_grapheme_safe_span(flag, 0, 1)
    assert not is_grapheme_safe_span(flag, 1, 2)
    assert not is_grapheme_safe_span(flag, 2, 3)
    assert not is_grapheme_safe_span(flag, 1, 3)
    assert not is_grapheme_safe_span(flag, 2, 2)
    assert is_grapheme_safe_span(flag, 3, 4)

    # Out-of-bounds / invalid indices
    assert not is_grapheme_safe_span("abc", -1, 1)
    assert not is_grapheme_safe_span("abc", 0, 4)
    assert not is_grapheme_safe_span("abc", 2, 1)
    assert not is_grapheme_safe_span("abc", True, 2)


def test_extended_candidate_edits_emits_all_character_kinds_with_clean_casing():
    # "The" at 0 -> shift_miss, neighbor, insertion, exchange ("Ht", not "hT"),
    # stutter, hand_mirror, anticipation ("E").
    at_cap = extended_candidate_edits("The", 0, neighbor_keys=ms.NEIGHBOR_KEYS)
    kinds_at_cap = {e.kind for e in at_cap}
    assert {
        ms.KIND_NEIGHBOR, KIND_INSERTION, KIND_EXCHANGE, KIND_STUTTER,
        KIND_SHIFT_MISS, KIND_HAND_MIRROR, KIND_ANTICIPATION,
    } <= kinds_at_cap
    exchanges = [e for e in at_cap if e.kind == KIND_EXCHANGE]
    assert exchanges == [ErrorEdit(KIND_EXCHANGE, 0, "Th", "Ht")]
    shift_misses = [e for e in at_cap if e.kind == KIND_SHIFT_MISS]
    assert shift_misses == [ErrorEdit(KIND_SHIFT_MISS, 0, "T", "t")]

    # "The" at 1 ('h') -> shift_sticky ('H'), omission ("he" -> "e"),
    # perseveration ('t', NOT spurious uppercase 'T').
    after_cap = extended_candidate_edits("The", 1, neighbor_keys=ms.NEIGHBOR_KEYS)
    assert ErrorEdit(KIND_SHIFT_STICKY, 1, "h", "H") in after_cap
    assert ErrorEdit(KIND_OMISSION, 1, "he", "e") in after_cap
    persev = [e for e in after_cap if e.kind == KIND_PERSEVERATION]
    assert all(e.typed.islower() for e in persev)
    assert ErrorEdit(KIND_PERSEVERATION, 1, "h", "t") in persev

    # "camelCase" at 2 ('m') -> anticipation of index 5 ('C') stays lowercase 'c'.
    camel = extended_candidate_edits("camelCase", 2, neighbor_keys=ms.NEIGHBOR_KEYS)
    antic = [e for e in camel if e.kind == KIND_ANTICIPATION]
    assert all(e.typed.islower() for e in antic)
    assert ErrorEdit(KIND_ANTICIPATION, 2, "m", "c") in antic

    # allow_omission=False disables omission.
    no_om = extended_candidate_edits(
        "writing", 2, neighbor_keys=ms.NEIGHBOR_KEYS, allow_omission=False
    )
    assert all(e.kind != KIND_OMISSION for e in no_om)

    # Accepts string-valued neighbor_keys as well as list-valued ones.
    str_neighbors = extended_candidate_edits("the", 0, neighbor_keys={"t": "ry"})
    assert {e.typed for e in str_neighbors if e.kind == ms.KIND_NEIGHBOR} == {"r", "y"}
    assert {e.typed for e in str_neighbors if e.kind == KIND_INSERTION} == {"tr", "ty"}

    # Grapheme-unsafe positions emit no candidates.
    assert extended_candidate_edits("e\u0301cole", 0, neighbor_keys=ms.NEIGHBOR_KEYS) == []
    assert extended_candidate_edits("e\u0301cole", 1, neighbor_keys=ms.NEIGHBOR_KEYS) == []
    assert extended_candidate_edits("e\u0301cole", 2, neighbor_keys=ms.NEIGHBOR_KEYS)

    with pytest.raises(IndexError):
        extended_candidate_edits("abc", 3, neighbor_keys=ms.NEIGHBOR_KEYS)
    with pytest.raises(IndexError):
        extended_candidate_edits("abc", True, neighbor_keys=ms.NEIGHBOR_KEYS)


def test_lexical_slip_candidate_respects_boundaries_case_and_apostrophes():
    edit = lexical_slip_candidate("Their house is near.", 0)
    assert edit is not None
    assert edit.kind == KIND_LEXICAL_SLIP
    assert edit.index == 0
    assert edit.intended == "Their"
    assert edit.typed in ("There", "They're")
    assert replay(delayed_correction_events(edit, " ", 300.0)) == "Their "

    # Mid-word and dirty boundaries are rejected.
    assert lexical_slip_candidate("bits and its", 1) is None
    assert lexical_slip_candidate("their's_foo", 0) is None
    assert lexical_slip_candidate("its'", 0) is None
    assert lexical_slip_candidate("its\u0301", 0) is None
    assert lexical_slip_candidate("plain words", 0) is None

    # Quoted words and typographic apostrophes work.
    quoted = lexical_slip_candidate("'its'", 1)
    assert quoted == ErrorEdit(KIND_LEXICAL_SLIP, 1, "its", "it's")
    typo_apos = lexical_slip_candidate("The dog\u2019s bowl lost its lid.", 20)
    assert typo_apos == ErrorEdit(KIND_LEXICAL_SLIP, 20, "its", "it\u2019s")

    # RNG explores all alternatives in multi-member sets.
    seen = {
        lexical_slip_candidate("their book", 0, rng=random.Random(seed)).typed
        for seed in range(20)
    }
    assert seen == {"there", "they're"}

    with pytest.raises(IndexError):
        lexical_slip_candidate("their", 5)


def test_delayed_correction_events_handles_spillover_reorient_and_instant_stutter():
    # General error with spillover + reorient pause.
    edit = ErrorEdit(ms.KIND_NEIGHBOR, 0, "h", "j")
    events = delayed_correction_events(
        edit, "el", 360.0, reorient_pause_ms=85.0
    )
    assert replay(events) == "hel"
    assert [e.op for e in events] == [
        ms.OP_TYPE, ms.OP_TYPE, ms.OP_TYPE,
        ms.OP_PAUSE, ms.OP_DELETE, ms.OP_PAUSE,
        ms.OP_TYPE, ms.OP_TYPE, ms.OP_TYPE,
    ]
    assert [e.role for e in events[:3]] == [ms.ROLE_TYPO, ms.ROLE_TEXT, ms.ROLE_TEXT]
    assert events[3].tag == "typo_detect" and events[3].role == ms.ROLE_TYPO
    assert events[4].count == 3 and events[4].tag == "typo_backspace"
    assert events[5].tag == "typo_reorient" and events[5].role == ms.ROLE_CORRECTION
    assert [e.char for e in events[6:]] == ["h", "e", "l"]

    # Instant single-delete stutter removes only the 1 duplicate char.
    stutter = ErrorEdit(KIND_STUTTER, 0, "t", "tt")
    instant = delayed_correction_events(stutter, "", 280.0)
    assert replay(instant) == "t"
    assert [e.op for e in instant] == [
        ms.OP_TYPE, ms.OP_TYPE, ms.OP_PAUSE, ms.OP_DELETE,
    ]
    assert [e.role for e in instant] == [
        ms.ROLE_TEXT, ms.ROLE_TYPO, ms.ROLE_TYPO, ms.ROLE_CORRECTION,
    ]
    assert instant[2].tag == "typo_detect"
    assert instant[3].count == 1 and instant[3].tag == "typo_backspace"

    # Disabling instant_stutter_single_delete or adding spillover deletes full span.
    full_stutter = delayed_correction_events(
        stutter, "", 280.0, instant_stutter_single_delete=False
    )
    assert replay(full_stutter) == "t"
    assert any(e.op == ms.OP_DELETE and e.count == 2 for e in full_stutter)

    # With prefix preservation (default), spilled stutter keeps the valid first 't'
    # as ROLE_TEXT and backspaces only the duplicate 't' + "he" (3 chars).
    spilled_stutter = delayed_correction_events(stutter, "he", 280.0)
    assert replay(spilled_stutter) == "the"
    assert spilled_stutter[0].char == "t" and spilled_stutter[0].role == ms.ROLE_TEXT
    assert spilled_stutter[1].char == "t" and spilled_stutter[1].role == ms.ROLE_TYPO
    assert any(e.op == ms.OP_DELETE and e.count == 3 for e in spilled_stutter)

    # Disabling preserve_prefix deletes the full 4-char span.
    spilled_stutter_full = delayed_correction_events(
        stutter, "he", 280.0, preserve_prefix=False
    )
    assert replay(spilled_stutter_full) == "the"
    assert any(e.op == ms.OP_DELETE and e.count == 4 for e in spilled_stutter_full)

    # Omission with spillover replays cleanly.
    omission = ErrorEdit(KIND_OMISSION, 2, "it", "t")
    om_events = delayed_correction_events(omission, "ng", 320.0)
    assert replay(om_events) == "itng"
    assert any(e.op == ms.OP_DELETE and e.count == 3 for e in om_events)

    # Validation on pause durations.
    for bad in (-1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="reaction_pause_ms"):
            delayed_correction_events(edit, "", bad)
        with pytest.raises(ValueError, match="reorient_pause_ms"):
            delayed_correction_events(edit, "", 100.0, reorient_pause_ms=bad)


def test_is_grapheme_safe_span_guards_indic_virama_conjuncts_and_hangul_jamo():
    # Devanagari Virama conjunct: "क्षत्रिय" = [क्ष(0..3), त्रि(3..7), य(7..8)].
    indic = "क्षत्रिय"
    assert not is_grapheme_safe_span(indic, 0, 1)
    assert not is_grapheme_safe_span(indic, 1, 2)
    assert not is_grapheme_safe_span(indic, 2, 3)
    assert not is_grapheme_safe_span(indic, 0, 3)
    assert not is_grapheme_safe_span(indic, 2, 2)
    assert is_grapheme_safe_span(indic, 3, 3)
    assert not is_grapheme_safe_span(indic, 3, 4)
    assert not is_grapheme_safe_span(indic, 5, 6)
    assert is_grapheme_safe_span(indic, 7, 8)
    assert extended_candidate_edits(indic, 2, neighbor_keys=ms.NEIGHBOR_KEYS) == []

    # Hangul Jamo syllable: L + V + T forms one 3-codepoint UAX #29 cluster.
    jamo = "\u1100\u1161\u11a8"
    assert not is_grapheme_safe_span(jamo, 0, 1)
    assert not is_grapheme_safe_span(jamo, 1, 2)
    assert not is_grapheme_safe_span(jamo, 2, 3)
    assert not is_grapheme_safe_span(jamo, 0, 3)
    assert not is_grapheme_safe_span(jamo, 1, 1)
    assert not is_grapheme_safe_span(jamo, 2, 2)
    assert extended_candidate_edits(jamo, 1, neighbor_keys=ms.NEIGHBOR_KEYS) == []

    # Local-window offset alignment past index 16.
    padded = ("a" * 24) + indic + " " + jamo + ("b" * 24)
    assert not is_grapheme_safe_span(padded, 24 + 2, 24 + 3)
    assert is_grapheme_safe_span(padded, 24 + 7, 24 + 8)
    jamo_start = 24 + len(indic) + 1
    assert not is_grapheme_safe_span(padded, jamo_start + 1, jamo_start + 2)


def test_is_grapheme_safe_span_guards_crlf_gb3():
    text = "ab\r\ncd"
    assert is_grapheme_safe_span(text, 0, 2)
    assert is_grapheme_safe_span(text, 4, 6)
    assert is_grapheme_safe_span(text, 2, 2)
    assert is_grapheme_safe_span(text, 4, 4)

    # Splitting between \r and \n or containing \r\n must be rejected.
    assert not is_grapheme_safe_span(text, 2, 3)  # ends between \r and \n
    assert not is_grapheme_safe_span(text, 3, 4)  # starts between \r and \n
    assert not is_grapheme_safe_span(text, 3, 3)  # boundary between \r and \n
    assert not is_grapheme_safe_span(text, 2, 4)  # contains \r\n
    assert not is_grapheme_safe_span(text, 0, 6)  # spans across \r\n
    assert not is_grapheme_safe_span(text, 1, 3)
    assert not is_grapheme_safe_span(text, 3, 5)

    # Standalone LF or bare CR are single-codepoint clusters and remain safe.
    assert is_grapheme_safe_span("a\nb", 0, 3)
    assert is_grapheme_safe_span("a\rb", 0, 3)


def test_candidate_edits_gates_combining_marks_and_nfd_hangul():
    from typepyyy.error_models import candidate_edits

    assert candidate_edits("e\u0301cole", 0) == []
    assert candidate_edits("e\u0301cole", 1) == []
    # In "cafe\u0301", index 2 ('f') must not exchange with or anticipate 'e\u0301'.
    at_f = candidate_edits("cafe\u0301", 2)
    assert all(e.kind != KIND_EXCHANGE for e in at_f)
    assert all(e.typed != "e" for e in at_f)

    # NFD Hangul Jamo L + V + T has isalpha()==True on every piece, yet must
    # never produce edits that split the syllable cluster.
    jamo = "\u1100\u1161\u11a8"
    for idx in range(len(jamo)):
        assert candidate_edits(jamo, idx) == []
    assert CognitiveErrorModel(error_rate=1.0, seed=1).plan_errors(jamo) == []


def test_edit_correction_events_validates_pause_and_skips_zero_delete():
    from typepyyy.error_models import edit_correction_events

    edit = ErrorEdit(KIND_STUTTER, 0, "t", "tt")
    for bad in (-1.0, float("nan"), float("inf"), True, "100"):
        with pytest.raises(ValueError, match="reaction_pause_ms"):
            edit_correction_events(edit, bad)

    # Empty edit.typed must not emit OP_DELETE(count=0).
    empty_typed = ErrorEdit(KIND_OMISSION, 0, "a", "")
    events = edit_correction_events(empty_typed, 250.0)
    assert all(e.op != ms.OP_DELETE for e in events)
    assert replay(events) == "a"


def test_lexical_slip_candidate_typographic_apostrophe_override_and_parity():
    ascii_text = "The dog's bowl lost its lid."
    typo_text = "The dog\u2019s bowl lost its lid."

    # Default (None) matches document style.
    assert lexical_slip_candidate(ascii_text, 20) == ErrorEdit(
        KIND_LEXICAL_SLIP, 20, "its", "it's"
    )
    assert lexical_slip_candidate(typo_text, 20) == ErrorEdit(
        KIND_LEXICAL_SLIP, 20, "its", "it\u2019s"
    )

    # Explicit override avoids scanning the full document and honors caller choice.
    assert lexical_slip_candidate(
        ascii_text, 20, use_typographic_apostrophe=True
    ) == ErrorEdit(KIND_LEXICAL_SLIP, 20, "its", "it\u2019s")
    assert lexical_slip_candidate(
        typo_text, 20, use_typographic_apostrophe=False
    ) == ErrorEdit(KIND_LEXICAL_SLIP, 20, "its", "it's")

    # Word already carrying a typographic apostrophe preserves it.
    assert lexical_slip_candidate(
        "its", 0, use_typographic_apostrophe=True
    ) == ErrorEdit(KIND_LEXICAL_SLIP, 0, "its", "it\u2019s")


def test_expanded_rich_error_taxonomy_exports_and_candidates():
    assert len(COGNITIVE_ERROR_KINDS) == 4
    assert len(RICH_ERROR_KINDS) == 16
    assert ERROR_KINDS == RICH_ERROR_KINDS
    assert ALL_ERROR_KINDS == RICH_ERROR_KINDS
    for kind in (
        KIND_SPACE_SWAP,
        KIND_SPACE_OMIT,
        KIND_PUNCT_NEIGHBOR,
        KIND_DIGIT_NEIGHBOR,
        KIND_DOUBLING_SHIFT,
    ):
        assert kind in RICH_ERROR_KINDS

    # Space swap: premature thumb spacebar at word-final letter before space.
    swap_cands = [
        e for e in extended_candidate_edits("the cat", 2, neighbor_keys=ms.NEIGHBOR_KEYS)
        if e.kind == KIND_SPACE_SWAP
    ]
    assert swap_cands == [ErrorEdit(KIND_SPACE_SWAP, 2, "e ", " e")]

    # Space omit: skipped spacebar between two words ("the cat" -> "thec").
    omit_cands = [
        e for e in extended_candidate_edits("the cat", 3, neighbor_keys=ms.NEIGHBOR_KEYS)
        if e.kind == KIND_SPACE_OMIT
    ]
    assert omit_cands == [ErrorEdit(KIND_SPACE_OMIT, 3, " c", "c")]

    # Word-final omission before space and before punctuation.
    wf_space = [
        e for e in extended_candidate_edits("cat sat", 2, neighbor_keys=ms.NEIGHBOR_KEYS)
        if e.kind == KIND_OMISSION
    ]
    assert ErrorEdit(KIND_OMISSION, 2, "t ", " ") in wf_space
    wf_punct = [
        e for e in extended_candidate_edits("cat.", 2, neighbor_keys=ms.NEIGHBOR_KEYS)
        if e.kind == KIND_OMISSION
    ]
    assert ErrorEdit(KIND_OMISSION, 2, "t.", ".") in wf_punct

    # Punctuation neighbors.
    for ch, expected in ((",", "."), (";", "'"), ("?", "/"), ("(", ")"), ("-", "=")):
        assert expected in PUNCT_NEIGHBOR_MAP[ch]
        punct_cands = [
            e for e in extended_candidate_edits(f"a{ch}b", 1, neighbor_keys=ms.NEIGHBOR_KEYS)
            if e.kind == KIND_PUNCT_NEIGHBOR
        ]
        assert any(e.typed == expected and e.intended == ch for e in punct_cands)

    # Digit neighbors across 0-9.
    for digit in "0123456789":
        assert DIGIT_NEIGHBOR_MAP[digit]
        digit_cands = [
            e for e in extended_candidate_edits(f"v{digit}x", 1, neighbor_keys=ms.NEIGHBOR_KEYS)
            if e.kind == KIND_DIGIT_NEIGHBOR
        ]
        assert {e.typed for e in digit_cands} == set(DIGIT_NEIGHBOR_MAP[digit])

    # Rumelhart & Norman doubling shift: double-letter omission & migration.
    dbl_omit = [
        e for e in extended_candidate_edits("letter", 2, neighbor_keys=ms.NEIGHBOR_KEYS)
        if e.kind == KIND_DOUBLING_SHIFT
    ]
    assert ErrorEdit(KIND_DOUBLING_SHIFT, 2, "tte", "te") in dbl_omit
    dbl_migrate = [
        e for e in extended_candidate_edits("book", 1, neighbor_keys=ms.NEIGHBOR_KEYS)
        if e.kind == KIND_DOUBLING_SHIFT
    ]
    assert ErrorEdit(KIND_DOUBLING_SHIFT, 1, "ook", "okk") in dbl_migrate

    # Every new candidate is grapheme-safe and never splits combining clusters.
    assert [
        e for e in extended_candidate_edits("cafe\u0301 test", 3, neighbor_keys=ms.NEIGHBOR_KEYS)
        if e.kind in (KIND_SPACE_SWAP, KIND_OMISSION)
    ] == []
    assert [
        e for e in extended_candidate_edits("the e\u0301cole", 3, neighbor_keys=ms.NEIGHBOR_KEYS)
        if e.kind == KIND_SPACE_OMIT
    ] == []


def test_prefix_preserving_minimal_deletion_across_error_kinds():
    # Insertion: "t" -> "tr" keeps 't' as ROLE_TEXT and deletes only 'r' (no retype!).
    ins = ErrorEdit(KIND_INSERTION, 0, "t", "tr")
    assert minimal_correction_prefix_len(ins) == 1
    ins_events = delayed_correction_events(ins, "", 250.0)
    assert replay(ins_events) == "t"
    assert ins_events[0].role == ms.ROLE_TEXT and ins_events[0].char == "t"
    assert ins_events[1].role == ms.ROLE_TYPO and ins_events[1].char == "r"
    assert next(e for e in ins_events if e.op == ms.OP_DELETE).count == 1
    assert not [e for e in ins_events if e.op == ms.OP_TYPE and e.role == ms.ROLE_CORRECTION]

    # Insertion with spillover "he": deletes 'r' + "he" (3 chars) and retypes "he".
    ins_spill = delayed_correction_events(ins, "he", 250.0)
    assert replay(ins_spill) == "the"
    assert next(e for e in ins_spill if e.op == ms.OP_DELETE).count == 3
    assert "".join(
        e.char for e in ins_spill if e.op == ms.OP_TYPE and e.role == ms.ROLE_CORRECTION
    ) == "he"

    # Lexical slip "their" -> "there" shares "the" (3 chars): deletes only "re" (2 chars).
    lex = ErrorEdit(KIND_LEXICAL_SLIP, 0, "their", "there")
    assert minimal_correction_prefix_len(lex) == 3
    lex_events = delayed_correction_events(lex, "", 300.0)
    assert replay(lex_events) == "their"
    assert next(e for e in lex_events if e.op == ms.OP_DELETE).count == 2
    assert "".join(
        e.char for e in lex_events if e.op == ms.OP_TYPE and e.role == ms.ROLE_CORRECTION
    ) == "ir"

    # Prefix clamp: when typed is a strict prefix of intended ("to" for "too"),
    # prefix_len is clamped to len(typed) - 1 so >= 1 ROLE_TYPO and >= 1 delete emit.
    short_lex = ErrorEdit(KIND_LEXICAL_SLIP, 0, "too", "to")
    assert minimal_correction_prefix_len(short_lex) == 1
    short_events = delayed_correction_events(short_lex, "", 300.0)
    assert replay(short_events) == "too"
    assert any(e.op == ms.OP_TYPE and e.role == ms.ROLE_TYPO for e in short_events)
    assert next(e for e in short_events if e.op == ms.OP_DELETE).count == 1

    # Doubling shift migration "ook" -> "okk" preserves leading 'o' (deletes 2, retypes "ok").
    dbl = ErrorEdit(KIND_DOUBLING_SHIFT, 1, "ook", "okk")
    assert minimal_correction_prefix_len(dbl) == 1
    dbl_events = delayed_correction_events(dbl, "", 250.0)
    assert replay(dbl_events) == "ook"
    assert next(e for e in dbl_events if e.op == ms.OP_DELETE).count == 2


def test_draft_synonyms_are_symmetric_and_preserve_capitalization():
    assert len(DRAFT_SYNONYM_GROUPS) >= 120
    assert len(DRAFT_SYNONYMS) >= 350

    for word, alts in DRAFT_SYNONYMS.items():
        assert word == word.lower() and word.isascii() and word.isalpha()
        assert word not in alts
        for alt in alts:
            assert alt in DRAFT_SYNONYMS
            assert word in DRAFT_SYNONYMS[alt]

    rng = random.Random(7)
    lower_alt = draft_synonym_for("important", rng)
    assert lower_alt is not None and lower_alt.islower() and lower_alt != "important"

    title_alt = draft_synonym_for("Important", random.Random(7))
    assert title_alt is not None and title_alt[0].isupper() and title_alt[1:].islower()

    upper_alt = draft_synonym_for("IMPORTANT", random.Random(7))
    assert upper_alt is not None and upper_alt.isupper()

    assert draft_synonym_for("zzznonexistentword", rng) is None
    assert draft_synonym_for("", rng) is None
