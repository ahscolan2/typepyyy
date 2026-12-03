"""Tests for macro_scripter.

The module has one invariant that everything downstream depends on:
`replay(generate_script(text)) == text`. Most of what follows exists to attack
it from a different angle - unusual characters, forced typos, forced revisions,
forced session gaps - because a script that loses a character is worse than one
that fails loudly.
"""

import math
import random
import statistics

import pytest

from typepyyy import emit_common
from typepyyy import error_models as em
from typepyyy import macro_scripter as ms
from typepyyy import pipeline
from typepyyy.macro_scripter import (
    MacroScripter,
    ScriptEvent,
    replay,
    tokenize,
)

from conftest import CORPUS, EDGE_CASES, PROSE

# Seeds used wherever a test needs several independent runs. Fixed, so a
# failure is always reproducible.
SEEDS = (0, 1, 7, 42, 12345)


@pytest.fixture
def scripter() -> MacroScripter:
    return MacroScripter(seed=20240617)


# --- the central invariant ---------------------------------------------------


@pytest.mark.parametrize("name", sorted(EDGE_CASES))
@pytest.mark.parametrize("seed", (0, 3))
def test_replay_reproduces_edge_case(name, seed):
    text = EDGE_CASES[name]
    script = MacroScripter(seed=seed).generate_script(text)
    assert replay(script) == text


def test_corpus_is_large_enough(corpus):
    # The invariant below is only convincing over a wide corpus, so the size is
    # asserted rather than assumed.
    assert len(corpus) >= 500


def test_replay_reproduces_corpus(corpus):
    scripter = MacroScripter(seed=99)
    for index, text in enumerate(corpus):
        script = scripter.generate_script(text)
        assert replay(script) == text, f"corpus[{index}] failed: {text!r}"


@pytest.mark.parametrize(
    "typo_rate,r_burst_probability",
    [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.5, 0.5)],
)
def test_replay_holds_at_parameter_extremes(
    corpus, typo_rate, r_burst_probability
):
    """Turning typos and revisions to their limits must not lose a character."""
    scripter = MacroScripter(
        seed=5,
        typo_rate=typo_rate,
        r_burst_probability=r_burst_probability,
        session_chars=40,
    )
    for text in corpus[::7]:
        assert replay(scripter.generate_script(text)) == text


def test_verify_script_agrees_with_replay(corpus, scripter):
    for text in corpus[::11]:
        script = scripter.generate_script(text)
        assert scripter.verify_script(text, script)


def test_verify_script_is_false_for_a_corrupted_script(scripter):
    script = scripter.generate_script("hello world")
    script.append(ScriptEvent(ms.OP_TYPE, char="!"))
    assert not scripter.verify_script("hello world", script)


def test_verify_script_is_false_when_replay_raises(scripter):
    # verify_script swallows the ValueError rather than propagating it, which
    # is the difference between "this script is wrong" and "this script is
    # malformed" - callers of a boolean predicate want the former.
    assert not scripter.verify_script("hi", [ScriptEvent(ms.OP_DELETE, count=9)])


# --- tokenize ----------------------------------------------------------------


def test_tokenize_roundtrips_corpus(corpus):
    for index, text in enumerate(corpus):
        assert "".join(tokenize(text)) == text, f"corpus[{index}]"


@pytest.mark.parametrize("name", sorted(EDGE_CASES))
def test_tokenize_roundtrips_edge_case(name):
    text = EDGE_CASES[name]
    assert "".join(tokenize(text)) == text


def test_tokenize_emits_each_whitespace_character_separately():
    assert tokenize("a \t\nb") == ["a", " ", "\t", "\n", "b"]


def test_tokenize_groups_non_whitespace_runs():
    assert tokenize("hello, world!") == ["hello,", " ", "world!"]


def test_tokenize_of_empty_text_is_empty():
    assert tokenize("") == []


def test_tokenize_never_produces_empty_tokens(corpus):
    for text in corpus:
        assert all(token for token in tokenize(text))


# --- replay error handling ---------------------------------------------------


def test_replay_rejects_delete_larger_than_buffer():
    script = [ScriptEvent(ms.OP_TYPE, char="a"), ScriptEvent(ms.OP_DELETE, count=2)]
    with pytest.raises(ValueError, match="exceeds buffer length"):
        replay(script)


def test_replay_rejects_delete_on_an_empty_buffer():
    with pytest.raises(ValueError, match="exceeds buffer length"):
        replay([ScriptEvent(ms.OP_DELETE, count=1)])


def test_replay_rejects_negative_delete():
    with pytest.raises(ValueError, match="must be >= 0"):
        replay([ScriptEvent(ms.OP_DELETE, count=-1)])


def test_replay_rejects_type_without_char():
    with pytest.raises(ValueError, match="TYPE event has no char"):
        replay([ScriptEvent(ms.OP_TYPE)])


def test_replay_ignores_pauses_and_gaps():
    script = [
        ScriptEvent(ms.OP_PAUSE, duration_ms=500.0),
        ScriptEvent(ms.OP_TYPE, char="h"),
        ScriptEvent(ms.OP_SESSION_GAP, duration_ms=3_600_000.0),
        ScriptEvent(ms.OP_TYPE, char="i"),
    ]
    assert replay(script) == "hi"


def test_delete_of_zero_is_a_no_op():
    script = [ScriptEvent(ms.OP_TYPE, char="a"), ScriptEvent(ms.OP_DELETE, count=0)]
    assert replay(script) == "a"


# --- ScriptEvent -------------------------------------------------------------


def test_to_dict_carries_only_the_meaningful_payload():
    assert ScriptEvent(ms.OP_TYPE, char="x").to_dict() == {
        "op": ms.OP_TYPE, "role": ms.ROLE_TEXT, "char": "x",
    }
    assert ScriptEvent(ms.OP_DELETE, count=3).to_dict() == {
        "op": ms.OP_DELETE, "role": ms.ROLE_TEXT, "count": 3,
    }
    assert ScriptEvent(ms.OP_PAUSE, duration_ms=1.23456).to_dict() == {
        "op": ms.OP_PAUSE, "role": ms.ROLE_TEXT, "duration_ms": 1.235,
    }
    assert ScriptEvent(ms.OP_SESSION_GAP, duration_ms=10.0).to_dict() == {
        "op": ms.OP_SESSION_GAP, "role": ms.ROLE_TEXT, "duration_ms": 10.0,
    }


# --- determinism and RNG isolation -------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_same_seed_gives_an_identical_script(seed, long_prose):
    first = MacroScripter(seed=seed).generate_script(long_prose)
    second = MacroScripter(seed=seed).generate_script(long_prose)
    assert first == second


def test_different_seeds_give_different_scripts(long_prose):
    scripts = [
        MacroScripter(seed=seed).generate_script(long_prose) for seed in SEEDS
    ]
    for index, other in enumerate(scripts[1:], start=1):
        assert other != scripts[0], f"seed {SEEDS[index]} matched seed {SEEDS[0]}"


def test_interleaving_another_scripter_does_not_change_the_output(long_prose):
    baseline = MacroScripter(seed=7).generate_script(long_prose)

    subject = MacroScripter(seed=7)
    noise = MacroScripter(seed=8)
    noise.generate_script(long_prose)
    assert subject.generate_script(long_prose) == baseline


def test_churning_the_global_rng_does_not_change_the_output(long_prose):
    baseline = MacroScripter(seed=7).generate_script(long_prose)

    random.seed(1)
    for _ in range(1000):
        random.random()
    subject = MacroScripter(seed=7)
    random.seed(2)
    for _ in range(500):
        random.gauss(0.0, 1.0)

    assert subject.generate_script(long_prose) == baseline


def test_generating_does_not_disturb_the_global_rng(long_prose):
    random.seed(4242)
    before = random.getstate()
    MacroScripter(seed=7).generate_script(long_prose)
    assert random.getstate() == before


# --- pause distributions -----------------------------------------------------

# The asymptotic standard error of a sample median from a lognormal is
# median * sigma * 1.2533 / sqrt(n). At n = 200000 and the widest sigma here
# (0.7) that is 0.20% of the median, so the 2% tolerance below is ten standard
# errors and the test is not a coin flip. Measured deviations at this seed are
# all under 0.4%.
PAUSE_SAMPLES = 200_000
PAUSE_MEDIAN_TOLERANCE = 0.02


def _mixture_median(spec: tuple[float, float, float, float, float]) -> float:
    """Exact theoretical median of a two-component lognormal mixture."""
    w1, m1, s1, m2, s2 = spec
    w2 = 1.0 - w1
    lo, hi = min(m1, m2) * 0.25, max(m1, m2) * 4.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        cdf = (
            w1 * 0.5 * (1.0 + math.erf((math.log(mid) - math.log(m1)) / (s1 * math.sqrt(2.0))))
            + w2 * 0.5 * (1.0 + math.erf((math.log(mid) - math.log(m2)) / (s2 * math.sqrt(2.0))))
        )
        if cdf < 0.5:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@pytest.mark.parametrize(
    "context",
    ["word", "clause", "sentence", "paragraph"],
)
def test_pause_median_matches_the_lognormal_median(context):
    sampler = MacroScripter(seed=20240617)
    draws = [sampler._pause_ms(context) for _ in range(PAUSE_SAMPLES)]

    expected = _mixture_median(ms.PAUSE_MIXTURES[context])
    observed = statistics.median(draws)
    assert observed == pytest.approx(expected, rel=PAUSE_MEDIAN_TOLERANCE)


def test_documented_pause_medians_are_the_ones_in_the_constants():
    # Primary lognormal anchor medians documented in macro_scripter.py and docs/model.md.
    expected = [310, 400, 580, 1050]
    actual = [
        round(math.exp(mu))
        for mu, _ in (
            ms.PAUSE_WORD, ms.PAUSE_CLAUSE, ms.PAUSE_SENTENCE, ms.PAUSE_PARAGRAPH
        )
    ]
    assert actual == expected
    # Mixture theoretical medians preserve strict syntactic ordering too.
    mix_medians = [
        _mixture_median(ms.PAUSE_MIXTURES[ctx])
        for ctx in ("word", "clause", "sentence", "paragraph")
    ]
    assert mix_medians == sorted(mix_medians) and len(set(mix_medians)) == 4


def test_pauses_are_ordered_by_syntactic_boundary():
    for smaller, larger in (
        (ms.PAUSE_WORD, ms.PAUSE_CLAUSE),
        (ms.PAUSE_CLAUSE, ms.PAUSE_SENTENCE),
        (ms.PAUSE_SENTENCE, ms.PAUSE_PARAGRAPH),
    ):
        assert smaller[0] < larger[0]


@pytest.mark.parametrize(
    "token,expected",
    [
        ("word", "word"),
        ("end.", "sentence"),
        ('end."', "sentence"),
        ("end!)", "sentence"),
        ("clause,", "clause"),
        ("clause;", "clause"),
        ("", "word"),
        ("word-", "word"),
    ],
)
def test_context_after_classifies_the_terminator(token, expected):
    assert MacroScripter._context_after(token) == expected


# --- thinking-pause budget and the 15-minute ceiling ---------------------------

# The README replay sample: 177 chars, two sentences.
README_SAMPLE_TEXT = (
    "Academic integrity depends on evidence that a piece of writing was "
    "actually composed by the person who submitted it. The process leaves "
    "traces that a finished document does not."
)


def _thinking_pauses(script):
    """PAUSE ops that are not typo reactions or revision beats."""
    return [e for e in script if e.op == ms.OP_PAUSE and e.role == ms.ROLE_TEXT]


def test_short_text_thinking_pauses_stay_within_budget():
    # The owner-facing rule of thumb: pauses are sentence/burst-level events,
    # not per-word events. On the 177-char README sample at seed 23 the
    # measured count is 3 thinking pauses (729/649/1011 ms, none over 2 s);
    # the bound below is a budget, not the exact count, so the stream can move
    # with future model work without tripping it.
    script = MacroScripter(seed=23).generate_script(README_SAMPLE_TEXT)
    thinking = _thinking_pauses(script)
    assert 0 <= len(thinking) <= 8
    assert sum(1 for e in thinking if e.duration_ms > 2_000.0) <= 2
    assert all(e.duration_ms <= ms.MAX_SILENCE_MS for e in thinking)


def test_long_text_thinking_pauses_track_sentences_not_words():
    # 2000 chars of prose, seed 23: measured 43 thinking pauses, roughly one
    # per one to three sentences. Before the boundary rework the same text
    # drew several hundred (a pause after nearly every word).
    text = (PROSE * 7)[:2000].strip()
    script = MacroScripter(seed=23).generate_script(text)
    assert 15 <= len(_thinking_pauses(script)) <= 60


def test_no_recorded_silence_exceeds_fifteen_minutes(corpus):
    # Sweep seeds over the thinned corpus, forcing sessions short enough that
    # the session-gap table - which draws 0.5-48 hours - is exercised. Every
    # pause and every gap must come in at or under the ceiling.
    for seed in SEEDS:
        scripter = MacroScripter(seed=seed, session_chars=60)
        gaps = 0
        for text in corpus[::13]:
            script = scripter.generate_script(text)
            for event in script:
                if event.op in (ms.OP_PAUSE, ms.OP_SESSION_GAP):
                    assert 0.0 < event.duration_ms <= ms.MAX_SILENCE_MS
            gaps += sum(1 for e in script if e.op == ms.OP_SESSION_GAP)
        assert gaps, f"seed {seed} saw no session gaps despite session_chars=60"


# --- bursts, typos and revisions ---------------------------------------------


def test_r_burst_probability_one_produces_revisions(long_prose):
    script = MacroScripter(
        seed=3, r_burst_probability=1.0, typo_rate=0.0
    ).generate_script(long_prose)

    deletes = [
        e for e in script
        if e.op == ms.OP_DELETE and e.role == ms.ROLE_REVISION_DELETE
    ]
    retypes = [e for e in script if e.role == ms.ROLE_REVISION_RETYPE]
    assert deletes, "no revision deletes with r_burst_probability=1.0"
    # Every deleted character is retyped, or the replay invariant could not hold.
    assert sum(e.count for e in deletes) == sum(
        1 for e in retypes if e.op == ms.OP_TYPE
    )
    assert replay(script) == long_prose


def test_no_deletions_without_typos_or_revisions(long_prose):
    script = MacroScripter(
        seed=3, typo_rate=0.0, r_burst_probability=0.0,
        structural_revision_rate=0.0,
    ).generate_script(long_prose)

    assert [e for e in script if e.op == ms.OP_DELETE] == []
    assert all(e.role == ms.ROLE_TEXT for e in script)


def test_typos_appear_as_a_four_event_correction_sequence(long_prose):
    script = MacroScripter(
        seed=11, typo_rate=0.35, r_burst_probability=0.0
    ).generate_script(long_prose)

    typo_positions = [
        i for i, e in enumerate(script)
        if e.op == ms.OP_TYPE and e.role == ms.ROLE_TYPO
    ]
    assert len(typo_positions) > 20, "not enough typos to test the sequence"

    for position in typo_positions:
        typed, pause, delete, retyped = script[position:position + 4]

        assert pause.op == ms.OP_PAUSE and pause.role == ms.ROLE_TYPO
        assert (
            ms.NEIGHBOR_TYPO_REACTION_BOUNDS_MS[0]
            <= pause.duration_ms
            <= ms.NEIGHBOR_TYPO_REACTION_BOUNDS_MS[1]
        )
        assert delete.op == ms.OP_DELETE
        assert delete.count == 1 and delete.role == ms.ROLE_CORRECTION
        assert retyped.op == ms.OP_TYPE and retyped.role == ms.ROLE_CORRECTION

        # A typo is a neighbouring key (with Shift applied, e.g. P/L + ';' -> ':'),
        # and never the character it replaces.
        assert typed.char != retyped.char
        neighbours = ms.NEIGHBOR_KEYS[retyped.char.lower()]
        expected_neighbours = {
            MacroScripter._apply_shift_to_neighbor(retyped.char, n)
            for n in neighbours
        }
        assert typed.char in expected_neighbours


def test_typos_only_happen_on_keys_the_neighbour_table_knows():
    # Every typo has to come out of NEIGHBOR_KEYS, so a CJK or emoji character
    # can never acquire one.
    script = MacroScripter(seed=2, typo_rate=1.0).generate_script(
        "日本語 \U0001f642 привет 1234 ...."
    )
    assert not [e for e in script if e.role == ms.ROLE_TYPO]


def test_typo_rate_zero_produces_no_typos(long_prose):
    script = MacroScripter(seed=4, typo_rate=0.0).generate_script(long_prose)
    assert not [e for e in script if e.role == ms.ROLE_TYPO]


def test_burst_ranges_are_ordered():
    # An R-burst is by definition the shorter one; if the ranges ever cross,
    # the "revision burst" name stops meaning anything.
    assert ms.R_BURST_RANGE[1] < ms.P_BURST_RANGE[0]


# --- structural (sentence-scale) revision --------------------------------------


def _revision_spans(text, script):
    """(deleted span, retyped string) for every revision event in `script`."""
    spans = []
    for index, event in enumerate(script):
        if event.op != ms.OP_DELETE or event.role != ms.ROLE_REVISION_DELETE:
            continue
        # Measure the buffer as it stood just before the delete, directly.
        buffer = []
        for prior in script[:index]:
            if prior.op == ms.OP_TYPE:
                buffer.append(prior.char)
            elif prior.op == ms.OP_DELETE:
                del buffer[-prior.count:]
        deleted = text[len(buffer) - event.count:len(buffer)]
        retyped = "".join(
            e.char
            for e in script[index + 1:]
            if e.op == ms.OP_TYPE and e.role == ms.ROLE_REVISION_RETYPE
        )[:event.count]
        spans.append((deleted, retyped))
    return spans


def test_structural_revision_deletes_a_whole_sentence_and_retypes_it():
    sentences = [
        "First sentence ends here.",
        "Second sentence ends there.",
    ]
    text = " ".join(sentences)
    script = MacroScripter(
        seed=11, typo_rate=0.0, r_burst_probability=0.0,
        structural_revision_rate=1.0,
    ).generate_script(text)

    spans = _revision_spans(text, script)
    # Every completed sentence is revised once, whole, at rate 1.0.
    assert [deleted for deleted, _ in spans] == sentences
    # The retype emits the identical characters, which is what keeps the
    # replay invariant true by construction.
    assert all(deleted == retyped for deleted, retyped in spans)
    assert replay(script) == text


def test_structural_revision_crosses_the_burst_boundary():
    # One 16-word sentence cannot fit inside any burst (they run 3-13 words),
    # so a delete covering the whole sentence necessarily crosses the boundary
    # of the burst that produced it.
    sentence = (
        "this old house has four tall oak trees and "
        "deep soft green grass all year round."
    )
    script = MacroScripter(
        seed=3, typo_rate=0.0, r_burst_probability=0.0,
        structural_revision_rate=1.0,
    ).generate_script(sentence)

    deletes = [
        e for e in script
        if e.op == ms.OP_DELETE and e.role == ms.ROLE_REVISION_DELETE
    ]
    assert len(deletes) == 1
    assert deletes[0].count == len(sentence)
    words = sentence.split()
    window = ms.P_BURST_RANGE[1]
    largest_burst_span = max(
        sum(len(word) + 1 for word in words[i:i + window]) - 1
        for i in range(len(words) - window + 1)
    )
    assert deletes[0].count > largest_burst_span
    assert replay(script) == sentence


def test_structural_revision_can_cross_a_paragraph_break(monkeypatch):
    # Reach back over a blank line to rework the paragraph's trailing sentence.
    monkeypatch.setattr(ms, "STRUCTURAL_BACK_ACROSS_PARAGRAPH", 1.0)
    text = "One two three.\n\nFour five six. Seven eight nine ten."
    script = MacroScripter(
        seed=1, typo_rate=0.0, r_burst_probability=0.0,
        structural_revision_rate=1.0,
    ).generate_script(text)

    spans = _revision_spans(text, script)
    assert spans, "structural_revision_rate=1.0 produced no revision"
    assert any("\n\n" in deleted for deleted, _ in spans)
    assert all(deleted == retyped for deleted, retyped in spans)
    assert replay(script) == text


def test_replay_holds_with_structural_revisions_forced(corpus):
    scripter = MacroScripter(
        seed=5, structural_revision_rate=1.0, r_burst_probability=0.3
    )
    for index, text in enumerate(corpus[::7]):
        assert replay(scripter.generate_script(text)) == text, (
            f"corpus[{index * 7}] failed: {text!r}"
        )


def test_same_seed_gives_an_identical_script_with_structural_revisions(long_prose):
    first = MacroScripter(
        seed=42, structural_revision_rate=0.5
    ).generate_script(long_prose)
    second = MacroScripter(
        seed=42, structural_revision_rate=0.5
    ).generate_script(long_prose)
    assert first == second


@pytest.mark.parametrize(
    "structural_revision_rate", [-0.001, -1.0, 1.001, 2.0, float("nan")]
)
def test_invalid_structural_revision_rate_is_rejected(structural_revision_rate):
    with pytest.raises(ValueError, match="structural_revision_rate"):
        MacroScripter(structural_revision_rate=structural_revision_rate)


def test_paragraph_trailing_detection():
    probe = MacroScripter._paragraph_trailing
    assert probe("One.\n\nTwo.", 4, 6)
    assert not probe("One. Two.", 4, 5)
    assert probe("One.\r\n\r\nTwo.", 4, 8)
    assert not probe("One.\nTwo.", 4, 5)
    assert probe("One.\u2029Two.", 4, 5)
    # Non-whitespace content (headings, bullet lists, or sentence text) in the
    # span between two punctuated sentences must NOT count as a blank-line gap.
    assert not probe("One.\n\nTwo.", 0, 6)
    assert not probe("One.\n\nHeading\n\nTwo.", 4, 15)
    assert not probe("One.\n\n- bullet\n\nTwo.", 4, 16)


def test_structural_revision_does_not_delete_heading_or_bullets_between_sentences(
    monkeypatch,
):
    monkeypatch.setattr(ms, "STRUCTURAL_BACK_ACROSS_PARAGRAPH", 1.0)
    text = "Sentence one.\n\nUnpunctuated Heading\n- bullet item\n\nSentence two."
    script = MacroScripter(
        seed=1,
        typo_rate=0.0,
        r_burst_probability=0.0,
        structural_revision_rate=1.0,
    ).generate_script(text)
    assert replay(script) == text
    spans = _revision_spans(text, script)
    assert [deleted for deleted, _ in spans] == ["Sentence one.", "Sentence two."]


# --- sessions ----------------------------------------------------------------


def test_session_gaps_appear_when_sessions_are_short(long_prose):
    script = MacroScripter(seed=6, session_chars=100).generate_script(long_prose)
    gaps = [e for e in script if e.op == ms.OP_SESSION_GAP]
    assert len(gaps) >= 3
    assert all(gap.duration_ms > 0.0 for gap in gaps)
    assert replay(script) == long_prose


def test_short_texts_contain_no_session_gaps():
    # A session runs 20-90 minutes at 160 chars/min, so a couple of thousand
    # characters cannot exhaust one.
    script = MacroScripter(seed=6).generate_script("A short sentence. " * 20)
    assert not [e for e in script if e.op == ms.OP_SESSION_GAP]


def test_a_session_gap_is_never_the_last_event(long_prose):
    for seed in SEEDS:
        script = MacroScripter(seed=seed, session_chars=30).generate_script(
            long_prose
        )
        assert script[-1].op != ms.OP_SESSION_GAP


def test_session_gap_durations_are_plausible(long_prose):
    script = MacroScripter(seed=6, session_chars=60).generate_script(long_prose)
    gaps = [e.duration_ms for e in script if e.op == ms.OP_SESSION_GAP]
    assert gaps
    # The table is drawn in minutes below the ceiling, so the clamp is a guard
    # and not the thing that picks the value.
    assert all(0.0 < gap <= ms.MAX_SILENCE_MS for gap in gaps)
    floor_ms = min(ms.SESSION_GAP_MINUTES) * 0.85 * 60_000.0
    assert all(gap >= floor_ms for gap in gaps)


def test_session_gaps_are_not_all_the_same_length(long_prose):
    """A gap distribution that always returns its ceiling is a constant.

    Drawing 0.5-48 hours and clamping at fifteen minutes made every gap in
    every record exactly 900000.0 ms, which is both wrong and trivially
    learnable by anything trained on these records.

    Distinctness alone would not catch a near-degenerate table - the
    continuous jitter makes any two unclamped draws distinct floats - so the
    assertions here are about spread: the gaps have to range across several
    minutes, none may sit on the ceiling, and more than one table entry has
    to actually be drawn.
    """
    script = MacroScripter(seed=6, session_chars=40).generate_script(long_prose * 4)
    gaps = [e.duration_ms for e in script if e.op == ms.OP_SESSION_GAP]
    assert len(gaps) >= 10, "fixture is meant to produce many gaps"
    assert not any(gap == ms.MAX_SILENCE_MS for gap in gaps)
    # The table spans 3-13 minutes; a dozen draws should cover most of it.
    spread_ms = max(gaps) - min(gaps)
    assert spread_ms > 4 * 60_000.0, f"gaps span only {spread_ms / 60_000.0:.2f} min"
    # And the spread comes from the table, not just the +/-15% jitter: the
    # jitter alone cannot stretch one entry across a 1.5x ratio.
    assert max(gaps) / min(gaps) > 1.5


def test_session_gap_weights_match_the_minutes():
    assert len(ms.SESSION_GAP_MINUTES) == len(ms.SESSION_GAP_WEIGHTS)
    assert sum(ms.SESSION_GAP_WEIGHTS) == pytest.approx(1.0)


def test_session_gap_table_stays_under_the_silence_ceiling():
    """The product rule: no recorded silence runs past fifteen minutes."""
    highest_ms = max(ms.SESSION_GAP_MINUTES) * 1.15 * 60_000.0
    assert highest_ms <= ms.MAX_SILENCE_MS


# --- constructor validation --------------------------------------------------


@pytest.mark.parametrize("typo_rate", [-0.001, -1.0, 1.001, 2.0, float("nan")])
def test_invalid_typo_rate_is_rejected(typo_rate):
    with pytest.raises(ValueError, match="typo_rate"):
        MacroScripter(typo_rate=typo_rate)


@pytest.mark.parametrize(
    "r_burst_probability", [-0.001, -1.0, 1.001, 2.0, float("nan")]
)
def test_invalid_r_burst_probability_is_rejected(r_burst_probability):
    with pytest.raises(ValueError, match="r_burst_probability"):
        MacroScripter(r_burst_probability=r_burst_probability)


@pytest.mark.parametrize("session_chars", [0, -1, -1000])
def test_invalid_session_chars_is_rejected(session_chars):
    with pytest.raises(ValueError, match="session_chars"):
        MacroScripter(session_chars=session_chars)


@pytest.mark.parametrize("typo_rate", [0.0, 0.5, 1.0])
def test_boundary_rates_are_accepted(typo_rate):
    MacroScripter(typo_rate=typo_rate, r_burst_probability=typo_rate)


def test_session_chars_none_is_accepted():
    assert MacroScripter(session_chars=None).session_chars is None


# --- structure ---------------------------------------------------------------


def test_empty_text_produces_an_empty_script(scripter):
    assert scripter.generate_script("") == []


def test_every_event_uses_a_known_op_and_role(corpus):
    ops = {ms.OP_TYPE, ms.OP_DELETE, ms.OP_PAUSE, ms.OP_SESSION_GAP}
    roles = {
        ms.ROLE_TEXT, ms.ROLE_TYPO, ms.ROLE_CORRECTION,
        ms.ROLE_REVISION_DELETE, ms.ROLE_REVISION_RETYPE,
    }
    scripter = MacroScripter(seed=1, typo_rate=0.2, r_burst_probability=0.5)
    for text in corpus[::9]:
        for event in scripter.generate_script(text):
            assert event.op in ops
            assert event.role in roles
            if event.op == ms.OP_TYPE:
                assert event.char is not None
            if event.op == ms.OP_DELETE:
                assert event.count > 0


def test_pause_durations_are_positive_and_finite(long_prose):
    script = MacroScripter(seed=1, session_chars=200).generate_script(long_prose)
    for event in script:
        if event.op in (ms.OP_PAUSE, ms.OP_SESSION_GAP):
            assert event.duration_ms > 0.0
            assert math.isfinite(event.duration_ms)


def test_word_boundaries_emit_no_pause():
    # Hesitation between words lives in the inter-key variance of the timing
    # engine; a PAUSE op after plain words put a pause every couple of seconds
    # of output. A burst-end pause can still precede a *word* token, but never
    # a space.
    script = MacroScripter(
        seed=1, typo_rate=0.0, r_burst_probability=0.0,
        structural_revision_rate=0.0,
    ).generate_script("one two three four five six seven eight nine ten")
    spaces = [i for i, e in enumerate(script) if e.op == ms.OP_TYPE and e.char == " "]
    assert spaces
    for index in spaces:
        assert script[index - 1].op != ms.OP_PAUSE


def test_paragraph_boundaries_always_pause():
    # A blank line emits Enter-Enter consecutively and fires a single
    # PAUSE_PARAGRAPH *after* the blank line (before starting the next paragraph).
    script = MacroScripter(
        seed=1, typo_rate=0.0, r_burst_probability=0.0,
        structural_revision_rate=0.0,
    ).generate_script("One two.\n\nThree four.")
    newlines = [
        i for i, e in enumerate(script) if e.op == ms.OP_TYPE and e.char == "\n"
    ]
    assert len(newlines) == 2
    assert newlines[1] == newlines[0] + 1
    assert script[newlines[1] + 1].op == ms.OP_PAUSE
    assert script[newlines[1] + 1].tag == "boundary_paragraph"
    assert script[newlines[1] + 2].op == ms.OP_TYPE and script[newlines[1] + 2].char == "T"

    # Triple newlines emit all 3 consecutively and fire only ONE paragraph pause.
    triple = MacroScripter(
        seed=1, typo_rate=0.0, r_burst_probability=0.0,
        structural_revision_rate=0.0,
    ).generate_script("One two.\n\n\nThree four.")
    assert replay(triple) == "One two.\n\n\nThree four."
    t_nl = [i for i, e in enumerate(triple) if e.op == ms.OP_TYPE and e.char == "\n"]
    assert t_nl == [t_nl[0], t_nl[0] + 1, t_nl[0] + 2]
    para_pauses = [
        e for e in triple if e.op == ms.OP_PAUSE and e.tag == "boundary_paragraph"
    ]
    assert len(para_pauses) == 1
    assert triple[t_nl[2] + 1] is para_pauses[0]

    # CRLF paragraph breaks also emit \r\n\r\n consecutively before the pause.
    crlf = MacroScripter(
        seed=1, typo_rate=0.0, r_burst_probability=0.0,
        structural_revision_rate=0.0,
    ).generate_script("One two.\r\n\r\nThree four.")
    assert replay(crlf) == "One two.\r\n\r\nThree four."
    cr_first = next(i for i, e in enumerate(crlf) if e.op == ms.OP_TYPE and e.char == "\r")
    assert [e.char for e in crlf[cr_first:cr_first + 4]] == ["\r", "\n", "\r", "\n"]
    assert crlf[cr_first + 4].op == ms.OP_PAUSE
    assert crlf[cr_first + 4].tag == "boundary_paragraph"


def test_boundary_pauses_fire_at_their_model_rates():
    # Sentence and clause boundaries pause at BOUNDARY_PAUSE_PROBABILITIES
    # (0.72 and 0.38), so across a seeded sweep both counts sit strictly between
    # none and all and track the configured model rates.
    text = ("One two three four. Five, six seven eight. " * 6).strip()
    sentences_per_run = text.count(". ") + text.count(".\n")
    clauses_per_run = text.count(", ")
    paused_sentence = 0
    paused_clause = 0
    seeds = range(20)
    for seed in seeds:
        events = MacroScripter(
            seed=seed, typo_rate=0.0, r_burst_probability=0.0,
            structural_revision_rate=0.0,
        ).generate_script(text)
        for index, event in enumerate(events):
            if event.op != ms.OP_PAUSE or event.role != ms.ROLE_TEXT:
                continue
            following = events[index + 1] if index + 1 < len(events) else None
            if following is not None and following.op == ms.OP_TYPE and following.char == " ":
                previous = next(
                    e for e in reversed(events[:index])
                    if e.op == ms.OP_TYPE and not e.char.isspace()
                )
                if previous.char == ".":
                    paused_sentence += 1
                elif previous.char == ",":
                    paused_clause += 1
    total_sentences = sentences_per_run * len(seeds)
    total_clauses = clauses_per_run * len(seeds)
    assert 0 < paused_sentence < total_sentences
    assert 0 < paused_clause < total_clauses
    assert paused_sentence / total_sentences == pytest.approx(
        ms.BOUNDARY_PAUSE_PROBABILITIES["sentence"], abs=0.12
    )
    assert paused_clause / total_clauses == pytest.approx(
        ms.BOUNDARY_PAUSE_PROBABILITIES["clause"], abs=0.12
    )


def test_reported_corpus_index_is_stable():
    # The corpus is rebuilt from a fixed seed, so a failure reported against
    # corpus[n] means the same text on the next run.
    from conftest import build_corpus

    assert build_corpus() == CORPUS


# --- tags, abbreviations, double-pause suppression, profiles, validation -----


def test_uppercase_p_and_l_four_event_sequence_uses_shifted_colon():
    text = "PLPLPLPLPLPLPLPLPLPLPLPL"
    script = MacroScripter(
        seed=1, typo_rate=1.0, r_burst_probability=0.0, structural_revision_rate=0.0
    ).generate_script(text)
    assert replay(script) == text

    typo_chars = set()
    for idx, event in enumerate(script):
        if event.op == ms.OP_TYPE and event.role == ms.ROLE_TYPO:
            typed, pause, delete, retyped = script[idx:idx + 4]
            assert pause.op == ms.OP_PAUSE and pause.tag == "typo_detect"
            assert delete.op == ms.OP_DELETE and delete.count == 1
            assert delete.tag == "typo_backspace"
            expected = {
                MacroScripter._apply_shift_to_neighbor(retyped.char, n)
                for n in ms.NEIGHBOR_KEYS[retyped.char.lower()]
            }
            assert typed.char in expected
            typo_chars.add(typed.char)
    assert ":" in typo_chars
    assert ";" not in typo_chars


def test_script_event_uses_slots_and_omits_internal_tag_from_to_dict():
    assert hasattr(ScriptEvent, "__slots__")
    ev_pause = ScriptEvent(ms.OP_PAUSE, duration_ms=123.456, tag="burst_end")
    ev_delete = ScriptEvent(ms.OP_DELETE, count=2, role=ms.ROLE_CORRECTION, tag="typo_backspace")
    assert not hasattr(ev_pause, "__dict__")
    assert ev_pause.tag == "burst_end"
    assert ev_delete.tag == "typo_backspace"
    assert ev_pause.to_dict() == {
        "op": ms.OP_PAUSE, "role": ms.ROLE_TEXT, "duration_ms": 123.456,
    }
    assert ev_delete.to_dict() == {
        "op": ms.OP_DELETE, "role": ms.ROLE_CORRECTION, "count": 2,
    }
    assert "tag" not in ev_pause.to_dict()
    assert "tag" not in ev_delete.to_dict()


def test_all_pauses_and_deletes_carry_documented_tags(long_prose):
    expected_pause_tags = {
        "boundary_clause", "boundary_sentence", "boundary_paragraph",
        "burst_end", "word_load", "typo_detect", "typo_reorient",
        "revision_think", "revision_retype",
    }
    expected_delete_tags = {"typo_backspace", "revision_backspace"}
    text = f"{long_prose}\n\n{long_prose}"
    for model in ms.TYPO_MODELS:
        script = MacroScripter(
            seed=7, typo_model=model, typo_rate=0.1, session_chars=400
        ).generate_script(text)
        assert replay(script) == text
        for event in script:
            assert "tag" not in event.to_dict()
            if event.op == ms.OP_PAUSE:
                assert event.tag in expected_pause_tags
            elif event.op == ms.OP_DELETE:
                assert event.tag in expected_delete_tags


@pytest.mark.parametrize(
    "token,expected",
    [
        ("Dr.", "word"),
        ("Mr.", "word"),
        ("Mrs.", "word"),
        ("Ms.", "word"),
        ("Prof.", "word"),
        ("e.g.", "word"),
        ("(e.g.", "word"),
        ("i.e.", "word"),
        ("etc.", "word"),
        ("vs.", "word"),
        ("U.S.", "word"),
        ("U.S.A.", "word"),
        ("Ph.D.", "word"),
        ("a.m.", "word"),
        ('"etc."', "word"),
        ("e.g.,", "clause"),
        ("Dr.!", "sentence"),
        ("U.S.?", "sentence"),
        ("end.\u00bb", "sentence"),
        ("end!\u201d", "sentence"),
        ("word...", "sentence"),
    ],
)
def test_context_after_ignores_abbreviations_and_handles_guillemets(token, expected):
    assert MacroScripter._context_after(token) == expected


def test_abbreviations_do_not_trigger_sentence_revisions():
    text = "Dr. Smith visited the U.S. office (e.g. Boston) yesterday."
    script = MacroScripter(
        seed=1, typo_rate=0.0, r_burst_probability=0.0, structural_revision_rate=1.0
    ).generate_script(text)
    assert replay(script) == text
    deletes = [e for e in script if e.op == ms.OP_DELETE]
    # Only the actual full sentence at "yesterday." triggers a structural revision.
    assert len(deletes) == 1
    assert deletes[0].count == len(text)


def test_double_pause_is_suppressed_at_burst_end(long_prose):
    # After an R-burst revision, no redundant burst_end pause follows retype.
    r_script = MacroScripter(
        seed=11, typo_rate=0.0, r_burst_probability=1.0, structural_revision_rate=0.0
    ).generate_script(long_prose)
    assert replay(r_script) == long_prose
    for idx in range(1, len(r_script)):
        if r_script[idx].op == ms.OP_PAUSE and r_script[idx].tag == "burst_end":
            assert r_script[idx - 1].role != ms.ROLE_REVISION_RETYPE

    # After a sentence boundary pause before a space, no burst_end pause fires
    # immediately after that space.
    s_script = MacroScripter(
        seed=6, typo_rate=0.0, r_burst_probability=0.0, structural_revision_rate=0.0
    ).generate_script(("One two three four. Five six seven eight. " * 10).strip())
    for idx in range(2, len(s_script)):
        if s_script[idx].op == ms.OP_PAUSE and s_script[idx].tag == "burst_end":
            assert not (
                s_script[idx - 1].op == ms.OP_TYPE
                and s_script[idx - 1].char.isspace()
                and s_script[idx - 2].op == ms.OP_PAUSE
                and s_script[idx - 2].tag in ("boundary_sentence", "boundary_paragraph")
            )


def test_profile_validation_and_timing_engine_profiles_fallback(monkeypatch):
    import types

    for profile in ("novice", "slow", "average", "fast", "expert"):
        scripter = MacroScripter(seed=1, profile=profile)
        assert scripter.profile == profile

    for bad in ("turbo", "", 0, None, True):
        with pytest.raises(ValueError, match="unknown profile"):
            MacroScripter(profile=bad)

    # Works cleanly when timing_engine.PROFILES is absent.
    monkeypatch.setattr(ms.timing_engine, "PROFILES", None, raising=False)
    novice = MacroScripter(seed=1, profile="novice", typo_model="rich")
    assert novice._p_burst_range == (4, 7)

    # Picks up timing_engine.PROFILES dynamically when present.
    custom = types.SimpleNamespace(p_burst_range=(5, 9), spillover_prob=0.33)
    monkeypatch.setattr(
        ms.timing_engine, "PROFILES", {"custom_tier": custom}, raising=False
    )
    picked = MacroScripter(seed=1, profile="custom_tier", typo_model="rich")
    assert picked._p_burst_range == (5, 9)
    assert picked._spillover_prob == pytest.approx(0.33)
    with pytest.raises(ValueError, match="unknown profile"):
        MacroScripter(profile="novice")


@pytest.mark.parametrize(
    "bad_event,match",
    [
        (ScriptEvent(ms.OP_TYPE, char=None), "no char"),
        (ScriptEvent(ms.OP_TYPE, char=""), "exactly one"),
        (ScriptEvent(ms.OP_TYPE, char="ab"), "exactly one"),
        (ScriptEvent(ms.OP_TYPE, char=123), "exactly one"),
        (ScriptEvent(ms.OP_DELETE, count=True), "integer"),
        (ScriptEvent(ms.OP_DELETE, count=1.5), "integer"),
        (ScriptEvent(ms.OP_DELETE, count="1"), "integer"),
        (ScriptEvent(ms.OP_DELETE, count=-1), ">= 0"),
        (ScriptEvent(ms.OP_PAUSE, duration_ms=True), "finite and >= 0"),
        (ScriptEvent(ms.OP_PAUSE, duration_ms="5"), "finite and >= 0"),
        (ScriptEvent(ms.OP_PAUSE, duration_ms=-0.1), "finite and >= 0"),
        (ScriptEvent(ms.OP_PAUSE, duration_ms=float("nan")), "finite and >= 0"),
        (ScriptEvent(ms.OP_SESSION_GAP, duration_ms=float("inf")), "finite and >= 0"),
        (ScriptEvent("UNKNOWN"), "unknown script op"),
    ],
)
def test_validate_script_event_error_paths(bad_event, match):
    with pytest.raises(ValueError, match=match):
        ms.validate_script_event(bad_event)


def test_generate_script_rejects_non_string_input():
    scripter = MacroScripter(seed=1)
    for bad in (None, 123, b"bytes", ["a"]):
        with pytest.raises(TypeError, match="text must be str"):
            scripter.generate_script(bad)


def test_choose_spillover_never_includes_newlines():
    # Direct unit test (kills M23): spillover must never cross a newline even
    # when word_end spans across one.
    scripter = MacroScripter(seed=7, typo_model="rich", profile="expert")
    edit = em.ErrorEdit("neighbor", 0, "a", "s")
    seen = set()
    for _ in range(100):
        spill = scripter._choose_spillover(
            "ab\ncd", edit, word_end=5, allow_trailing_space=False
        )
        assert "\n" not in spill
        assert spill in ("", "b")
        seen.add(spill)
    assert "b" in seen


def test_choose_spillover_and_rich_mode_preserve_grapheme_clusters():
    # Direct unit test (kills M24): spillover must stop before combining marks.
    scripter = MacroScripter(seed=11, typo_model="rich", profile="expert")
    edit = em.ErrorEdit("neighbor", 0, "c", "v")
    seen = set()
    for _ in range(100):
        spill = scripter._choose_spillover(
            "cafe\u0301", edit, word_end=5, allow_trailing_space=False
        )
        assert "e" not in spill and "\u0301" not in spill
        assert spill in ("", "a", "af")
        seen.add(spill)
    assert "af" in seen

    # End-to-end rich-mode records over combining accents and Devanagari Virama
    # conjuncts (Bug F2) must pass emit_common.validate_live_text across 20 seeds.
    combining_text = "cafe\u0301 " * 20
    indic_text = "क्षत्रिय हिन्दी परीक्षण वाक्य। " * 3
    combining_typos = 0
    for seed in range(20):
        rec_comb = pipeline.generate(
            combining_text,
            profile="expert",
            typo_model="rich",
            seed=seed,
            typo_rate=0.25,
            r_burst_probability=0.0,
            structural_revision_rate=0.0,
        )
        emit_common.validate_live_text(rec_comb)
        combining_typos += sum(rec_comb["error_kinds"].values())

        rec_indic = pipeline.generate(
            indic_text,
            profile="average",
            typo_model="rich",
            seed=seed,
            typo_rate=0.25,
            r_burst_probability=0.0,
            structural_revision_rate=0.0,
        )
        emit_common.validate_live_text(rec_indic)
    assert combining_typos > 0


def test_rich_mode_scales_p_burst_length_across_skill_tiers():
    # Kills M29: rich mode uses profile-specific P-burst ranges, so novices hit
    # burst_end pauses far more frequently than experts over 400 words.
    text = ("alpha beta gamma delta " * 100).strip()
    novice_script = MacroScripter(
        seed=13,
        profile="novice",
        typo_model="rich",
        typo_rate=0.0,
        r_burst_probability=0.0,
        structural_revision_rate=0.0,
    ).generate_script(text)
    expert_script = MacroScripter(
        seed=13,
        profile="expert",
        typo_model="rich",
        typo_rate=0.0,
        r_burst_probability=0.0,
        structural_revision_rate=0.0,
    ).generate_script(text)

    novice_pauses = sum(
        1 for e in novice_script if e.op == ms.OP_PAUSE and e.tag == "burst_end"
    )
    expert_pauses = sum(
        1 for e in expert_script if e.op == ms.OP_PAUSE and e.tag == "burst_end"
    )
    assert expert_pauses > 0
    assert novice_pauses > expert_pauses * 1.8

    # Neighbor mode preserves P_BURST_RANGE regardless of profile.
    neighbor_novice = MacroScripter(
        seed=13,
        profile="novice",
        typo_model="neighbor",
        typo_rate=0.0,
        r_burst_probability=0.0,
        structural_revision_rate=0.0,
    ).generate_script(text)
    neighbor_pauses = sum(
        1 for e in neighbor_novice if e.op == ms.OP_PAUSE and e.tag == "burst_end"
    )
    assert novice_pauses > neighbor_pauses * 1.4


def test_r_burst_never_deletes_leading_whitespace_or_crosses_paragraph_break():
    leading_text = "\n\nalpha beta gamma delta epsilon zeta eta theta iota kappa"
    para_text = (
        "First short para.\n\n"
        "second paragraph words alpha beta gamma delta epsilon zeta eta theta"
    )
    for model in ms.TYPO_MODELS:
        for seed in range(10):
            s_lead = MacroScripter(
                seed=seed,
                typo_model=model,
                typo_rate=0.0,
                r_burst_probability=1.0,
                structural_revision_rate=0.0,
            ).generate_script(leading_text)
            assert replay(s_lead) == leading_text
            buf: list[str] = []
            saw_prefix = False
            for ev in s_lead:
                if ev.op == ms.OP_TYPE:
                    buf.append(ev.char)
                    if len(buf) >= 2:
                        saw_prefix = True
                elif ev.op == ms.OP_DELETE:
                    del buf[-ev.count:]
                    if saw_prefix:
                        assert "".join(buf).startswith("\n\n")

            s_para = MacroScripter(
                seed=seed,
                typo_model=model,
                typo_rate=0.0,
                r_burst_probability=1.0,
                structural_revision_rate=0.0,
            ).generate_script(para_text)
            assert replay(s_para) == para_text
            buf2: list[str] = []
            entered_para2 = False
            prefix = "First short para.\n\n"
            for ev in s_para:
                if ev.op == ms.OP_TYPE:
                    buf2.append(ev.char)
                    if "".join(buf2).startswith(prefix):
                        entered_para2 = True
                elif ev.op == ms.OP_DELETE:
                    del buf2[-ev.count:]
                    if entered_para2:
                        assert "".join(buf2).startswith(prefix)


def test_false_start_revision_only_capitalizes_at_sentence_open():
    scripter = MacroScripter(seed=7, typo_model="rich")
    for _ in range(40):
        mid = scripter._false_start_revision("London", sentence_opens=False)
        mid_typed = "".join(e.char for e in mid if e.op == ms.OP_TYPE)
        assert mid_typed and mid_typed[0].islower()

        opening = scripter._false_start_revision("London", sentence_opens=True)
        open_typed = "".join(e.char for e in opening if e.op == ms.OP_TYPE)
        assert open_typed and open_typed[0].isupper()

    # End-to-end: mid-sentence proper nouns never trigger capitalized false starts.
    text = (
        "we visited London and Paris and Berlin and Tokyo and Rome and "
        "Madrid and Lisbon and Vienna and Prague and Dublin yesterday "
    ) * 4
    saw_false_start = False
    for seed in range(10):
        script = MacroScripter(
            seed=seed,
            typo_model="rich",
            typo_rate=0.0,
            r_burst_probability=1.0,
            structural_revision_rate=0.0,
        ).generate_script(text)
        assert replay(script) == text
        for idx, ev in enumerate(script):
            if ev.op == ms.OP_DELETE and ev.tag == "revision_backspace":
                after = script[idx + 2] if idx + 2 < len(script) else None
                if after is None or after.role != ms.ROLE_REVISION_RETYPE:
                    # Collect the abandoned false-start chars right before the think pause.
                    end_typed = idx - 1  # revision_think pause
                    start_typed = end_typed - ev.count
                    starter = "".join(
                        e.char for e in script[start_typed:end_typed] if e.op == ms.OP_TYPE
                    )
                    assert starter and starter[0].islower()
                    saw_false_start = True
    assert saw_false_start


def test_snap_delete_count_checks_full_span_and_aborts_unsafe_revisions():
    scripter = MacroScripter(seed=1, typo_model="rich")
    # Every word boundary before the trailing combining mark spans over e\u0301 -> abort (0).
    unsafe_tail = "hello cafe\u0301"
    assert scripter._snap_delete_count(unsafe_tail, 0, len(unsafe_tail), 5) == 0
    assert scripter._revise(unsafe_tail, 0, len(unsafe_tail)) == []

    # When a safe suffix word exists after the combining mark, snap strictly to it.
    safe_suffix = "hello cafe\u0301 world"
    snapped = scripter._snap_delete_count(safe_suffix, 0, len(safe_suffix), 15)
    assert snapped == len("world")


def test_neighbor_and_rich_modes_pass_live_validation_with_revisions_on_graphemes():
    grapheme_texts = [
        "cafe\u0301 naive\u0308 re\u0301sume\u0301. " * 6,
        "a\u200db c\u200cd hello world. " * 6,
        "family \U0001f469\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466 ok here. " * 6,
        "क्षत्रिय हिन्दी परीक्षण वाक्य। " * 4,
        "\u1100\u1161\u11a8 hello world test. " * 6,
        "us \U0001f1fa\U0001f1f8 flag check here. " * 6,
    ]
    for model in ms.TYPO_MODELS:
        for text in grapheme_texts:
            for seed in range(5):
                rec = pipeline.generate(
                    text,
                    profile="fast",
                    typo_model=model,
                    seed=seed,
                    typo_rate=0.4,
                    r_burst_probability=1.0,
                    structural_revision_rate=1.0,
                )
                assert rec["target_text"] == text
                emit_common.validate_live_text(rec)


def test_asymmetric_revision_pauses_and_profile_scaled_sessions():
    sampler = MacroScripter(seed=77)
    burst_think = [
        sampler._sample_revision_pause_ms("think", structural=False)
        for _ in range(4000)
    ]
    burst_retype = [
        sampler._sample_revision_pause_ms("retype", structural=False)
        for _ in range(4000)
    ]
    sent_think = [
        sampler._sample_revision_pause_ms("think", structural=True)
        for _ in range(4000)
    ]
    sent_retype = [
        sampler._sample_revision_pause_ms("retype", structural=True)
        for _ in range(4000)
    ]
    assert statistics.median(burst_think) > 2.0 * statistics.median(burst_retype)
    assert statistics.median(sent_think) > 1.8 * statistics.median(sent_retype)
    assert statistics.median(sent_think) > 1.4 * statistics.median(burst_think)
    assert any(d > 2000.0 for d in sent_think)

    # Profile-scaled automatic session budgets scale monotonically with skill.
    cpms = [
        ms.effective_composition_cpm(p)
        for p in ("novice", "slow", "average", "fast", "expert")
    ]
    assert cpms == sorted(cpms) and cpms[0] < cpms[-1]
    assert cpms[0] >= 65.0 and cpms[-1] <= 320.0
