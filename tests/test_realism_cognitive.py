"""Empirically-grounded cognitive writing-process realism and forensic metric tests."""

from __future__ import annotations

import math
import random
import statistics

import pytest

from typepyyy import benchmark
from typepyyy import emit_common
from typepyyy import error_models as em
from typepyyy import macro_scripter as ms
from typepyyy import pipeline
from typepyyy import timing_engine as te
from typepyyy.macro_scripter import MacroScripter

MULTI_PARA_PROSE = (
    "Academic integrity depends on clear evidence that an important document "
    "was actually written by the person who submitted it. However, modern "
    "drafting tools often make the writing process appear deceptively smooth, "
    "because the finished essay hides every hesitation and small revision.\n\n"
    "In practice, writers frequently pause before major claims, reconsider "
    "specific wording, and repair subtle errors after reading a full sentence. "
    "This pattern shows how cognitive planning shapes both burst length and "
    "punctuation timing across a realistic composition session.\n\n"
    "When researchers analyze keystroke logs from 2024 and 2025 studies, they "
    "measure pause locations, revision trajectories, and word-level fluency; "
    "the resulting data provides strong support for process-based models."
)


def _reconstruct_keystroke_dicts(keystrokes: list[dict]) -> str:
    """Reconstruct target text from serialized pipeline keystroke dicts."""
    key_events = [
        pipeline.KeyEvent(
            index=ev["index"],
            kind=ev["kind"],
            char=ev["char"],
            keydown_ms=ev["keydown_ms"],
            keyup_ms=ev["keyup_ms"],
            dwell_ms=ev["dwell_ms"],
            iki_ms=ev["iki_ms"],
            motor_iki_ms=ev["motor_iki_ms"],
            flight_ms=ev["flight_ms"],
            role=ev["role"],
        )
        for ev in keystrokes
    ]
    return pipeline.reconstruct(key_events)


def _skewness(vals: list[float]) -> float:
    n = len(vals)
    if n < 3:
        return 0.0
    m = sum(vals) / n
    var = sum((x - m) ** 2 for x in vals) / n
    if var <= 0.0:
        return 0.0
    sd = math.sqrt(var)
    return sum(((x - m) / sd) ** 3 for x in vals) / n


def _extract_revision_spans(
    script: list[ms.ScriptEvent],
) -> list[tuple[str, str, int, int, list[str]]]:
    """Return `(deleted, retyped, cut_index, bs_count, buffer_before)` per revision."""
    buf: list[str] = []
    spans: list[tuple[str, str, int, int, list[str]]] = []
    n = len(script)
    for idx, ev in enumerate(script):
        if ev.op == ms.OP_TYPE:
            buf.append(ev.char)
        elif ev.op == ms.OP_DELETE:
            if ev.tag == "revision_backspace" and ev.count > 0:
                actual = min(ev.count, len(buf))
                cut = len(buf) - actual
                deleted = "".join(buf[cut:])
                retyped_chars: list[str] = []
                k = idx + 1
                while k < n and script[k].op == ms.OP_PAUSE:
                    k += 1
                while k < n and script[k].role == ms.ROLE_REVISION_RETYPE:
                    if script[k].op == ms.OP_TYPE:
                        retyped_chars.append(script[k].char)
                    elif script[k].op == ms.OP_DELETE and script[k].count:
                        del retyped_chars[-script[k].count:]
                    k += 1
                spans.append((deleted, "".join(retyped_chars), cut, ev.count, list(buf)))
                del buf[cut:]
            elif ev.count:
                del buf[-ev.count:]
    return spans


# --- 1. Non-verbatim revisions, overshoot, and corpus invariants -------------


def test_rich_mode_keeps_verbatim_revision_rate_below_15_percent_across_seeds():
    verbatim_total = 0
    revision_total = 0
    for seed in range(20):
        rec = pipeline.generate(
            MULTI_PARA_PROSE,
            profile="average",
            typo_model="rich",
            seed=seed,
        )
        assert rec["target_text"] == MULTI_PARA_PROSE
        assert _reconstruct_keystroke_dicts(rec["keystrokes"]) == MULTI_PARA_PROSE
        emit_common.validate_live_text(rec)
        v_cnt, t_cnt = benchmark._revision_verbatim_counts(rec["keystrokes"])
        verbatim_total += v_cnt
        revision_total += t_cnt

    assert revision_total >= 40, f"expected >=40 multi-char revisions, got {revision_total}"
    rate = verbatim_total / revision_total
    assert rate < 0.15, f"expected rich verbatim revision rate < 15%, got {rate:.1%}"


def test_all_five_non_verbatim_revision_mechanisms_and_overshoot_fire():
    # (1) Domain-agnostic lookahead / omitted-modifier skip works on French text
    # with zero English synonym table hits.
    french = (
        "le petit atelier communautaire construit une nouvelle bibliotheque "
        "municipale pendant plusieurs semaines tranquilles dans notre quartier "
    ) * 4
    saw_lookahead = False
    for seed in range(25):
        script = MacroScripter(
            seed=seed,
            typo_model="rich",
            typo_rate=0.0,
            r_burst_probability=1.0,
            structural_revision_rate=0.0,
        ).generate_script(french)
        assert ms.replay(script) == french
        for deleted, retyped, _cut, _cnt, _buf in _extract_revision_spans(script):
            if deleted and retyped and deleted != retyped and len(retyped) > len(deleted):
                # Lookahead skip deletes a shorter word sequence and retypes the
                # omitted modifier + the skipped-to words.
                del_words = deleted.strip().split()
                ret_words = retyped.strip().split()
                if del_words and len(ret_words) > len(del_words) and del_words[-1] == ret_words[-1]:
                    saw_lookahead = True
                    break
        if saw_lookahead:
            break
    assert saw_lookahead, "domain-agnostic lookahead skip never fired on French prose"

    # (2) Bidirectional synonym / register-draft substitution preserves case.
    syn_text = (
        "Important evidence clearly shows why this major process remains useful. "
        "However, careful writing often demonstrates how strong methods work. "
    ) * 4
    saw_synonym_swap = False
    saw_cap_preserved = False
    for seed in range(25):
        script = MacroScripter(
            seed=seed,
            typo_model="rich",
            typo_rate=0.0,
            r_burst_probability=1.0,
            structural_revision_rate=0.0,
        ).generate_script(syn_text)
        assert ms.replay(script) == syn_text
        for deleted, retyped, _cut, _cnt, _buf in _extract_revision_spans(script):
            if not (deleted and retyped and deleted != retyped):
                continue
            d_words = [w.strip(".,;:") for w in deleted.split() if w.strip(".,;:").isalpha()]
            r_words = [w.strip(".,;:") for w in retyped.split() if w.strip(".,;:").isalpha()]
            for dw, rw in zip(d_words, r_words, strict=False):
                if dw.lower() != rw.lower() and dw.lower() in em.DRAFT_SYNONYMS.get(rw.lower(), ()):
                    saw_synonym_swap = True
                    if rw[0].isupper() and dw[0].isupper():
                        saw_cap_preserved = True
    assert saw_synonym_swap, "bidirectional synonym draft substitution never fired"
    assert saw_cap_preserved, "capitalization-preserving synonym swap never fired"

    # (3) Clause-continuation / punctuation reconsideration.
    clause_text = (
        "The committee reviewed the proposal, the students asked questions, "
        "the chairs summarized the points, and the meeting adjourned. "
    ) * 5
    saw_clause_reconsider = False
    for seed in range(40):
        script = MacroScripter(
            seed=seed,
            typo_model="rich",
            typo_rate=0.0,
            r_burst_probability=1.0,
            structural_revision_rate=0.0,
        ).generate_script(clause_text)
        assert ms.replay(script) == clause_text
        for deleted, retyped, _cut, _cnt, _buf in _extract_revision_spans(script):
            if deleted != retyped and (
                ("." in deleted and "," in retyped)
                or ("," in deleted and "." in retyped)
            ):
                saw_clause_reconsider = True
                break
        if saw_clause_reconsider:
            break
    assert saw_clause_reconsider, "clause/punctuation reconsideration never fired"

    # (4) Structural delayed causal typo repair: sentence typed with an embedded
    # subtle error 8-28 chars before end, then backspaced to the typo and fixed.
    sent_text = (
        "Careful researchers verify every measurement carefully before publishing results. "
        "Detailed laboratory notebooks capture experimental conditions throughout each trial. "
    ) * 6
    saw_delayed_causal = False
    for seed in range(30):
        script = MacroScripter(
            seed=seed,
            typo_model="rich",
            typo_rate=0.0,
            r_burst_probability=0.0,
            structural_revision_rate=1.0,
        ).generate_script(sent_text)
        assert ms.replay(script) == sent_text
        for deleted, retyped, _cut, _cnt, _buf in _extract_revision_spans(script):
            if len(deleted) >= 8 and deleted != retyped and deleted[-5:] == retyped[-5:]:
                saw_delayed_causal = True
                break
        if saw_delayed_causal:
            break
    assert saw_delayed_causal, "structural delayed causal typo repair never fired"

    # (5) Context-aware truncated false starts (including 2-5 char mid-word drafts)
    # and (6) 1-character backspace overshoot on delete_count >= 4.
    plain_text = (
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
        "nu xi omicron pi rho sigma tau upsilon phi chi psi omega. "
    ) * 5
    saw_truncated_false_start = False
    saw_overshoot = False
    for seed in range(25):
        script = MacroScripter(
            seed=seed,
            typo_model="rich",
            typo_rate=0.0,
            r_burst_probability=1.0,
            structural_revision_rate=0.0,
        ).generate_script(plain_text)
        assert ms.replay(script) == plain_text
        for deleted, retyped, cut, cnt, buf in _extract_revision_spans(script):
            if not retyped and 2 <= len(deleted) <= 5 and not deleted.endswith(" "):
                saw_truncated_false_start = True
            if retyped and cnt >= 5 and cut > 0 and not buf[cut - 1].isspace() and buf[cut].isspace():
                # 1-char overshoot deleted the space right before the word boundary.
                assert "\n" not in deleted[:1]
                saw_overshoot = True
    assert saw_truncated_false_start, "truncated mid-word false start never fired"
    assert saw_overshoot, "1-character backspace overshoot never fired"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Simple sentence with literal \x08 backspace inside text. Another sentence here.",
        "Line one.\r\n\r\nLine two with CRLF breaks, however important, stays exact.\r\n",
        "Café naïve résumé e\u0301cole co\u0302te\u0301 important process here.\n\nSecond paragraph.",
        "Family \U0001f469\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466 flag \U0001f1fa\U0001f1f8 important evidence shows results.",
        "क्षत्रिय हिन्दी परीक्षण वाक्य। \u1100\u1161\u11a8 Hangul cluster test, however important.",
    ],
)
def test_rich_cognitive_upgrades_preserve_exact_reconstruction_and_determinism(text):
    rec1 = pipeline.generate(
        text,
        profile="average",
        typo_model="rich",
        seed=13,
        typo_rate=0.15,
        r_burst_probability=0.8,
        structural_revision_rate=0.5,
    )
    rec2 = pipeline.generate(
        text,
        profile="average",
        typo_model="rich",
        seed=13,
        typo_rate=0.15,
        r_burst_probability=0.8,
        structural_revision_rate=0.5,
    )
    assert rec1 == rec2
    assert rec1["target_text"] == text
    assert _reconstruct_keystroke_dicts(rec1["keystrokes"]) == text
    if "\x08" not in text and "\r" not in text:
        emit_common.validate_live_text(rec1)


# --- 2. Asymmetric lognormal revision pauses & neighbor typo reaction --------


def test_asymmetric_revision_pauses_and_right_skewed_neighbor_reaction_pauses():
    burst_think: list[float] = []
    burst_retype: list[float] = []
    sent_think: list[float] = []
    sent_retype: list[float] = []
    for seed in range(25):
        b_script = MacroScripter(
            seed=seed,
            typo_model="rich",
            typo_rate=0.0,
            r_burst_probability=1.0,
            structural_revision_rate=0.0,
        ).generate_script(MULTI_PARA_PROSE)
        for ev in b_script:
            if ev.tag == "revision_think":
                burst_think.append(ev.duration_ms)
            elif ev.tag == "revision_retype":
                burst_retype.append(ev.duration_ms)

        s_script = MacroScripter(
            seed=seed,
            typo_model="rich",
            typo_rate=0.0,
            r_burst_probability=0.0,
            structural_revision_rate=1.0,
        ).generate_script(MULTI_PARA_PROSE)
        for ev in s_script:
            if ev.tag == "revision_think":
                sent_think.append(ev.duration_ms)
            elif ev.tag == "revision_retype":
                sent_retype.append(ev.duration_ms)

    assert len(burst_think) >= 50 and len(burst_retype) >= 50
    assert len(sent_think) >= 30 and len(sent_retype) >= 30
    assert statistics.median(burst_think) > 1.8 * statistics.median(burst_retype)
    assert statistics.median(sent_think) > 1.8 * statistics.median(sent_retype)
    assert statistics.median(sent_think) > 1.3 * statistics.median(burst_think)
    assert any(d > 2000.0 for d in sent_think), "expected >2s sentence re-reading pauses"
    assert _skewness(burst_think) > 0.5

    # Neighbor-mode typo_detect pauses: right-skewed lognormal (not flat 300-800ms).
    reactions: list[float] = []
    for seed in range(15):
        n_script = MacroScripter(
            seed=seed,
            typo_model="neighbor",
            typo_rate=0.25,
            r_burst_probability=0.0,
            structural_revision_rate=0.0,
        ).generate_script(MULTI_PARA_PROSE)
        reactions.extend(
            ev.duration_ms for ev in n_script if ev.tag == "typo_detect"
        )
    assert len(reactions) >= 400
    assert 440.0 <= statistics.mean(reactions) <= 560.0
    assert _skewness(reactions) > 0.35
    assert any(d > 800.0 for d in reactions), "expected right tail past old 800ms boxcar"
    assert all(
        ms.NEIGHBOR_TYPO_REACTION_BOUNDS_MS[0] <= d <= ms.NEIGHBOR_TYPO_REACTION_BOUNDS_MS[1]
        for d in reactions
    )


# --- 3. Medimorec & Risko pause hierarchy & continuous lexical load ----------


def test_medimorec_risko_pause_hierarchy_and_2s_tails():
    pooled: dict[str, list[float]] = {
        "within_word": [],
        "between_word": [],
        "clause": [],
        "sentence": [],
        "paragraph": [],
    }
    for seed in range(25):
        rec = pipeline.generate(
            MULTI_PARA_PROSE,
            profile="average",
            typo_model="rich",
            seed=seed,
        )
        samples = benchmark._collect_pause_hierarchy_samples(rec["keystrokes"])
        for k, vals in samples.items():
            pooled[k].extend(vals)

    summary = benchmark._summarize_pause_buckets(pooled)
    med = summary["medians_ms"]
    pct2 = summary["pct_over_2s"]

    assert (
        med["within_word"]
        < med["between_word"]
        < med["clause"]
        < med["sentence"]
        < med["paragraph"]
    ), f"broken pause hierarchy: {med}"
    assert 6.0 <= pct2["sentence"] <= 28.0, f"unexpected sentence >=2s: {pct2['sentence']}%"
    assert 15.0 <= pct2["paragraph"] <= 55.0, f"unexpected paragraph >=2s: {pct2['paragraph']}%"


def test_continuous_lexical_load_score_smoothness_and_novelty_decay():
    # Function words score far lower than novel content words.
    func_scores = [
        MacroScripter.lexical_load_score(w, seen_count=0)
        for w in ("the", "of", "and", "in", "to")
    ]
    novel_scores = [
        MacroScripter.lexical_load_score(w, seen_count=0)
        for w in ("epistemology", "historiography", "phenomenology", "conceptualization")
    ]
    assert max(func_scores) < 0.15
    assert min(novel_scores) > 0.65

    # Smooth monotonic transition across word lengths (no step cliff at len == 9).
    by_len = [
        MacroScripter.lexical_load_score("a" * length, seen_count=0)
        for length in range(3, 14)
    ]
    assert by_len == sorted(by_len)
    # Step from 8 -> 9 is gentle (< 0.12), not a sudden jump.
    assert by_len[6] - by_len[5] < 0.12

    # Within-document novelty decay: first mention > second mention > fourth mention.
    s0 = MacroScripter.lexical_load_score("methodology", seen_count=0)
    s1 = MacroScripter.lexical_load_score("methodology", seen_count=1)
    s3 = MacroScripter.lexical_load_score("methodology", seen_count=3)
    assert s0 > s1 > s3


# --- 4. Right-skewed P-bursts & profile-scaled sessions ----------------------


def test_right_skewed_p_burst_word_lengths_across_all_five_profiles():
    means: list[float] = []
    for profile in te.PROFILE_NAMES:
        scripter = MacroScripter(seed=101, profile=profile, typo_model="rich")
        draws = [float(scripter._sample_p_burst_words()) for _ in range(3000)]
        mean_val = statistics.mean(draws)
        cv = statistics.pstdev(draws) / mean_val
        skew = _skewness(draws)
        means.append(mean_val)
        assert 0.45 <= cv <= 1.05, f"{profile} P-burst CV out of band: {cv:.3f}"
        assert skew > 0.6, f"{profile} P-burst skew too low: {skew:.3f}"
    # Monotone mean burst length from novice -> expert.
    assert means == sorted(means) and means[-1] > 2.0 * means[0]

    # Emitted pause-terminated P-bursts on multi-paragraph prose also show CV/skew.
    emitted_lengths: list[float] = []
    for seed in range(20):
        rec = pipeline.generate(
            MULTI_PARA_PROSE, profile="average", typo_model="rich", seed=seed
        )
        emitted_lengths.extend(
            float(x) for x in benchmark._extract_p_burst_word_lengths(rec["keystrokes"])
        )
    assert len(emitted_lengths) >= 60
    emitted_cv = statistics.pstdev(emitted_lengths) / statistics.mean(emitted_lengths)
    emitted_skew = _skewness(emitted_lengths)
    assert 0.40 <= emitted_cv <= 1.30
    assert emitted_skew > 0.40


def test_profile_scaled_automatic_session_budgets():
    short = MULTI_PARA_PROSE
    for profile in te.PROFILE_NAMES:
        script = MacroScripter(seed=1, profile=profile, typo_model="rich").generate_script(short)
        assert not any(ev.op == ms.OP_SESSION_GAP for ev in script)

    # On a 12,000-char document, novice (CPM ~71.5 -> 20-90 min = 1,430-6,435 chars)
    # takes multiple sessions, whereas expert (CPM ~275 -> 5,500-24,750 chars)
    # takes far fewer session gaps.
    long_doc = (MULTI_PARA_PROSE + "\n\n") * 18
    novice_gaps = sum(
        sum(
            1
            for ev in MacroScripter(
                seed=seed, profile="novice", typo_rate=0.0,
                r_burst_probability=0.0, structural_revision_rate=0.0,
            ).generate_script(long_doc)
            if ev.op == ms.OP_SESSION_GAP
        )
        for seed in range(5)
    )
    expert_gaps = sum(
        sum(
            1
            for ev in MacroScripter(
                seed=seed, profile="expert", typo_rate=0.0,
                r_burst_probability=0.0, structural_revision_rate=0.0,
            ).generate_script(long_doc)
            if ev.op == ms.OP_SESSION_GAP
        )
        for seed in range(5)
    )
    assert novice_gaps > expert_gaps and novice_gaps >= 5


# --- 5. New error kinds & prefix-preserving minimal deletion end-to-end ------


def test_new_error_kinds_fire_end_to_end_and_preserve_live_validation():
    text = (
        "The committee reviewed 142 books, 389 letters, and 750 reports; "
        "however, did room 604 (section 2-9) keep its loose pattern? "
        "Their professor noted that all 1980s figures remain accurate. "
    ) * 4
    seen: dict[str, int] = {}
    for seed in range(15):
        rec = pipeline.generate(
            text, profile="average", typo_model="rich", typo_rate=0.10, seed=seed
        )
        assert rec["target_text"] == text
        assert _reconstruct_keystroke_dicts(rec["keystrokes"]) == text
        emit_common.validate_live_text(rec)
        for kind, count in rec["error_kinds"].items():
            seen[kind] = seen.get(kind, 0) + count

    for new_kind in (
        em.KIND_SPACE_SWAP,
        em.KIND_SPACE_OMIT,
        em.KIND_PUNCT_NEIGHBOR,
        em.KIND_DIGIT_NEIGHBOR,
        em.KIND_DOUBLING_SHIFT,
    ):
        assert seen.get(new_kind, 0) > 0, f"{new_kind} never fired end-to-end"


# --- 6. Unit tests for all 12 forensic benchmark calculators -----------------


def test_forensic_1_dfa_alpha_distinguishes_white_noise_from_persistent_series():
    rng = random.Random(2026)
    white = [math.exp(rng.gauss(5.0, 0.25)) for _ in range(800)]
    alpha_white = benchmark.dfa_alpha(white)
    assert 0.35 <= alpha_white <= 0.65

    # Persistent AR(1) / fractional-like drift has higher scaling exponent.
    x = 0.0
    persistent: list[float] = []
    for _ in range(800):
        x = 0.96 * x + rng.gauss(0.0, 0.12)
        persistent.append(math.exp(5.0 + x))
    alpha_pers = benchmark.dfa_alpha(persistent)
    assert alpha_pers > alpha_white + 0.25

    # Too short -> safe 0.0.
    assert benchmark.dfa_alpha([100.0] * 10) == 0.0


def test_forensic_2_long_range_lag20_and_lag50_acf():
    # Slow monotone ramp has high lag-20 and lag-50 autocorrelation.
    ramp = [[100.0 + float(i) for i in range(200)]]
    assert benchmark.lag_autocorrelation_segments(ramp, 20) > 0.9
    assert benchmark.lag_autocorrelation_segments(ramp, 50) > 0.9

    # Deterministic white noise stays near 0.
    rng = random.Random(99)
    noise = [[rng.gauss(100.0, 20.0) for _ in range(500)]]
    assert abs(benchmark.lag_autocorrelation_segments(noise, 20)) < 0.15
    assert abs(benchmark.lag_autocorrelation_segments(noise, 50)) < 0.15


def test_forensic_3_flight_cliff_ratio_40ms():
    # Opposite-hand pairs ('f' left -> 'j' right): 3 in (15, 40], 2 in (40, 65].
    events = [
        {"kind": "key", "char": "f", "motor_iki_ms": 0.0, "iki_ms": 0.0, "flight_ms": 0.0},
        {"kind": "key", "char": "j", "motor_iki_ms": 120.0, "iki_ms": 120.0, "flight_ms": 20.0},
        {"kind": "key", "char": "f", "motor_iki_ms": 130.0, "iki_ms": 130.0, "flight_ms": 30.0},
        {"kind": "key", "char": "j", "motor_iki_ms": 135.0, "iki_ms": 135.0, "flight_ms": 35.0},
        {"kind": "key", "char": "f", "motor_iki_ms": 150.0, "iki_ms": 150.0, "flight_ms": 50.0},
        {"kind": "key", "char": "j", "motor_iki_ms": 160.0, "iki_ms": 160.0, "flight_ms": 60.0},
    ]
    assert benchmark.flight_cliff_ratio_40ms(events) == pytest.approx(1.5)
    assert benchmark.flight_cliff_ratio_40ms([]) == 0.0


def test_forensic_4_same_hand_diff_finger_rollover_rate():
    # 'a' (left pinky) -> 's' (left ring) -> 'd' (left middle) -> 'f' (left index):
    # 3 SHDF transitions, 1 negative flight; 'f' -> 'j' is opposite-hand (ignored);
    # 'f' -> 'r' is same-finger (ignored).
    events = [
        {"kind": "key", "char": "a", "motor_iki_ms": 0.0, "flight_ms": 0.0},
        {"kind": "key", "char": "s", "motor_iki_ms": 100.0, "flight_ms": -10.0},
        {"kind": "key", "char": "d", "motor_iki_ms": 120.0, "flight_ms": 20.0},
        {"kind": "key", "char": "f", "motor_iki_ms": 120.0, "flight_ms": 25.0},
        {"kind": "key", "char": "j", "motor_iki_ms": 90.0, "flight_ms": -20.0},
        {"kind": "key", "char": "f", "motor_iki_ms": 90.0, "flight_ms": -15.0},
        {"kind": "key", "char": "r", "motor_iki_ms": 140.0, "flight_ms": 40.0},
    ]
    assert benchmark.same_hand_diff_finger_rollover_rate(events) == pytest.approx(1.0 / 3.0)
    assert benchmark.same_hand_diff_finger_rollover_rate([]) == 0.0


def test_forensic_5_verbatim_revision_rate():
    def _type(s: str) -> list[dict]:
        return [{"kind": "key", "char": ch, "role": "text"} for ch in s]

    def _bs(n: int) -> list[dict]:
        return [{"kind": "backspace", "char": None, "role": "revision_delete"} for _ in range(n)]

    # Revision 1: delete "abcdef" and retype "abcdef" (verbatim).
    # Revision 2: delete "ghijkl" and retype "mnopqr" (non-verbatim).
    # Local typo: delete 2 chars "xy" and retype "xy" (below min_chars=6, ignored).
    events = (
        _type("abcdef") + _bs(6) + _type("abcdef")
        + _type("ghijkl") + _bs(6) + _type("mnopqr")
        + _type("xy") + [{"kind": "backspace", "char": None, "role": "correction"}] * 2 + _type("xy")
    )
    assert benchmark.verbatim_revision_rate(events) == pytest.approx(0.5)
    assert benchmark.verbatim_revision_rate([]) == 0.0


def test_forensic_6_measure_pause_hierarchy():
    events = [
        {"kind": "key", "char": "a", "role": "text", "iki_ms": 0.0, "motor_iki_ms": 0.0},
        {"kind": "key", "char": "b", "role": "text", "iki_ms": 120.0, "motor_iki_ms": 120.0},
        {"kind": "key", "char": " ", "role": "text", "iki_ms": 150.0, "motor_iki_ms": 150.0},
        {"kind": "key", "char": "c", "role": "text", "iki_ms": 300.0, "motor_iki_ms": 140.0},
        {"kind": "key", "char": ",", "role": "text", "iki_ms": 130.0, "motor_iki_ms": 130.0},
        {"kind": "key", "char": " ", "role": "text", "iki_ms": 500.0, "motor_iki_ms": 130.0},
        {"kind": "key", "char": "d", "role": "text", "iki_ms": 140.0, "motor_iki_ms": 140.0},
        {"kind": "key", "char": ".", "role": "text", "iki_ms": 130.0, "motor_iki_ms": 130.0},
        {"kind": "key", "char": " ", "role": "text", "iki_ms": 2200.0, "motor_iki_ms": 140.0},
        {"kind": "key", "char": "E", "role": "text", "iki_ms": 150.0, "motor_iki_ms": 150.0},
        {"kind": "key", "char": "\n", "role": "text", "iki_ms": 140.0, "motor_iki_ms": 140.0},
        {"kind": "key", "char": "\n", "role": "text", "iki_ms": 140.0, "motor_iki_ms": 140.0},
        {"kind": "key", "char": "F", "role": "text", "iki_ms": 2800.0, "motor_iki_ms": 160.0},
    ]
    res = benchmark.measure_pause_hierarchy(events)
    assert res["medians_ms"]["within_word"] == pytest.approx(120.0)
    assert res["medians_ms"]["between_word"] == pytest.approx(300.0)
    assert res["medians_ms"]["clause"] == pytest.approx(500.0)
    assert res["medians_ms"]["sentence"] == pytest.approx(2200.0)
    assert res["medians_ms"]["paragraph"] == pytest.approx(2800.0)
    assert res["pct_over_2s"]["between_word"] == 0.0
    assert res["pct_over_2s"]["sentence"] == 100.0
    assert res["pct_over_2s"]["paragraph"] == 100.0


def test_forensic_7_measure_p_burst_shape():
    def _burst_events(word_counts: list[int]) -> list[dict]:
        evs: list[dict] = []
        for b_idx, n_words in enumerate(word_counts):
            for w in range(n_words):
                first_iki = 800.0 if (b_idx > 0 and w == 0) else 140.0
                evs.append({"kind": "key", "char": "a", "role": "text", "iki_ms": first_iki, "motor_iki_ms": 140.0})
                evs.append({"kind": "key", "char": " ", "role": "text", "iki_ms": 120.0, "motor_iki_ms": 120.0})
        return evs

    flat_cv, flat_skew = benchmark.measure_p_burst_shape(_burst_events([5, 5, 5, 5, 5]))
    assert flat_cv == 0.0 and flat_skew == 0.0

    skewed_cv, skewed_skew = benchmark.measure_p_burst_shape(
        _burst_events([2, 3, 3, 4, 4, 5, 6, 12, 22])
    )
    assert skewed_cv > 0.5
    assert skewed_skew > 1.0


def test_forensic_8_split_half_key_dwell_r():
    offsets = {"a": 80.0, "b": 100.0, "c": 120.0, "d": 140.0, "e": 160.0}
    consistent = [
        {"kind": "key", "char": ch, "dwell_ms": offsets[ch]}
        for _ in range(12)
        for ch in offsets
    ]
    assert benchmark.split_half_key_dwell_r(consistent) == pytest.approx(1.0)

    inverted = [
        {"kind": "key", "char": ch, "dwell_ms": offsets[ch]}
        for _ in range(6)
        for ch in offsets
    ] + [
        {"kind": "key", "char": ch, "dwell_ms": 240.0 - offsets[ch]}
        for _ in range(6)
        for ch in offsets
    ]
    assert benchmark.split_half_key_dwell_r(inverted) == pytest.approx(-1.0)
    assert benchmark.split_half_key_dwell_r([]) == 0.0


def test_forensic_9_post_error_slowing_ms():
    events = [
        {"kind": "key", "char": "a", "role": "text", "motor_iki_ms": 0.0},
        {"kind": "key", "char": "b", "role": "text", "motor_iki_ms": 150.0},
        {"kind": "key", "char": "c", "role": "text", "motor_iki_ms": 150.0},
        {"kind": "key", "char": "x", "role": "typo", "motor_iki_ms": 150.0},
        {"kind": "backspace", "char": None, "role": "correction", "motor_iki_ms": 180.0},
        {"kind": "key", "char": "d", "role": "correction", "motor_iki_ms": 230.0},
        {"kind": "key", "char": "e", "role": "correction", "motor_iki_ms": 230.0},
    ]
    assert benchmark.post_error_slowing_ms(events) == pytest.approx(80.0)
    assert benchmark.post_error_slowing_ms([]) == 0.0


def test_forensic_10_lexical_onset_contrast_ms():
    def _stream(words: list[tuple[str, float]]) -> list[dict]:
        evs: list[dict] = []
        for idx, (word, onset_iki) in enumerate(words):
            if idx > 0:
                evs.append({"kind": "key", "char": " ", "role": "text", "iki_ms": 120.0, "motor_iki_ms": 120.0})
            for j, ch in enumerate(word):
                iki = onset_iki if (idx > 0 and j == 0) else 120.0
                evs.append({"kind": "key", "char": ch, "role": "text", "iki_ms": iki, "motor_iki_ms": 120.0})
        return evs

    events = _stream([
        ("start", 120.0),
        ("the", 160.0),
        ("methodology", 210.0),
        ("and", 160.0),
        ("evidence", 210.0),
    ])
    assert benchmark.lexical_onset_contrast_ms(events) == pytest.approx(50.0)
    assert benchmark.lexical_onset_contrast_ms([]) == 0.0


def test_forensic_11_autorepeat_delay_valid():
    valid_run = [
        {"kind": "backspace", "iki_ms": 500.0, "motor_iki_ms": 180.0},
        {"kind": "backspace", "iki_ms": 300.0, "motor_iki_ms": 300.0},
        {"kind": "backspace", "iki_ms": 40.0, "motor_iki_ms": 40.0},
        {"kind": "backspace", "iki_ms": 40.0, "motor_iki_ms": 40.0},
    ]
    assert benchmark.autorepeat_delay_valid(valid_run) is True

    invalid_run = [
        {"kind": "backspace", "iki_ms": 500.0, "motor_iki_ms": 180.0},
        {"kind": "backspace", "iki_ms": 95.0, "motor_iki_ms": 95.0},
        {"kind": "backspace", "iki_ms": 42.0, "motor_iki_ms": 42.0},
    ]
    assert benchmark.autorepeat_delay_valid(invalid_run) is False
    assert benchmark.autorepeat_delay_valid([]) is True


def test_forensic_12_measure_shift_kinematics():
    rec = pipeline.generate(
        "Alpha Beta Gamma Delta Epsilon Zeta Eta Theta Iota Kappa! ",
        profile="average",
        seed=5,
        typo_rate=0.0,
        r_burst_probability=0.0,
        structural_revision_rate=0.0,
    )
    consistency, lead_skew = benchmark.measure_shift_kinematics(rec)
    assert 0.5 <= consistency <= 1.0
    assert math.isfinite(lead_skew)

    assert benchmark.measure_shift_kinematics({"keystrokes": []}) == (0.0, 0.0)


# --- 7. Edge-case guards on overshoot, clause reconsideration, and newlines --


def test_overshoot_refuses_leading_indentation_and_newlines():
    # Force overshoot probability to 1.0 via deterministic stub RNG on a rich scripter.
    class AlwaysZeroRng(random.Random):
        def random(self) -> float:
            return 0.0

    scripter = MacroScripter(seed=1, typo_model="rich")
    scripter._rng = AlwaysZeroRng(1)

    # Leading spaces at buffer start (index 0) must never be overshot.
    t0 = "    hello world"
    assert scripter._maybe_apply_overshoot(t0, 4, 5, "hello") == (5, "hello")

    # Leading spaces or tabs immediately after a single LF or CRLF must never be overshot.
    for text, cut in (
        ("line1\n    hello", 10),
        ("line1\n\thello", 7),
        ("line1\r\n    hello", 11),
        ("line1\nhello", 6),
    ):
        assert scripter._maybe_apply_overshoot(text, cut, 5, "hello") == (5, "hello")

    # Normal mid-line inter-word space IS eligible for 1-char overshoot.
    mid = "alpha hello"
    assert scripter._maybe_apply_overshoot(mid, 6, 5, "hello") == (6, " hello")


def test_clause_reconsideration_does_not_merge_across_non_word_boundaries():
    scripter = MacroScripter(seed=7, typo_model="rich")

    # Must not cross '!', '?', ';', or sentence-ending quote into a following comma word.
    for text in (
        "Wait! Next, continue here.",
        "Ready? Next, continue here.",
        "First; second, continue here.",
        'He said "done." Next, continue here.',
    ):
        tokens = ms.tokenize(text)
        # token_index=0 starts at "Wait!", "Ready?", "First;", or "He" (check index of '"done."').
        start_idx = 0 if not text.startswith("He") else tokens.index('"done."')
        committed = sum(len(t) for t in tokens[:start_idx])
        assert (
            scripter._clause_reconsideration_revision(text, tokens, start_idx, committed)
            is None
        )

    # Genuine 2-word clause span ("the proposal, next") still triggers cleanly.
    valid = "the proposal, next item"
    v_tokens = ms.tokenize(valid)
    res = scripter._clause_reconsideration_revision(valid, v_tokens, 0, 0)
    assert res is not None
    events, consumed, span_len, word_count, last_tok = res
    assert last_tok == "proposal," and word_count == 2 and consumed == 3
    assert ms.replay(events) == valid[:span_len]


def test_plan_structural_draft_stops_at_single_newline_breaks():
    scripter = MacroScripter(seed=3, typo_model="rich")

    # Single-newline bulleted or line-broken text must not be bridged by a structural draft.
    for text in (
        "- important item one\n- important item two.",
        "First line without period\nSecond important line here.",
        "Line one\r\nImportant second line here.",
    ):
        tokens = ms.tokenize(text)
        assert (
            scripter._plan_structural_draft(text, tokens, 0, 0, 0, 10_000) is None
        )

    # Single-line prose sentence still plans a non-verbatim structural draft cleanly.
    single_line = "The important evidence clearly shows how the process works."
    sl_tokens = ms.tokenize(single_line)
    plan = scripter._plan_structural_draft(single_line, sl_tokens, 0, 0, 0, 10_000)
    assert plan is not None
    assert plan["sent_end_char"] == len(single_line)


def test_short_structural_fallback_uses_a_single_probability_draw():
    # "Go now." cannot fit a planted draft. A second independent roll at
    # sentence end used to turn a requested 50% rate into about 25%.
    revised = 0
    for seed in range(500):
        script = MacroScripter(
            seed=seed, typo_model="rich", typo_rate=0,
            structural_revision_rate=0.5, r_burst_probability=0,
        ).generate_script("Go now.")
        assert ms.replay(script) == "Go now."
        revised += any(e.role == ms.ROLE_REVISION_DELETE for e in script)
    assert 200 < revised < 300


def test_rich_planning_can_precede_or_follow_space_without_adding_pauses():
    text = "We talked, then walked. They listened, then left. " * 40
    def generate():
        return MacroScripter(
            seed=14, typo_model="rich", typo_rate=0,
            structural_revision_rate=0, r_burst_probability=0,
        ).generate_script(text)

    script = generate()
    assert generate() == script
    assert ms.replay(script) == text
    for tag in ("boundary_clause", "boundary_sentence"):
        positions = [i for i, event in enumerate(script) if event.tag == tag]
        assert any(script[i - 1].char == " " for i in positions)
        assert any(script[i + 1].char == " " for i in positions)
        assert all(script[i + 1].op == ms.OP_TYPE for i in positions)


@pytest.mark.parametrize("text, index", [("a,b", 1), ("a5b", 1), ("a b", 1)])
def test_single_kind_positions_use_profile_weights(text, index):
    def rate(profile):
        model = MacroScripter(profile=profile, seed=35, typo_model="rich", typo_rate=0.5)
        return sum(model._rich_error(text, index) is not None for _ in range(5000)) / 5000

    novice, average, expert = (rate(p) for p in ("novice", "average", "expert"))
    if text[index] == " ":
        assert novice < expert and average < expert
    else:
        assert novice > average > expert


def test_uneditable_previous_paragraph_keeps_current_sentence_revision():
    text = "Go now.\r\n\r\nStop now."
    for seed in range(40):
        script = MacroScripter(
            seed=seed, typo_model="rich", typo_rate=0,
            structural_revision_rate=1, r_burst_probability=0,
        ).generate_script(text)
        assert [d for d, *_ in _extract_revision_spans(script)] == ["Go now.", "Stop now."]
