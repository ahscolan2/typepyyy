"""
Project Typepyyy - Timing Engine

Generates micro-level keystroke timing (inter-key intervals, dwell times,
co-articulation rollover, and Shift chord lead/lag) for a stream of key actions.

The engine is *stateful*: it models a 4-pole log-spaced 1/f^alpha pink-noise
LRTC cascade so consecutive keystrokes exhibit authentic long-range temporal
correlations across lags 1..50+ and fractal DFA scaling (alpha ~ 0.72-0.84).
It does not own a clock - it reports intervals, and the caller (pipeline.py)
accumulates them into absolute timestamps. This keeps a single source of truth
for time.

Timing model, per keystroke i:

    log(iki_i) = log(effective_base_i) + (a_i - 0.5 * var_a) + (e_i - mu_e)

    a_i = sum_{k=0}^{3} a_{k,i}             (4-pole log-spaced AR(1) cascade,
                                             exact lag-1 persistence phi,
                                             exact stationary variance var_a)
    e_i ~ Gaussian + smooth micro-hesitation mixture (strictly finite moments
                                             of all orders, exact analytical
                                             variance var_e and cumulant mu_e)

Working in log space makes lag-1 autocorrelation analytically tractable.
Mean-drift compensation (-0.5 * var_a and -mu_e) preserves expected intervals
before physical constraints. Extreme autocorrelation targets are best effort
because the model limits log-tempo variance and enforces finger clearance.

Dwell times are decoupled from WPM scaling (per Dhakal et al., CHI 2018) and
sampled from a shifted Gamma distribution matched to each profile's
(dwell_mean_ms, dwell_std_ms) above dwell_floor_ms, modulated by key-class
biomechanics, per-writer biometric key/finger/hand biases, two-pole dwell AR(1)
(fast + slow drift), and mild pace coupling.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
import math
from typing import Optional, Union

import numpy as np

# --- Configuration Constants (Research Baselines) ---

# Salthouse (1986) digraph baselines, in ms.
BASE_DELAY_ALTERNATE_HAND = 136.0
BASE_DELAY_SAME_HAND_DIFF_FINGER = 168.0
BASE_DELAY_SAME_FINGER = 218.0

# Space bar is struck with a thumb and overlaps well with either hand.
BASE_DELAY_SPACE = 120.0

# Dhakal et al. CHI 2018 population dwell anchors (average profile).
DWELL_MEAN = 116.0
DWELL_STD = 20.0
DWELL_FLOOR = 40.0

# Target mean typing speed for profile="average", Dhakal et al. CHI 2018.
TARGET_WPM_AVERAGE = 52.0

# Multiplicative noise on the inter-key interval, in log space.
# SIGMA_E is the default profile noise anchor (average profile); SIGMA_A is
# solved from target_autocorrelation in __init__ / calibrate().
SIGMA_E = 0.22
AR1_PHI = 0.90
DEFAULT_TARGET_AUTOCORRELATION = 0.35

# 4-pole log-spaced 1/f^alpha pink-noise LRTC cascade (Granger / Ward-Greenwood).
_LRTC_BASE_TAUS: tuple[float, ...] = (1.8, 8.5, 42.0, 220.0)
_LRTC_ALPHA_TARGET = 0.83
# A modeling guardrail above the standard benchmark's calibration range.
# At this limit the latent tempo multiplier alone already has a coefficient
# of variation of sqrt(exp(0.90) - 1) ~= 1.21.
_MAX_LATENT_VARIANCE = 0.90

# Fallback variance and lag-1 autocorrelation of log(effective_base) over
# ordinary English prose. calibrate() replaces these with values measured on
# the text actually being typed once at least MIN_CALIBRATION_DIGRAPHS digraphs
# are observed.
VAR_LOG_BASE_TYPICAL = 0.125
RHO_LOG_BASE_TYPICAL = 0.065
MIN_CALIBRATION_DIGRAPHS = 30

# Physical bounds on a single motor inter-key interval, ms. MIN_IKI_MS reflects
# physical key travel; MAX_MOTOR_IKI_MS bounds extreme parameter combinations
# (e.g. target_autocorrelation very close to phi or high fatigue) so motor
# intervals stay finite and never explode into multi-hour silences or overflow.
MIN_IKI_MS = 15.0
MAX_MOTOR_IKI_MS = 60_000.0
_MAX_LOG_IKI = 20.0

# Bigram and trigram speedup tables.
# SPEED_BOOST_BIGRAM and COMMON_BIGRAMS are preserved for backwards
# compatibility; _effective_base uses graded tiers scaled by each profile's
# bigram_boost_scale.
SPEED_BOOST_BIGRAM = 0.4
COMMON_BIGRAMS = {
    "th", "he", "in", "er", "an", "re", "on", "at", "en", "nd",
    "ti", "es", "or", "te", "of", "ed", "is", "it", "al", "ar",
    "st", "to", "nt", "ng", "se", "ha", "as", "ou", "io", "le",
}

BIGRAM_TIER_1 = frozenset({
    "th", "he", "in", "er", "an", "re", "on", "at", "en", "nd", "ti", "es",
})
BIGRAM_TIER_2 = frozenset(COMMON_BIGRAMS) - BIGRAM_TIER_1
BIGRAM_TIER_3 = frozenset({
    "ve", "co", "me", "hi", "ri", "ro", "ic", "ne", "ea", "ra", "li",
    "ch", "ll", "be", "ma", "si", "om", "ur", "ca", "el", "ta", "la", "ns",
    "di", "fo", "ho", "pe", "pr", "no", "ct", "us", "ac", "ot", "il", "tr",
    "ly", "nc", "et", "ut", "ss", "so", "rs", "un",
})

COMMON_TRIGRAMS = frozenset({
    "the", "and", "ing", "her", "hat", "his", "tha", "ere", "for", "ent",
    "ion", "ter", "was", "you", "ith", "ver", "all", "wit", "thi", "tio",
    "est", "ers", "ati", "ate", "res", "ont", "pro", "com", "men", "ess",
    "out", "but", "not", "are", "our", "one", "hav", "ave", "ove", "igh",
    "ght", "str", "con", "per",
})

_BIGRAM_BOOST_TIER_1 = 0.34
_BIGRAM_BOOST_TIER_2 = 0.24
_BIGRAM_BOOST_TIER_3 = 0.12
_TRIGRAM_BOOST = 0.08

# --- Lexical Complexity & English Syllable/Morpheme Tables -------------------

_FUNCTION_WORDS: frozenset[str] = frozenset({
    "a", "an", "the", "and", "or", "but", "nor", "so", "yet", "for", "as",
    "at", "by", "in", "of", "on", "to", "up", "off", "out", "into", "onto",
    "from", "with", "over", "under", "about", "after", "before", "between",
    "through", "during", "without", "within", "against", "among", "around",
    "i", "me", "my", "we", "us", "our", "you", "your", "he", "him", "his",
    "she", "her", "it", "its", "they", "them", "their", "this", "that",
    "these", "those", "who", "whom", "whose", "which", "what", "where",
    "when", "why", "how", "is", "am", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "shall", "should", "can", "could", "may", "might", "must", "not", "no",
    "if", "than", "then", "there", "here", "all", "any", "each", "some",
    "one", "two", "more", "most", "very", "just", "only", "also", "even",
})

_HIGH_FREQ_WORDS: frozenset[str] = _FUNCTION_WORDS | frozenset({
    "about", "above", "across", "actually", "add", "again", "ago", "allow",
    "almost", "along", "already", "although", "always", "another", "answer",
    "anything", "appear", "area", "ask", "away", "back", "bad", "because",
    "become", "begin", "behind", "believe", "below", "best", "better",
    "beyond", "big", "body", "book", "both", "bring", "build", "business",
    "buy", "call", "car", "care", "case", "change", "child", "city", "clear",
    "close", "come", "company", "consider", "continue", "country", "course",
    "create", "cut", "day", "decide", "different", "done", "door", "down",
    "early", "easy", "either", "else", "end", "enough", "every", "everyone",
    "everything", "example", "expect", "eye", "face", "fact", "fall", "family",
    "far", "feel", "few", "find", "first", "follow", "form", "found", "free",
    "friend", "full", "game", "gave", "get", "give", "go", "going", "good",
    "got", "great", "group", "grow", "hand", "happen", "hard", "head", "hear",
    "help", "high", "hold", "home", "hope", "hour", "house", "however", "idea",
    "important", "include", "keep", "kind", "knew", "know", "known", "large",
    "last", "late", "later", "lead", "learn", "least", "leave", "left", "less",
    "let", "letter", "level", "life", "light", "like", "line", "little", "live",
    "local", "long", "look", "lose", "lot", "love", "low", "made", "make",
    "making", "man", "many", "matter", "maybe", "mean", "meet", "member",
    "men", "mind", "minute", "money", "month", "morning", "mother", "move",
    "much", "name", "need", "neither", "never", "new", "next", "night", "none",
    "nothing", "now", "number", "offer", "often", "old", "once", "open",
    "order", "other", "others", "own", "page", "paper", "part", "party",
    "pass", "past", "pay", "people", "perhaps", "person", "place", "plan",
    "play", "point", "possible", "power", "present", "problem", "process",
    "program", "provide", "public", "pull", "put", "question", "quite",
    "raise", "rather", "reach", "read", "real", "really", "reason", "record",
    "remain", "remember", "report", "require", "result", "right", "room",
    "run", "said", "same", "saw", "say", "school", "second", "see", "seem",
    "seen", "self", "sell", "send", "sense", "serve", "service", "set",
    "several", "shall", "short", "show", "side", "since", "sit", "small",
    "social", "someone", "something", "sometimes", "soon", "speak", "spend",
    "stand", "start", "state", "stay", "still", "stop", "story", "student",
    "study", "such", "suggest", "sure", "system", "table", "take", "taken",
    "talk", "tell", "term", "thing", "think", "though", "thought", "three",
    "time", "today", "together", "told", "too", "took", "top", "toward",
    "try", "turn", "understand", "until", "use", "used", "usually", "value",
    "view", "wait", "walk", "want", "water", "way", "week", "well", "went",
    "whether", "while", "white", "whole", "win", "woman", "word", "work",
    "world", "write", "written", "wrong", "year", "young",
})

_MORPHEME_PREFIXES: tuple[str, ...] = (
    "counter", "super", "inter", "trans", "multi", "under", "anti", "auto",
    "over", "semi", "post", "fore", "sub", "pre", "pro", "dis", "mis", "non",
    "con", "com", "per", "out", "un", "re", "in", "im", "de", "ex", "co",
    "en", "em",
)

_MORPHEME_SUFFIXES: tuple[str, ...] = (
    "graphy", "ology", "meter", "tion", "sion", "ment", "ness", "able",
    "ible", "ical", "ious", "eous", "less", "ship", "hood", "ward", "wise",
    "ally", "ful", "ity", "ive", "ize", "ise", "ous", "ing", "est", "ism",
    "ist", "ary", "ory", "ly", "ed", "er", "al", "ic",
)

_INSEPARABLE_ONSETS: frozenset[str] = frozenset({
    "bl", "br", "ch", "cl", "cr", "dr", "fl", "fr", "gh", "gl", "gr",
    "ph", "pl", "pr", "sc", "sh", "sk", "sl", "sm", "sn", "sp", "st",
    "sw", "th", "tr", "tw", "wh", "wr",
})

_VOWELS: frozenset[str] = frozenset("aeiouy")
_RARE_LETTERS: frozenset[str] = frozenset("qzxj")
_RARE_CLUSTERS: tuple[str, ...] = (
    "pt", "mn", "gn", "kn", "wr", "ps", "ph", "rh", "xc", "cz", "sz", "sch",
)


@lru_cache(maxsize=2048)
def _word_boundaries(lower_alpha: str) -> tuple[frozenset[int], frozenset[int]]:
    """Detect English morpheme and syllable boundary indices inside `lower_alpha`.

    An index `i` indicates that the transition `lower_alpha[i - 1] -> lower_alpha[i]`
    crosses a morpheme or syllable boundary.
    """
    n = len(lower_alpha)
    if n < 5 or not lower_alpha.isascii() or not lower_alpha.isalpha():
        return frozenset(), frozenset()

    morpheme: set[int] = set()
    for pref in _MORPHEME_PREFIXES:
        plen = len(pref)
        if n - plen >= 3 and lower_alpha.startswith(pref):
            morpheme.add(plen)
            break

    for suff in _MORPHEME_SUFFIXES:
        slen = len(suff)
        if n - slen >= 3 and lower_alpha.endswith(suff):
            morpheme.add(n - slen)
            break

    # Find vowel nuclei (treat word-initial 'y' as a consonant).
    def _is_vowel(idx: int) -> bool:
        ch = lower_alpha[idx]
        if ch == "y":
            return idx > 0
        return ch in _VOWELS

    nuclei: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if _is_vowel(i):
            start = i
            while i < n and _is_vowel(i):
                i += 1
            nuclei.append((start, i))
        else:
            i += 1

    syllable: set[int] = set()
    for (_, v1_end), (v2_start, _v2_end) in pairwise(nuclei):
        # Ignore trailing silent 'e' nucleus at word end.
        if v2_start == n - 1 and lower_alpha[v2_start] == "e":
            continue
        c_len = v2_start - v1_end
        if c_len == 1:
            split = v1_end
        elif c_len >= 2:
            tail2 = lower_alpha[v2_start - 2:v2_start]
            if c_len == 2 and tail2 in _INSEPARABLE_ONSETS:
                split = v1_end
            else:
                split = v1_end + 1
        else:
            continue
        if 2 <= split <= n - 2 and split not in morpheme:
            syllable.add(split)

    return frozenset(morpheme), frozenset(syllable)


def _extract_word_core(token: str) -> tuple[str, int]:
    """Strip outer punctuation from `token`, returning `(core, start_offset)`."""
    n = len(token)
    start = 0
    while start < n and not token[start].isalnum():
        start += 1
    end = n
    while end > start and not token[end - 1].isalnum():
        end -= 1
    return token[start:end], start


@lru_cache(maxsize=4096)
def _analyze_word(
    token: str,
) -> tuple[str, int, str, frozenset[int], frozenset[int], float, bool]:
    """Cached word analysis: `(core, core_start, low, morph_b, syll_b, base_lex, is_func)`."""
    core, core_start = _extract_word_core(token)
    if not core:
        return "", core_start, "", frozenset(), frozenset(), 0.25, True
    low = core.lower()
    morph_b, syll_b = _word_boundaries(low)
    len_score = 1.0 / (1.0 + math.exp(-0.55 * (len(core) - 6.0)))
    is_func = low in _FUNCTION_WORDS
    if is_func:
        score = 0.05 + 0.12 * len_score
    elif low in _HIGH_FREQ_WORDS:
        score = 0.16 + 0.30 * len_score
    else:
        score = 0.34 + 0.48 * len_score

    rarity = 0.0
    if not core.isascii():
        rarity += 0.12
    if len(core) >= 2 and core.isupper():
        rarity += 0.10
    elif any(ch.isupper() for ch in core[1:]):
        rarity += 0.08
    if any(ch.isdigit() for ch in core):
        rarity += 0.08
    if any(ch in _RARE_LETTERS for ch in low):
        rarity += 0.06
    if any(cl in low for cl in _RARE_CLUSTERS):
        rarity += 0.06
    score += min(0.16, rarity)
    return core, core_start, low, morph_b, syll_b, score, is_func


# --- Skill Profiles ----------------------------------------------------------

PROFILE_NAMES: tuple[str, ...] = ("novice", "slow", "average", "fast", "expert")
PROFILE_ORDER = PROFILE_NAMES


@dataclass(frozen=True, slots=True)
class TypingProfile:
    """Biomechanical and behavioral parameters for a typing skill tier."""

    name: str
    label: str
    description: str
    target_wpm: float
    iki_multiplier: float
    dwell_mean_ms: float
    dwell_std_ms: float
    dwell_floor_ms: float
    sigma_e: float
    rollover_prob: float
    rollover_overlap_range: tuple[float, float]
    bigram_boost_scale: float
    shift_penalty: float
    shift_lead_range_ms: tuple[float, float]
    shift_lag_range_ms: tuple[float, float]
    row_reach_scale: float
    backspace_burst_factor: float
    min_same_finger_flight_ms: float
    hand_alt_factor: float
    p_burst_range: tuple[int, int]
    spillover_prob: float
    coarticulation_strength: float = 0.0
    same_hand_coarticulation: float = 0.0
    coarticulation_advance_ms: float = 0.0
    autorepeat_hold_prob: float = 0.65
    hesitation_prob: float = 0.03


PROFILES: dict[str, TypingProfile] = {
    "novice": TypingProfile(
        name="novice",
        label="Novice (~26 WPM)",
        description=(
            "Beginner or hunt-and-peck typist (~26 WPM): slow visual search, "
            "rare rollover, larger reach penalties."
        ),
        target_wpm=26.0,
        iki_multiplier=2.0,
        dwell_mean_ms=128.0,
        dwell_std_ms=28.0,
        dwell_floor_ms=40.0,
        sigma_e=0.30,
        rollover_prob=0.05,
        rollover_overlap_range=(5.0, 18.0),
        bigram_boost_scale=0.40,
        shift_penalty=1.34,
        shift_lead_range_ms=(85.0, 180.0),
        shift_lag_range_ms=(45.0, 110.0),
        row_reach_scale=1.50,
        backspace_burst_factor=0.55,
        min_same_finger_flight_ms=55.0,
        hand_alt_factor=1.06,
        p_burst_range=(4, 7),
        spillover_prob=0.22,
        coarticulation_strength=0.12,
        same_hand_coarticulation=0.0,
        coarticulation_advance_ms=46.0,
        autorepeat_hold_prob=0.25,
        hesitation_prob=0.040,
    ),
    "slow": TypingProfile(
        name="slow",
        label="Slow (~35 WPM)",
        description=(
            "Careful, unhurried typist (~35 WPM): steady cadence, light "
            "rollover, moderate reach overhead."
        ),
        target_wpm=35.0,
        iki_multiplier=1.5,
        dwell_mean_ms=122.0,
        dwell_std_ms=23.0,
        dwell_floor_ms=40.0,
        sigma_e=0.26,
        rollover_prob=0.15,
        rollover_overlap_range=(5.0, 24.0),
        bigram_boost_scale=0.70,
        shift_penalty=1.25,
        shift_lead_range_ms=(55.0, 125.0),
        shift_lag_range_ms=(30.0, 75.0),
        row_reach_scale=1.25,
        backspace_burst_factor=0.42,
        min_same_finger_flight_ms=40.0,
        hand_alt_factor=1.00,
        p_burst_range=(6, 10),
        spillover_prob=0.30,
        coarticulation_strength=0.18,
        same_hand_coarticulation=0.0,
        coarticulation_advance_ms=62.0,
        autorepeat_hold_prob=0.40,
        hesitation_prob=0.035,
    ),
    "average": TypingProfile(
        name="average",
        label="Average (~52 WPM)",
        description=(
            "Everyday adult typist (~52 WPM): balanced motor rhythm, ~116 ms "
            "dwells, moderate cross-hand rollover."
        ),
        target_wpm=52.0,
        iki_multiplier=1.0,
        dwell_mean_ms=116.0,
        dwell_std_ms=20.0,
        dwell_floor_ms=40.0,
        sigma_e=0.22,
        rollover_prob=0.30,
        rollover_overlap_range=(5.0, 30.0),
        bigram_boost_scale=1.00,
        shift_penalty=1.18,
        shift_lead_range_ms=(35.0, 85.0),
        shift_lag_range_ms=(18.0, 52.0),
        row_reach_scale=1.00,
        backspace_burst_factor=0.34,
        min_same_finger_flight_ms=28.0,
        hand_alt_factor=0.98,
        p_burst_range=(8, 13),
        spillover_prob=0.40,
        coarticulation_strength=0.21,
        same_hand_coarticulation=0.28,
        coarticulation_advance_ms=64.0,
        autorepeat_hold_prob=0.65,
        hesitation_prob=0.030,
    ),
    "fast": TypingProfile(
        name="fast",
        label="Fast (~74 WPM)",
        description=(
            "Proficient touch typist (~74 WPM): tight rhythm, clear hand "
            "alternation advantage, frequent rollover."
        ),
        target_wpm=74.0,
        iki_multiplier=0.7,
        dwell_mean_ms=106.0,
        dwell_std_ms=17.0,
        dwell_floor_ms=40.0,
        sigma_e=0.19,
        rollover_prob=0.50,
        rollover_overlap_range=(8.0, 42.0),
        bigram_boost_scale=1.15,
        shift_penalty=1.12,
        shift_lead_range_ms=(25.0, 62.0),
        shift_lag_range_ms=(14.0, 40.0),
        row_reach_scale=0.85,
        backspace_burst_factor=0.29,
        min_same_finger_flight_ms=20.0,
        hand_alt_factor=0.94,
        p_burst_range=(10, 16),
        spillover_prob=0.50,
        coarticulation_strength=0.23,
        same_hand_coarticulation=0.36,
        coarticulation_advance_ms=62.0,
        autorepeat_hold_prob=0.80,
        hesitation_prob=0.025,
    ),
    "expert": TypingProfile(
        name="expert",
        label="Expert (~100 WPM)",
        description=(
            "High-speed touch typist (~100 WPM): high rollover overlap, "
            "minimal reach penalty, rapid correction bursts."
        ),
        target_wpm=100.0,
        iki_multiplier=0.52,
        dwell_mean_ms=96.0,
        dwell_std_ms=15.0,
        dwell_floor_ms=40.0,
        sigma_e=0.16,
        rollover_prob=0.66,
        rollover_overlap_range=(12.0, 56.0),
        bigram_boost_scale=1.25,
        shift_penalty=1.08,
        shift_lead_range_ms=(18.0, 46.0),
        shift_lag_range_ms=(10.0, 32.0),
        row_reach_scale=0.70,
        backspace_burst_factor=0.26,
        min_same_finger_flight_ms=15.0,
        hand_alt_factor=0.90,
        p_burst_range=(12, 19),
        spillover_prob=0.58,
        coarticulation_strength=0.27,
        same_hand_coarticulation=0.28,
        coarticulation_advance_ms=62.0,
        autorepeat_hold_prob=0.90,
        hesitation_prob=0.020,
    ),
}

# Derived from PROFILES; preserves slow=1.5, average=1.0, fast=0.7.
PROFILE_MULTIPLIERS: dict[str, float] = {
    name: PROFILES[name].iki_multiplier for name in PROFILE_NAMES
}


def get_profile(name: str) -> TypingProfile:
    """Return the TypingProfile for `name`, or raise ValueError if unknown."""
    if not isinstance(name, str) or name not in PROFILES:
        raise ValueError(
            f"unknown profile {name!r}; expected one of {list(PROFILE_NAMES)}"
        )
    return PROFILES[name]


# Global scale factor applied to every inter-key interval so that
# profile="average" lands near TARGET_WPM_AVERAGE on ordinary English prose.
# Derived empirically with the default within-document dynamics enabled.
# See tests/test_timing_engine.py::test_average_profile_types_at_the_target_rate.
WPM_CALIBRATION = 1.735

# Per-profile prose-baseline normalization compensating for the net mean shift
# from profile-specific coarticulation, finger strategy, bigram_boost_scale,
# row_reach_scale, hand_alt_factor, and shift_penalty so each tier hits its
# target_wpm on English prose while preserving all biomechanical contrasts.
_PROFILE_WPM_NORM: dict[str, float] = {
    "novice": 1.01,
    "slow": 1.16,
    "average": 1.32,
    "fast": 1.42,
    "expert": 1.44,
}

# Preserved legacy rollover constants (average profile anchors).
ROLLOVER_PROBABILITY = 0.30
ROLLOVER_OVERLAP_RANGE = (5.0, 30.0)
_MAX_INERTIAL_OVERLAP_MS = 10.0
_COART_SOFT_FLOOR_MS = 42.0
_COART_ADVANCE_KNEE_MS = 78.0

# --- Within-document dynamics --------------------------------------------------

# Fatigue: motor intervals inflate with initial slope `fatigue_rate` per ten
# minutes of active typing, saturating smoothly at +5 * fatigue_rate over
# multi-hour sessions (tau = 50 min) rather than growing unboundedly.
FATIGUE_RATE = 0.03
MAX_FATIGUE_RATE = 10.0
MAX_WITHIN_DOC_MULTIPLIER = 100.0
_FATIGUE_SATURATION_MULT = 5.0
_FATIGUE_TAU_MS = 600_000.0 * _FATIGUE_SATURATION_MULT  # 50 minutes
_FATIGUE_RECOVERY_TAU_MS = 900_000.0  # 15 minutes exponential break recovery
_FATIGUE_NOISE_INFLATION = 0.30

# Warmup: the first keystrokes of a session run this fraction slow, decaying
# exponentially with time constant WARMUP_TAU_MS, so the effect is mostly gone
# within the first minute. 0 disables it.
WARMUP_STRENGTH = 0.10
WARMUP_TAU_MS = 25_000.0

# Burst-onset hand-repositioning warmup after pauses >= 1000 ms.
_BURST_ONSET_PAUSE_THRESHOLD_MS = 1000.0
_BURST_ONSET_FACTORS: tuple[float, ...] = (1.12, 1.05)

# Familiarity: a digraph already typed in this document runs faster on
# repetition, approaching this fraction asymptotically. The cache is
# document-level, so it persists across session gaps. 0 disables it.
FAMILIARITY_BOOST = 0.08

# --- Keyboard geometry -------------------------------------------------------

# 'b' belongs to the left index finger, and Tab sits on the left pinky column.
LEFT_HAND_KEYS = set("qwertasdfgbzxcv12345`~!@#$%\t")
RIGHT_HAND_KEYS = set("yuiophjklnm67890-=[]\\;',./^&*()_+{}|:\"<>?")

# Finger numbering: 1-4 left (1 = pinky, 2 = ring, 3 = middle, 4 = index),
# 7-10 right (7 = index, 8 = middle, 9 = ring, 10 = pinky), 11 = thumb.
# Both index columns share a single finger ID per hand so cross-column
# index-finger digraphs (e.g. 'rt', 'tr', 'un', 'nu', 'fb') are classified as
# same-finger rather than different-finger.
FINGER_MAP = {
    'q': 1, 'a': 1, 'z': 1, '1': 1, '`': 1, '\t': 1,
    'w': 2, 's': 2, 'x': 2, '2': 2,
    'e': 3, 'd': 3, 'c': 3, '3': 3,
    'r': 4, 'f': 4, 'v': 4, '4': 4,
    't': 4, 'g': 4, 'b': 4, '5': 4,
    'y': 7, 'h': 7, 'n': 7, '6': 7,
    'u': 7, 'j': 7, 'm': 7, '7': 7,
    'i': 8, 'k': 8, ',': 8, '8': 8,
    'o': 9, 'l': 9, '.': 9, '9': 9,
    'p': 10, ';': 10, '/': 10, '0': 10, '-': 10, '=': 10,
    '[': 10, ']': 10, '\\': 10, "'": 10,
    ' ': 11,
}

# Skill-authentic finger-strategy coarsenings (Feit et al., CHI 2016).
# Every reduced map is a strict coarsening of canonical 10-finger FINGER_MAP,
# so same-finger physical clearance on the persona's strategy strictly implies
# zero same-finger overlap under 10-finger touch typing as well.
_FINGER_STRATEGY_MAPS: dict[str, dict[int, int]] = {
    "2-finger": {1: 4, 2: 4, 3: 4, 4: 4, 7: 7, 8: 7, 9: 7, 10: 7, 11: 11},
    "4-finger": {1: 3, 2: 3, 3: 3, 4: 4, 7: 7, 8: 8, 9: 8, 10: 8, 11: 11},
    "6-finger": {1: 2, 2: 2, 3: 3, 4: 4, 7: 7, 8: 8, 9: 8, 10: 8, 11: 11},
    "8-finger": {1: 2, 2: 2, 3: 3, 4: 4, 7: 7, 8: 8, 9: 9, 10: 9, 11: 11},
    "10-finger": {1: 1, 2: 2, 3: 3, 4: 4, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11},
}

# Approximate English character frequencies used to mean-center per-writer
# biometric dwell and hand-dominance biases so profile dwell/WPM anchors hold.
_ENGLISH_KEY_FREQS: dict[str, float] = {
    ' ': 0.175, 'e': 0.105, 't': 0.075, 'a': 0.068, 'o': 0.062, 'i': 0.058,
    'n': 0.056, 's': 0.052, 'h': 0.050, 'r': 0.049, 'd': 0.035, 'l': 0.033,
    'c': 0.023, 'u': 0.023, 'm': 0.020, 'w': 0.019, 'f': 0.018, 'g': 0.017,
    'y': 0.016, 'p': 0.016, 'b': 0.012, 'v': 0.008, 'k': 0.006, 'j': 0.001,
    'x': 0.001, 'q': 0.001, 'z': 0.001, '.': 0.008, ',': 0.008,
}

# Characters that require Shift, mapped to the unshifted key in the same
# position. Typing these costs an extra pinky press on the opposite hand.
SHIFTED_CHARS = {
    '!': '1', '@': '2', '#': '3', '$': '4', '%': '5',
    '^': '6', '&': '7', '*': '8', '(': '9', ')': '0',
    '_': '-', '+': '=', '{': '[', '}': ']', '|': '\\',
    ':': ';', '"': "'", '<': ',', '>': '.', '?': '/', '~': '`',
}

# Cost of acquiring Shift, as a multiplier on the inter-key interval (average).
SHIFT_PENALTY = 1.18
_SHIFT_HOLD_FACTOR = 1.04
_SHIFT_RELEASE_FACTOR = 1.05

# Tab is left-pinky; Enter and Backspace are right-pinky reaches.
TAB_FINGER = 1
ENTER_FINGER = 10
BACKSPACE_FINGER = 10

# Backspace is represented in the keystroke stream by this character.
BACKSPACE = "\b"

# Physical QWERTY (row, col) coordinates for base keys.
# Row 0 = number row, 1 = top alpha, 2 = home row, 3 = bottom alpha, 4 = space.
KEY_POSITIONS: dict[str, tuple[int, int]] = {
    '`': (0, 0), '1': (0, 1), '2': (0, 2), '3': (0, 3), '4': (0, 4),
    '5': (0, 5), '6': (0, 6), '7': (0, 7), '8': (0, 8), '9': (0, 9),
    '0': (0, 10), '-': (0, 11), '=': (0, 12), BACKSPACE: (0, 13),
    '\t': (1, 0), 'q': (1, 1), 'w': (1, 2), 'e': (1, 3), 'r': (1, 4),
    't': (1, 5), 'y': (1, 6), 'u': (1, 7), 'i': (1, 8), 'o': (1, 9),
    'p': (1, 10), '[': (1, 11), ']': (1, 12), '\\': (1, 13),
    'a': (2, 1), 's': (2, 2), 'd': (2, 3), 'f': (2, 4), 'g': (2, 5),
    'h': (2, 6), 'j': (2, 7), 'k': (2, 8), 'l': (2, 9), ';': (2, 10),
    "'": (2, 11), '\n': (2, 12), '\r': (2, 12),
    'z': (3, 1), 'x': (3, 2), 'c': (3, 3), 'v': (3, 4), 'b': (3, 5),
    'n': (3, 6), 'm': (3, 7), ',': (3, 8), '.': (3, 9), '/': (3, 10),
    ' ': (4, 5),
}

# Biomechanical multipliers applied inside _effective_base.
_SAME_KEY_REPEAT_FACTOR = 0.76
_INWARD_ROLL_FACTOR = 0.94
_OUTWARD_ROLL_FACTOR = 1.06
_WORD_TO_SPACE_FACTOR = 0.94
_SPACE_TO_WORD_FACTOR = 1.24
_DOUBLE_SPACE_FACTOR = 0.90

# Key-class dwell multipliers, centered near 1.0 across ordinary English prose.
_DWELL_CLASS_MULTIPLIERS: dict[str, float] = {
    "home_row": 0.96,
    "top_bottom": 1.02,
    "pinky": 1.08,
    "number_sym": 1.10,
    "space": 1.07,
    "backspace": 1.06,
    "enter": 1.15,
}
_HOME_ROW_CENTER_KEYS = frozenset("sdfghjkl")
_PINKY_FINGERS = frozenset({1, 10})
_RING_FINGERS = frozenset({2, 9})

# Two-pole dwell AR(1) (fast motor autocorrelation + slow drift) and pace coupling.
_DWELL_AR_PHI = 0.55
_DWELL_AR_PHI_SLOW = 0.985
_DWELL_AR_SLOW_WEIGHT = 0.20
_DWELL_AR_SIGMA = 0.11
_DWELL_PACE_COUPLING = 0.30

# Backspace burst and authentic OS typematic auto-repeat timing parameters.
_BACKSPACE_BURST_DWELL_FACTOR = 0.68
_BACKSPACE_AUTOREPEAT_MIN_RUN = 7
_OS_REPEAT_DELAY_RANGE_MS = (300.0, 480.0)
_OS_REPEAT_PERIOD_RANGE_MS = (43.5, 48.5)
_OS_REPEAT_MIN_TICK_MS = 42.2

# Post-error slowing and error-kinematics multipliers (Logan & Crump, 2010).
_SPILLOVER_PES_FACTORS: tuple[float, ...] = (1.18, 1.10, 1.04)
_CORRECTION_PES_FACTORS: tuple[float, ...] = (1.18, 1.10, 1.04)
_RAPID_SLIP_TAG_KEYWORDS: tuple[str, ...] = (
    "exchange", "insertion", "space_swap", "stutter", "transposition",
)
_GLANCING_DWELL_TAG_KEYWORDS: tuple[str, ...] = ("insertion", "stutter")


def _validate_real_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    return float(value)


def validate_seed(seed: Optional[int]) -> Optional[int]:
    """Validate an optional RNG seed (None or non-negative integer, not bool)."""
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    return seed


def _base_key_of(char: str) -> str:
    """Map a character to the physical key used to type it."""
    mapped = _BASE_KEY_MAP.get(char)
    if mapped is not None:
        return mapped
    return char.lower()


def finger_of(char: str) -> int:
    """Return the canonical 10-finger ID (1-4 left, 7-10 right, 11 thumb, 0 unmapped)."""
    return _CANON_FINGER_MAP.get(char, 0)


# Precomputed O(1) ASCII character lookup tables eliminating redundant per-key
# helper calls on the hot path.
_NEEDS_SHIFT_SET: frozenset[str] = frozenset(SHIFTED_CHARS) | frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
)
_BASE_KEY_MAP: dict[str, str] = {
    chr(code): (SHIFTED_CHARS[chr(code)] if chr(code) in SHIFTED_CHARS else chr(code).lower())
    for code in range(128)
}
_PHYS_CHAR_MAP: dict[str, str] = {
    chr(code): (
        chr(code).lower()
        if "A" <= chr(code) <= "Z"
        else SHIFTED_CHARS.get(chr(code), chr(code))
    )
    for code in range(128)
}


def _compute_hand_for_key(key: str) -> str:
    if key == ' ':
        return "thumb"
    if key == '\t':
        return "left"
    if key in ('\n', '\r', BACKSPACE):
        return "right"
    if key in LEFT_HAND_KEYS:
        return "left"
    if key in RIGHT_HAND_KEYS:
        return "right"
    return "unknown"


def _compute_canon_finger_for_key(key: str) -> int:
    if key == '\t':
        return TAB_FINGER
    if key in ('\n', '\r'):
        return ENTER_FINGER
    if key == BACKSPACE:
        return BACKSPACE_FINGER
    return FINGER_MAP.get(key, 0)


_HAND_MAP: dict[str, str] = {
    ch: _compute_hand_for_key(base_k) for ch, base_k in _BASE_KEY_MAP.items()
}
_CANON_FINGER_MAP: dict[str, int] = {
    ch: _compute_canon_finger_for_key(base_k) for ch, base_k in _BASE_KEY_MAP.items()
}
_STRATEGY_CHAR_FINGER_MAPS: dict[str, dict[str, int]] = {
    strat_name: {
        ch: (coarsen.get(cf, cf) if cf != 0 else 0)
        for ch, cf in _CANON_FINGER_MAP.items()
    }
    for strat_name, coarsen in _FINGER_STRATEGY_MAPS.items()
}


def _compute_row_reach_base(key: str) -> float:
    pos = KEY_POSITIONS.get(key)
    if pos is None:
        return 0.0
    row, col = pos
    if row == 2:
        if col >= 12:
            return 0.10
        if col in (5, 6):
            return 0.02
        return 0.0
    if row == 1:
        return 0.12 if (col == 0 or col >= 11) else 0.03
    if row == 3:
        return 0.06
    if row == 0:
        return 0.16 if key == BACKSPACE else 0.18
    return 0.0


_ROW_REACH_BASE_MAP: dict[str, float] = {
    k: _compute_row_reach_base(k) for k in KEY_POSITIONS
}


def _compute_dwell_class_for_char(ch: str) -> float:
    key = _BASE_KEY_MAP[ch]
    if key == ' ':
        return _DWELL_CLASS_MULTIPLIERS["space"]
    if key in ('\n', '\r'):
        return _DWELL_CLASS_MULTIPLIERS["enter"]
    if key == BACKSPACE:
        return _DWELL_CLASS_MULTIPLIERS["top_bottom"]
    pos = KEY_POSITIONS.get(key)
    if pos is None:
        return _DWELL_CLASS_MULTIPLIERS["top_bottom"]
    if pos[0] == 0 or ch in SHIFTED_CHARS:
        return _DWELL_CLASS_MULTIPLIERS["number_sym"]
    cf = _CANON_FINGER_MAP[ch]
    if cf in _PINKY_FINGERS:
        return _DWELL_CLASS_MULTIPLIERS["pinky"]
    if key in _HOME_ROW_CENTER_KEYS:
        return _DWELL_CLASS_MULTIPLIERS["home_row"]
    return _DWELL_CLASS_MULTIPLIERS["top_bottom"]


_DWELL_CLASS_MAP: dict[str, float] = {
    chr(code): _compute_dwell_class_for_char(chr(code)) for code in range(128)
}
_DWELL_TOP_BOTTOM_DEFAULT = _DWELL_CLASS_MULTIPLIERS["top_bottom"]


def _splitmix64(x: int) -> int:
    """Deterministic 64-bit integer mixer (independent of PYTHONHASHSEED)."""
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def _build_lrtc_poles(
    target_phi: float,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Build 4 log-spaced AR(1) poles with power-law weights and exact sum(w_k*phi_k)==target_phi."""
    taus = _LRTC_BASE_TAUS
    raw_w = [tau ** (2.0 * _LRTC_ALPHA_TARGET - 2.0) for tau in taus]
    sum_w = math.fsum(raw_w)
    weights = tuple(w / sum_w for w in raw_w)

    phi_base = [math.exp(-1.0 / tau) for tau in taus]
    phi_natural = math.fsum(w * p for w, p in zip(weights, phi_base, strict=True))
    tau_max = taus[-1]
    phi_anchor_max = math.exp(-1.0 / tau_max)

    if phi_natural <= target_phi < phi_anchor_max:
        # Anchor the slowest pole at tau_max = 220 keystrokes and compress the
        # faster log-scales smoothly so sum(w_k * phi_k) == target_phi without
        # inflating finite-sample bias on medium-length texts.
        lo, hi = 1e-4, 1.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            phis_mid = [
                math.exp(-1.0 / (tau_max * ((tau / tau_max) ** mid)))
                for tau in taus
            ]
            val = math.fsum(w * p for w, p in zip(weights, phis_mid, strict=True))
            if val > target_phi:
                lo = mid
            else:
                hi = mid
        c = 0.5 * (lo + hi)
        phis = tuple(
            math.exp(-1.0 / (tau_max * ((tau / tau_max) ** c)))
            for tau in taus
        )
        return phis, weights

    # Uniform time-scaling covers the remaining (0, phi_natural) and [phi_anchor_max, 1).
    lo, hi = 1e-6, 1e6
    for _ in range(96):
        mid = 0.5 * (lo + hi)
        phis_mid = [math.exp(-1.0 / (mid * tau)) for tau in taus]
        val = math.fsum(w * p for w, p in zip(weights, phis_mid, strict=True))
        if val < target_phi:
            lo = mid
        else:
            hi = mid
    scale = 0.5 * (lo + hi)
    phis = tuple(math.exp(-1.0 / (scale * tau)) for tau in taus)
    return phis, weights


def _scan_char_word_spans(
    chars: Sequence[str],
) -> list[tuple[Optional[str], Optional[int]]]:
    """Compute `(word_context, word_pos)` for each character in a flat stream."""
    n = len(chars)
    spans: list[tuple[Optional[str], Optional[int]]] = [(None, None)] * n
    i = 0
    while i < n:
        ch = chars[i]
        if ch == BACKSPACE or ch.isspace():
            i += 1
            continue
        start = i
        while i < n and chars[i] != BACKSPACE and not chars[i].isspace():
            i += 1
        word = "".join(chars[start:i])
        for pos in range(i - start):
            spans[start + pos] = (word, pos)
    return spans


@dataclass(slots=True)
class KeyTiming:
    """Timing for one key action. All values in milliseconds.

    iki_ms is the interval from the *previous keydown* to this keydown.
    dwell_ms is how long this key is held. The caller derives absolute
    timestamps and the keyup-to-keydown "flight" from these two.

    prev_overlap_ms is non-zero when this keystroke rolls over the previous one:
    the previous key stays down this many milliseconds past *this* key's
    keydown.

    shift_lead_ms is how early Shift goes down before a shifted character when
    acquiring Shift (0.0 when unshifted or continuing a held Shift run).
    shift_lag_ms is how long Shift remains held past a shifted character's
    keyup if released after that character (0.0 when unshifted).
    """

    iki_ms: float
    dwell_ms: float
    prev_overlap_ms: float = 0.0
    shift_lead_ms: float = 0.0
    shift_lag_ms: float = 0.0

    @property
    def rollover(self) -> bool:
        return self.prev_overlap_ms > 0.0


class TimingEngine:
    """Stateful generator of keystroke intervals.

    Each instance owns its own random number generators, so two engines with
    the same seed produce identical streams regardless of what else in the
    process has consumed randomness.
    """

    def __init__(
        self,
        profile: str = "average",
        seed: Optional[int] = None,
        target_autocorrelation: float = DEFAULT_TARGET_AUTOCORRELATION,
        phi: float = AR1_PHI,
        fatigue_rate: float = FATIGUE_RATE,
        warmup_strength: float = WARMUP_STRENGTH,
        familiarity_boost: float = FAMILIARITY_BOOST,
    ):
        spec = get_profile(profile)
        seed = validate_seed(seed)
        phi = _validate_real_number(phi, "phi")
        if not 0.0 < phi < 1.0:
            raise ValueError(f"phi must be in (0, 1), got {phi}")
        target_autocorrelation = _validate_real_number(
            target_autocorrelation, "target_autocorrelation"
        )
        if not 0.0 <= target_autocorrelation < phi:
            raise ValueError(
                f"target_autocorrelation must be in [0, phi); got "
                f"{target_autocorrelation} with phi={phi}. The emitted "
                f"autocorrelation cannot reach the latent persistence."
            )
        fatigue_rate = _validate_real_number(fatigue_rate, "fatigue_rate")
        if not 0.0 <= fatigue_rate <= MAX_FATIGUE_RATE:
            raise ValueError(
                f"fatigue_rate must be finite and in [0, {MAX_FATIGUE_RATE}], "
                f"got {fatigue_rate}"
            )
        warmup_strength = _validate_real_number(warmup_strength, "warmup_strength")
        if not 0.0 <= warmup_strength < 1.0:
            raise ValueError(
                f"warmup_strength must be in [0, 1), got {warmup_strength}"
            )
        familiarity_boost = _validate_real_number(
            familiarity_boost, "familiarity_boost"
        )
        if not 0.0 <= familiarity_boost < 1.0:
            raise ValueError(
                f"familiarity_boost must be in [0, 1), got {familiarity_boost}"
            )

        self.profile = spec.name
        self.profile_spec = spec
        self.multiplier = spec.iki_multiplier
        self.phi = phi
        self.target_autocorrelation = target_autocorrelation
        self.fatigue_rate = fatigue_rate
        self.warmup_strength = warmup_strength
        self.familiarity_boost = familiarity_boost

        # Per-instance isolated RNGs: stream RNG + biometric persona sub-RNG.
        root_seq = (
            np.random.SeedSequence(seed)
            if seed is not None
            else np.random.SeedSequence()
        )
        main_seq, persona_seq = root_seq.spawn(2)
        self._rng = np.random.Generator(np.random.PCG64(main_seq))
        persona_rng = np.random.Generator(np.random.PCG64(persona_seq))
        self._persona_seed = int(persona_rng.integers(0, 2**32))

        # Per-engine OS typematic auto-repeat parameters (authentic delay + cadence).
        self._os_repeat_delay_ms = float(
            persona_rng.uniform(*_OS_REPEAT_DELAY_RANGE_MS)
        )
        self._os_repeat_period_ms = float(
            persona_rng.uniform(*_OS_REPEAT_PERIOD_RANGE_MS)
        )

        # Skill-authentic finger strategy (Feit et al., CHI 2016).
        if spec.name == "novice":
            self.finger_strategy = (
                "2-finger" if persona_rng.random() < 0.50 else "4-finger"
            )
        elif spec.name == "slow":
            self.finger_strategy = "6-finger"
        elif spec.name == "average":
            self.finger_strategy = (
                "8-finger" if persona_rng.random() < 0.50 else "10-finger"
            )
        else:
            self.finger_strategy = "10-finger"
        self._finger_coarsen = _FINGER_STRATEGY_MAPS[self.finger_strategy]
        self._finger_map = _STRATEGY_CHAR_FINGER_MAPS[self.finger_strategy]
        self._std_normal = self._rng.standard_normal
        self._last_w_par = 0.0
        self._last_word_ctx: Optional[str] = None
        self._last_word_info: Optional[
            tuple[str, int, str, frozenset[int], frozenset[int], float, bool]
        ] = None

        # Per-writer biometric persona: hand dominance, finger/key dwell biases,
        # and deterministic digraph idiosyncrasies.
        self._dominant_hand = (
            "right" if persona_rng.random() < 0.88 else "left"
        )
        speed_asym = float(persona_rng.uniform(0.03, 0.05))
        dwell_asym = float(persona_rng.uniform(0.02, 0.04))
        # English left/right keystrokes are ~56%/44%; normalize mean speed to 1.0.
        if self._dominant_hand == "right":
            raw_left_spd = 1.0 + speed_asym
            raw_right_spd = 1.0 - speed_asym
            hand_dwell_off = {"left": dwell_asym, "right": -dwell_asym}
        else:
            raw_left_spd = 1.0 - speed_asym
            raw_right_spd = 1.0 + speed_asym
            hand_dwell_off = {"left": -dwell_asym, "right": dwell_asym}
        mean_spd = 0.56 * raw_left_spd + 0.44 * raw_right_spd
        self._hand_speed_mult: dict[str, float] = {
            "left": raw_left_spd / mean_spd,
            "right": raw_right_spd / mean_spd,
            "thumb": 1.0,
            "unknown": 1.0,
        }

        finger_dwell_off = {
            f: float(persona_rng.normal(0.0, 0.055))
            for f in (1, 2, 3, 4, 7, 8, 9, 10, 11)
        }
        raw_key_dwell: dict[str, float] = {}
        for key in KEY_POSITIONS:
            canon_f = finger_of(key)
            hand = self._hand(key)
            h_off = hand_dwell_off.get(hand, 0.0)
            f_off = finger_dwell_off.get(canon_f, 0.0)
            k_off = float(persona_rng.normal(0.0, 0.070))
            raw_key_dwell[key] = math.exp(h_off + f_off + k_off)

        # Frequency-weighted mean-centering so profile dwell_mean_ms stays anchored.
        freq_sum = math.fsum(_ENGLISH_KEY_FREQS.values())
        weighted_mean = (
            math.fsum(
                freq * raw_key_dwell.get(k, 1.0)
                for k, freq in _ENGLISH_KEY_FREQS.items()
            )
            / freq_sum
        )
        clamped = {
            k: max(0.80, min(1.24, v / weighted_mean))
            for k, v in raw_key_dwell.items()
        }
        weighted_mean2 = (
            math.fsum(
                freq * clamped.get(k, 1.0)
                for k, freq in _ENGLISH_KEY_FREQS.items()
            )
            / freq_sum
        )
        self._key_dwell_bias: dict[str, float] = {
            k: max(0.80, min(1.24, v / weighted_mean2))
            for k, v in clamped.items()
        }
        self._digraph_bias_cache: dict[str, float] = {}

        # Finite-moment motor noise: Gaussian log-noise + smooth rare within-word
        # micro-hesitation mixture (all moments strictly finite across profiles).
        self._sigma_e = spec.sigma_e
        self._sigma_norm = 1.12 * spec.sigma_e
        self._hesitation_prob = spec.hesitation_prob
        self._hesitation_mu = 0.44 + 0.55 * spec.sigma_e
        self._hesitation_sigma = 0.14
        self._var_e = (
            self._sigma_norm * self._sigma_norm
            + self._hesitation_prob * (self._hesitation_sigma ** 2)
            + self._hesitation_prob
            * (1.0 - self._hesitation_prob)
            * (self._hesitation_mu ** 2)
        )
        self._mu_e = self._noise_cumulant(1.0)
        self._mu_e_burst = self._noise_cumulant(0.45)

        # 4-pole log-spaced 1/f^alpha pink-noise LRTC cascade with exact
        # lag-1 persistence sum(w_k * phi_k) == phi.
        self._pole_phis, self._pole_weights = _build_lrtc_poles(phi)
        self._pole_sigmas: list[float] = [0.0, 0.0, 0.0, 0.0]
        self._pole_innovs: list[float] = [0.0, 0.0, 0.0, 0.0]
        self._a_poles: list[float] = [0.0, 0.0, 0.0, 0.0]

        # Shifted-Gamma dwell parameters matched to (dwell_mean_ms, dwell_std_ms).
        self._dwell_floor = spec.dwell_floor_ms
        dwell_excess = spec.dwell_mean_ms - spec.dwell_floor_ms
        self._dwell_gamma_k = (dwell_excess / spec.dwell_std_ms) ** 2
        self._dwell_gamma_theta = (spec.dwell_std_ms ** 2) / dwell_excess
        self._dwell_cap = spec.dwell_mean_ms + 4.2 * spec.dwell_std_ms

        # Two-pole dwell AR(1): fast motor coupling + slow drift pole (phi=0.985).
        dwell_fast_sd = _DWELL_AR_SIGMA * math.sqrt(1.0 - _DWELL_AR_SLOW_WEIGHT)
        dwell_slow_sd = _DWELL_AR_SIGMA * math.sqrt(_DWELL_AR_SLOW_WEIGHT)
        self._dwell_ar_fast = 0.0
        self._dwell_ar_slow = 0.0
        self._dwell_ar_fast_innov = dwell_fast_sd * math.sqrt(
            1.0 - _DWELL_AR_PHI * _DWELL_AR_PHI
        )
        self._dwell_ar_slow_innov = dwell_slow_sd * math.sqrt(
            1.0 - _DWELL_AR_PHI_SLOW * _DWELL_AR_PHI_SLOW
        )

        self.var_a = 0.0
        self.sigma_a = 0.0
        self._calibrated = False
        self._steps_taken = 0
        self._solve_latent_variance(
            VAR_LOG_BASE_TYPICAL, RHO_LOG_BASE_TYPICAL, redraw_state=True
        )

        self.prev_key: Optional[str] = None
        self._prev_prev_key: Optional[str] = None
        self._prev_dwell: Optional[float] = None
        self._prev_shifted = False
        self._prev_was_backspace = False
        self._backspace_run_count = 0
        self._bs_run_held = False
        self._bs_brake_tail = 0
        self._prev_finger = 0
        self._prev_key_id: Optional[tuple[str, str]] = None
        self._finger_release_ms: dict[int, float] = {}
        self._finger_key: dict[int, str] = {}
        self._key_release_ms: dict[tuple[str, str], float] = {}

        # Post-error slowing & burst-onset warmup state.
        self._error_spillover_step = 0
        self._correction_char_index = 0
        self._burst_onset_step = 0

        self._active_ms = 0.0
        self._fatigue_ms = 0.0
        self._digraph_counts: dict[str, int] = {}
        self._word_counts: dict[str, int] = {}

    @property
    def _a(self) -> float:
        """Current combined 4-pole LRTC latent speed state."""
        return math.fsum(self._a_poles)

    @property
    def _dwell_ar(self) -> float:
        """Current combined two-pole dwell AR(1) state."""
        return self._dwell_ar_fast + self._dwell_ar_slow

    def _noise_cumulant(
        self, scale: float, sigma_norm: Optional[float] = None
    ) -> float:
        """Exact log E[exp(scale * e)] for centered Gaussian + micro-hesitation noise."""
        sn = self._sigma_norm if sigma_norm is None else sigma_norm
        p = self._hesitation_prob
        mh = self._hesitation_mu
        sh = self._hesitation_sigma
        mix_mgf = (1.0 - p) + p * math.exp(
            scale * mh + 0.5 * (scale * sh) * (scale * sh)
        )
        return 0.5 * (scale * sn) * (scale * sn) + math.log(mix_mgf) - scale * p * mh

    def _digraph_persona_bias(self, digraph: str) -> float:
        """Deterministic per-writer idiosyncratic digraph multiplier in [0.88, 1.12]."""
        cached = self._digraph_bias_cache.get(digraph)
        if cached is not None:
            return cached
        acc = self._persona_seed ^ 0x517CC1B727220A95
        for ch in digraph:
            acc = _splitmix64(acc ^ ord(ch))
        h1 = _splitmix64(acc)
        h2 = _splitmix64(h1)
        u1 = (h1 >> 11) * (1.0 / (1 << 53))
        u2 = (h2 >> 11) * (1.0 / (1 << 53))
        # Triangular distribution in [-0.12, +0.12], mean 0.0, std ~0.049.
        mult = 1.0 + 0.12 * (u1 + u2 - 1.0)
        self._digraph_bias_cache[digraph] = mult
        return mult

    def _solve_latent_variance(
        self,
        var_base: float,
        rho_base: float,
        *,
        redraw_state: bool = False,
    ) -> None:
        """Solve the 4-pole LRTC cascade variance for target_autocorrelation."""
        prev_sigma_a = self.sigma_a
        rho = self.target_autocorrelation
        numerator = rho * (self._var_e + var_base) - rho_base * var_base
        # As rho approaches phi the unconstrained solution diverges. The
        # -var_a / 2 drift correction would then drive nearly all intervals
        # onto their physical floors, destroying both speed and correlation.
        self.var_a = min(
            _MAX_LATENT_VARIANCE, max(0.0, numerator / (self.phi - rho))
        )
        self.sigma_a = math.sqrt(self.var_a)

        for k in range(4):
            sig_k = math.sqrt(self._pole_weights[k] * self.var_a)
            phi_k = self._pole_phis[k]
            self._pole_sigmas[k] = sig_k
            self._pole_innovs[k] = sig_k * math.sqrt(max(0.0, 1.0 - phi_k * phi_k))

        if self.sigma_a <= 0.0:
            self._a_poles = [0.0, 0.0, 0.0, 0.0]
        elif redraw_state or prev_sigma_a <= 0.0:
            self._a_poles = [
                float(self._rng.normal(0.0, sig_k)) for sig_k in self._pole_sigmas
            ]
        elif self._steps_taken == 0 and not self._calibrated:
            if self.sigma_a != prev_sigma_a:
                scale = self.sigma_a / prev_sigma_a
                self._a_poles = [st * scale for st in self._a_poles]

    def calibrate(
        self,
        chars: Sequence[str],
        *,
        with_word_context: bool = False,
    ) -> None:
        """Re-solve the latent variance against the text about to be typed.

        Uses O(1)-memory streaming accumulators for variance and lag-1
        autocorrelation, and does not mutate _a mid-stream when already
        calibrated. Does nothing for a sequence too short to estimate from.
        """
        n = 0
        x0 = 0.0
        sum_d = 0.0
        sum_d2 = 0.0
        sum_prod = 0.0
        prev_d = 0.0
        min_x = math.inf
        max_x = -math.inf

        prev: Optional[str] = None
        prev_prev: Optional[str] = None
        prev_shifted = False
        counts: Optional[dict[str, int]] = (
            {} if self.familiarity_boost > 0.0 else None
        )
        word_spans = _scan_char_word_spans(chars) if with_word_context else None
        word_counts: Optional[dict[str, int]] = {} if with_word_context else None

        for idx, char in enumerate(chars):
            if char == BACKSPACE:
                if prev is not None:
                    x = math.log(BASE_DELAY_SAME_HAND_DIFF_FINGER)
                    if n == 0:
                        x0 = x
                        d = 0.0
                        min_x = x
                        max_x = x
                    else:
                        d = x - x0
                        if x < min_x:
                            min_x = x
                        if x > max_x:
                            max_x = x
                        sum_prod += prev_d * d
                    sum_d += d
                    sum_d2 += d * d
                    prev_d = d
                    n += 1
                prev_prev = None
                prev = None
                prev_shifted = False
                continue

            word_ctx: Optional[str] = None
            word_pos: Optional[int] = None
            if word_spans is not None:
                word_ctx, word_pos = word_spans[idx]

            if prev is not None:
                x = math.log(
                    self._effective_base(
                        prev,
                        char,
                        counts,
                        prev_prev_char=prev_prev,
                        prev_shifted=prev_shifted,
                        word_context=word_ctx,
                        word_pos=word_pos,
                        word_counts=word_counts,
                    )
                )
                if n == 0:
                    x0 = x
                    d = 0.0
                    min_x = x
                    max_x = x
                else:
                    d = x - x0
                    if x < min_x:
                        min_x = x
                    if x > max_x:
                        max_x = x
                    sum_prod += prev_d * d
                sum_d += d
                sum_d2 += d * d
                prev_d = d
                n += 1

                if counts is not None:
                    pk = _BASE_KEY_MAP.get(prev)
                    ck = _BASE_KEY_MAP.get(char)
                    digraph = (pk if pk is not None else prev.lower()) + (
                        ck if ck is not None else char.lower()
                    )
                    counts[digraph] = counts.get(digraph, 0) + 1

            if word_counts is not None and word_ctx is not None and word_pos == 0:
                core, _start, low, _mb, _sb, _sc, _isf = self._get_word_info(word_ctx)
                if core:
                    word_counts[low] = word_counts.get(low, 0) + 1

            prev_prev = prev
            prev = char
            prev_shifted = char in _NEEDS_SHIFT_SET

        if n < MIN_CALIBRATION_DIGRAPHS:
            return

        if min_x == max_x:
            # Constant base-delay sequence has zero variance and autocorrelation.
            self._solve_latent_variance(0.0, 0.0, redraw_state=False)
            self._calibrated = True
            return

        mean_d = sum_d / n
        ss = sum_d2 - n * mean_d * mean_d
        if ss <= 0.0:
            self._solve_latent_variance(0.0, 0.0, redraw_state=False)
            self._calibrated = True
            return

        var_base = ss / n
        cov_num = sum_prod - mean_d * (2.0 * sum_d - prev_d) + (n - 1) * mean_d * mean_d
        rho_base = max(-1.0, min(1.0, cov_num / ss))

        self._solve_latent_variance(var_base, rho_base, redraw_state=False)
        self._calibrated = True

    # -- keyboard helpers ----------------------------------------------------

    def _get_word_info(
        self, word_context: str
    ) -> tuple[str, int, str, frozenset[int], frozenset[int], float, bool]:
        """O(1) identity-cached word analysis for consecutive chars in the same word."""
        if word_context is self._last_word_ctx and self._last_word_info is not None:
            return self._last_word_info
        info = _analyze_word(word_context)
        self._last_word_ctx = word_context
        self._last_word_info = info
        return info

    @staticmethod
    def _base_key(char: str) -> str:
        """Map a character to the physical key used to type it."""
        mapped = _BASE_KEY_MAP.get(char)
        if mapped is not None:
            return mapped
        return char.lower()

    @staticmethod
    def _needs_shift(char: str) -> bool:
        return char in _NEEDS_SHIFT_SET

    def _hand(self, char: str) -> str:
        return _HAND_MAP.get(char, "unknown")

    def finger_of(self, char: str) -> int:
        """Return the persona's finger ID for `char` (1-4 left, 7-10 right, 11 thumb, 0 unknown)."""
        return self._finger_map.get(char, 0)

    def _finger(self, char: str) -> int:
        return self._finger_map.get(char, 0)

    def _base_delay(self, prev_char: str, char: str) -> float:
        """Salthouse (1986) digraph classification (exact 4 baseline constants)."""
        p_hand = _HAND_MAP.get(prev_char, "unknown")
        c_hand = _HAND_MAP.get(char, "unknown")

        if p_hand == "thumb" or c_hand == "thumb":
            return BASE_DELAY_SPACE

        if p_hand == "unknown" or c_hand == "unknown":
            return BASE_DELAY_SAME_HAND_DIFF_FINGER

        if p_hand != c_hand:
            return BASE_DELAY_ALTERNATE_HAND

        fmap = self._finger_map
        p_finger = fmap.get(prev_char, 0)
        c_finger = fmap.get(char, 0)
        if p_finger == c_finger and p_finger != 0:
            return BASE_DELAY_SAME_FINGER

        return BASE_DELAY_SAME_HAND_DIFF_FINGER

    def _coarticulation_weight_resolved(
        self,
        p_key: str,
        c_key: str,
        p_hand: str,
        c_hand: str,
        p_finger: int,
        c_finger: int,
        digraph: str,
    ) -> float:
        """Co-articulation weight using pre-resolved keys, hands, and fingers."""
        if (
            p_key == c_key
            or p_key == BACKSPACE
            or c_key == BACKSPACE
            or p_hand == "unknown"
            or c_hand == "unknown"
            or p_finger == 0
            or c_finger == 0
            or p_finger == c_finger
        ):
            return 0.0

        spec = self.profile_spec
        if p_hand == "thumb" or c_hand == "thumb":
            weight = 0.88 if c_hand == "thumb" else 0.42
        elif p_hand != c_hand:
            weight = 1.00
        else:
            sh = spec.same_hand_coarticulation
            if sh <= 0.0:
                return 0.0
            inward = (
                (p_hand == "left" and c_finger > p_finger)
                or (p_hand == "right" and c_finger < p_finger)
            )
            weight = (0.78 if inward else 0.42) * sh
            if inward:
                if digraph in BIGRAM_TIER_1:
                    weight = min(1.0, weight + 0.40)
                elif digraph in BIGRAM_TIER_2:
                    weight = min(1.0, weight + 0.22)

        if digraph in BIGRAM_TIER_1 or digraph in BIGRAM_TIER_2:
            weight = min(1.08, weight * 1.08)
        return weight

    def _coarticulation_weight(self, prev_char: str, char: str) -> float:
        """Smooth parallel motor preparation weight in [0, 1.08] for eligible pairs.

        Strictly 0.0 for same-finger, same-key, unknown, or backspace transitions.
        """
        p_key = _BASE_KEY_MAP.get(prev_char) or prev_char.lower()
        c_key = _BASE_KEY_MAP.get(char) or char.lower()
        p_hand = _HAND_MAP.get(prev_char, "unknown")
        c_hand = _HAND_MAP.get(char, "unknown")
        fmap = self._finger_map
        return self._coarticulation_weight_resolved(
            p_key,
            c_key,
            p_hand,
            c_hand,
            fmap.get(prev_char, 0),
            fmap.get(char, 0),
            p_key + c_key,
        )

    def _lexical_complexity(
        self,
        word: str,
        word_counts: Optional[dict[str, int]] = None,
    ) -> float:
        """Smooth lexical complexity L(w) in [0, 1] for word-onset planning."""
        _core, _start, low, _mb, _sb, score, is_func = self._get_word_info(word)
        if not is_func:
            counts = self._word_counts if word_counts is None else word_counts
            seen_count = counts.get(low, 0)
            score += 0.18 * (0.45 ** seen_count)
        return 1.0 if score > 1.0 else (0.0 if score < 0.0 else score)

    def _row_reach_penalty(
        self,
        prev_pos: Optional[tuple[int, int]],
        curr_pos: Optional[tuple[int, int]],
        curr_key: str,
    ) -> float:
        """Extra reach cost (as a fraction) for the target key's row/column."""
        if curr_pos is None:
            return 0.0
        if curr_pos[0] == 0 and curr_key != BACKSPACE and prev_pos is not None and prev_pos[0] == 0:
            return 0.04
        return _ROW_REACH_BASE_MAP.get(curr_key, 0.0)

    def _dwell_class_multiplier(
        self,
        char: str,
        *,
        is_backspace: bool,
        bs_index: int,
    ) -> float:
        """Key-class dwell multiplier centered near 1.0 on English prose."""
        if is_backspace:
            return (
                _BACKSPACE_BURST_DWELL_FACTOR
                if bs_index >= 1
                else _DWELL_CLASS_MULTIPLIERS["backspace"]
            )
        return _DWELL_CLASS_MAP.get(char, _DWELL_TOP_BOTTOM_DEFAULT)

    # -- sampling ------------------------------------------------------------

    def _advance_latent_speed(self) -> float:
        """Step the 4-pole log-spaced LRTC AR(1) cascade."""
        if self.sigma_a <= 0.0:
            return 0.0
        poles = self._a_poles
        phis = self._pole_phis
        innovs = self._pole_innovs
        sn = self._std_normal
        a0 = phis[0] * poles[0] + innovs[0] * sn()
        a1 = phis[1] * poles[1] + innovs[1] * sn()
        a2 = phis[2] * poles[2] + innovs[2] * sn()
        a3 = phis[3] * poles[3] + innovs[3] * sn()
        poles[0] = a0
        poles[1] = a1
        poles[2] = a2
        poles[3] = a3
        return a0 + a1 + a2 + a3

    def _sample_noise(self, sigma_norm: Optional[float] = None) -> float:
        """Zero-mean finite-moment log noise: Gaussian + rare smooth micro-hesitation."""
        sn_scale = self._sigma_norm if sigma_norm is None else sigma_norm
        std_n = self._std_normal
        e = sn_scale * std_n()
        hp = self._hesitation_prob
        if hp > 0.0 and self._rng.random() < hp:
            e += self._hesitation_mu + self._hesitation_sigma * std_n()
        return e - hp * self._hesitation_mu

    def _sample_dwell(self) -> float:
        """Shifted-Gamma dwell matched to (dwell_mean_ms, dwell_std_ms) above floor."""
        excess = float(
            self._rng.gamma(self._dwell_gamma_k, self._dwell_gamma_theta)
        )
        return self._dwell_floor + max(1e-6, excess)

    def _sample_shift_interval(self, bounds: tuple[float, float]) -> float:
        """Sample a smooth right-skewed Shift lead/lag inside `bounds`."""
        lo, hi = bounds
        if hi <= lo:
            return float(lo)
        return float(lo + (hi - lo) * float(self._rng.beta(2.0, 2.8)))

    # -- public API ----------------------------------------------------------

    def reset_context(self, pause_ms: float = 0.0) -> None:
        """Forget the previous key, Shift hold, and backspace-burst state.

        Called after a pause long enough that the previous keystroke no longer
        influences the next one - a session gap, or a deliberate think pause.
        When `pause_ms >= 1000.0`, arms brief decaying burst-onset hand
        repositioning warmup (+12% on key 1, +5% on key 2).
        The latent speed state is deliberately *not* reset: typing speed
        persists across a short pause.
        """
        pause_ms = _validate_real_number(pause_ms, "pause_ms")
        if pause_ms < 0.0:
            raise ValueError(f"pause_ms must be >= 0, got {pause_ms}")
        self.prev_key = None
        self._prev_prev_key = None
        self._prev_dwell = None
        self._prev_shifted = False
        self._prev_was_backspace = False
        self._backspace_run_count = 0
        self._bs_run_held = False
        self._bs_brake_tail = 0
        self._prev_finger = 0
        self._prev_key_id = None
        self._finger_release_ms.clear()
        self._finger_key.clear()
        self._key_release_ms.clear()
        self._error_spillover_step = 0
        self._burst_onset_step = (
            1 if pause_ms >= _BURST_ONSET_PAUSE_THRESHOLD_MS else 0
        )

    def reset_fatigue(self, gap_ms: Optional[float] = None) -> None:
        """Reset or exponentially decay accumulated fatigue across a break.

        When `gap_ms is None`, resets fatigue exposure to 0.0 (full recovery).
        When `gap_ms >= 0.0`, decays fatigue smoothly via exp(-gap_ms / 900_000).
        """
        if gap_ms is None:
            self._fatigue_ms = 0.0
            return
        gap_val = _validate_real_number(gap_ms, "gap_ms")
        if gap_val < 0.0:
            raise ValueError(f"gap_ms must be >= 0, got {gap_val}")
        self._fatigue_ms *= math.exp(-gap_val / _FATIGUE_RECOVERY_TAU_MS)

    def reset_speed(self, *, gap_ms: Optional[float] = None) -> None:
        """Redraw the latent speed from its stationary distribution."""
        if self.sigma_a > 0.0:
            self._a_poles = [
                float(self._rng.normal(0.0, sig_k)) for sig_k in self._pole_sigmas
            ]
        else:
            self._a_poles = [0.0, 0.0, 0.0, 0.0]
        self._dwell_ar_fast = 0.0
        self._dwell_ar_slow = 0.0
        self._active_ms = 0.0
        self.reset_fatigue(gap_ms=gap_ms)
        self._prev_finger = 0
        self._prev_key_id = None
        self._finger_release_ms.clear()
        self._finger_key.clear()
        self._key_release_ms.clear()
        self._error_spillover_step = 0
        self._correction_char_index = 0
        self._burst_onset_step = 0

    def _effective_base(
        self,
        prev_char: str,
        char: str,
        seen: Optional[Union[set[str], dict[str, int]]] = None,
        *,
        prev_prev_char: Optional[str] = None,
        prev_shifted: Optional[bool] = None,
        word_context: Optional[str] = None,
        word_pos: Optional[int] = None,
        word_counts: Optional[dict[str, int]] = None,
        coart_scale: float = 1.0,
        include_persona: bool = True,
    ) -> float:
        """Base interval for a digraph with QWERTY, co-articulation, lexical & Shift effects."""
        # CRLF ("\r\n") represents a single physical Enter press encoded as
        # two code points; avoid applying a same-finger Enter-to-Enter penalty.
        if prev_char == "\r" and char == "\n":
            self._last_w_par = 0.0
            return BASE_DELAY_SPACE * 0.5

        spec = self.profile_spec
        p_key = _BASE_KEY_MAP.get(prev_char)
        if p_key is None:
            p_key = prev_char.lower()
        c_key = _BASE_KEY_MAP.get(char)
        if c_key is None:
            c_key = char.lower()
        p_hand = _HAND_MAP.get(prev_char, "unknown")
        c_hand = _HAND_MAP.get(char, "unknown")
        fmap = self._finger_map
        p_finger = fmap.get(prev_char, 0)
        c_finger = fmap.get(char, 0)
        p_pos = KEY_POSITIONS.get(p_key)
        c_pos = KEY_POSITIONS.get(c_key)
        digraph = p_key + c_key

        # Inline Salthouse (1986) base delay + biomechanical multipliers on the
        # already-resolved keys/hands/fingers (avoids redundant helper calls).
        if p_hand == "thumb" or c_hand == "thumb":
            base = BASE_DELAY_SPACE
            if p_key == ' ' and c_key == ' ':
                base *= _DOUBLE_SPACE_FACTOR
            elif c_key == ' ':
                base *= _WORD_TO_SPACE_FACTOR
            elif word_context is not None:
                lex_load = self._lexical_complexity(word_context, word_counts)
                base *= 1.08 + 0.34 * lex_load
            else:
                base *= _SPACE_TO_WORD_FACTOR
        elif p_hand == "unknown" or c_hand == "unknown":
            base = BASE_DELAY_SAME_HAND_DIFF_FINGER
        elif p_hand != c_hand:
            base = BASE_DELAY_ALTERNATE_HAND * spec.hand_alt_factor
        elif p_finger == c_finger and p_finger != 0:
            base = BASE_DELAY_SAME_FINGER
            if p_key == c_key:
                base *= _SAME_KEY_REPEAT_FACTOR
            elif p_pos is not None and c_pos is not None:
                row_diff = abs(p_pos[0] - c_pos[0])
                col_diff = abs(p_pos[1] - c_pos[1])
                if row_diff == 0:
                    base *= 1.0 + 0.04 * min(col_diff, 2)
                elif row_diff == 1:
                    base *= 1.06 + 0.02 * min(col_diff, 2)
                elif row_diff == 2:
                    base *= 1.20 + 0.02 * min(col_diff, 2)
                else:
                    base *= 1.34 + 0.02 * min(col_diff, 2)
        else:
            base = BASE_DELAY_SAME_HAND_DIFF_FINGER
            if p_finger != 0 and c_finger != 0:
                inward = (
                    (p_hand == "left" and c_finger > p_finger)
                    or (p_hand == "right" and c_finger < p_finger)
                )
                base *= _INWARD_ROLL_FACTOR if inward else _OUTWARD_ROLL_FACTOR

        # Smooth mechanistic co-articulation onset pull on parallel transitions.
        w_par = 0.0
        if coart_scale > 0.0 and (
            spec.coarticulation_strength > 0.0 or spec.coarticulation_advance_ms > 0.0
        ):
            w_par = self._coarticulation_weight_resolved(
                p_key, c_key, p_hand, c_hand, p_finger, c_finger, digraph
            )
            if w_par > 0.0:
                pull = min(0.45, spec.coarticulation_strength * w_par * coart_scale)
                base *= 1.0 - pull
                adv_ms = spec.coarticulation_advance_ms * w_par * coart_scale
                if adv_ms > 0.0:
                    scale = (
                        self.multiplier
                        * _PROFILE_WPM_NORM[self.profile]
                        * WPM_CALIBRATION
                    )
                    est_ms = base * scale
                    u = est_ms - _COART_SOFT_FLOOR_MS
                    if u > 0.0:
                        u2 = u * u
                        advanced_ms = est_ms - adv_ms * u2 / (
                            u2 + _COART_ADVANCE_KNEE_MS * _COART_ADVANCE_KNEE_MS
                        )
                        min_base = MIN_IKI_MS / scale
                        cand_base = advanced_ms / scale
                        base = cand_base if cand_base > min_base else min_base
        self._last_w_par = w_par

        # English morpheme/syllable boundary slowing and word-final momentum
        # (mean-centered near 1.0 across prose; O(1) cached per word).
        if word_context is not None and word_pos is not None and word_pos > 0:
            core, core_start, _low, morph_b, syll_b, _sc, _isf = self._get_word_info(
                word_context
            )
            core_pos = word_pos - core_start
            core_len = len(core)
            if core_len and 0 < core_pos < core_len:
                if core_pos in morph_b:
                    base *= 1.125
                elif core_pos in syll_b:
                    base *= 1.065
                elif core_len >= 5 and core_pos == core_len - 1:
                    base *= 0.960
                else:
                    base *= 0.985

        # Row-reach penalty (with digit-run adaptation) scaled by skill.
        if c_pos is not None:
            if (
                c_pos[0] == 0
                and c_key != BACKSPACE
                and p_pos is not None
                and p_pos[0] == 0
            ):
                reach_pen = 0.04
            else:
                reach_pen = _ROW_REACH_BASE_MAP.get(c_key, 0.0)
            if reach_pen > 0.0:
                base *= 1.0 + reach_pen * spec.row_reach_scale

        # Pinky / ring finger weakness penalty on the target key.
        if c_finger in _PINKY_FINGERS:
            base *= 1.0 + 0.07 * (0.5 + 0.5 * spec.row_reach_scale)
        elif c_finger in _RING_FINGERS:
            base *= 1.0 + 0.03 * (0.5 + 0.5 * spec.row_reach_scale)

        # Graded bigram tiers + top English trigrams scaled by bigram_boost_scale.
        boost_scale = spec.bigram_boost_scale
        if digraph in BIGRAM_TIER_1:
            base *= 1.0 - min(0.48, _BIGRAM_BOOST_TIER_1 * boost_scale)
        elif digraph in BIGRAM_TIER_2:
            base *= 1.0 - min(0.38, _BIGRAM_BOOST_TIER_2 * boost_scale)
        elif digraph in BIGRAM_TIER_3:
            base *= 1.0 - min(0.24, _BIGRAM_BOOST_TIER_3 * boost_scale)

        if prev_prev_char is not None:
            pp_key = _BASE_KEY_MAP.get(prev_prev_char)
            trigram = (pp_key if pp_key is not None else prev_prev_char.lower()) + digraph
            if trigram in COMMON_TRIGRAMS:
                base *= 1.0 - min(0.15, _TRIGRAM_BOOST * boost_scale)

        # Shift continuity: acquisition penalty, continuous-hold discount, release cost.
        curr_shifted = char in _NEEDS_SHIFT_SET
        prev_was_shifted = (
            (prev_char in _NEEDS_SHIFT_SET) if prev_shifted is None else prev_shifted
        )
        if curr_shifted:
            base *= _SHIFT_HOLD_FACTOR if prev_was_shifted else spec.shift_penalty
        elif prev_was_shifted:
            base *= _SHIFT_RELEASE_FACTOR

        # Per-writer biometric hand-dominance speed & digraph idiosyncrasy.
        if include_persona:
            base *= self._hand_speed_mult.get(c_hand, 1.0)
            base *= self._digraph_persona_bias(digraph)

        # Familiarity speedup: exact full boost for set callers (backwards
        # compatibility), smooth graded approach for dict repetition counts.
        if seen is not None and self.familiarity_boost > 0.0:
            if isinstance(seen, dict):
                count = seen.get(digraph, 0)
                if count > 0:
                    graded = self.familiarity_boost * (1.0 - 0.5 ** count)
                    base *= 1.0 - graded
            elif digraph in seen:
                base *= 1.0 - self.familiarity_boost

        return base

    def _fatigue_fraction(self) -> float:
        """Dimensionless accumulated fatigue in [0, 1); 0.0 when fatigue_rate == 0."""
        if self.fatigue_rate <= 0.0 or self._fatigue_ms <= 0.0:
            return 0.0
        return 1.0 - math.exp(-self._fatigue_ms / _FATIGUE_TAU_MS)

    def _within_document_factor(self) -> float:
        """Warmup and saturating fatigue multiplier for the next interval."""
        factor = 1.0
        if self.warmup_strength > 0.0:
            factor *= 1.0 + self.warmup_strength * math.exp(
                -self._active_ms / WARMUP_TAU_MS
            )
        if self.fatigue_rate > 0.0:
            cap = _FATIGUE_SATURATION_MULT * self.fatigue_rate
            factor *= 1.0 + cap * (1.0 - math.exp(-self._fatigue_ms / _FATIGUE_TAU_MS))
        return min(factor, MAX_WITHIN_DOC_MULTIPLIER)

    def next_keystroke(
        self,
        char: str,
        *,
        is_backspace: Optional[bool] = None,
        role: Optional[str] = None,
        tag: Optional[str] = None,
        run_index: int = 0,
        run_length: int = 1,
        word_context: Optional[str] = None,
        word_pos: Optional[int] = None,
    ) -> KeyTiming:
        """Timing for typing `char` given everything typed so far."""
        if isinstance(run_index, bool) or not isinstance(run_index, int) or run_index < 0:
            raise ValueError(f"run_index must be a non-negative integer, got {run_index!r}")
        if isinstance(run_length, bool) or not isinstance(run_length, int) or run_length < 1:
            raise ValueError(f"run_length must be a positive integer, got {run_length!r}")

        spec = self.profile_spec
        effective_is_backspace = (
            (char == BACKSPACE) if is_backspace is None else bool(is_backspace)
        )
        literal_bs_char = (not effective_is_backspace) and (char == BACKSPACE)

        # Track consecutive backspace bursts for both explicit run_index callers
        # and legacy 1-argument callers.
        just_finished_backspace = False
        bs_index = 0
        if effective_is_backspace:
            if run_index > 0:
                bs_index = run_index
                self._backspace_run_count = run_index + 1
            elif run_length > 1:
                bs_index = 0
                self._backspace_run_count = 1
            elif self._prev_was_backspace:
                bs_index = self._backspace_run_count
                self._backspace_run_count += 1
            else:
                bs_index = 0
                self._backspace_run_count = 1

            if bs_index == 0:
                if run_length >= _BACKSPACE_AUTOREPEAT_MIN_RUN:
                    hold_p = min(
                        0.97,
                        spec.autorepeat_hold_prob
                        + min(0.15, 0.015 * max(0, run_length - _BACKSPACE_AUTOREPEAT_MIN_RUN)),
                    )
                    self._bs_run_held = bool(self._rng.random() < hold_p)
                    if self._bs_run_held:
                        u_tail = float(self._rng.random())
                        if run_length >= 9:
                            self._bs_brake_tail = (
                                0 if u_tail < 0.10 else (1 if u_tail < 0.55 else 2)
                            )
                        else:
                            self._bs_brake_tail = (
                                0 if u_tail < 0.15 else (1 if u_tail < 0.70 else 2)
                            )
                    else:
                        self._bs_brake_tail = 0
                else:
                    self._bs_run_held = False
                    self._bs_brake_tail = 0
            self._error_spillover_step = 0
            self._correction_char_index = 0
            self._burst_onset_step = 0
        else:
            just_finished_backspace = self._prev_was_backspace
            self._backspace_run_count = 0
            self._bs_run_held = False
            self._bs_brake_tail = 0

        # Role & tag kinematics: error slips, inner-loop spillover PES, and
        # post-correction cautiousness (Logan & Crump, 2010).
        role_iki_mult = 1.0
        role_dwell_mult = 1.0
        coart_scale = 1.0
        if not effective_is_backspace:
            if role == "typo":
                tag_low = tag.lower() if isinstance(tag, str) else ""
                if any(kw in tag_low for kw in _RAPID_SLIP_TAG_KEYWORDS):
                    role_iki_mult = float(self._rng.uniform(0.86, 0.94))
                else:
                    role_iki_mult = float(self._rng.uniform(0.90, 0.97))
                if any(kw in tag_low for kw in _GLANCING_DWELL_TAG_KEYWORDS):
                    role_dwell_mult = float(self._rng.uniform(0.82, 0.90))
                else:
                    role_dwell_mult = float(self._rng.uniform(0.90, 0.96))
                self._error_spillover_step = 1
                self._correction_char_index = 0
            elif role == "correction":
                c_idx = self._correction_char_index
                if c_idx < len(_CORRECTION_PES_FACTORS):
                    role_iki_mult = _CORRECTION_PES_FACTORS[c_idx]
                    if c_idx < 2:
                        coart_scale = 0.0
                    else:
                        coart_scale = 0.5
                self._correction_char_index += 1
                self._error_spillover_step = 0
            else:
                self._correction_char_index = 0
                if self._error_spillover_step > 0:
                    s_idx = self._error_spillover_step - 1
                    if s_idx < len(_SPILLOVER_PES_FACTORS):
                        role_iki_mult = _SPILLOVER_PES_FACTORS[s_idx]
                        if s_idx < 2:
                            coart_scale = 0.5
                    self._error_spillover_step = (
                        self._error_spillover_step + 1
                        if self._error_spillover_step < len(_SPILLOVER_PES_FACTORS)
                        else 0
                    )

            # Brief decaying burst-onset warmup after pauses >= 1000 ms.
            if self._burst_onset_step > 0:
                b_idx = self._burst_onset_step - 1
                if b_idx < len(_BURST_ONSET_FACTORS):
                    role_iki_mult *= _BURST_ONSET_FACTORS[b_idx]
                self._burst_onset_step = (
                    self._burst_onset_step + 1
                    if self._burst_onset_step < len(_BURST_ONSET_FACTORS)
                    else 0
                )

        a = self._advance_latent_speed()
        fatigue_frac = self._fatigue_fraction()
        sigma_norm_eff = self._sigma_norm * (1.0 + _FATIGUE_NOISE_INFLATION * fatigue_frac)
        e = self._sample_noise(sigma_norm_eff)
        mu_e_eff = (
            self._mu_e
            if sigma_norm_eff == self._sigma_norm
            else self._noise_cumulant(1.0, sigma_norm_eff)
        )
        mu_e_burst_eff = (
            self._mu_e_burst
            if sigma_norm_eff == self._sigma_norm
            else self._noise_cumulant(0.45, sigma_norm_eff)
        )

        # Authentic OS typematic auto-repeat regime for held long deletions.
        repeat_end = run_length - self._bs_brake_tail
        in_os_repeat_delay = (
            effective_is_backspace
            and self._bs_run_held
            and run_length >= _BACKSPACE_AUTOREPEAT_MIN_RUN
            and bs_index == 1
        )
        in_os_repeat_tick = (
            effective_is_backspace
            and self._bs_run_held
            and run_length >= _BACKSPACE_AUTOREPEAT_MIN_RUN
            and 2 <= bs_index < repeat_end
        )
        in_os_repeat_brake = (
            effective_is_backspace
            and self._bs_run_held
            and run_length >= _BACKSPACE_AUTOREPEAT_MIN_RUN
            and bs_index >= max(2, repeat_end)
        )

        within_doc = self._within_document_factor()
        curr_shifted = (not effective_is_backspace) and (char in _NEEDS_SHIFT_SET)
        fmap = self._finger_map
        cur_f = (
            0
            if literal_bs_char
            else (fmap.get(BACKSPACE, 0) if effective_is_backspace else fmap.get(char, 0))
        )
        if effective_is_backspace:
            cur_phys = BACKSPACE
            cur_key_id: tuple[str, str] = ("backspace", "")
        else:
            cp = _BASE_KEY_MAP.get(char)
            cur_phys = cp if cp is not None else char.lower()
            phys_char = _PHYS_CHAR_MAP.get(char)
            if phys_char is None:
                phys_char = char
            cur_key_id = ("key", phys_char)

        if in_os_repeat_delay:
            # OS initial typematic hold delay (300-480 ms): clears tap #0 dwell
            # cleanly with zero self-clipping, then enters hardware repeat cadence.
            raw_delay = self._os_repeat_delay_ms + float(self._rng.normal(0.0, 8.0))
            prev_bs_rel = self._key_release_ms.get(cur_key_id, self._active_ms)
            min_clear_delay = prev_bs_rel - self._active_ms + 15.0
            iki = min(MAX_MOTOR_IKI_MS, max(250.0, raw_delay, min_clear_delay))
            dwell = self._dwell_floor + float(self._rng.uniform(0.2, 1.4))
            shift_lead_ms = 0.0
            shift_lag_ms = 0.0
            overlap = 0.0
        elif in_os_repeat_tick:
            # Tight OS typematic repeat cadence (~43.5-48.5 ms, strictly >= 42.2 ms)
            # with short dwell in [40.2, 41.4] ms -> flight >= +0.8 ms > 0 ALWAYS.
            raw_tick = self._os_repeat_period_ms + float(self._rng.normal(0.0, 1.0))
            iki = max(_OS_REPEAT_MIN_TICK_MS, min(55.0, raw_tick))
            dwell = self._dwell_floor + float(self._rng.uniform(0.2, 1.4))
            shift_lead_ms = 0.0
            shift_lag_ms = 0.0
            overlap = 0.0
        else:
            if effective_is_backspace and bs_index >= 1:
                if in_os_repeat_brake and bs_index == repeat_end:
                    # Brief visual-check release and re-aim gap after releasing held Backspace.
                    brake_scale = 0.75 + 0.25 * min(1.5, self.multiplier)
                    iki = float(self._rng.uniform(115.0, 215.0)) * brake_scale
                    iki = max(110.0, min(280.0, iki))
                else:
                    # Smooth accelerating-then-braking manual Backspace tap cadence.
                    burst_base = (
                        BASE_DELAY_SAME_FINGER
                        * WPM_CALIBRATION
                        * spec.backspace_burst_factor
                    )
                    if in_os_repeat_brake:
                        burst_base *= 1.28
                    elif bs_index == 1:
                        burst_base *= 1.05
                    elif run_length >= 3 and bs_index == run_length - 1:
                        burst_base *= 1.18
                    else:
                        burst_base *= 0.90

                    var_burst_a = 0.09 * self.var_a
                    log_burst = max(
                        -_MAX_LOG_IKI,
                        min(
                            _MAX_LOG_IKI,
                            math.log(burst_base)
                            + (0.30 * a - 0.5 * var_burst_a)
                            + (0.45 * e - mu_e_burst_eff),
                        ),
                    )
                    iki = math.exp(log_burst) * within_doc
            else:
                self._last_w_par = 0.0
                if literal_bs_char:
                    base = BASE_DELAY_SAME_HAND_DIFF_FINGER
                elif self.prev_key is None:
                    base = BASE_DELAY_SAME_HAND_DIFF_FINGER
                    if effective_is_backspace:
                        base *= 1.0 + 0.16 * spec.row_reach_scale
                    else:
                        if curr_shifted:
                            base *= spec.shift_penalty
                        if word_context is not None and (
                            word_pos is None or word_pos == 0
                        ):
                            lex_load = self._lexical_complexity(word_context)
                            base *= 0.92 + 0.24 * lex_load
                else:
                    base = self._effective_base(
                        self.prev_key,
                        char,
                        self._digraph_counts,
                        prev_prev_char=self._prev_prev_key,
                        prev_shifted=self._prev_shifted,
                        word_context=word_context,
                        word_pos=word_pos,
                        coart_scale=coart_scale,
                    )
                    if self.familiarity_boost > 0.0 and not effective_is_backspace:
                        pk = _BASE_KEY_MAP.get(self.prev_key)
                        digraph = (
                            pk if pk is not None else self.prev_key.lower()
                        ) + cur_phys
                        self._digraph_counts[digraph] = (
                            self._digraph_counts.get(digraph, 0) + 1
                        )

                # Post-correction return-to-home slowing on first resumed char.
                if just_finished_backspace:
                    base *= 1.22 + 0.10 * spec.row_reach_scale

                # Clamp exponent before math.exp so extreme autocorrelation
                # targets close to phi never overflow or emit inf/NaN.
                log_iki = max(
                    -_MAX_LOG_IKI,
                    min(
                        _MAX_LOG_IKI,
                        math.log(base)
                        + (a - 0.5 * self.var_a)
                        + (e - mu_e_eff),
                    ),
                )
                iki = math.exp(log_iki)
                iki *= (
                    self.multiplier
                    * _PROFILE_WPM_NORM[self.profile]
                    * WPM_CALIBRATION
                    * within_doc
                    * role_iki_mult
                )

            # Enforce physical same-finger and same-key flight clearance across
            # both adjacent and non-adjacent presses with stochastic positive
            # jitter above min_flight (eliminating Dirac-delta spikes).
            if cur_f > 0:
                prev_rel = self._finger_release_ms.get(cur_f)
                if prev_rel is not None:
                    prev_f_key = self._finger_key.get(cur_f)
                    is_same_key = (
                        prev_f_key == cur_phys
                        or (prev_f_key == "\r" and cur_phys == "\n")
                    )
                    if prev_f_key is not None and not is_same_key:
                        min_flight = spec.min_same_finger_flight_ms
                    else:
                        min_flight = 0.5 * spec.min_same_finger_flight_ms
                    min_clear = prev_rel - self._active_ms + min_flight
                    if iki < min_clear:
                        iki = min_clear + float(self._rng.gamma(2.0, 2.5))

            prev_key_rel = self._key_release_ms.get(cur_key_id)
            if prev_key_rel is not None:
                min_clear_key = (
                    prev_key_rel
                    - self._active_ms
                    + 0.5 * spec.min_same_finger_flight_ms
                )
                if iki < min_clear_key:
                    iki = min_clear_key + float(self._rng.gamma(2.0, 2.5))

            iki = min(MAX_MOTOR_IKI_MS, max(MIN_IKI_MS, iki))

            # Shifted-Gamma dwell with key-class, biometric persona, two-pole
            # AR(1) (fast + slow drift), and mild pace coupling.
            raw_dwell = self._sample_dwell()
            std_n = self._std_normal
            self._dwell_ar_fast = (
                _DWELL_AR_PHI * self._dwell_ar_fast
                + self._dwell_ar_fast_innov * std_n()
            )
            self._dwell_ar_slow = (
                _DWELL_AR_PHI_SLOW * self._dwell_ar_slow
                + self._dwell_ar_slow_innov * std_n()
            )
            dwell_ar_combined = self._dwell_ar_fast + self._dwell_ar_slow
            clamped_a = max(-0.8, min(0.8, a))
            var_mod = (
                _DWELL_AR_SIGMA * _DWELL_AR_SIGMA
                + (_DWELL_PACE_COUPLING * _DWELL_PACE_COUPLING)
                * min(self.var_a, 0.25)
            )
            log_mod = max(
                -0.35,
                min(
                    0.35,
                    dwell_ar_combined
                    + _DWELL_PACE_COUPLING * clamped_a
                    - 0.5 * var_mod,
                ),
            )
            class_mult = (
                (
                    _BACKSPACE_BURST_DWELL_FACTOR
                    if bs_index >= 1
                    else _DWELL_CLASS_MULTIPLIERS["backspace"]
                )
                if effective_is_backspace
                else _DWELL_CLASS_MAP.get(char, _DWELL_TOP_BOTTOM_DEFAULT)
            )
            persona_dwell_mult = (
                1.0
                if literal_bs_char
                else self._key_dwell_bias.get(cur_phys, 1.0)
            )
            excess = (
                (raw_dwell - self._dwell_floor)
                * class_mult
                * persona_dwell_mult
                * role_dwell_mult
                * math.exp(log_mod)
            )
            dwell = min(self._dwell_cap, self._dwell_floor + max(1e-6, excess))

            # Shift chord lead and lag on Shift transitions.
            if curr_shifted:
                shift_lead_ms = (
                    0.0
                    if self._prev_shifted
                    else self._sample_shift_interval(spec.shift_lead_range_ms)
                )
                shift_lag_ms = self._sample_shift_interval(spec.shift_lag_range_ms)
            else:
                shift_lead_ms = 0.0
                shift_lag_ms = 0.0

            # Mechanistic cliff-free co-articulation rollover: onset pull in
            # _effective_base naturally produces iki < prev_dwell without any
            # 40ms threshold; add only a tiny bounded inertial release lag
            # strictly respecting _dwell_cap when overlap already occurred.
            overlap = 0.0
            if (
                not effective_is_backspace
                and not literal_bs_char
                and self.prev_key is not None
                and self._prev_dwell is not None
                and iki < self._prev_dwell
                and coart_scale > 0.0
                and self._last_w_par > 0.0
            ):
                natural_overlap = self._prev_dwell - iki
                max_room = max(0.0, self._dwell_cap - self._prev_dwell)
                inertia = min(
                    max_room,
                    _MAX_INERTIAL_OVERLAP_MS
                    * float(self._rng.beta(2.0, 5.0)),
                )
                overlap = natural_overlap + inertia

        # Record document-level word count for novelty decay.
        if (
            not effective_is_backspace
            and not literal_bs_char
            and word_context is not None
            and (word_pos is None or word_pos == 0)
        ):
            core, _start, low_core, _mb, _sb, _sc, _isf = self._get_word_info(
                word_context
            )
            if core:
                self._word_counts[low_core] = self._word_counts.get(low_core, 0) + 1

        next_active_ms = self._active_ms + iki
        if overlap > 0.0:
            extended_rel = next_active_ms + overlap
            if self._prev_finger > 0:
                old_rel = self._finger_release_ms.get(self._prev_finger)
                if old_rel is None or extended_rel > old_rel:
                    self._finger_release_ms[self._prev_finger] = extended_rel
            if self._prev_key_id is not None:
                old_krel = self._key_release_ms.get(self._prev_key_id)
                if old_krel is None or extended_rel > old_krel:
                    self._key_release_ms[self._prev_key_id] = extended_rel
        if cur_f > 0:
            self._finger_release_ms[cur_f] = next_active_ms + dwell
            self._finger_key[cur_f] = cur_phys
        self._key_release_ms[cur_key_id] = next_active_ms + dwell

        if literal_bs_char:
            self._prev_prev_key = None
            self.prev_key = None
        else:
            self._prev_prev_key = self.prev_key
            self.prev_key = BACKSPACE if effective_is_backspace else char
        self._prev_dwell = dwell
        self._prev_shifted = curr_shifted
        self._prev_was_backspace = effective_is_backspace
        self._prev_finger = cur_f
        self._prev_key_id = cur_key_id
        self._active_ms = next_active_ms
        self._fatigue_ms += iki
        self._steps_taken += 1
        return KeyTiming(
            iki_ms=iki,
            dwell_ms=dwell,
            prev_overlap_ms=overlap,
            shift_lead_ms=shift_lead_ms,
            shift_lag_ms=shift_lag_ms,
        )
