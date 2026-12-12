"""
Project Typepyyy - Macro Scripter

Generates the high-level writing process: bursts of fluent typing separated by
pauses, typos that get corrected, revisions that delete and retype, and gaps
between writing sessions.

The output is a flat list of ScriptEvent operations that, replayed in order,
reproduce the target text exactly. That invariant is the point of this module:
everything downstream assumes `replay(generate_script(text)) == text`.

Based on Chenoweth & Hayes (P-bursts and R-bursts) and Leijten & Van Waes
(revision behaviour).
"""

from dataclasses import dataclass
import math
import random
import re
from typing import Optional
import unicodedata

from typepyyy import timing_engine
from typepyyy.timing_engine import validate_seed

# Operation names.
OP_TYPE = "TYPE"
OP_DELETE = "DELETE"
OP_PAUSE = "PAUSE"
OP_SESSION_GAP = "SESSION_GAP"

# Roles, recorded on each event so a downstream consumer can label keystrokes
# without having to re-derive intent from the operation sequence.
ROLE_TEXT = "text"
ROLE_TYPO = "typo"
ROLE_CORRECTION = "correction"
ROLE_REVISION_DELETE = "revision_delete"
ROLE_REVISION_RETYPE = "revision_retype"
ROLE_REVIEW = "review"

# Chenoweth & Hayes burst lengths, in words.
P_BURST_RANGE = (8, 13)
R_BURST_RANGE = (3, 7)
R_BURST_PROBABILITY = 0.20

# Shifted discrete-lognormal P-burst specs per skill tier:
# (target_mean_words, min_words, max_words, log_sigma).
# Matched to empirical Chenoweth & Hayes / Leijten & Van Waes means while
# yielding right-skewed burst lengths (CV ~0.55-0.65, skew > 1.0).
_P_BURST_SPECS: dict[str, tuple[float, int, int, float]] = {
    "novice": (5.5, 1, 16, 0.72),
    "slow": (7.5, 1, 20, 0.70),
    "average": (10.5, 2, 28, 0.68),
    "fast": (13.0, 2, 34, 0.68),
    "expert": (15.5, 3, 40, 0.68),
}

# Probability, rolled at each sentence, that the writer revises at sentence
# scale (non-verbatim causal/synonym draft repair in rich mode; whole-sentence
# retype in neighbor mode).
STRUCTURAL_REVISION_RATE = 0.08

# When a structural revision fires and the previous sentence was the trailing
# sentence of the paragraph before this one, the chance the writer reaches
# back over the paragraph break to rework that sentence instead.
STRUCTURAL_BACK_ACROSS_PARAGRAPH = 0.3

# Primary lognormal pause anchors (mu, sigma) on log-milliseconds, matching
# Medimorec & Risko (2017) pause-location hierarchy (within_word < between_word
# < clause < sentence < paragraph). Medians of primary components are exp(mu):
# 310ms, 400ms, 580ms, 1050ms respectively.
PAUSE_WORD = (math.log(310.0), 0.38)
PAUSE_CLAUSE = (math.log(400.0), 0.40)
PAUSE_SENTENCE = (math.log(580.0), 0.45)
PAUSE_PARAGRAPH = (math.log(1050.0), 0.45)

# Almond et al. (2012) two-component lognormal mixtures per syntactic location:
# (w1, median1_ms, sigma1, median2_ms, sigma2).
# Produces strict empirical ordering, ~12-17% sentence boundaries >= 2000 ms,
# and ~28-36% paragraph boundaries >= 2000 ms.
PAUSE_MIXTURES: dict[str, tuple[float, float, float, float, float]] = {
    "word": (0.88, 310.0, 0.38, 1150.0, 0.42),
    "clause": (0.85, 400.0, 0.40, 1700.0, 0.44),
    "sentence": (0.70, 580.0, 0.45, 2350.0, 0.50),
    "paragraph": (0.65, 1050.0, 0.45, 2900.0, 0.48),
    "burst_end": (0.90, 460.0, 0.40, 1350.0, 0.42),
}

# Soft upper bound on single cognitive boundary pauses (ms) to keep natural
# macro-planning tails up to ~8-12 s without freak lognormal extremes.
_BOUNDARY_PAUSE_MAX_MS = 12_000.0

# How often a syntactic boundary inside a burst actually becomes a PAUSE op.
BOUNDARY_PAUSE_PROBABILITIES = {
    "clause": 0.38,
    "sentence": 0.72,
    "paragraph": 1.0,
}

# Hard ceiling on any single recorded silence - thinking pause or session
# gap - in milliseconds (15 minutes).
MAX_SILENCE_MS = 900_000.0

# Legacy uniform reaction range (preserved for CognitiveErrorModel compatibility).
TYPO_REACTION_RANGE = (300.0, 800.0)

# Right-skewed lognormal reaction pause for neighbor-mode typo detection
# (mean ~500 ms, removing the flat uniform boxcar).
NEIGHBOR_TYPO_REACTION_LOGNORMAL = (math.log(470.0), 0.35)
NEIGHBOR_TYPO_REACTION_BOUNDS_MS = (180.0, 2200.0)

# Legacy uniform revision range (preserved for constant compatibility).
REVISION_PAUSE_RANGE = (400.0, 1500.0)

# Asymmetric right-skewed lognormal revision pauses: pre-delete re-reading
# (`revision_think`) is roughly 2.2-2.5x longer than post-delete re-planning
# (`revision_retype`), with heavier sentence-scale tails (> 2 s).
REVISION_THINK_BURST_LOGNORMAL = (math.log(750.0), 0.55)
REVISION_THINK_SENTENCE_LOGNORMAL = (math.log(1350.0), 0.55)
REVISION_THINK_BOUNDS_MS = (220.0, 10_000.0)

REVISION_RETYPE_BURST_LOGNORMAL = (math.log(300.0), 0.45)
REVISION_RETYPE_SENTENCE_LOGNORMAL = (math.log(600.0), 0.45)
REVISION_RETYPE_BOUNDS_MS = (120.0, 5_000.0)

TYPO_RATE = 0.03

TYPO_MODELS = ("neighbor", "rich")
TYPO_MODEL_DEFAULT = "neighbor"
COMPOSITIONS = ("standard", "essay")
COMPOSITION_DEFAULT = "standard"

KIND_NEIGHBOR = "neighbor"

# Fraction of a completed R-burst that gets deleted and retyped.
REVISION_FRACTION_RANGE = (0.4, 1.0)

# A writing session runs 20-90 minutes; composition CPM scales by profile WPM.
SESSION_MINUTES_RANGE = (20.0, 90.0)
NOMINAL_COMPOSITION_CPM = 160.0
_SESSION_EFFICIENCY_FACTOR = 0.55
_SESSION_CPM_BOUNDS = (65.0, 320.0)
_FALLBACK_PROFILE_WPM: dict[str, float] = {
    "novice": 26.0,
    "slow": 35.0,
    "average": 52.0,
    "fast": 74.0,
    "expert": 100.0,
}

# Gaps between sessions, in minutes.
SESSION_GAP_MINUTES = (3.0, 5.0, 8.0, 11.0, 13.0)
SESSION_GAP_WEIGHTS = (0.22, 0.28, 0.24, 0.16, 0.10)

SENTENCE_ENDERS = frozenset(".!?")
CLAUSE_ENDERS = frozenset(",;:")

# Physically adjacent keys on a QWERTY board, used for substitution typos.
NEIGHBOR_KEYS: dict[str, list[str]] = {
    'q': ['w', 'a', 's'],
    'w': ['q', 'e', 'a', 's', 'd'],
    'e': ['w', 'r', 's', 'd', 'f'],
    'r': ['e', 't', 'd', 'f', 'g'],
    't': ['r', 'y', 'f', 'g', 'h'],
    'y': ['t', 'u', 'g', 'h', 'j'],
    'u': ['y', 'i', 'h', 'j', 'k'],
    'i': ['u', 'o', 'j', 'k', 'l'],
    'o': ['i', 'p', 'k', 'l'],
    'p': ['o', 'l', ';'],
    'a': ['q', 'w', 's', 'z'],
    's': ['a', 'w', 'e', 'd', 'z', 'x'],
    'd': ['s', 'e', 'r', 'f', 'x', 'c'],
    'f': ['d', 'r', 't', 'g', 'c', 'v'],
    'g': ['f', 't', 'y', 'h', 'v', 'b'],
    'h': ['g', 'y', 'u', 'j', 'b', 'n'],
    'j': ['h', 'u', 'i', 'k', 'n', 'm'],
    'k': ['j', 'i', 'o', 'l', 'm'],
    'l': ['k', 'o', 'p', ';'],
    'z': ['a', 's', 'x'],
    'x': ['z', 's', 'd', 'c'],
    'c': ['x', 'd', 'f', 'v'],
    'v': ['c', 'f', 'g', 'b'],
    'b': ['v', 'g', 'h', 'n'],
    'n': ['b', 'h', 'j', 'm'],
    'm': ['n', 'j', 'k'],
}

# Punctuation neighbors that change glyph when Shift is held (e.g. Shift+';' -> ':').
_SHIFTED_NEIGHBORS: dict[str, str] = {
    ";": ":",
}

# Common abbreviations whose trailing period should not be treated as a
# sentence boundary in _context_after().
ABBREVIATIONS = frozenset({
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "rev.", "hon.",
    "gen.", "col.", "lt.", "sgt.", "capt.", "gov.", "sen.", "rep.",
    "vs.", "etc.", "e.g.", "i.e.", "cf.", "al.", "fig.", "vol.",
    "pp.", "ed.", "eds.", "inc.", "ltd.", "corp.", "co.", "dept.", "est.",
    "approx.", "misc.", "jan.", "feb.", "mar.", "apr.", "jun.", "jul.",
    "aug.", "sep.", "sept.", "oct.", "nov.", "dec.",
    "u.s.", "u.s.a.", "u.k.", "u.n.", "a.m.", "p.m.", "ph.d.", "m.d.",
    "b.a.", "m.a.",
})

# Compact ~250-word English closed-class & ultra-high-frequency function-word
# set used for smooth lexical-load scoring and lexical-onset telemetry.
FUNCTION_WORDS: frozenset[str] = frozenset({
    "a", "about", "above", "across", "after", "again", "against", "all",
    "almost", "along", "already", "also", "although", "always", "am", "among",
    "an", "and", "another", "any", "anybody", "anyone", "anything", "are",
    "aren't", "around", "as", "at", "away", "back", "be", "because", "been",
    "before", "behind", "being", "below", "beside", "between", "beyond", "both",
    "but", "by", "can", "can't", "cannot", "come", "could", "couldn't", "dare",
    "did", "didn't", "do", "does", "doesn't", "doing", "don't", "done", "down",
    "during", "each", "either", "else", "enough", "even", "ever", "every",
    "everybody", "everyone", "everything", "few", "first", "for", "from",
    "further", "get", "give", "go", "got", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "he'd", "he'll", "he's", "hence", "her",
    "here", "here's", "hers", "herself", "him", "himself", "his", "how",
    "however", "i", "i'd", "i'll", "i'm", "i've", "if", "in", "indeed",
    "instead", "into", "is", "isn't", "it", "it's", "its", "itself", "just",
    "keep", "know", "last", "later", "least", "less", "let", "like", "little",
    "made", "make", "many", "may", "maybe", "me", "might", "mine", "more",
    "most", "mostly", "much", "must", "my", "myself", "near", "need", "neither",
    "never", "next", "no", "nobody", "none", "nor", "not", "nothing", "now",
    "of", "off", "often", "on", "once", "one", "only", "onto", "or", "other",
    "others", "ought", "our", "ours", "ourselves", "out", "over", "own", "per",
    "perhaps", "put", "quite", "rather", "really", "said", "same", "say", "see",
    "seem", "several", "shall", "she", "she'd", "she'll", "she's", "should",
    "shouldn't", "since", "so", "some", "somebody", "someone", "something",
    "sometimes", "soon", "still", "such", "take", "tell", "than", "that",
    "that's", "the", "their", "theirs", "them", "themselves", "then", "there",
    "there's", "therefore", "these", "they", "they'd", "they'll", "they're",
    "they've", "thing", "think", "this", "those", "though", "three", "through",
    "thus", "to", "too", "toward", "towards", "two", "under", "unless", "until",
    "up", "upon", "us", "use", "used", "very", "want", "was", "wasn't", "way",
    "we", "we'd", "we'll", "we're", "we've", "well", "went", "were", "weren't",
    "what", "what's", "whatever", "when", "where", "whereas", "whether",
    "which", "while", "who", "who's", "whoever", "whom", "whose", "why", "will",
    "with", "within", "without", "won't", "would", "wouldn't", "yet", "you",
    "you'd", "you'll", "you're", "you've", "your", "yours", "yourself",
    "yourselves",
})

_OPENING_PUNCTUATION = "\"'([{\u00ab\u2018\u201c"
_CLOSING_PUNCTUATION = frozenset("\"')}]\u00bb\u2019\u201d")
_DOTTED_INITIALISM_RE = re.compile(r"^(?:[a-z]\.){2,}$")
_STRIP_PUNCT_CHARS = "\"'()[]{}.,;:!?\u00ab\u00bb\u2018\u2019\u201c\u201d"

_BOUNDARY_PAUSE_TAGS: dict[str, str] = {
    "clause": "boundary_clause",
    "sentence": "boundary_sentence",
    "paragraph": "boundary_paragraph",
}

# Fallback 5-profile macro settings matching timing_engine.PROFILES when
# MacroScripter is used standalone or before timing_engine.PROFILES is loaded.
_FALLBACK_PROFILE_SETTINGS: dict[str, tuple[tuple[int, int], float]] = {
    "novice": ((4, 7), 0.22),
    "slow": ((6, 10), 0.30),
    "average": ((8, 13), 0.40),
    "fast": ((10, 16), 0.50),
    "expert": ((12, 19), 0.58),
}

# R-burst ranges in rich mode stay shorter than each profile's P-burst range.
_RICH_R_BURST_RANGES: dict[str, tuple[int, int]] = {
    "novice": (2, 4),
    "slow": (2, 5),
    "average": R_BURST_RANGE,
    "fast": R_BURST_RANGE,
    "expert": R_BURST_RANGE,
}

# Skill-weighted error mixture for rich mode (normalized over applicable kinds
# at each position). Novices skew toward neighbor substitutions, omissions, and
# reach/punct/digit slips; experts skew toward rollover transpositions, space
# swaps, sticky Shift, doubling shifts, and hand mirrors.
_RICH_KIND_WEIGHTS: dict[str, dict[str, float]] = {
    "novice": {
        KIND_NEIGHBOR: 0.40,
        "omission": 0.16,
        "insertion": 0.08,
        "exchange": 0.05,
        "stutter": 0.07,
        "hand_mirror": 0.03,
        "anticipation": 0.05,
        "perseveration": 0.06,
        "shift_miss": 0.30,
        "shift_sticky": 0.12,
        "lexical_slip": 0.30,
        "space_swap": 0.10,
        "space_omit": 0.14,
        "punct_neighbor": 0.35,
        "digit_neighbor": 0.35,
        "doubling_shift": 0.18,
    },
    "slow": {
        KIND_NEIGHBOR: 0.36,
        "omission": 0.14,
        "insertion": 0.09,
        "exchange": 0.08,
        "stutter": 0.07,
        "hand_mirror": 0.04,
        "anticipation": 0.06,
        "perseveration": 0.06,
        "shift_miss": 0.26,
        "shift_sticky": 0.16,
        "lexical_slip": 0.32,
        "space_swap": 0.14,
        "space_omit": 0.14,
        "punct_neighbor": 0.32,
        "digit_neighbor": 0.32,
        "doubling_shift": 0.22,
    },
    "average": {
        KIND_NEIGHBOR: 0.30,
        "omission": 0.12,
        "insertion": 0.10,
        "exchange": 0.14,
        "stutter": 0.07,
        "hand_mirror": 0.06,
        "anticipation": 0.07,
        "perseveration": 0.07,
        "shift_miss": 0.22,
        "shift_sticky": 0.22,
        "lexical_slip": 0.35,
        "space_swap": 0.18,
        "space_omit": 0.15,
        "punct_neighbor": 0.28,
        "digit_neighbor": 0.28,
        "doubling_shift": 0.26,
    },
    "fast": {
        KIND_NEIGHBOR: 0.23,
        "omission": 0.10,
        "insertion": 0.12,
        "exchange": 0.21,
        "stutter": 0.06,
        "hand_mirror": 0.09,
        "anticipation": 0.08,
        "perseveration": 0.07,
        "shift_miss": 0.18,
        "shift_sticky": 0.42,
        "lexical_slip": 0.35,
        "space_swap": 0.24,
        "space_omit": 0.18,
        "punct_neighbor": 0.22,
        "digit_neighbor": 0.22,
        "doubling_shift": 0.30,
    },
    "expert": {
        KIND_NEIGHBOR: 0.17,
        "omission": 0.08,
        "insertion": 0.13,
        "exchange": 0.27,
        "stutter": 0.05,
        "hand_mirror": 0.12,
        "anticipation": 0.09,
        "perseveration": 0.07,
        "shift_miss": 0.14,
        "shift_sticky": 0.52,
        "lexical_slip": 0.35,
        "space_swap": 0.30,
        "space_omit": 0.20,
        "punct_neighbor": 0.18,
        "digit_neighbor": 0.18,
        "doubling_shift": 0.34,
    },
}

# Right-skewed lognormal (mu, sigma) reaction pauses before backspacing in rich
# mode, scaling from ~580 ms (novice) down to ~255 ms (expert).
_RICH_REACTION_LOGNORMAL: dict[str, tuple[float, float]] = {
    "novice": (math.log(580.0), 0.35),
    "slow": (math.log(480.0), 0.33),
    "average": (math.log(390.0), 0.32),
    "fast": (math.log(310.0), 0.30),
    "expert": (math.log(255.0), 0.28),
}
_RICH_REACTION_BOUNDS_MS = (120.0, 2500.0)

# Brief post-backspace reorientation pause parameters in rich mode.
_RICH_REORIENT_PROB_SINGLE = 0.18
_RICH_REORIENT_PROB_MULTI = 0.38
_RICH_REORIENT_LOGNORMAL = (4.55, 0.35)
_RICH_REORIENT_BOUNDS_MS = (35.0, 450.0)

# Conditional spillover length distribution (1-4 chars) when detection lags.
_SPILLOVER_LENGTHS = (1, 2, 3, 4)
_SPILLOVER_WEIGHTS = (0.48, 0.28, 0.16, 0.08)

# Space-omit additional spillover (0-2 more chars -> 1-3 chars total into next word).
_SPACE_OMIT_EXTRA_LENGTHS = (0, 1, 2)
_SPACE_OMIT_EXTRA_WEIGHTS = (0.45, 0.35, 0.20)

# Relative rate multipliers for non-letter rich errors so overall error rate
# stays aligned with --typo-rate on English prose.
_SPACE_OMIT_RATE_SCALE = 0.22
_SYMBOL_ERROR_RATE_SCALE = 0.65

# Context-aware false-start / abandoned-phrasing pools in rich mode (including
# mid-word 2-5 char truncated drafts of alternate verbs, conjunctions, articles).
_FALSE_START_LOWER = (
    "that ", "which ", "really ", "quite ", "rather ", "actually ", "perhaps ",
    "simply ", "mostly ", "almost ", "maybe ", "in fact ", "just ", "often ",
    "although ", "because ", "instead ", "usually ", "however ", "clearly ",
    "probably ", "basically ", "the ", "for ", "with ", "an ",
    "whi", "pro", "con", "alt", "bec", "sim", "per", "sho", "mak", "ind",
)
_FALSE_START_UPPER = (
    "However ", "Actually ", "Perhaps ", "While ", "Rather ", "Instead ",
    "Although ", "In fact ", "Because ", "Meanwhile ", "Still ", "Usually ",
    "Clearly ", "Therefore ", "Moreover ", "Since ", "The ", "For ",
    "How", "Act", "Per", "Whi", "Pro", "Con", "Alt", "Bec", "Ins", "Sin",
)

# Clause/punctuation reconsideration draft continuations in rich mode.
_PERIOD_TO_CLAUSE_DRAFTS = (
    ", and ", ", which ", ", so ", ", while ", ", though ", ", because ",
    "; however ",
)
_COMMA_TO_SENTENCE_STARTERS = (
    "This ", "The ", "That ", "It ", "However ", "Still ", "They ",
)

# 1-character backspace overshoot probability on rich-mode deletions >= 4 chars.
_OVERSHOOT_PROBABILITY = 0.10
_OVERSHOOT_MIN_DELETE = 4

# Pure verbatim fallback probability in rich mode (keeps verbatim revisions < 10%).
_RICH_VERBATIM_R_BURST_PROB = 0.04
_RICH_VERBATIM_STRUCTURAL_PROB = 0.04

# Mild within-session typo-rate inflation in rich mode (resets on SESSION_GAP).
_SESSION_FATIGUE_PER_1K_CHARS = 0.04
_SESSION_FATIGUE_MAX_BOOST = 0.30


def effective_composition_cpm(profile: str) -> float:
    """Return effective composition CPM scaled by `profile`'s target WPM."""
    target_wpm: Optional[float] = None
    profiles = getattr(timing_engine, "PROFILES", None)
    if isinstance(profiles, dict) and profile in profiles:
        spec = profiles[profile]
        raw_wpm = getattr(spec, "target_wpm", None)
        if (
            isinstance(raw_wpm, (int, float))
            and not isinstance(raw_wpm, bool)
            and math.isfinite(raw_wpm)
            and raw_wpm > 0.0
        ):
            target_wpm = float(raw_wpm)
    if target_wpm is None:
        target_wpm = _FALLBACK_PROFILE_WPM.get(profile)
    if target_wpm is None:
        return NOMINAL_COMPOSITION_CPM
    lo_cpm, hi_cpm = _SESSION_CPM_BOUNDS
    return max(lo_cpm, min(hi_cpm, _SESSION_EFFICIENCY_FACTOR * target_wpm * 5.0))


def _resolve_profile(profile: str) -> tuple[str, tuple[int, int], float]:
    """Validate `profile` and return `(name, p_burst_range, spillover_prob)`."""
    if not isinstance(profile, str):
        raise ValueError(
            f"unknown profile {profile!r}; expected one of "
            f"{sorted(_FALLBACK_PROFILE_SETTINGS)}"
        )
    profiles = getattr(timing_engine, "PROFILES", None)
    if isinstance(profiles, dict) and profiles:
        spec = profiles.get(profile)
        if spec is None:
            raise ValueError(
                f"unknown profile {profile!r}; expected one of "
                f"{sorted(profiles)}"
            )
        fallback_burst, fallback_spill = _FALLBACK_PROFILE_SETTINGS.get(
            profile, (P_BURST_RANGE, 0.40)
        )
        p_burst = getattr(spec, "p_burst_range", fallback_burst)
        spillover = getattr(spec, "spillover_prob", fallback_spill)
        return profile, (int(p_burst[0]), int(p_burst[1])), float(spillover)
    if profile not in _FALLBACK_PROFILE_SETTINGS:
        raise ValueError(
            f"unknown profile {profile!r}; expected one of "
            f"{sorted(_FALLBACK_PROFILE_SETTINGS)}"
        )
    p_burst, spillover = _FALLBACK_PROFILE_SETTINGS[profile]
    return profile, p_burst, spillover


def _validate_probability(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0.0 <= value <= 1.0
    ):
        raise ValueError(f"{name} must be in [0, 1], got {value}")
    return float(value)


@dataclass(slots=True)
class ScriptEvent:
    """One operation in the writing process.

    Exactly one payload field is meaningful per op:
      TYPE         -> char
      DELETE       -> count
      PAUSE        -> duration_ms
      SESSION_GAP  -> duration_ms

    `tag` is an optional internal classification for downstream timing and
    analysis and is intentionally omitted from `to_dict()`.
    """

    op: str
    char: Optional[str] = None
    count: int = 0
    duration_ms: float = 0.0
    role: str = ROLE_TEXT
    tag: Optional[str] = None

    def to_dict(self) -> dict:
        d = {"op": self.op, "role": self.role}
        if self.op == OP_TYPE:
            d["char"] = self.char
        elif self.op == OP_DELETE:
            d["count"] = self.count
        else:
            d["duration_ms"] = round(self.duration_ms, 3)
        return d


def validate_script_event(event: ScriptEvent) -> None:
    """Reject malformed operations before replay or timing changes any state."""
    if event.op == OP_TYPE:
        if event.char is None:
            raise ValueError("TYPE event has no char")
        if not isinstance(event.char, str) or len(event.char) != 1:
            raise ValueError("TYPE char must be exactly one Unicode code point")
    elif event.op == OP_DELETE:
        if isinstance(event.count, bool) or not isinstance(event.count, int):
            raise ValueError("DELETE count must be an integer")
        if event.count < 0:
            raise ValueError(f"DELETE count must be >= 0, got {event.count}")
    elif event.op in (OP_PAUSE, OP_SESSION_GAP):
        if (
            isinstance(event.duration_ms, bool)
            or not isinstance(event.duration_ms, (int, float))
            or not math.isfinite(event.duration_ms)
            or event.duration_ms < 0
        ):
            raise ValueError(f"{event.op} duration_ms must be finite and >= 0")
    else:
        raise ValueError(f"unknown script op {event.op!r}")


def replay(events: list[ScriptEvent]) -> str:
    """Apply the script to an empty buffer and return the resulting text."""
    buffer: list[str] = []
    for event in events:
        validate_script_event(event)
        if event.op == OP_TYPE:
            buffer.append(event.char)
        elif event.op == OP_DELETE:
            if event.count > len(buffer):
                raise ValueError(
                    f"DELETE of {event.count} exceeds buffer length {len(buffer)}"
                )
            if event.count:
                del buffer[-event.count:]
    return "".join(buffer)


def _is_newline(ch: str) -> bool:
    return ch in ("\n", "\r", "\u2028", "\u2029")


def tokenize(text: str) -> list[str]:
    """Split into word tokens and individual whitespace characters."""
    tokens: list[str] = []
    current: list[str] = []
    for ch in text:
        if ch.isspace():
            if current:
                tokens.append("".join(current))
                current = []
            tokens.append(ch)
        else:
            current.append(ch)
    if current:
        tokens.append("".join(current))
    return tokens


class MacroScripter:
    """Generates a writing-process script for a target text."""

    def __init__(
        self,
        seed: Optional[int] = None,
        typo_rate: float = TYPO_RATE,
        r_burst_probability: float = R_BURST_PROBABILITY,
        session_chars: Optional[int] = None,
        structural_revision_rate: float = STRUCTURAL_REVISION_RATE,
        typo_model: str = TYPO_MODEL_DEFAULT,
        profile: str = "average",
        composition: str = COMPOSITION_DEFAULT,
    ):
        seed = validate_seed(seed)
        if composition not in COMPOSITIONS:
            raise ValueError(f"composition must be one of {COMPOSITIONS}, got {composition!r}")
        self.composition = composition
        self._essay_seed = seed
        typo_rate = _validate_probability(typo_rate, "typo_rate")
        if typo_model not in TYPO_MODELS:
            raise ValueError(
                f"typo_model must be one of {TYPO_MODELS}, got {typo_model!r}"
            )
        profile_name, p_burst_range, spillover_prob = _resolve_profile(profile)
        r_burst_probability = _validate_probability(
            r_burst_probability, "r_burst_probability"
        )
        structural_revision_rate = _validate_probability(
            structural_revision_rate, "structural_revision_rate"
        )
        if session_chars is not None and (
            isinstance(session_chars, bool)
            or not isinstance(session_chars, int)
            or session_chars <= 0
        ):
            raise ValueError(
                f"session_chars must be a positive integer, got {session_chars}"
            )

        self._rng = random.Random(seed)
        # Independent placement draws keep the content and number of edits
        # independent of which side of a space receives the planning delay.
        self._placement_rng = random.Random(None if seed is None else seed ^ 0x53504143)
        self.typo_rate = typo_rate
        self.r_burst_probability = r_burst_probability
        self.structural_revision_rate = structural_revision_rate
        self.session_chars = session_chars
        self.typo_model = typo_model
        self.profile = profile_name
        self._p_burst_range = p_burst_range
        self._spillover_prob = spillover_prob
        self.error_kinds: dict[str, int] = {}
        if typo_model == "rich":
            from typepyyy import error_models

            self._error_models = error_models
            self._is_grapheme_safe = error_models.is_grapheme_safe_span
        else:
            self._error_models = None
            self._is_grapheme_safe = None

    def _grapheme_safe_fn(self):
        """Return `error_models.is_grapheme_safe_span`, importing lazily once."""
        fn = self._is_grapheme_safe
        if fn is None:
            from typepyyy import error_models

            fn = error_models.is_grapheme_safe_span
            self._is_grapheme_safe = fn
        return fn

    # -- sampling ------------------------------------------------------------

    def _pause_ms(self, context: str) -> float:
        """Sample a pause from the two-component Almond et al. lognormal mixture."""
        w1, med1, sig1, med2, sig2 = PAUSE_MIXTURES.get(
            context, PAUSE_MIXTURES["word"]
        )
        if self._rng.random() < w1:
            draw = self._rng.lognormvariate(math.log(med1), sig1)
        else:
            draw = self._rng.lognormvariate(math.log(med2), sig2)
        return min(draw, _BOUNDARY_PAUSE_MAX_MS, MAX_SILENCE_MS)

    def _sample_revision_pause_ms(
        self, phase: str, *, structural: bool = False
    ) -> float:
        """Asymmetric right-skewed lognormal revision pause (think > retype)."""
        if phase == "think":
            mu, sigma = (
                REVISION_THINK_SENTENCE_LOGNORMAL
                if structural
                else REVISION_THINK_BURST_LOGNORMAL
            )
            lo, hi = REVISION_THINK_BOUNDS_MS
        else:
            mu, sigma = (
                REVISION_RETYPE_SENTENCE_LOGNORMAL
                if structural
                else REVISION_RETYPE_BURST_LOGNORMAL
            )
            lo, hi = REVISION_RETYPE_BOUNDS_MS
        draw = self._rng.lognormvariate(mu, sigma)
        return min(MAX_SILENCE_MS, max(lo, min(hi, draw)))

    def _sample_neighbor_reaction_ms(self) -> float:
        """Right-skewed lognormal typo reaction pause for neighbor mode."""
        mu, sigma = NEIGHBOR_TYPO_REACTION_LOGNORMAL
        lo, hi = NEIGHBOR_TYPO_REACTION_BOUNDS_MS
        draw = self._rng.lognormvariate(mu, sigma)
        return min(MAX_SILENCE_MS, max(lo, min(hi, draw)))

    def _next_session_length(self) -> int:
        minutes = self._rng.uniform(*SESSION_MINUTES_RANGE)
        return max(1, int(minutes * effective_composition_cpm(self.profile)))

    @staticmethod
    def _apply_shift_to_neighbor(char: str, typo: str) -> str:
        if char.isupper():
            return _SHIFTED_NEIGHBORS.get(typo, typo.upper())
        return typo

    def _maybe_typo(
        self,
        char: str,
        *,
        text: Optional[str] = None,
        index: Optional[int] = None,
    ) -> Optional[str]:
        """Return a neighbour-key substitution for `char`, or None."""
        if self._rng.random() >= self.typo_rate:
            return None
        if (
            text is not None
            and index is not None
            and not self._grapheme_safe_fn()(text, index, index + 1)
        ):
            return None
        neighbors = NEIGHBOR_KEYS.get(char.lower())
        if not neighbors:
            return None
        typo = self._apply_shift_to_neighbor(char, self._rng.choice(neighbors))
        if typo == char:
            return None
        return typo

    def _effective_typo_rate(self, chars_this_session: int) -> float:
        """Mild session-fatigue inflation on typo rate in rich mode."""
        if self.typo_rate <= 0.0:
            return 0.0
        boost = min(
            _SESSION_FATIGUE_MAX_BOOST,
            _SESSION_FATIGUE_PER_1K_CHARS * (chars_this_session / 1000.0),
        )
        return min(1.0, self.typo_rate * (1.0 + boost))

    def _rich_error(
        self,
        text: str,
        index: int,
        effective_rate: Optional[float] = None,
        *,
        use_typographic_apostrophe: Optional[bool] = None,
        allow_cross_word: bool = True,
    ):
        """One planned error at `text[index]` under the rich model, or None."""
        base_rate = self.typo_rate if effective_rate is None else effective_rate
        if base_rate <= 0.0:
            return None
        char = text[index]
        em = self._error_models
        weights_table = _RICH_KIND_WEIGHTS[self.profile]
        # These positions only offer one kind of error. Normalizing a
        # singleton candidate pool cancels its profile weight, so scale the
        # occurrence probability relative to the average profile instead.
        special = None
        if char == " ":
            special = em.KIND_SPACE_OMIT
        elif char in em.PUNCT_NEIGHBOR_MAP:
            special = em.KIND_PUNCT_NEIGHBOR
        elif char in em.DIGIT_NEIGHBOR_MAP:
            special = em.KIND_DIGIT_NEIGHBOR
        rate = base_rate
        if special is not None:
            scale = _SPACE_OMIT_RATE_SCALE if char == " " else _SYMBOL_ERROR_RATE_SCALE
            relative = weights_table[special] / _RICH_KIND_WEIGHTS["average"][special]
            rate = min(1.0, base_rate * scale * relative)
        if self._rng.random() >= rate:
            return None
        candidates = em.extended_candidate_edits(
            text, index, neighbor_keys=NEIGHBOR_KEYS
        )
        if not allow_cross_word:
            candidates = [
                c
                for c in candidates
                if c.kind not in (em.KIND_SPACE_SWAP, em.KIND_SPACE_OMIT)
                and " " not in c.intended
            ]
        lex = em.lexical_slip_candidate(
            text,
            index,
            rng=self._rng,
            use_typographic_apostrophe=use_typographic_apostrophe,
        )
        if lex is not None:
            candidates.append(lex)
        if not candidates:
            return None

        by_kind: dict[str, list] = {}
        for edit in candidates:
            by_kind.setdefault(edit.kind, []).append(edit)

        kinds = list(by_kind)
        kind_weights = [weights_table.get(kind, 0.05) for kind in kinds]
        chosen_kind = self._rng.choices(kinds, weights=kind_weights, k=1)[0]
        return self._rng.choice(by_kind[chosen_kind])

    def _sample_rich_reaction_ms(self) -> float:
        """Right-skewed lognormal reaction pause before noticing a rich error."""
        mu, sigma = _RICH_REACTION_LOGNORMAL.get(
            self.profile, _RICH_REACTION_LOGNORMAL["average"]
        )
        lo, hi = _RICH_REACTION_BOUNDS_MS
        draw = self._rng.lognormvariate(mu, sigma)
        return min(MAX_SILENCE_MS, max(lo, min(hi, draw)))

    def _sample_rich_reorient_ms(self, delete_count: int) -> float:
        """Optional brief post-backspace pause before resuming typing."""
        prob = (
            _RICH_REORIENT_PROB_MULTI
            if delete_count >= 2
            else _RICH_REORIENT_PROB_SINGLE
        )
        if self._rng.random() >= prob:
            return 0.0
        lo, hi = _RICH_REORIENT_BOUNDS_MS
        draw = self._rng.lognormvariate(*_RICH_REORIENT_LOGNORMAL)
        return min(MAX_SILENCE_MS, max(lo, min(hi, draw)))

    def _choose_spillover(
        self,
        text: str,
        edit,
        word_end: int,
        allow_trailing_space: bool,
        *,
        next_word_end: Optional[int] = None,
    ) -> str:
        """Choose grapheme-safe spillover chars typed before noticing `edit`."""
        em = self._error_models
        after_edit = edit.index + len(edit.intended)

        if edit.kind == em.KIND_SPACE_OMIT:
            # Already typed 1st char of next word; optionally spill 0-2 more
            # chars (total 1-3 chars into next word).
            desired = self._rng.choices(
                _SPACE_OMIT_EXTRA_LENGTHS,
                weights=_SPACE_OMIT_EXTRA_WEIGHTS,
                k=1,
            )[0]
            cap_end = next_word_end if next_word_end is not None else word_end
            limit = min(desired, max(0, cap_end - after_edit), len(text) - after_edit)
            for length in range(limit, 0, -1):
                candidate = text[after_edit:after_edit + length]
                if any(_is_newline(ch) for ch in candidate):
                    continue
                if em.is_grapheme_safe_span(text, edit.index, after_edit + length):
                    return candidate
            return ""

        if (
            edit.kind == em.KIND_SPACE_SWAP
            or (
                edit.kind in (em.KIND_OMISSION, em.KIND_DOUBLING_SHIFT)
                and after_edit > word_end
            )
        ):
            # Already consumed the trailing space; caught immediately or 1-2
            # chars into the following word.
            if next_word_end is None or self._rng.random() >= self._spillover_prob:
                return ""
            desired = self._rng.choice((1, 2))
            limit = min(
                desired,
                max(0, next_word_end - after_edit),
                len(text) - after_edit,
            )
            for length in range(limit, 0, -1):
                candidate = text[after_edit:after_edit + length]
                if any(_is_newline(ch) for ch in candidate):
                    continue
                if em.is_grapheme_safe_span(text, edit.index, after_edit + length):
                    return candidate
            return ""

        if edit.kind == em.KIND_LEXICAL_SLIP:
            if (
                allow_trailing_space
                and after_edit == word_end
                and after_edit < len(text)
                and text[after_edit] == " "
                and self._rng.random() < self._spillover_prob
                and em.is_grapheme_safe_span(text, edit.index, after_edit + 1)
            ):
                return " "
            return ""

        if self._rng.random() >= self._spillover_prob:
            return ""

        desired = self._rng.choices(
            _SPILLOVER_LENGTHS, weights=_SPILLOVER_WEIGHTS, k=1
        )[0]
        max_available = (word_end - after_edit) + (1 if allow_trailing_space else 0)
        limit = min(desired, max_available, len(text) - after_edit)
        for length in range(limit, 0, -1):
            candidate = text[after_edit:after_edit + length]
            if any(_is_newline(ch) for ch in candidate):
                continue
            if em.is_grapheme_safe_span(text, edit.index, after_edit + length):
                return candidate
        return ""

    def _sample_p_burst_words(self) -> int:
        """Right-skewed shifted discrete-lognormal P-burst length in words."""
        if self.typo_model == "rich":
            spec = _P_BURST_SPECS.get(self.profile)
            if spec is None:
                p_lo, p_hi = self._p_burst_range
                target_mean = 0.5 * (p_lo + p_hi)
                lo = max(1, p_lo // 2)
                hi = max(p_hi * 2, lo + 4)
                sigma = 0.68
            else:
                target_mean, lo, hi, sigma = spec
        else:
            target_mean, lo, hi, sigma = _P_BURST_SPECS["average"]
        excess_mean = max(0.5, target_mean - lo)
        mu = math.log(excess_mean) - 0.5 * sigma * sigma
        raw = self._rng.lognormvariate(mu, sigma)
        return max(lo, min(hi, lo + round(raw)))

    def _burst_limit(self) -> tuple[int, bool]:
        """Return (word_limit, is_revision_burst) for the next burst."""
        if self.typo_model == "rich":
            r_range = _RICH_R_BURST_RANGES.get(self.profile, R_BURST_RANGE)
        else:
            r_range = R_BURST_RANGE
        if self._rng.random() < self.r_burst_probability:
            return self._rng.randint(*r_range), True
        return self._sample_p_burst_words(), False

    @staticmethod
    def _is_abbreviation(core: str) -> bool:
        cleaned = core.lstrip(_OPENING_PUNCTUATION).lower()
        if cleaned in ABBREVIATIONS:
            return True
        return bool(_DOTTED_INITIALISM_RE.match(cleaned))

    @staticmethod
    def _context_after(token: str) -> str:
        """Classify the pause that should follow a word token."""
        if not token:
            return "word"
        end = len(token)
        while end > 0:
            ch = token[end - 1]
            if ch in SENTENCE_ENDERS:
                if ch == "." and MacroScripter._is_abbreviation(token[:end]):
                    return "word"
                return "sentence"
            if ch in CLAUSE_ENDERS:
                return "clause"
            category = unicodedata.category(ch)
            # Skip closing punctuation and quotes to find the real terminator.
            if category in ("Pe", "Pf", "Po") and ch in _CLOSING_PUNCTUATION:
                end -= 1
                continue
            break
        return "word"

    @staticmethod
    def _paragraph_trailing(text: str, prev_end: int, next_start: int) -> bool:
        """True if the whitespace gap `[prev_end, next_start)` holds a paragraph break."""
        raw = text[prev_end:next_start]
        if not raw.isspace():
            return False
        between = raw.replace("\r\n", "\n").replace("\r", "\n")
        return between.count("\n") + between.count("\u2028") >= 2 or "\u2029" in between

    @staticmethod
    def _split_word_core(piece: str) -> tuple[str, str, str]:
        """Split a token into `(leading_punct, core, trailing_punct)`."""
        start = 0
        end = len(piece)
        while start < end and piece[start] in _STRIP_PUNCT_CHARS:
            start += 1
        while end > start and piece[end - 1] in _STRIP_PUNCT_CHARS:
            end -= 1
        return piece[:start], piece[start:end], piece[end:]

    @classmethod
    def lexical_load_score(
        cls,
        piece: str,
        *,
        seen_count: int = 0,
        sentence_opens: bool = False,
    ) -> float:
        """Smooth continuous lexical-load score L(w) in [0, 1] for `piece`.

        Combines closed-class function-word membership, a smooth word-length
        sigmoid (replacing the sharp >= 9 step cliff), mid-sentence
        capitalization/rarity, and within-document word novelty.
        """
        _lead, core, _trail = cls._split_word_core(piece)
        if not core or not any(ch.isalpha() for ch in core):
            return 0.0
        lower = core.lower().replace("\u2019", "'")
        len_sigmoid = 1.0 / (1.0 + math.exp(-0.55 * (len(core) - 6.0)))
        if lower in FUNCTION_WORDS:
            novelty = 0.04 if seen_count == 0 else 0.0
            return max(0.0, min(1.0, 0.12 * len_sigmoid + novelty))
        novelty = 0.15 * (0.5 ** max(0, seen_count))
        cap_rare = 0.0
        if not sentence_opens and any(ch.isupper() for ch in core):
            cap_rare += 0.15
        if "-" in core or any(ch.isdigit() for ch in core) or not core.isascii():
            cap_rare += 0.10
        raw = 0.50 * len_sigmoid + 0.25 + novelty + cap_rare
        return max(0.0, min(1.0, raw))

    def _maybe_word_load_pause(
        self,
        piece: str,
        *,
        seen_count: int = 0,
        sentence_opens: bool = False,
    ) -> Optional[ScriptEvent]:
        """Smooth lexical-load pre-word hesitation using two-component mixture."""
        load = self.lexical_load_score(
            piece, seen_count=seen_count, sentence_opens=sentence_opens
        )
        if load <= 0.0:
            return None
        prob = 0.008 + 0.272 * load
        if self._rng.random() >= prob:
            return None
        duration = self._pause_ms("word")
        return ScriptEvent(
            OP_PAUSE, duration_ms=duration, role=ROLE_TEXT, tag="word_load"
        )

    def _maybe_apply_overshoot(
        self,
        text: str,
        cut_index: int,
        delete_count: int,
        retyped: str,
        *,
        min_cut: int = 0,
    ) -> tuple[int, str]:
        """On ~10% of rich-mode deletions >= 4 chars, over-delete 1 safe char."""
        if (
            self.typo_model != "rich"
            or delete_count < _OVERSHOOT_MIN_DELETE
            or cut_index <= min_cut
            or cut_index > len(text)
        ):
            return delete_count, retyped
        prev_ch = text[cut_index - 1]
        if _is_newline(prev_ch):
            return delete_count, retyped
        if prev_ch.isspace():
            # Refuse to overshoot into leading indentation at buffer start or
            # immediately after any line break (e.g. "\n    " or "\n\t").
            scan = cut_index - 1
            while scan >= 0 and text[scan].isspace() and not _is_newline(text[scan]):
                scan -= 1
            if scan < 0 or _is_newline(text[scan]):
                return delete_count, retyped
        if not self._grapheme_safe_fn()(text, cut_index - 1, cut_index):
            return delete_count, retyped
        if self._rng.random() < _OVERSHOOT_PROBABILITY:
            return delete_count + 1, prev_ch + retyped
        return delete_count, retyped

    def _emit_revision_tail(
        self,
        text: str,
        cut_index: int,
        delete_count: int,
        retyped: str,
        *,
        structural: bool = False,
        min_cut: int = 0,
        allow_overshoot: bool = True,
    ) -> list[ScriptEvent]:
        """Emit pause -> delete (with optional 1-char overshoot) -> pause -> retype."""
        if allow_overshoot:
            delete_count, retyped = self._maybe_apply_overshoot(
                text, cut_index, delete_count, retyped, min_cut=min_cut
            )
        events: list[ScriptEvent] = [
            ScriptEvent(
                OP_PAUSE,
                duration_ms=self._sample_revision_pause_ms(
                    "think", structural=structural
                ),
                role=ROLE_REVISION_DELETE,
                tag="revision_think",
            ),
            ScriptEvent(
                OP_DELETE,
                count=delete_count,
                role=ROLE_REVISION_DELETE,
                tag="revision_backspace",
            ),
            ScriptEvent(
                OP_PAUSE,
                duration_ms=self._sample_revision_pause_ms(
                    "retype", structural=structural
                ),
                role=ROLE_REVISION_RETYPE,
                tag="revision_retype",
            ),
        ]
        events.extend(
            ScriptEvent(OP_TYPE, char=ch, role=ROLE_REVISION_RETYPE)
            for ch in retyped
        )
        return events

    def _false_start_revision(
        self, upcoming_word: str, *, sentence_opens: bool = False
    ) -> list[ScriptEvent]:
        """Type a short abandoned phrasing (or 2-5 char mid-word draft), pause, delete."""
        if not upcoming_word:
            return []
        first = upcoming_word[0]
        if not (first.isascii() and first.isalpha()):
            return []
        if len(upcoming_word) > 1 and upcoming_word.isupper():
            return []

        pool = (
            _FALSE_START_UPPER
            if sentence_opens and first.isupper()
            else _FALSE_START_LOWER
        )
        lower_upcoming = upcoming_word.lower()
        filtered = [
            phrase
            for phrase in pool
            if not lower_upcoming.startswith(phrase.strip().lower())
            and not phrase.strip().lower().startswith(lower_upcoming)
        ]
        starter = self._rng.choice(filtered or pool)
        stripped_len = len(starter.rstrip())
        if stripped_len >= 5 and self._rng.random() < 0.45:
            starter = starter[:self._rng.randint(2, min(5, stripped_len - 1))]

        events: list[ScriptEvent] = [
            ScriptEvent(OP_TYPE, char=ch, role=ROLE_TEXT) for ch in starter
        ]
        events.append(
            ScriptEvent(
                OP_PAUSE,
                duration_ms=self._sample_revision_pause_ms("think", structural=False),
                role=ROLE_REVISION_DELETE,
                tag="revision_think",
            )
        )
        events.append(
            ScriptEvent(
                OP_DELETE,
                count=len(starter),
                role=ROLE_REVISION_DELETE,
                tag="revision_backspace",
            )
        )
        events.append(
            ScriptEvent(
                OP_PAUSE,
                duration_ms=self._sample_revision_pause_ms("retype", structural=False),
                role=ROLE_REVISION_RETYPE,
                tag="revision_retype",
            )
        )
        return events

    def _lookahead_skip_revision(
        self,
        text: str,
        tokens: list[str],
        token_index: int,
        committed: int,
        *,
        min_cut: int = 0,
        max_chars: Optional[int] = None,
    ) -> Optional[tuple[list[ScriptEvent], int, int, int, str]]:
        """Domain-agnostic omitted-modifier skip over 3-4 upcoming words.

        Types a shortened draft skipping 1 intermediate word from the actual
        upcoming target span (e.g. 'the community' for 'the small community'),
        pauses, backspaces back to the divergence point, and types the full
        target wording. Works on any language with space-separated words.
        """
        if token_index + 4 >= len(tokens):
            return None
        w0, sp1, w1, sp2, w2 = tokens[token_index:token_index + 5]
        if (
            sp1 != " "
            or sp2 != " "
            or w0.isspace()
            or w1.isspace()
            or w2.isspace()
            or self._context_after(w0) != "word"
            or self._context_after(w1) != "word"
        ):
            return None

        use_four = False
        w3 = ""
        if token_index + 6 < len(tokens):
            sp3, cand_w3 = tokens[token_index + 5], tokens[token_index + 6]
            if (
                sp3 == " "
                and not cand_w3.isspace()
                and self._context_after(w2) == "word"
                and (len(w2) < 6 or self._rng.random() < 0.55)
            ):
                use_four = True
                w3 = cand_w3

        if use_four:
            target_span = f"{w0} {w1} {w2} {w3}"
            draft_tail = f"{w2} {w3}"
            target_tail = f"{w1} {w2} {w3}"
            consumed_tokens = 7
            consumed_words = 4
            last_piece = w3
        else:
            target_span = f"{w0} {w1} {w2}"
            draft_tail = w2
            target_tail = f"{w1} {w2}"
            consumed_tokens = 5
            consumed_words = 3
            last_piece = w2

        span_len = len(target_span)
        if max_chars is not None and span_len > max_chars:
            return None
        if committed + span_len > len(text):
            return None
        if text[committed:committed + span_len] != target_span:
            return None

        is_safe = self._grapheme_safe_fn()
        if not is_safe(text, committed, committed + span_len):
            return None
        draft = f"{w0} {draft_tail}"
        if not is_safe(draft, 0, len(draft)):
            return None

        cut_index = committed + len(w0) + 1
        events: list[ScriptEvent] = [
            ScriptEvent(OP_TYPE, char=ch, role=ROLE_TEXT) for ch in draft
        ]
        events.extend(
            self._emit_revision_tail(
                text,
                cut_index=cut_index,
                delete_count=len(draft_tail),
                retyped=target_tail,
                structural=False,
                min_cut=min_cut,
                allow_overshoot=True,
            )
        )
        return events, consumed_tokens, span_len, consumed_words, last_piece

    def _synonym_draft_revision(
        self,
        text: str,
        tokens: list[str],
        token_index: int,
        committed: int,
        *,
        min_cut: int = 0,
        max_chars: Optional[int] = None,
    ) -> Optional[tuple[list[ScriptEvent], int, int, int, str]]:
        """Type an alternate register/synonym draft phrasing, pause, backspace, retype."""
        em = self._error_models
        if em is None:
            return None

        # Gather up to 4 consecutive space-separated words starting at token_index.
        words: list[str] = []
        idx = token_index
        while len(words) < 4 and idx < len(tokens):
            tok = tokens[idx]
            if tok.isspace():
                break
            words.append(tok)
            if self._context_after(tok) != "word":
                break
            if idx + 1 < len(tokens) and tokens[idx + 1] == " ":
                idx += 2
            else:
                break
        if not words:
            return None

        match_pos: Optional[int] = None
        draft_word = ""
        for k, tok in enumerate(words):
            lead, core, trail = self._split_word_core(tok)
            alt = em.draft_synonym_for(core, self._rng)
            if alt is not None:
                match_pos = k
                draft_word = f"{lead}{alt}{trail}"
                break
        if match_pos is None:
            return None

        # Optionally type 1-2 following target words before revising the phrasing.
        end_word_idx = match_pos
        if (
            match_pos + 1 < len(words)
            and self._context_after(words[match_pos]) == "word"
            and self._rng.random() < 0.70
        ):
            end_word_idx = match_pos + 1
            if (
                match_pos + 2 < len(words)
                and self._context_after(words[match_pos + 1]) == "word"
                and self._rng.random() < 0.50
            ):
                end_word_idx = match_pos + 2

        chosen_words = words[:end_word_idx + 1]
        target_span = " ".join(chosen_words)
        span_len = len(target_span)
        if max_chars is not None and span_len > max_chars:
            return None
        if committed + span_len > len(text):
            return None
        if text[committed:committed + span_len] != target_span:
            return None

        prefix_words = chosen_words[:match_pos]
        prefix_str = (" ".join(prefix_words) + " ") if prefix_words else ""
        follow_words = chosen_words[match_pos + 1:]
        follow_str = (" " + " ".join(follow_words)) if follow_words else ""
        draft_tail = draft_word + follow_str
        target_tail = chosen_words[match_pos] + follow_str
        if draft_tail == target_tail:
            return None

        is_safe = self._grapheme_safe_fn()
        if not is_safe(text, committed, committed + span_len):
            return None
        draft = prefix_str + draft_tail
        if not is_safe(draft, 0, len(draft)):
            return None

        cut_index = committed + len(prefix_str)
        events: list[ScriptEvent] = [
            ScriptEvent(OP_TYPE, char=ch, role=ROLE_TEXT) for ch in draft
        ]
        events.extend(
            self._emit_revision_tail(
                text,
                cut_index=cut_index,
                delete_count=len(draft_tail),
                retyped=target_tail,
                structural=False,
                min_cut=min_cut,
                allow_overshoot=True,
            )
        )
        consumed_tokens = 2 * len(chosen_words) - 1
        return events, consumed_tokens, span_len, len(chosen_words), chosen_words[-1]

    def _clause_reconsideration_revision(
        self,
        text: str,
        tokens: list[str],
        token_index: int,
        committed: int,
        *,
        min_cut: int = 0,
        max_chars: Optional[int] = None,
    ) -> Optional[tuple[list[ScriptEvent], int, int, int, str]]:
        """At a comma or period within 2 upcoming words, type an alternate boundary."""
        words: list[str] = []
        idx = token_index
        while len(words) < 2 and idx < len(tokens):
            tok = tokens[idx]
            if tok.isspace():
                break
            words.append(tok)
            if tok.endswith((",", ".")) or self._context_after(tok) != "word":
                break
            if idx + 1 < len(tokens) and tokens[idx + 1] == " ":
                idx += 2
            else:
                break
        if not words:
            return None

        last = words[-1]
        if len(last) < 2 or last[-1] not in (",", "."):
            return None
        ctx = self._context_after(last)
        if last[-1] == "." and ctx != "sentence":
            return None
        if last[-1] == "," and ctx != "clause":
            return None

        # Require a following space and ASCII word so the boundary is genuine.
        consumed_tokens = 2 * len(words) - 1
        after_tok_idx = token_index + consumed_tokens
        if (
            after_tok_idx + 1 >= len(tokens)
            or tokens[after_tok_idx] != " "
            or tokens[after_tok_idx + 1].isspace()
            or not tokens[after_tok_idx + 1][0].isascii()
            or not tokens[after_tok_idx + 1][0].isalpha()
        ):
            return None

        target_span = " ".join(words)
        span_len = len(target_span)
        if max_chars is not None and span_len > max_chars:
            return None
        if committed + span_len > len(text):
            return None
        if text[committed:committed + span_len] != target_span:
            return None

        is_safe = self._grapheme_safe_fn()
        if not is_safe(text, committed, committed + span_len):
            return None

        stem_prefix = target_span[:-1]
        target_punct = target_span[-1]
        if target_punct == ",":
            alt_boundary = ". " + self._rng.choice(_COMMA_TO_SENTENCE_STARTERS)
        else:
            alt_boundary = self._rng.choice(_PERIOD_TO_CLAUSE_DRAFTS)

        draft = stem_prefix + alt_boundary
        if not is_safe(draft, 0, len(draft)):
            return None

        cut_index = committed + len(stem_prefix)
        events: list[ScriptEvent] = [
            ScriptEvent(OP_TYPE, char=ch, role=ROLE_TEXT) for ch in draft
        ]
        events.extend(
            self._emit_revision_tail(
                text,
                cut_index=cut_index,
                delete_count=len(alt_boundary),
                retyped=target_punct,
                structural=False,
                min_cut=min_cut,
                allow_overshoot=True,
            )
        )
        return events, consumed_tokens, span_len, len(words), last

    def _plan_structural_draft(
        self,
        text: str,
        tokens: list[str],
        token_index: int,
        committed: int,
        chars_this_session: int,
        session_limit: int,
        *,
        use_typographic_apostrophe: bool = False,
    ) -> Optional[dict]:
        """Plan a non-verbatim sentence-scale revision (synonym draft or causal typo).

        Scans forward to the end of the current in-session sentence; if
        eligible, returns a plan dict specifying a divergence point inside the
        sentence so the writer types an alternate draft or subtle typo,
        continues to the sentence boundary, pauses to re-read, backspaces to
        the divergence, and retypes cleanly.
        """
        em = self._error_models
        if em is None:
            return None

        # Scan forward for the closing token of this sentence.
        scan_tok = token_index
        scan_pos = committed
        word_spans: list[tuple[int, int, int, str]] = []
        sent_end_tok: Optional[int] = None
        sent_end_char: Optional[int] = None
        while scan_tok < len(tokens):
            tok = tokens[scan_tok]
            if tok.isspace():
                if _is_newline(tok):
                    return None
                scan_pos += len(tok)
                scan_tok += 1
                continue
            w_start = scan_pos
            w_end = scan_pos + len(tok)
            word_spans.append((scan_tok, w_start, w_end, tok))
            scan_pos = w_end
            if self._context_after(tok) == "sentence":
                sent_end_tok = scan_tok
                sent_end_char = w_end
                break
            scan_tok += 1

        if sent_end_tok is None or sent_end_char is None:
            return None
        sent_len = sent_end_char - committed
        if sent_len < 12:
            return None
        if chars_this_session + sent_len >= session_limit:
            return None

        is_safe = self._grapheme_safe_fn()

        # Candidate 1: Synonym / register draft word within the trailing 8..65 chars.
        syn_candidates: list[tuple[int, int, str]] = []
        win_lo = max(committed, sent_end_char - 65)
        win_hi = sent_end_char - 6
        for _t_idx, w_start, w_end, tok in word_spans:
            if w_start < win_lo or w_start > win_hi:
                continue
            lead, core, trail = self._split_word_core(tok)
            alt = em.draft_synonym_for(core, self._rng)
            if alt is None:
                continue
            draft_word = f"{lead}{alt}{trail}"
            if (
                draft_word != tok
                and is_safe(text, w_start, sent_end_char)
                and is_safe(draft_word, 0, len(draft_word))
            ):
                syn_candidates.append((w_start, w_end, draft_word))

        # Candidate 2: Delayed causal subtle typo 8..28 chars before sentence end.
        typo_lo = max(committed, sent_end_char - 28)
        typo_hi = max(committed, sent_end_char - 8)
        if typo_hi <= typo_lo:
            typo_hi = max(committed, sent_end_char - 4)
        typo_candidates: list[tuple[int, int, str]] = []
        causal_kinds = (
            KIND_NEIGHBOR,
            em.KIND_EXCHANGE,
            em.KIND_OMISSION,
            em.KIND_LEXICAL_SLIP,
        )
        for _t_idx, w_start, w_end, _tok in word_spans:
            if w_end <= typo_lo or w_start >= typo_hi:
                continue
            for idx in range(max(w_start, typo_lo), min(w_end, typo_hi)):
                edits = em.extended_candidate_edits(
                    text, idx, neighbor_keys=NEIGHBOR_KEYS
                )
                lex = em.lexical_slip_candidate(
                    text,
                    idx,
                    rng=self._rng,
                    use_typographic_apostrophe=use_typographic_apostrophe,
                )
                if lex is not None:
                    edits.append(lex)
                for ed in edits:
                    if ed.kind not in causal_kinds:
                        continue
                    ed_end = ed.index + len(ed.intended)
                    if ed_end > w_end:
                        continue
                    if " " in ed.intended or " " in ed.typed:
                        continue
                    if (
                        ed.typed != ed.intended
                        and is_safe(text, ed.index, sent_end_char)
                        and is_safe(ed.typed, 0, len(ed.typed))
                    ):
                        typo_candidates.append((ed.index, ed_end, ed.typed))

        choices: list[tuple[str, list[tuple[int, int, str]]]] = []
        if syn_candidates:
            choices.append(("synonym", syn_candidates))
        if typo_candidates:
            choices.append(("causal_typo", typo_candidates))
        if not choices:
            return None

        mode, pool = self._rng.choice(choices)
        draft_start, draft_end, draft_typed = self._rng.choice(pool)
        return {
            "mode": mode,
            "draft_start": draft_start,
            "draft_end": draft_end,
            "draft_typed": draft_typed,
            "sent_end_tok": sent_end_tok,
            "sent_end_char": sent_end_char,
            "planted": False,
            "extra_chars": len(draft_typed) - (draft_end - draft_start),
        }

    def _place_boundary_pauses(self, events: list[ScriptEvent]) -> None:
        """Place rich-mode planning pauses on either side of a single space."""
        # A bounded per-writer tendency, not an empirical population estimate.
        after_space = 0.20 + 0.60 * self._placement_rng.betavariate(2.0, 2.0)
        for i in range(1, len(events) - 2):
            pause = events[i]
            if pause.op != OP_PAUSE or pause.tag not in ("boundary_clause", "boundary_sentence"):
                continue
            space, following = events[i + 1], events[i + 2]
            if (
                space.op == OP_TYPE and space.char == " "
                and following.op == OP_TYPE and following.char
                and not following.char.isspace()
                and following.role == ROLE_TEXT
                and self._placement_rng.random() < after_space
            ):
                events[i], events[i + 1] = space, pause

    # -- script construction -------------------------------------------------

    def generate_script(self, text: str) -> list[ScriptEvent]:
        """Build the full writing-process script for `text`.

        Guarantees `replay(result) == text`.
        """
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        self.error_kinds.clear()
        events: list[ScriptEvent] = []
        if not text:
            return events

        tokens = tokenize(text)
        essay = None
        if self.composition == "essay":
            from typepyyy.essay import EssayPlanner

            essay = EssayPlanner(self._essay_seed, self.structural_revision_rate)
        doc_typographic_apostrophe = (
            self._error_models.TYPOGRAPHIC_APOSTROPHE in text and "'" not in text
            if self._error_models is not None
            else False
        )

        burst_limit, is_r_burst = self._burst_limit()
        words_in_burst = 0

        session_limit = self.session_chars or self._next_session_length()
        chars_this_session = 0

        committed = 0
        burst_start = 0
        para_floor = 0
        pending_burst_start = True

        pending_context: Optional[str] = None
        newlines_since_word = 0
        paragraph_paused = False
        just_paused_boundary = False

        # Track within-document word frequencies for smooth lexical novelty.
        seen_words: dict[str, int] = {}

        # Track completed sentence spans (start, end) within the current
        # session so structural revisions stay inside the current session and
        # _paragraph_trailing inspects only inter-sentence whitespace.
        sentence_spans: list[tuple[int, int]] = []
        current_sentence_start: Optional[int] = None
        sentence_opens = True
        # None means no decision yet. True schedules a retrospective
        # revision, False means no revision or an already planned draft.
        structural_retype: Optional[bool] = None
        active_sentence_draft: Optional[dict] = None

        # Non-zero when a cross-space error (space_swap/space_omit/word-final
        # omission) already typed the leading characters of the next word.
        resume_word_pos = 0

        token_index = 0
        while token_index < len(tokens):
            piece = tokens[token_index]
            is_whitespace = piece.isspace()

            if is_whitespace:
                # Treat CRLF as one indivisible logical newline so pauses and
                # session gaps never split \r from \n.
                is_crlf = (
                    piece == "\r"
                    and token_index + 1 < len(tokens)
                    and tokens[token_index + 1] == "\n"
                )
                unit_chars = ("\r", "\n") if is_crlf else (piece,)
                unit_is_newline = is_crlf or _is_newline(piece)
                next_idx = token_index + (2 if is_crlf else 1)
                next_is_newline = next_idx < len(tokens) and _is_newline(
                    tokens[next_idx]
                )

                if unit_is_newline:
                    newlines_since_word += 1

                if pending_context is not None:
                    context = pending_context
                    pending_context = None
                else:
                    context = "word"

                if essay and context == "sentence" and essay.review(
                    text, current_sentence_start, committed, events
                ):
                    # One review replaces the regular sentence/paragraph pause.
                    context = "word"
                    just_paused_boundary = True
                    paragraph_paused = True
                    pending_burst_start = True
                    words_in_burst = 0
                    burst_limit, is_r_burst = self._burst_limit()

                is_paragraph_break = unit_is_newline and (
                    newlines_since_word >= 2 or piece == "\u2029"
                )
                if is_paragraph_break:
                    # A blank line ends any unpunctuated heading/line above it
                    # and keeps R-bursts from deleting back across paragraphs.
                    sentence_opens = True
                    structural_retype = None
                    pending_burst_start = True

                # Rich-mode space omission between two plain words ("the cat" -> "thec").
                if (
                    self.typo_model == "rich"
                    and piece == " "
                    and context == "word"
                    and not just_paused_boundary
                    and active_sentence_draft is None
                    and token_index + 1 < len(tokens)
                    and not tokens[token_index + 1].isspace()
                    and chars_this_session + 2 < session_limit
                    and words_in_burst < burst_limit
                ):
                    effective_rate = self._effective_typo_rate(chars_this_session)
                    sp_edit = self._rich_error(
                        text,
                        committed,
                        effective_rate,
                        use_typographic_apostrophe=doc_typographic_apostrophe,
                    )
                    if sp_edit is not None and sp_edit.kind == self._error_models.KIND_SPACE_OMIT:
                        em = self._error_models
                        next_word = tokens[token_index + 1]
                        next_w_end = committed + 1 + len(next_word)
                        spillover = self._choose_spillover(
                            text,
                            sp_edit,
                            committed + 1,
                            False,
                            next_word_end=next_w_end,
                        )
                        reaction_ms = self._sample_rich_reaction_ms()
                        prefix_len = em.minimal_correction_prefix_len(
                            sp_edit, instant_stutter_single_delete=True
                        )
                        del_count = (len(sp_edit.typed) - prefix_len) + len(spillover)
                        reorient_ms = self._sample_rich_reorient_ms(del_count)
                        events.extend(
                            em.delayed_correction_events(
                                sp_edit,
                                spillover,
                                reaction_ms,
                                reorient_pause_ms=reorient_ms,
                                instant_stutter_single_delete=True,
                            )
                        )
                        self.error_kinds[sp_edit.kind] = (
                            self.error_kinds.get(sp_edit.kind, 0) + 1
                        )
                        total_consumed = len(sp_edit.intended) + len(spillover)
                        committed += total_consumed
                        chars_this_session += total_consumed
                        resume_word_pos = total_consumed - 1
                        token_index += 1
                        continue

                if self._rng.random() < BOUNDARY_PAUSE_PROBABILITIES.get(
                    context, 0.0
                ):
                    events.append(
                        ScriptEvent(
                            OP_PAUSE,
                            duration_ms=self._pause_ms(context),
                            tag=_BOUNDARY_PAUSE_TAGS.get(context, "boundary_word"),
                        )
                    )
                    if context == "sentence":
                        just_paused_boundary = True

                for ch in unit_chars:
                    events.append(ScriptEvent(OP_TYPE, char=ch))
                    committed += 1
                    chars_this_session += 1

                if (
                    is_paragraph_break
                    and not paragraph_paused
                    and not next_is_newline
                    and next_idx < len(tokens)
                ):
                    if self._rng.random() < BOUNDARY_PAUSE_PROBABILITIES.get(
                        "paragraph", 0.0
                    ):
                        events.append(
                            ScriptEvent(
                                OP_PAUSE,
                                duration_ms=self._pause_ms("paragraph"),
                                tag=_BOUNDARY_PAUSE_TAGS["paragraph"],
                            )
                        )
                        just_paused_boundary = True
                    paragraph_paused = True

                token_index = next_idx
                continue

            # Word token.
            resuming_mid_word = resume_word_pos > 0
            start_pos = resume_word_pos
            resume_word_pos = 0

            just_had_session_gap = False
            if (
                not resuming_mid_word
                and active_sentence_draft is None
                and chars_this_session >= session_limit
            ):
                events.append(
                    ScriptEvent(
                        OP_SESSION_GAP,
                        duration_ms=self._sample_session_gap_ms(),
                    )
                )
                chars_this_session = 0
                session_limit = self.session_chars or self._next_session_length()
                pending_context = None
                just_paused_boundary = False
                just_had_session_gap = True
                burst_limit, is_r_burst = self._burst_limit()
                words_in_burst = 0
                burst_start = committed
                para_floor = committed
                pending_burst_start = False
                # Structural revisions cannot reach back across a session gap.
                sentence_spans.clear()
                current_sentence_start = None
                sentence_opens = True
                structural_retype = None

            newlines_since_word = 0
            paragraph_paused = False

            if pending_burst_start and not resuming_mid_word:
                burst_start = committed
                para_floor = committed
                pending_burst_start = False

            word_opens_sentence = sentence_opens and not resuming_mid_word
            if word_opens_sentence:
                current_sentence_start = committed
                sentence_opens = False
                structural_retype = None

            just_paused_or_revised = just_paused_boundary or just_had_session_gap
            if (
                not resuming_mid_word
                and active_sentence_draft is None
                and words_in_burst >= burst_limit
            ):
                did_revision = False
                consumed_proactive: Optional[
                    tuple[list[ScriptEvent], int, int, int, str]
                ] = None
                if is_r_burst and committed > burst_start:
                    rev_events: list[ScriptEvent] = []
                    if self.typo_model == "rich":
                        max_proactive = (
                            max(0, session_limit - chars_this_session)
                            if self.session_chars is not None
                            else None
                        )
                        strategy = self._rng.choices(
                            (
                                "lookahead",
                                "synonym",
                                "false_start",
                                "clause",
                                "verbatim",
                            ),
                            weights=(0.30, 0.28, 0.25, 0.12, _RICH_VERBATIM_R_BURST_PROB),
                            k=1,
                        )[0]
                        order = (
                            [strategy]
                            + [
                                s
                                for s in (
                                    "synonym",
                                    "lookahead",
                                    "clause",
                                    "false_start",
                                    "verbatim",
                                )
                                if s != strategy
                            ]
                        )
                        for cand in order:
                            if cand == "lookahead":
                                res = self._lookahead_skip_revision(
                                    text,
                                    tokens,
                                    token_index,
                                    committed,
                                    min_cut=para_floor,
                                    max_chars=max_proactive,
                                )
                                if res is not None:
                                    consumed_proactive = res
                                    break
                            elif cand == "synonym":
                                res = self._synonym_draft_revision(
                                    text,
                                    tokens,
                                    token_index,
                                    committed,
                                    min_cut=para_floor,
                                    max_chars=max_proactive,
                                )
                                if res is not None:
                                    consumed_proactive = res
                                    break
                            elif cand == "clause":
                                res = self._clause_reconsideration_revision(
                                    text,
                                    tokens,
                                    token_index,
                                    committed,
                                    min_cut=para_floor,
                                    max_chars=max_proactive,
                                )
                                if res is not None:
                                    consumed_proactive = res
                                    break
                            elif cand == "false_start":
                                rev_events = self._false_start_revision(
                                    piece, sentence_opens=word_opens_sentence
                                )
                                if rev_events:
                                    break
                            elif essay is None:
                                rev_events = self._revise(
                                    text,
                                    burst_start,
                                    committed,
                                    min_cut=para_floor,
                                )
                                if rev_events:
                                    break
                    elif essay:
                        rev_events = self._false_start_revision(
                            piece, sentence_opens=word_opens_sentence
                        )
                    else:
                        rev_events = self._revise(
                            text, burst_start, committed, min_cut=para_floor
                        )

                    if consumed_proactive is not None:
                        (
                            p_events,
                            consumed_toks,
                            consumed_chars,
                            _consumed_words,
                            last_piece,
                        ) = consumed_proactive
                        events.extend(p_events)
                        for idx_w in range(
                            token_index, token_index + consumed_toks, 2
                        ):
                            _, w_core, _ = self._split_word_core(tokens[idx_w])
                            if w_core:
                                w_key = w_core.lower().replace("\u2019", "'")
                                seen_words[w_key] = seen_words.get(w_key, 0) + 1
                        committed += consumed_chars
                        chars_this_session += consumed_chars
                        burst_limit, is_r_burst = self._burst_limit()
                        words_in_burst = 0
                        burst_start = committed
                        just_paused_boundary = False
                        pending_context = self._context_after(last_piece)
                        if word_opens_sentence:
                            # This sentence already opened with a planned draft.
                            # Don't fall back to a second, verbatim structural wipe.
                            structural_retype = False
                        if pending_context == "sentence":
                            if current_sentence_start is not None:
                                sentence_spans.append(
                                    (current_sentence_start, committed)
                                )
                            sentence_opens = True
                            structural_retype = None
                        token_index += consumed_toks
                        continue

                    if rev_events:
                        events.extend(rev_events)
                        did_revision = True

                if not did_revision and not just_paused_boundary:
                    events.append(
                        ScriptEvent(
                            OP_PAUSE,
                            duration_ms=self._pause_ms("burst_end"),
                            tag="burst_end",
                        )
                    )
                burst_limit, is_r_burst = self._burst_limit()
                words_in_burst = 0
                burst_start = committed
                just_paused_or_revised = True

            just_paused_boundary = False

            # Decide once per sentence. If the draft is too short or has
            # no safe alternative, keep the original decision for the fallback.
            if (
                essay is None
                and self.typo_model == "rich"
                and word_opens_sentence
                and active_sentence_draft is None
                and self.structural_revision_rate > 0.0
            ):
                structural_retype = self._rng.random() < self.structural_revision_rate
                if structural_retype and self._rng.random() >= _RICH_VERBATIM_STRUCTURAL_PROB:
                    active_sentence_draft = self._plan_structural_draft(
                        text,
                        tokens,
                        token_index,
                        committed,
                        chars_this_session,
                        session_limit,
                        use_typographic_apostrophe=doc_typographic_apostrophe,
                    )
                    structural_retype = active_sentence_draft is None

            # Smooth continuous lexical-load pre-word hesitation in rich mode.
            _, piece_core, _ = self._split_word_core(piece)
            piece_key = piece_core.lower().replace("\u2019", "'") if piece_core else ""
            prior_word_count = seen_words.get(piece_key, 0) if piece_key else 0
            if (
                not resuming_mid_word
                and self.typo_model == "rich"
                and committed > 0
                and not just_paused_or_revised
                and (not events or events[-1].op not in (OP_PAUSE, OP_SESSION_GAP))
            ):
                load_pause = self._maybe_word_load_pause(
                    piece,
                    seen_count=prior_word_count,
                    sentence_opens=word_opens_sentence,
                )
                if load_pause is not None:
                    events.append(load_pause)
            if piece_key and not resuming_mid_word:
                seen_words[piece_key] = prior_word_count + 1

            word_start = committed - start_pos
            word_end = word_start + len(piece)
            word_context = self._context_after(piece)
            consumed_trailing_space = False
            consumed_next_word_chars = 0
            pos = start_pos
            while pos < len(piece):
                # Emit planted sentence-level non-verbatim draft / causal typo.
                if (
                    active_sentence_draft is not None
                    and not active_sentence_draft["planted"]
                    and committed == active_sentence_draft["draft_start"]
                ):
                    draft_typed = active_sentence_draft["draft_typed"]
                    draft_span = (
                        active_sentence_draft["draft_end"]
                        - active_sentence_draft["draft_start"]
                    )
                    events.extend(
                        ScriptEvent(OP_TYPE, char=ch, role=ROLE_TEXT)
                        for ch in draft_typed
                    )
                    active_sentence_draft["planted"] = True
                    committed += draft_span
                    chars_this_session += draft_span
                    pos += draft_span
                    continue

                char = piece[pos]

                if self.typo_model == "rich":
                    # Avoid local typos overlapping a pending sentence draft span.
                    skip_local = (
                        active_sentence_draft is not None
                        and not active_sentence_draft["planted"]
                        and committed <= active_sentence_draft["draft_start"]
                        and word_end > active_sentence_draft["draft_start"]
                    )
                    effective_rate = self._effective_typo_rate(chars_this_session)
                    edit = (
                        None
                        if skip_local
                        else self._rich_error(
                            text,
                            committed,
                            effective_rate,
                            use_typographic_apostrophe=doc_typographic_apostrophe,
                            allow_cross_word=(
                                active_sentence_draft is None
                                and token_index + 1 < len(tokens)
                                and tokens[token_index + 1] == " "
                                and word_context == "word"
                                and chars_this_session + 2 < session_limit
                            ),
                        )
                    )
                    if edit is not None:
                        em = self._error_models
                        allow_space = (
                            active_sentence_draft is None
                            and token_index + 1 < len(tokens)
                            and tokens[token_index + 1] == " "
                            and word_context == "word"
                        )
                        next_word_end: Optional[int] = None
                        if (
                            allow_space
                            and token_index + 2 < len(tokens)
                            and not tokens[token_index + 2].isspace()
                            and chars_this_session + len(piece) + 3 < session_limit
                            and words_in_burst + 1 < burst_limit
                        ):
                            next_word_end = (
                                word_end + 1 + len(tokens[token_index + 2])
                            )
                        spillover = self._choose_spillover(
                            text,
                            edit,
                            word_end,
                            allow_space,
                            next_word_end=next_word_end,
                        )
                        reaction_ms = self._sample_rich_reaction_ms()
                        prefix_len = em.minimal_correction_prefix_len(
                            edit, instant_stutter_single_delete=True
                        )
                        del_count = (len(edit.typed) - prefix_len) + len(spillover)
                        retype_len = (len(edit.intended) - prefix_len) + len(spillover)
                        reorient_ms = (
                            0.0
                            if retype_len == 0
                            else self._sample_rich_reorient_ms(del_count)
                        )
                        events.extend(
                            em.delayed_correction_events(
                                edit,
                                spillover,
                                reaction_ms,
                                reorient_pause_ms=reorient_ms,
                                instant_stutter_single_delete=True,
                            )
                        )
                        self.error_kinds[edit.kind] = (
                            self.error_kinds.get(edit.kind, 0) + 1
                        )
                        total_consumed = len(edit.intended) + len(spillover)
                        committed += total_consumed
                        chars_this_session += total_consumed
                        if committed > word_end:
                            consumed_trailing_space = True
                            consumed_next_word_chars = committed - (word_end + 1)
                            pos = len(piece)
                        else:
                            pos += total_consumed
                    else:
                        events.append(ScriptEvent(OP_TYPE, char=char))
                        committed += 1
                        chars_this_session += 1
                        pos += 1
                    continue

                typo = self._maybe_typo(char, text=text, index=committed)
                if typo is not None:
                    self.error_kinds[KIND_NEIGHBOR] = (
                        self.error_kinds.get(KIND_NEIGHBOR, 0) + 1
                    )
                    events.append(
                        ScriptEvent(OP_TYPE, char=typo, role=ROLE_TYPO)
                    )
                    events.append(
                        ScriptEvent(
                            OP_PAUSE,
                            duration_ms=self._sample_neighbor_reaction_ms(),
                            role=ROLE_TYPO,
                            tag="typo_detect",
                        )
                    )
                    events.append(
                        ScriptEvent(
                            OP_DELETE,
                            count=1,
                            role=ROLE_CORRECTION,
                            tag="typo_backspace",
                        )
                    )
                    events.append(
                        ScriptEvent(OP_TYPE, char=char, role=ROLE_CORRECTION)
                    )
                else:
                    events.append(ScriptEvent(OP_TYPE, char=char))
                committed += 1
                chars_this_session += 1
                pos += 1

            words_in_burst += 1
            if consumed_trailing_space:
                pending_context = None
                resume_word_pos = consumed_next_word_chars
                token_index += 2
                continue

            pending_context = word_context
            if pending_context == "sentence":
                if current_sentence_start is not None:
                    sentence_spans.append((current_sentence_start, committed))
                sentence_opens = True

            # Execute planned non-verbatim sentence-level structural repair.
            if (
                active_sentence_draft is not None
                and token_index == active_sentence_draft["sent_end_tok"]
            ):
                if active_sentence_draft["planted"]:
                    d_start = active_sentence_draft["draft_start"]
                    d_end_char = active_sentence_draft["sent_end_char"]
                    del_count = (
                        (d_end_char - d_start)
                        + active_sentence_draft["extra_chars"]
                    )
                    retyped = text[d_start:d_end_char]
                    events.extend(
                        self._emit_revision_tail(
                            text,
                            cut_index=d_start,
                            delete_count=del_count,
                            retyped=retyped,
                            structural=True,
                            min_cut=para_floor,
                            allow_overshoot=True,
                        )
                    )
                    burst_limit, is_r_burst = self._burst_limit()
                    words_in_burst = 0
                    burst_start = committed
                    pending_burst_start = True
                active_sentence_draft = None
                structural_retype = None
                token_index += 1
                continue

            if (
                essay is None
                and pending_context == "sentence"
                and self.structural_revision_rate > 0.0
                and sentence_spans
                and committed > sentence_spans[-1][0]
                and (
                    structural_retype
                    if structural_retype is not None
                    else self._rng.random() < self.structural_revision_rate
                )
            ):
                curr_start, _curr_end = sentence_spans[-1]
                span_start = curr_start
                if len(sentence_spans) > 1:
                    prev_start, prev_end = sentence_spans[-2]
                    if (
                        self._paragraph_trailing(text, prev_end, curr_start)
                        and self._rng.random() < STRUCTURAL_BACK_ACROSS_PARAGRAPH
                        and self._grapheme_safe_fn()(text, prev_start, committed)
                    ):
                        span_start = prev_start
                rev_events = self._revise(
                    text,
                    span_start,
                    committed,
                    1.0,
                    structural=True,
                    min_cut=span_start,
                )
                if rev_events:
                    events.extend(rev_events)
                    burst_limit, is_r_burst = self._burst_limit()
                    words_in_burst = 0
                    burst_start = committed
                    pending_burst_start = True

            token_index += 1

        if essay and pending_context == "sentence":
            essay.review(text, current_sentence_start, committed, events)
        if self.typo_model == "rich":
            self._place_boundary_pauses(events)
        return events

    def _sample_session_gap_ms(self) -> float:
        minutes = self._rng.choices(
            SESSION_GAP_MINUTES, weights=SESSION_GAP_WEIGHTS
        )[0]
        minutes *= self._rng.uniform(0.85, 1.15)
        return min(minutes * 60_000.0, MAX_SILENCE_MS)

    def _snap_delete_count(
        self, text: str, span_start: int, committed: int, raw_count: int
    ) -> int:
        """Snap an R-burst delete span to the nearest grapheme-safe word boundary."""
        span = committed - span_start
        target_cut = committed - raw_count
        is_safe = self._grapheme_safe_fn()
        boundaries: list[int] = []
        for idx in range(span_start, committed):
            is_word_start = idx == span_start or (
                text[idx - 1].isspace() and not text[idx].isspace()
            )
            if not is_word_start:
                continue
            if not is_safe(text, idx, committed):
                continue
            boundaries.append(idx)
        if not boundaries:
            return 0
        best_cut = min(boundaries, key=lambda pos: (abs(pos - target_cut), pos))
        return max(1, min(span, committed - best_cut))

    def _revise(
        self,
        text: str,
        span_start: int,
        committed: int,
        fraction: Optional[float] = None,
        *,
        structural: bool = False,
        min_cut: Optional[int] = None,
    ) -> list[ScriptEvent]:
        """Delete back over a span of the target text and retype it."""
        span = committed - span_start
        if span <= 0:
            return []

        snap_to_word = fraction is None and self.typo_model == "rich"
        if fraction is None:
            fraction = self._rng.uniform(*REVISION_FRACTION_RANGE)
        delete_count = max(1, min(span, round(span * fraction)))
        if snap_to_word:
            delete_count = self._snap_delete_count(
                text, span_start, committed, delete_count
            )
            if delete_count <= 0:
                return []

        cut_index = committed - delete_count
        if not self._grapheme_safe_fn()(text, cut_index, committed):
            return []

        retyped = text[cut_index:committed]
        if not retyped:
            return []

        floor = span_start if min_cut is None else min_cut
        return self._emit_revision_tail(
            text,
            cut_index=cut_index,
            delete_count=delete_count,
            retyped=retyped,
            structural=structural,
            min_cut=floor,
            allow_overshoot=(self.typo_model == "rich"),
        )

    def verify_script(self, text: str, events: list[ScriptEvent]) -> bool:
        """True if replaying `events` reproduces `text` exactly."""
        try:
            return replay(events) == text
        except ValueError:
            return False
