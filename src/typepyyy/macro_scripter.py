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

# Chenoweth & Hayes burst lengths, in words.
P_BURST_RANGE = (8, 13)
R_BURST_RANGE = (3, 7)
R_BURST_PROBABILITY = 0.20

# Probability, rolled at each completed sentence, that the writer deletes the
# whole sentence back and retypes it verbatim.
STRUCTURAL_REVISION_RATE = 0.08

# When a structural revision fires and the previous sentence was the trailing
# sentence of the paragraph before this one, the chance the writer reaches
# back over the paragraph break to rework that sentence instead.
STRUCTURAL_BACK_ACROSS_PARAGRAPH = 0.3

# Lognormal pause parameters (mu, sigma) on log-milliseconds. Medians are
# exp(mu): 90ms, 181ms, 493ms, 1097ms respectively.
PAUSE_WORD = (4.5, 0.4)
PAUSE_CLAUSE = (5.2, 0.5)
PAUSE_SENTENCE = (6.2, 0.6)
PAUSE_PARAGRAPH = (7.0, 0.7)

# How often a syntactic boundary inside a burst actually becomes a PAUSE op.
BOUNDARY_PAUSE_PROBABILITIES = {
    "clause": 0.2,
    "sentence": 0.4,
    "paragraph": 1.0,
}

# Hard ceiling on any single recorded silence - thinking pause or session
# gap - in milliseconds (15 minutes).
MAX_SILENCE_MS = 900_000.0

# Reaction time before noticing and fixing a typo, ms.
TYPO_REACTION_RANGE = (300.0, 800.0)

# Pause before beginning a revision, and before retyping after one.
REVISION_PAUSE_RANGE = (400.0, 1500.0)

TYPO_RATE = 0.03

TYPO_MODELS = ("neighbor", "rich")
TYPO_MODEL_DEFAULT = "neighbor"

KIND_NEIGHBOR = "neighbor"

# Fraction of a completed R-burst that gets deleted and retyped.
REVISION_FRACTION_RANGE = (0.4, 1.0)

# A writing session runs 20-90 minutes at nominal composition rate.
SESSION_MINUTES_RANGE = (20.0, 90.0)
NOMINAL_COMPOSITION_CPM = 160.0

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

_OPENING_PUNCTUATION = "\"'([{\u00ab\u2018\u201c"
_CLOSING_PUNCTUATION = frozenset("\"')}]\u00bb\u2019\u201d")
_DOTTED_INITIALISM_RE = re.compile(r"^(?:[a-z]\.){2,}$")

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
# at each position). Novices skew toward neighbor substitutions and omissions;
# experts skew toward rollover transpositions, sticky Shift, and hand mirrors.
_RICH_KIND_WEIGHTS: dict[str, dict[str, float]] = {
    "novice": {
        KIND_NEIGHBOR: 0.42,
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
    },
    "slow": {
        KIND_NEIGHBOR: 0.38,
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
    },
    "average": {
        KIND_NEIGHBOR: 0.32,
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
    },
    "fast": {
        KIND_NEIGHBOR: 0.24,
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
    },
    "expert": {
        KIND_NEIGHBOR: 0.18,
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

# False-start / abandoned-phrasing revisions on a fraction of rich-mode R-bursts.
_FALSE_START_PROBABILITY = 0.35
_FALSE_START_LOWER = (
    "that ", "which ", "really ", "quite ", "rather ", "actually ", "perhaps ",
    "simply ", "mostly ", "almost ", "maybe ", "in fact ", "just ", "often ",
)
_FALSE_START_UPPER = (
    "However ", "Actually ", "Perhaps ", "While ", "Rather ", "Instead ",
    "Although ", "In fact ", "Because ", "Meanwhile ", "Still ", "Usually ",
)

# Cognitive-load pre-word hesitation before long/complex tokens in rich mode.
_WORD_LOAD_MIN_LEN = 9
_WORD_LOAD_LOGNORMAL = (5.05, 0.38)

# Mild within-session typo-rate inflation in rich mode (resets on SESSION_GAP).
_SESSION_FATIGUE_PER_1K_CHARS = 0.04
_SESSION_FATIGUE_MAX_BOOST = 0.30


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
    ):
        seed = validate_seed(seed)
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
        """Sample a pause appropriate to what was just typed."""
        if context == "paragraph":
            mu, sigma = PAUSE_PARAGRAPH
        elif context == "sentence":
            mu, sigma = PAUSE_SENTENCE
        elif context == "clause":
            mu, sigma = PAUSE_CLAUSE
        else:
            mu, sigma = PAUSE_WORD
        return min(self._rng.lognormvariate(mu, sigma), MAX_SILENCE_MS)

    def _next_session_length(self) -> int:
        minutes = self._rng.uniform(*SESSION_MINUTES_RANGE)
        return int(minutes * NOMINAL_COMPOSITION_CPM)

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
    ):
        """One planned error at `text[index]` under the rich model, or None."""
        rate = self.typo_rate if effective_rate is None else effective_rate
        if self._rng.random() >= rate:
            return None
        em = self._error_models
        candidates = em.extended_candidate_edits(
            text, index, neighbor_keys=NEIGHBOR_KEYS
        )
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

        weights_table = _RICH_KIND_WEIGHTS.get(
            self.profile, _RICH_KIND_WEIGHTS["average"]
        )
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
    ) -> str:
        """Choose 0-4 grapheme-safe spillover chars typed before noticing `edit`."""
        em = self._error_models
        after_edit = edit.index + len(edit.intended)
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

    def _burst_limit(self) -> tuple[int, bool]:
        """Return (word_limit, is_revision_burst) for the next burst."""
        if self.typo_model == "rich":
            r_range = _RICH_R_BURST_RANGES.get(self.profile, R_BURST_RANGE)
            p_range = self._p_burst_range
        else:
            r_range = R_BURST_RANGE
            p_range = P_BURST_RANGE
        if self._rng.random() < self.r_burst_probability:
            return self._rng.randint(*r_range), True
        return self._rng.randint(*p_range), False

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
        return "\n\n" in between or "\u2029" in between

    def _maybe_word_load_pause(self, piece: str) -> Optional[ScriptEvent]:
        """Brief pre-word cognitive hesitation before long/complex tokens."""
        if len(piece) < _WORD_LOAD_MIN_LEN or not any(ch.isalpha() for ch in piece):
            return None
        prob = min(0.65, 0.30 + 0.03 * (len(piece) - _WORD_LOAD_MIN_LEN))
        if self._rng.random() >= prob:
            return None
        duration = min(
            self._rng.lognormvariate(*_WORD_LOAD_LOGNORMAL), MAX_SILENCE_MS
        )
        return ScriptEvent(
            OP_PAUSE, duration_ms=duration, role=ROLE_TEXT, tag="word_load"
        )

    def _false_start_revision(
        self, upcoming_word: str, *, sentence_opens: bool = False
    ) -> list[ScriptEvent]:
        """Type a short abandoned phrasing, pause, and delete it completely."""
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
        if stripped_len >= 5 and self._rng.random() < 0.40:
            starter = starter[:self._rng.randint(3, stripped_len - 1)]

        events: list[ScriptEvent] = [
            ScriptEvent(OP_TYPE, char=ch, role=ROLE_TEXT) for ch in starter
        ]
        events.append(
            ScriptEvent(
                OP_PAUSE,
                duration_ms=self._rng.uniform(*REVISION_PAUSE_RANGE),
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
                duration_ms=self._rng.uniform(*REVISION_PAUSE_RANGE),
                role=ROLE_REVISION_RETYPE,
                tag="revision_retype",
            )
        )
        return events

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
        pending_burst_start = True

        pending_context: Optional[str] = None
        newlines_since_word = 0
        paragraph_paused = False
        just_paused_boundary = False

        # Track completed sentence spans (start, end) within the current
        # session so structural revisions stay inside the current session and
        # _paragraph_trailing inspects only inter-sentence whitespace.
        sentence_spans: list[tuple[int, int]] = []
        current_sentence_start: Optional[int] = None
        sentence_opens = True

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

                is_paragraph_break = unit_is_newline and (
                    newlines_since_word >= 2 or piece == "\u2029"
                )
                if is_paragraph_break:
                    # A blank line ends any unpunctuated heading/line above it
                    # and keeps R-bursts from deleting back across paragraphs.
                    sentence_opens = True
                    pending_burst_start = True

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

            # Word token. Check session boundaries before starting a word so a
            # session gap never fires before trailing whitespace or splits CRLF.
            just_had_session_gap = False
            if chars_this_session >= session_limit:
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
                pending_burst_start = False
                # Structural revisions cannot reach back across a session gap.
                sentence_spans.clear()
                current_sentence_start = None
                sentence_opens = True

            newlines_since_word = 0
            paragraph_paused = False

            if pending_burst_start:
                burst_start = committed
                pending_burst_start = False

            word_opens_sentence = sentence_opens
            if sentence_opens:
                current_sentence_start = committed
                sentence_opens = False

            just_paused_or_revised = just_paused_boundary or just_had_session_gap
            if words_in_burst >= burst_limit:
                did_revision = False
                if is_r_burst and committed > burst_start:
                    rev_events: list[ScriptEvent] = []
                    if (
                        self.typo_model == "rich"
                        and self._rng.random() < _FALSE_START_PROBABILITY
                    ):
                        rev_events = self._false_start_revision(
                            piece, sentence_opens=word_opens_sentence
                        )
                    if not rev_events:
                        rev_events = self._revise(text, burst_start, committed)
                    if rev_events:
                        events.extend(rev_events)
                        did_revision = True
                if not did_revision and not just_paused_boundary:
                    events.append(
                        ScriptEvent(
                            OP_PAUSE,
                            duration_ms=self._pause_ms("sentence"),
                            tag="burst_end",
                        )
                    )
                burst_limit, is_r_burst = self._burst_limit()
                words_in_burst = 0
                burst_start = committed
                just_paused_or_revised = True

            just_paused_boundary = False

            if (
                self.typo_model == "rich"
                and committed > 0
                and not just_paused_or_revised
                and (not events or events[-1].op not in (OP_PAUSE, OP_SESSION_GAP))
            ):
                load_pause = self._maybe_word_load_pause(piece)
                if load_pause is not None:
                    events.append(load_pause)

            word_end = committed + len(piece)
            consumed_trailing_space = False
            pos = 0
            while pos < len(piece):
                char = piece[pos]

                if self.typo_model == "rich":
                    effective_rate = self._effective_typo_rate(chars_this_session)
                    edit = self._rich_error(
                        text,
                        committed,
                        effective_rate,
                        use_typographic_apostrophe=doc_typographic_apostrophe,
                    )
                    if edit is not None:
                        em = self._error_models
                        allow_space = (
                            token_index + 1 < len(tokens)
                            and tokens[token_index + 1] == " "
                            and self._context_after(piece) == "word"
                        )
                        spillover = self._choose_spillover(
                            text, edit, word_end, allow_space
                        )
                        reaction_ms = self._sample_rich_reaction_ms()
                        is_instant_stutter = (
                            edit.kind == em.KIND_STUTTER
                            and spillover == ""
                            and len(edit.intended) == 1
                            and len(edit.typed) == 2
                            and edit.typed[0] == edit.intended
                            and edit.typed[1] == edit.intended
                        )
                        reorient_ms = (
                            0.0
                            if is_instant_stutter
                            else self._sample_rich_reorient_ms(
                                len(edit.typed) + len(spillover)
                            )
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
                            duration_ms=self._rng.uniform(*TYPO_REACTION_RANGE),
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
                token_index += 2
                continue

            pending_context = self._context_after(piece)
            if pending_context == "sentence":
                if current_sentence_start is not None:
                    sentence_spans.append((current_sentence_start, committed))
                sentence_opens = True

            if (
                pending_context == "sentence"
                and self.structural_revision_rate > 0.0
                and sentence_spans
                and committed > sentence_spans[-1][0]
                and self._rng.random() < self.structural_revision_rate
            ):
                curr_start, _curr_end = sentence_spans[-1]
                span_start = curr_start
                if len(sentence_spans) > 1:
                    prev_start, prev_end = sentence_spans[-2]
                    if (
                        self._paragraph_trailing(text, prev_end, curr_start)
                        and self._rng.random() < STRUCTURAL_BACK_ACROSS_PARAGRAPH
                    ):
                        span_start = prev_start
                rev_events = self._revise(text, span_start, committed, 1.0)
                if rev_events:
                    events.extend(rev_events)
                    burst_limit, is_r_burst = self._burst_limit()
                    words_in_burst = 0
                    burst_start = committed
                    pending_burst_start = True

            token_index += 1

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
    ) -> list[ScriptEvent]:
        """Delete back over a span of the target text and retype it verbatim."""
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

        if not self._grapheme_safe_fn()(text, committed - delete_count, committed):
            return []

        retyped = text[committed - delete_count:committed]
        if not retyped:
            return []

        events: list[ScriptEvent] = [
            ScriptEvent(
                OP_PAUSE,
                duration_ms=self._rng.uniform(*REVISION_PAUSE_RANGE),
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
                duration_ms=self._rng.uniform(*REVISION_PAUSE_RANGE),
                role=ROLE_REVISION_RETYPE,
                tag="revision_retype",
            ),
        ]
        events.extend(
            ScriptEvent(OP_TYPE, char=ch, role=ROLE_REVISION_RETYPE)
            for ch in retyped
        )
        return events

    def verify_script(self, text: str, events: list[ScriptEvent]) -> bool:
        """True if replaying `events` reproduces `text` exactly."""
        try:
            return replay(events) == text
        except ValueError:
            return False
