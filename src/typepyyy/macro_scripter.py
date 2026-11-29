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
from typing import Optional
import unicodedata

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


def _validate_probability(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0.0 <= value <= 1.0
    ):
        raise ValueError(f"{name} must be in [0, 1], got {value}")
    return float(value)


@dataclass
class ScriptEvent:
    """One operation in the writing process.

    Exactly one payload field is meaningful per op:
      TYPE         -> char
      DELETE       -> count
      PAUSE        -> duration_ms
      SESSION_GAP  -> duration_ms
    """

    op: str
    char: Optional[str] = None
    count: int = 0
    duration_ms: float = 0.0
    role: str = ROLE_TEXT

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
    ):
        seed = validate_seed(seed)
        typo_rate = _validate_probability(typo_rate, "typo_rate")
        if typo_model not in TYPO_MODELS:
            raise ValueError(
                f"typo_model must be one of {TYPO_MODELS}, got {typo_model!r}"
            )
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
        self.error_kinds: dict[str, int] = {}
        if typo_model == "rich":
            from typepyyy import error_models

            self._error_models = error_models
        else:
            self._error_models = None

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

    def _maybe_typo(self, char: str) -> Optional[str]:
        """Return a neighbour-key substitution for `char`, or None."""
        if self._rng.random() >= self.typo_rate:
            return None
        neighbors = NEIGHBOR_KEYS.get(char.lower())
        if not neighbors:
            return None
        typo = self._apply_shift_to_neighbor(char, self._rng.choice(neighbors))
        if typo == char:
            return None
        return typo

    def _rich_error(self, text: str, index: int):
        """One planned error at `text[index]` under the rich model, or None."""
        if self._rng.random() >= self.typo_rate:
            return None
        em = self._error_models
        options: list = list(em.candidate_edits(text, index))
        char = text[index]
        if NEIGHBOR_KEYS.get(char.lower()):
            options.append(KIND_NEIGHBOR)
        if not options:
            return None
        choice = self._rng.choice(options)
        if choice == KIND_NEIGHBOR:
            typo = self._apply_shift_to_neighbor(
                char, self._rng.choice(NEIGHBOR_KEYS[char.lower()])
            )
            if typo == char:
                return None
            choice = em.ErrorEdit(KIND_NEIGHBOR, index, char, typo)
        return choice

    def _burst_limit(self) -> tuple[int, bool]:
        """Return (word_limit, is_revision_burst) for the next burst."""
        if self._rng.random() < self.r_burst_probability:
            return self._rng.randint(*R_BURST_RANGE), True
        return self._rng.randint(*P_BURST_RANGE), False

    @staticmethod
    def _context_after(token: str) -> str:
        """Classify the pause that should follow a word token."""
        if not token:
            return "word"
        for ch in reversed(token):
            if ch in SENTENCE_ENDERS:
                return "sentence"
            if ch in CLAUSE_ENDERS:
                return "clause"
            category = unicodedata.category(ch)
            # Skip closing punctuation and quotes to find the real terminator.
            if category in ("Pe", "Pf", "Po") and ch in "\"')]}'\u2019\u201d":
                continue
            break
        return "word"

    @staticmethod
    def _paragraph_trailing(text: str, prev_end: int, next_start: int) -> bool:
        """True if the whitespace gap `[prev_end, next_start)` holds a paragraph break."""
        between = text[prev_end:next_start].replace("\r\n", "\n").replace("\r", "\n")
        return "\n\n" in between or "\u2029" in between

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

        burst_limit, is_r_burst = self._burst_limit()
        words_in_burst = 0

        session_limit = self.session_chars or self._next_session_length()
        chars_this_session = 0

        committed = 0
        burst_start = 0

        pending_context: Optional[str] = None
        newlines_since_word = 0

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

                if unit_is_newline:
                    newlines_since_word += 1

                if pending_context is not None:
                    context = pending_context
                    pending_context = None
                elif unit_is_newline and (newlines_since_word >= 2 or piece == "\u2029"):
                    context = "paragraph"
                else:
                    context = "word"

                if unit_is_newline and (newlines_since_word == 2 or piece == "\u2029"):
                    # A blank line ends any unpunctuated heading/line above it.
                    sentence_opens = True

                if self._rng.random() < BOUNDARY_PAUSE_PROBABILITIES.get(
                    context, 0.0
                ):
                    events.append(
                        ScriptEvent(
                            OP_PAUSE, duration_ms=self._pause_ms(context)
                        )
                    )

                for ch in unit_chars:
                    events.append(ScriptEvent(OP_TYPE, char=ch))
                    committed += 1
                    chars_this_session += 1

                token_index += 2 if is_crlf else 1
                continue

            # Word token. Check session boundaries before starting a word so a
            # session gap never fires before trailing whitespace or splits CRLF.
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
                burst_limit, is_r_burst = self._burst_limit()
                words_in_burst = 0
                burst_start = committed
                # Structural revisions cannot reach back across a session gap.
                sentence_spans.clear()
                current_sentence_start = None
                sentence_opens = True

            newlines_since_word = 0

            if sentence_opens:
                current_sentence_start = committed
                sentence_opens = False

            if words_in_burst >= burst_limit:
                if is_r_burst and committed > burst_start:
                    events.extend(self._revise(text, burst_start, committed))
                events.append(
                    ScriptEvent(OP_PAUSE, duration_ms=self._pause_ms("sentence"))
                )
                burst_limit, is_r_burst = self._burst_limit()
                words_in_burst = 0
                burst_start = committed

            consumed_by_error = 0
            for char in piece:
                if consumed_by_error:
                    consumed_by_error -= 1
                    continue

                if self.typo_model == "rich":
                    edit = self._rich_error(text, committed)
                    if edit is not None:
                        events.extend(
                            self._error_models.edit_correction_events(
                                edit,
                                self._rng.uniform(*TYPO_REACTION_RANGE),
                            )
                        )
                        self.error_kinds[edit.kind] = (
                            self.error_kinds.get(edit.kind, 0) + 1
                        )
                        span = len(edit.intended)
                        committed += span
                        chars_this_session += span
                        consumed_by_error = span - 1
                    else:
                        events.append(ScriptEvent(OP_TYPE, char=char))
                        committed += 1
                        chars_this_session += 1
                    continue

                typo = self._maybe_typo(char)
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
                        )
                    )
                    events.append(
                        ScriptEvent(OP_DELETE, count=1, role=ROLE_CORRECTION)
                    )
                    events.append(
                        ScriptEvent(OP_TYPE, char=char, role=ROLE_CORRECTION)
                    )
                else:
                    events.append(ScriptEvent(OP_TYPE, char=char))
                committed += 1
                chars_this_session += 1

            words_in_burst += 1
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
                events.extend(self._revise(text, span_start, committed, 1.0))
                burst_limit, is_r_burst = self._burst_limit()
                words_in_burst = 0
                burst_start = committed

            token_index += 1

        return events

    def _sample_session_gap_ms(self) -> float:
        minutes = self._rng.choices(
            SESSION_GAP_MINUTES, weights=SESSION_GAP_WEIGHTS
        )[0]
        minutes *= self._rng.uniform(0.85, 1.15)
        return min(minutes * 60_000.0, MAX_SILENCE_MS)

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

        if fraction is None:
            fraction = self._rng.uniform(*REVISION_FRACTION_RANGE)
        delete_count = max(1, min(span, round(span * fraction)))

        retyped = text[committed - delete_count:committed]
        if not retyped:
            return []

        events: list[ScriptEvent] = [
            ScriptEvent(
                OP_PAUSE,
                duration_ms=self._rng.uniform(*REVISION_PAUSE_RANGE),
                role=ROLE_REVISION_DELETE,
            ),
            ScriptEvent(
                OP_DELETE, count=delete_count, role=ROLE_REVISION_DELETE
            ),
            ScriptEvent(
                OP_PAUSE,
                duration_ms=self._rng.uniform(*REVISION_PAUSE_RANGE),
                role=ROLE_REVISION_RETYPE,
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
