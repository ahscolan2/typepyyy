"""
Project Typepyyy - Cognitive error models (optional, standalone).

A library of typing errors richer than the single neighbour-key substitution
that macro_scripter implements: anticipations, perseverations, transpositions,
stutters, and homophone confusions.

By default nothing runs this model: `typepyyy` and the desktop app use
macro_scripter's own neighbour-key typo model. Passing `--typo-model rich`
switches the generator to the wider taxonomy: MacroScripter then draws error
candidates from candidate_edits() and corrections from edit_correction_events()
below, at typing time inside its own burst flow, spending the same --typo-rate
budget.

It is written to compose with macro_scripter rather than to replace it. The
scripts it emits are macro_scripter.ScriptEvent objects in the same op
vocabulary, so they replay under the same invariant the rest of the project
depends on:

    macro_scripter.replay(model.build_error_script(text)) == text
"""

from collections.abc import Sequence
from dataclasses import dataclass
import math
import random
import re
from typing import Optional
import unicodedata

from typepyyy import macro_scripter as ms
from typepyyy.macro_scripter import ScriptEvent
from typepyyy.timing_engine import validate_seed

# Error kinds.
KIND_ANTICIPATION = "anticipation"
KIND_PERSEVERATION = "perseveration"
KIND_EXCHANGE = "exchange"
KIND_STUTTER = "stutter"

ANTICIPATION_DISTANCES = (2, 3)
PERSEVERATION_DISTANCES = (1, 2)

STUTTER_KEYS = frozenset("tprsldkmn")

DEFAULT_ERROR_RATE = 0.03


@dataclass(frozen=True)
class ErrorEdit:
    """One error, described against the *original* text."""

    kind: str
    index: int
    intended: str
    typed: str

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "index": self.index,
            "intended": self.intended,
            "typed": self.typed,
        }


def _common_prefix_length(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def is_suffix_edit(original: str, flawed: str) -> bool:
    """True if the difference between the two strings reaches the end of both."""
    prefix = _common_prefix_length(original, flawed)
    if prefix == len(original) or prefix == len(flawed):
        return True
    return original[-1] != flawed[-1]


def candidate_edits(text: str, index: int) -> list[ErrorEdit]:
    """Every cognitive error kind that is physically applicable at `index`.

    A pure function of the text and position - no randomness - so a caller can
    inspect what is possible before deciding whether anything happens.
    Anticipation and perseveration stay strictly within a contiguous run of
    letters so errors never jump across spaces, punctuation, or line breaks.
    """
    if isinstance(index, bool) or not isinstance(index, int) or not (0 <= index < len(text)):
        raise IndexError(f"index {index!r} out of range for text of length {len(text)}")

    candidates: list[ErrorEdit] = []
    char = text[index]
    if not char.isalpha():
        return candidates

    following = text[index + 1] if index + 1 < len(text) else ""
    if following.isalpha() and following != char:
        candidates.append(
            ErrorEdit(
                KIND_EXCHANGE,
                index,
                text[index:index + 2],
                following + char,
            )
        )

    if char.lower() in STUTTER_KEYS:
        candidates.append(ErrorEdit(KIND_STUTTER, index, char, char * 2))

    for distance in ANTICIPATION_DISTANCES:
        ahead = index + distance
        if (
            ahead < len(text)
            and text[ahead] != char
            and all(text[pos].isalpha() for pos in range(index + 1, ahead + 1))
        ):
            candidates.append(
                ErrorEdit(KIND_ANTICIPATION, index, char, text[ahead])
            )

    for distance in PERSEVERATION_DISTANCES:
        behind = index - distance
        if (
            behind >= 0
            and text[behind] != char
            and all(text[pos].isalpha() for pos in range(behind, index))
        ):
            candidates.append(
                ErrorEdit(KIND_PERSEVERATION, index, char, text[behind])
            )

    return candidates


def edit_correction_events(
    edit: ErrorEdit, reaction_pause_ms: float
) -> list[ScriptEvent]:
    """Type the error, notice it after `reaction_pause_ms`, backspace, retype.

    Deletes the entire `edit.typed` span and retypes `edit.intended` (including
    both characters of a stutter) so every rich error follows the uniform
    typo-TYPE -> typo-PAUSE -> correction-DELETE -> correction-TYPE structure.
    """
    events: list[ScriptEvent] = [
        ScriptEvent(ms.OP_TYPE, char=ch, role=ms.ROLE_TYPO)
        for ch in edit.typed
    ]
    events.append(
        ScriptEvent(ms.OP_PAUSE, duration_ms=reaction_pause_ms, role=ms.ROLE_TYPO)
    )
    events.append(
        ScriptEvent(ms.OP_DELETE, count=len(edit.typed), role=ms.ROLE_CORRECTION)
    )
    events.extend(
        ScriptEvent(ms.OP_TYPE, char=ch, role=ms.ROLE_CORRECTION)
        for ch in edit.intended
    )
    return events


class CognitiveErrorModel:
    """Introduces cognitive typing errors and the scripts that correct them."""

    def __init__(
        self,
        error_rate: float = DEFAULT_ERROR_RATE,
        seed: Optional[int] = None,
    ):
        if (
            isinstance(error_rate, bool)
            or not isinstance(error_rate, (int, float))
            or not math.isfinite(error_rate)
            or not 0.0 <= error_rate <= 1.0
        ):
            raise ValueError(f"error_rate must be in [0, 1], got {error_rate}")
        seed = validate_seed(seed)
        self.error_rate = float(error_rate)
        self._rng = random.Random(seed)

    # -- error planning ------------------------------------------------------

    def _candidates(self, text: str, index: int) -> list[ErrorEdit]:
        return candidate_edits(text, index)

    def plan_errors(self, text: str) -> list[ErrorEdit]:
        """Decide where errors happen, without changing the text."""
        edits: list[ErrorEdit] = []
        index = 0
        while index < len(text):
            if self._rng.random() < self.error_rate:
                candidates = self._candidates(text, index)
                if candidates:
                    edit = self._rng.choice(candidates)
                    edits.append(edit)
                    index += len(edit.intended)
                    continue
            index += 1
        return edits

    @staticmethod
    def apply_edits(text: str, edits: Sequence[ErrorEdit]) -> str:
        """Return the text as it would look with `edits` typed but not fixed."""
        pieces: list[str] = []
        cursor = 0
        for edit in edits:
            if edit.index < cursor:
                raise ValueError(
                    f"edits overlap at index {edit.index}; expected them "
                    f"non-overlapping and in order"
                )
            if edit.index > len(text):
                raise ValueError(
                    f"edit index {edit.index} exceeds text length {len(text)}"
                )
            if text[edit.index:edit.index + len(edit.intended)] != edit.intended:
                raise ValueError(
                    f"edit at index {edit.index} does not match the text it "
                    f"describes ({edit.intended!r})"
                )
            pieces.append(text[cursor:edit.index])
            pieces.append(edit.typed)
            cursor = edit.index + len(edit.intended)
        pieces.append(text[cursor:])
        return "".join(pieces)

    def introduce_errors(self, text: str) -> str:
        """The flawed intermediate state: `text` with uncorrected errors in it."""
        return self.apply_edits(text, self.plan_errors(text))

    # -- correction ----------------------------------------------------------

    def _reaction_pause(self, role: str) -> ScriptEvent:
        """The delay between making an error and noticing it."""
        return ScriptEvent(
            ms.OP_PAUSE,
            duration_ms=self._rng.uniform(*ms.TYPO_REACTION_RANGE),
            role=role,
        )

    def correction_events(self, edit: ErrorEdit) -> list[ScriptEvent]:
        """Type the error, notice it, backspace it, type what was intended."""
        return edit_correction_events(
            edit, self._rng.uniform(*ms.TYPO_REACTION_RANGE)
        )

    def generate_correction_script(
        self, original: str, flawed: str
    ) -> list[ScriptEvent]:
        """Events that turn `flawed` into `original` by backspacing and retyping."""
        if original == flawed:
            return []
        if not is_suffix_edit(original, flawed):
            raise ValueError(
                "correction is not expressible as backspaces: the difference "
                f"between {flawed!r} and {original!r} is interior, and DELETE "
                "only removes characters from the end of the buffer"
            )

        prefix = _common_prefix_length(original, flawed)
        events: list[ScriptEvent] = [self._reaction_pause(ms.ROLE_CORRECTION)]

        delete_count = len(flawed) - prefix
        if delete_count:
            events.append(
                ScriptEvent(ms.OP_DELETE, count=delete_count, role=ms.ROLE_CORRECTION)
            )
        events.extend(
            ScriptEvent(ms.OP_TYPE, char=ch, role=ms.ROLE_CORRECTION)
            for ch in original[prefix:]
        )
        return events

    # -- composition with macro_scripter -------------------------------------

    def build_error_script(self, text: str) -> list[ScriptEvent]:
        """A script that types `text`, making and immediately fixing errors."""
        edits = {edit.index: edit for edit in self.plan_errors(text)}
        events: list[ScriptEvent] = []
        index = 0
        while index < len(text):
            edit = edits.get(index)
            if edit is None:
                events.append(ScriptEvent(ms.OP_TYPE, char=text[index]))
                index += 1
                continue
            events.extend(self.correction_events(edit))
            index += len(edit.intended)
        return events


CONFUSION_SETS: tuple[tuple[str, ...], ...] = (
    ("their", "there", "they're"),
    ("your", "you're"),
    ("its", "it's"),
    ("then", "than"),
    ("affect", "effect"),
    ("to", "too"),
    ("lose", "loose"),
    ("accept", "except"),
    ("principal", "principle"),
    ("complement", "compliment"),
    ("weather", "whether"),
    ("advice", "advise"),
    ("who's", "whose"),
    ("passed", "past"),
    ("led", "lead"),
)


def _build_confusion_table() -> dict[str, tuple[str, ...]]:
    table: dict[str, tuple[str, ...]] = {}
    for group in CONFUSION_SETS:
        for word in group:
            table[word] = tuple(other for other in group if other != word)
    return table


CONFUSIONS = _build_confusion_table()

TYPOGRAPHIC_APOSTROPHE = "\u2019"
_APOSTROPHES = ("'", TYPOGRAPHIC_APOSTROPHE)
_OPENING_SINGLE_QUOTES = ("'", "\u2018")

# A word, optionally carrying internal apostrophes so "it's" and "they're"
# are single tokens.
WORD_PATTERN = re.compile(r"(?<!\w)[^\W\d_]+(?:['\u2019][^\W\d_]+)*(?!\w)")


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


@dataclass(frozen=True)
class Substitution:
    """One word replaced by a confusable one, located in the source text."""

    index: int
    original: str
    replacement: str

    def to_dict(self) -> dict:
        return {
            "kind": "lexical_confusion",
            "index": self.index,
            "original": self.original,
            "replacement": self.replacement,
        }


def _match_case(source: str, replacement: str) -> str:
    """Give `replacement` the capitalisation of the word it replaces."""
    if len(source) > 1 and source.isupper():
        return replacement.upper()
    if source[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


class SemanticSubstitution:
    """Replaces a word with one it is genuinely confused with."""

    def __init__(self, seed: Optional[int] = None):
        seed = validate_seed(seed)
        self.substitutions = CONFUSIONS
        self._rng = random.Random(seed)

    @staticmethod
    def _has_clean_boundaries(text: str, start: int, end: int) -> bool:
        # Python's \w excludes combining marks; they still belong to the
        # surrounding word and must not create a replacement boundary.
        if start > 0 and unicodedata.category(text[start - 1]).startswith("M"):
            return False
        if end < len(text) and unicodedata.category(text[end]).startswith("M"):
            return False
        # Prevent backtracking across apostrophes into alphanumeric tokens or
        # identifiers such as "their's_foo", "its'a1", "1'their", or "a_b'its".
        if (
            start >= 2
            and text[start - 1] in _APOSTROPHES
            and _is_word_char(text[start - 2])
        ):
            return False
        if (
            end + 1 < len(text)
            and text[end] in _APOSTROPHES
            and _is_word_char(text[end + 1])
        ):
            return False
        # Reject trailing bare possessive apostrophes like "its'" while keeping
        # quoted words like "'its'" or "\u2018its\u2019".
        if (
            end < len(text)
            and text[end] in _APOSTROPHES
            and not (start > 0 and text[start - 1] in _OPENING_SINGLE_QUOTES)
        ):
            return False
        return True

    def candidates(self, text: str) -> list[re.Match]:
        """Every whole-word occurrence in `text` that has a confusable form."""
        return [
            match
            for match in WORD_PATTERN.finditer(text)
            if self._lookup_key(match.group(0)) in self.substitutions
            and self._has_clean_boundaries(text, match.start(), match.end())
        ]

    @staticmethod
    def _lookup_key(word: str) -> str:
        return word.lower().replace(TYPOGRAPHIC_APOSTROPHE, "'")

    def maybe_substitute(self, text: str) -> tuple[str, Optional[Substitution]]:
        """Substitute one randomly chosen confusable word, if there is one."""
        matches = self.candidates(text)
        if not matches:
            return text, None

        match = self._rng.choice(matches)
        word = match.group(0)
        replacement = self._rng.choice(self.substitutions[self._lookup_key(word)])
        replacement = _match_case(word, replacement)
        # Keep the apostrophe style of the word or surrounding document.
        if TYPOGRAPHIC_APOSTROPHE in word or (
            TYPOGRAPHIC_APOSTROPHE in text and "'" not in text
        ):
            replacement = replacement.replace("'", TYPOGRAPHIC_APOSTROPHE)

        new_text = text[:match.start()] + replacement + text[match.end():]
        return new_text, Substitution(match.start(), word, replacement)
