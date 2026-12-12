"""
Project Typepyyy - Cognitive error models (optional, standalone).

A library of typing errors richer than the single neighbour-key substitution
that macro_scripter implements: anticipations, perseverations, transpositions,
stutters, and homophone confusions.

By default nothing runs this model: `typepyyy` and the desktop app use
macro_scripter's own neighbour-key typo model. Passing `--typo-model rich`
switches the generator to the wider taxonomy: MacroScripter then draws error
candidates from extended_candidate_edits() and lexical_slip_candidate() and
builds corrections with delayed_correction_events() below, at typing time inside
its own burst flow, spending the same --typo-rate budget.

It is written to compose with macro_scripter rather than to replace it. The
scripts it emits are macro_scripter.ScriptEvent objects in the same op
vocabulary, so they replay under the same invariant the rest of the project
depends on:

    macro_scripter.replay(model.build_error_script(text)) == text
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import random
import re
from typing import Optional
import unicodedata

from wcwidth import iter_graphemes

from typepyyy import macro_scripter as ms
from typepyyy.macro_scripter import ScriptEvent
from typepyyy.timing_engine import validate_seed

# Error kinds (original 4 preserved verbatim for CognitiveErrorModel).
KIND_ANTICIPATION = "anticipation"
KIND_PERSEVERATION = "perseveration"
KIND_EXCHANGE = "exchange"
KIND_STUTTER = "stutter"

# Extended rich-mode error kinds.
KIND_OMISSION = "omission"
KIND_INSERTION = "insertion"
KIND_SHIFT_MISS = "shift_miss"
KIND_SHIFT_STICKY = "shift_sticky"
KIND_HAND_MIRROR = "hand_mirror"
KIND_LEXICAL_SLIP = "lexical_slip"
KIND_SPACE_SWAP = "space_swap"
KIND_SPACE_OMIT = "space_omit"
KIND_PUNCT_NEIGHBOR = "punct_neighbor"
KIND_DIGIT_NEIGHBOR = "digit_neighbor"
KIND_DOUBLING_SHIFT = "doubling_shift"

COGNITIVE_ERROR_KINDS: tuple[str, ...] = (
    KIND_ANTICIPATION,
    KIND_PERSEVERATION,
    KIND_EXCHANGE,
    KIND_STUTTER,
)

RICH_ERROR_KINDS: tuple[str, ...] = (
    ms.KIND_NEIGHBOR,
    KIND_OMISSION,
    KIND_INSERTION,
    KIND_EXCHANGE,
    KIND_STUTTER,
    KIND_SHIFT_MISS,
    KIND_SHIFT_STICKY,
    KIND_HAND_MIRROR,
    KIND_ANTICIPATION,
    KIND_PERSEVERATION,
    KIND_LEXICAL_SLIP,
    KIND_SPACE_SWAP,
    KIND_SPACE_OMIT,
    KIND_PUNCT_NEIGHBOR,
    KIND_DIGIT_NEIGHBOR,
    KIND_DOUBLING_SHIFT,
)

ERROR_KINDS = RICH_ERROR_KINDS
ALL_ERROR_KINDS = RICH_ERROR_KINDS

# Adjacent US-QWERTY punctuation and symbol slips (symmetric core pairs).
PUNCT_NEIGHBOR_MAP: dict[str, tuple[str, ...]] = {
    ",": (".",),
    ".": (",", "/"),
    ";": ("'", ":"),
    "'": (";",),
    ":": (";", '"'),
    '"': ("'", ":"),
    "?": ("/",),
    "/": ("?", "."),
    "(": (")",),
    ")": ("(",),
    "-": ("=",),
    "=": ("-",),
    "[": ("]",),
    "]": ("[",),
}

# Adjacent US-QWERTY number-row digit slips (0-9).
DIGIT_NEIGHBOR_MAP: dict[str, tuple[str, ...]] = {
    "1": ("2",),
    "2": ("1", "3"),
    "3": ("2", "4"),
    "4": ("3", "5"),
    "5": ("4", "6"),
    "6": ("5", "7"),
    "7": ("6", "8"),
    "8": ("7", "9"),
    "9": ("8", "0"),
    "0": ("9",),
}

ANTICIPATION_DISTANCES = (2, 3)
PERSEVERATION_DISTANCES = (1, 2)

STUTTER_KEYS = frozenset("tprsldkmn")
EXTENDED_STUTTER_KEYS = frozenset("etaoinshrdlcumwfgypbvk")

# Homologous opposite-hand keys on US-QWERTY (same row and finger mirror).
HAND_MIRROR_MAP: dict[str, str] = {
    "q": "p", "p": "q",
    "w": "o", "o": "w",
    "e": "i", "i": "e",
    "r": "u", "u": "r",
    "t": "y", "y": "t",
    "s": "l", "l": "s",
    "d": "k", "k": "d",
    "f": "j", "j": "f",
    "g": "h", "h": "g",
    "v": "m", "m": "v",
    "b": "n", "n": "b",
}

DEFAULT_ERROR_RATE = 0.03


@dataclass(frozen=True, slots=True)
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
    if not is_grapheme_safe_span(text, index, index + 1):
        return candidates

    char = text[index]
    if not char.isalpha():
        return candidates

    following = text[index + 1] if index + 1 < len(text) else ""
    if (
        following.isalpha()
        and following != char
        and is_grapheme_safe_span(text, index, index + 2)
    ):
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
            and is_grapheme_safe_span(text, index, ahead + 1)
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
            and is_grapheme_safe_span(text, behind, index + 1)
            and all(text[pos].isalpha() for pos in range(behind, index))
        ):
            candidates.append(
                ErrorEdit(KIND_PERSEVERATION, index, char, text[behind])
            )

    return candidates


def _is_regional_indicator(char: str) -> bool:
    code = ord(char)
    return 0x1F1E6 <= code <= 0x1F1FF


def _is_combining_or_joiner(char: str) -> bool:
    """True for codepoints that attach to or join with adjacent codepoints."""
    code = ord(char)
    if code < 128:
        return False
    return (
        unicodedata.category(char).startswith("M")
        or char in ("\u200c", "\u200d")
        or 0xFE00 <= code <= 0xFE0F
        or 0xE0100 <= code <= 0xE01EF
        or 0x1F3FB <= code <= 0x1F3FF
        or 0xE0020 <= code <= 0xE007F
    )


def _is_hangul_jamo(char: str) -> bool:
    code = ord(char)
    return (
        0x1100 <= code <= 0x11FF
        or 0xA960 <= code <= 0xA97F
        or 0xD7B0 <= code <= 0xD7FF
    )


def _is_grapheme_piece(char: str) -> bool:
    """True for codepoints that combine with or join adjacent characters."""
    return (
        _is_combining_or_joiner(char)
        or _is_regional_indicator(char)
        or _is_hangul_jamo(char)
    )


def is_grapheme_safe_span(text: str, start: int, end: int) -> bool:
    """True if `text[start:end]` never splits or deletes inside a grapheme cluster.

    Rejects spans splitting or containing CRLF (UAX #29 GB3), combining marks
    (M*), ZWJ/ZWNJ, variation selectors, emoji skin-tone modifiers, regional
    indicators, Hangul Jamo, or any multi-codepoint UAX #29 grapheme cluster
    (such as Indic Virama conjuncts).
    """
    if (
        isinstance(start, bool)
        or isinstance(end, bool)
        or not isinstance(start, int)
        or not isinstance(end, int)
        or start < 0
        or end > len(text)
        or start > end
    ):
        return False

    # UAX #29 GB3: CRLF ("\r\n") is an indivisible two-codepoint grapheme
    # cluster even though it is pure ASCII. Guard it before the isascii() fast path.
    if (
        start > 0
        and start < len(text)
        and text[start - 1] == "\r"
        and text[start] == "\n"
    ):
        return False
    if (
        end > 0
        and end < len(text)
        and text[end - 1] == "\r"
        and text[end] == "\n"
    ):
        return False
    if "\r\n" in text[start:end]:
        return False

    for pos in range(start, end):
        if _is_grapheme_piece(text[pos]):
            return False

    if start > 0:
        prev = text[start - 1]
        if prev in ("\u200c", "\u200d"):
            return False
        if (
            _is_regional_indicator(prev)
            and start < len(text)
            and _is_regional_indicator(text[start])
        ):
            return False

    if end < len(text):
        nxt = text[end]
        if _is_combining_or_joiner(nxt):
            return False
        if (
            _is_regional_indicator(nxt)
            and end > 0
            and _is_regional_indicator(text[end - 1])
        ):
            return False

    win_start = max(0, start - 16)
    win_end = min(len(text), end + 16)
    window = text[win_start:win_end]
    if not window.isascii():
        rel_start = start - win_start
        rel_end = end - win_start
        cursor = 0
        for cluster in iter_graphemes(window):
            c_end = cursor + len(cluster)
            if cursor < rel_start < c_end or cursor < rel_end < c_end:
                return False
            if c_end > rel_start and cursor < rel_end and len(cluster) > 1:
                return False
            cursor = c_end
            if cursor >= rel_end:
                break

    return True


def _match_letter_case(reference: str, replacement: str) -> str:
    """Give a single-character `replacement` the case of `reference`."""
    if reference.isupper():
        return replacement.upper()
    if reference.islower():
        return replacement.lower()
    return replacement


def extended_candidate_edits(
    text: str,
    index: int,
    *,
    neighbor_keys: Mapping[str, Sequence[str]],
    allow_omission: bool = True,
) -> list[ErrorEdit]:
    """Extended taxonomy of motor and cognitive errors applicable at `index`.

    Pure function of `(text, index, neighbor_keys, allow_omission)` with no
    randomness. Respects Unicode grapheme boundaries and keeps capitalization
    realistic on exchanges, anticipations, and perseverations.
    """
    if isinstance(index, bool) or not isinstance(index, int) or not (0 <= index < len(text)):
        raise IndexError(f"index {index!r} out of range for text of length {len(text)}")

    candidates: list[ErrorEdit] = []
    if not is_grapheme_safe_span(text, index, index + 1):
        return candidates

    char = text[index]

    # Space omission between two adjacent words ("the cat" -> "thec").
    if char == " ":
        if (
            index > 0
            and text[index - 1].isalpha()
            and index + 1 < len(text)
            and text[index + 1].isalpha()
            and is_grapheme_safe_span(text, index, index + 2)
        ):
            nxt = text[index + 1]
            candidates.append(
                ErrorEdit(KIND_SPACE_OMIT, index, " " + nxt, nxt)
            )
        return candidates

    # Adjacent number-row digit slips (0-9).
    digit_neighbors = DIGIT_NEIGHBOR_MAP.get(char)
    if digit_neighbors:
        for adj in digit_neighbors:
            if adj != char:
                candidates.append(ErrorEdit(KIND_DIGIT_NEIGHBOR, index, char, adj))
        return candidates

    # Adjacent punctuation/symbol slips.
    punct_neighbors = PUNCT_NEIGHBOR_MAP.get(char)
    if punct_neighbors:
        for adj in punct_neighbors:
            if adj != char:
                candidates.append(ErrorEdit(KIND_PUNCT_NEIGHBOR, index, char, adj))
        return candidates

    if not char.isalpha():
        return candidates

    lower = char.lower()

    # Adjacent-key substitution (neighbor) and fat-finger insertion.
    neighbors = neighbor_keys.get(lower)
    if neighbors:
        for neighbor in neighbors:
            adj = ms.MacroScripter._apply_shift_to_neighbor(char, neighbor)
            if len(adj) == 1 and adj != char:
                candidates.append(ErrorEdit(ms.KIND_NEIGHBOR, index, char, adj))
                candidates.append(
                    ErrorEdit(KIND_INSERTION, index, char, char + adj)
                )

    # Adjacent-letter transposition (exchange), letter omission (within-word
    # and word-final), and premature thumb spacebar swap (space_swap).
    if index + 1 < len(text) and is_grapheme_safe_span(text, index, index + 2):
        following = text[index + 1]
        if following.isalpha() and following != char:
            first = _match_letter_case(char, following)
            second = _match_letter_case(following, char)
            swapped = first + second
            intended = text[index:index + 2]
            if len(first) == 1 and len(second) == 1 and swapped != intended:
                candidates.append(
                    ErrorEdit(KIND_EXCHANGE, index, intended, swapped)
                )

        if allow_omission:
            if (
                following.isalpha()
                and following != char  # doubled letters use KIND_DOUBLING_SHIFT
                and not (char.isupper() and following.islower())
            ):
                candidates.append(
                    ErrorEdit(
                        KIND_OMISSION, index, text[index:index + 2], following
                    )
                )
            elif (
                index > 0
                and text[index - 1].isalpha()
                and not char.isupper()
                and (following == " " or following in ",.;:!?")
            ):
                candidates.append(
                    ErrorEdit(
                        KIND_OMISSION, index, text[index:index + 2], following
                    )
                )

        if (
            following == " "
            and index > 0
            and text[index - 1].isalpha()
        ):
            candidates.append(
                ErrorEdit(KIND_SPACE_SWAP, index, char + " ", " " + char)
            )

    # Rumelhart & Norman double-letter omission or migration ("letter" ->
    # "leter"/"leteer", "occurring" -> "ocuring").
    if (
        index + 2 < len(text)
        and text[index + 1] == char
        and (index == 0 or text[index - 1] != char)
        and is_grapheme_safe_span(text, index, index + 3)
    ):
        third = text[index + 2]
        if third.isalpha() or third == " ":
            candidates.append(
                ErrorEdit(
                    KIND_DOUBLING_SHIFT,
                    index,
                    text[index:index + 3],
                    char + third,
                )
            )
        if (
            third.isalpha()
            and third.lower() != lower
            and third.islower()
            and char.islower()
        ):
            candidates.append(
                ErrorEdit(
                    KIND_DOUBLING_SHIFT,
                    index,
                    text[index:index + 3],
                    char + third * 2,
                )
            )

    # Key-bounce stutter across the broader extended key set.
    if lower in EXTENDED_STUTTER_KEYS:
        candidates.append(ErrorEdit(KIND_STUTTER, index, char, char * 2))

    # Shift errors: dropped Shift on capitals, sticky Shift right after one.
    if char.isupper() and len(lower) == 1 and lower != char:
        candidates.append(ErrorEdit(KIND_SHIFT_MISS, index, char, lower))

    if (
        char.islower()
        and index > 0
        and text[index - 1].isalpha()
        and text[index - 1].isupper()
        and is_grapheme_safe_span(text, index - 1, index + 1)
    ):
        upper = char.upper()
        if len(upper) == 1 and upper != char:
            candidates.append(ErrorEdit(KIND_SHIFT_STICKY, index, char, upper))

    # Homologous opposite-hand mirror slip.
    mirror = HAND_MIRROR_MAP.get(lower)
    if mirror is not None:
        mirrored = mirror.upper() if char.isupper() else mirror
        if len(mirrored) == 1 and mirrored != char:
            candidates.append(ErrorEdit(KIND_HAND_MIRROR, index, char, mirrored))

    # Anticipation (within-word, matched to target letter's case).
    for distance in ANTICIPATION_DISTANCES:
        ahead = index + distance
        if (
            ahead < len(text)
            and is_grapheme_safe_span(text, index, ahead + 1)
            and all(text[pos].isalpha() for pos in range(index + 1, ahead + 1))
        ):
            typed_ch = _match_letter_case(char, text[ahead])
            if len(typed_ch) == 1 and typed_ch != char:
                candidates.append(
                    ErrorEdit(KIND_ANTICIPATION, index, char, typed_ch)
                )

    # Perseveration (within-word, matched to target letter's case).
    for distance in PERSEVERATION_DISTANCES:
        behind = index - distance
        if (
            behind >= 0
            and is_grapheme_safe_span(text, behind, index + 1)
            and all(text[pos].isalpha() for pos in range(behind, index))
        ):
            typed_ch = _match_letter_case(char, text[behind])
            if len(typed_ch) == 1 and typed_ch != char:
                candidates.append(
                    ErrorEdit(KIND_PERSEVERATION, index, char, typed_ch)
                )

    return candidates


def lexical_slip_candidate(
    text: str,
    index: int,
    *,
    rng: Optional[random.Random] = None,
    use_typographic_apostrophe: Optional[bool] = None,
) -> Optional[ErrorEdit]:
    """Return a self-correctable homophone slip if a confusable word starts at `index`.

    Checks clean word boundaries and grapheme safety so typing the confused word,
    pausing, backspacing it, and typing the intended word preserves exact replay.
    """
    if isinstance(index, bool) or not isinstance(index, int) or not (0 <= index < len(text)):
        raise IndexError(f"index {index!r} out of range for text of length {len(text)}")

    match = WORD_PATTERN.match(text, index)
    if match is None:
        return None
    start, end = match.start(), match.end()
    if not SemanticSubstitution._has_clean_boundaries(text, start, end):
        return None
    if not is_grapheme_safe_span(text, start, end):
        return None

    word = match.group(0)
    key = SemanticSubstitution._lookup_key(word)
    options = CONFUSIONS.get(key)
    if not options:
        return None

    replacement = rng.choice(options) if rng is not None else options[0]
    replacement = _match_case(word, replacement)
    if "'" in replacement:
        if TYPOGRAPHIC_APOSTROPHE in word or (
            use_typographic_apostrophe
            if use_typographic_apostrophe is not None
            else (TYPOGRAPHIC_APOSTROPHE in text and "'" not in text)
        ):
            replacement = replacement.replace("'", TYPOGRAPHIC_APOSTROPHE)
    if replacement == word:
        return None
    return ErrorEdit(KIND_LEXICAL_SLIP, start, word, replacement)


def _validate_pause_ms(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0.0
    ):
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return float(value)


def edit_correction_events(
    edit: ErrorEdit, reaction_pause_ms: float
) -> list[ScriptEvent]:
    """Type the error, notice it after `reaction_pause_ms`, backspace, retype.

    Deletes the entire `edit.typed` span and retypes `edit.intended` (including
    both characters of a stutter) so every error follows the uniform
    typo-TYPE -> typo-PAUSE -> correction-DELETE -> correction-TYPE structure.
    """
    reaction_pause_ms = _validate_pause_ms(reaction_pause_ms, "reaction_pause_ms")
    events: list[ScriptEvent] = [
        ScriptEvent(ms.OP_TYPE, char=ch, role=ms.ROLE_TYPO)
        for ch in edit.typed
    ]
    events.append(
        ScriptEvent(
            ms.OP_PAUSE,
            duration_ms=reaction_pause_ms,
            role=ms.ROLE_TYPO,
            tag="typo_detect",
        )
    )
    if edit.typed:
        events.append(
            ScriptEvent(
                ms.OP_DELETE,
                count=len(edit.typed),
                role=ms.ROLE_CORRECTION,
                tag="typo_backspace",
            )
        )
    events.extend(
        ScriptEvent(ms.OP_TYPE, char=ch, role=ms.ROLE_CORRECTION)
        for ch in edit.intended
    )
    return events


def minimal_correction_prefix_len(
    edit: ErrorEdit,
    *,
    instant_stutter_single_delete: bool = True,
    preserve_prefix: bool = True,
) -> int:
    """Return length of shared valid prefix preserved by `delayed_correction_events`.

    Preserves at most `len(edit.typed) - 1` characters so every repair emits at
    least one divergent `ROLE_TYPO` stroke and at least one backspace, while
    ensuring the preserved boundary never splits a Unicode grapheme cluster.
    """
    if not preserve_prefix:
        return 0
    if edit.kind == KIND_STUTTER and not instant_stutter_single_delete:
        return 0
    if not edit.typed or not edit.intended:
        return 0
    prefix_len = _common_prefix_length(edit.intended, edit.typed)
    if prefix_len >= len(edit.typed):
        prefix_len = len(edit.typed) - 1
    if (
        prefix_len > 0
        and is_grapheme_safe_span(edit.typed, prefix_len, len(edit.typed))
        and is_grapheme_safe_span(edit.intended, prefix_len, prefix_len)
    ):
        return prefix_len
    return 0


def delayed_correction_events(
    edit: ErrorEdit,
    spillover: str,
    reaction_pause_ms: float,
    *,
    reorient_pause_ms: float = 0.0,
    instant_stutter_single_delete: bool = True,
    preserve_prefix: bool = True,
) -> list[ScriptEvent]:
    """Emit a typo with optional delayed-detection spillover and minimal repair.

    Sequence:
      1. Valid shared prefix (`ROLE_TEXT`, when prefix preservation applies) +
         divergent mistyped suffix (`ROLE_TYPO`) + spillover chars (`ROLE_TEXT`)
      2. Reaction pause (`OP_PAUSE`, `ROLE_TYPO`, tag=`typo_detect`)
      3. Minimal backspace burst (`OP_DELETE`, `ROLE_CORRECTION`, tag=`typo_backspace`)
      4. Optional brief reorientation pause (`OP_PAUSE`, `ROLE_CORRECTION`, tag=`typo_reorient`)
      5. Correction retype of `edit.intended[prefix:] + spillover` (`ROLE_CORRECTION`)

    Prefix preservation ensures:
      - `KIND_STUTTER` (with or without spillover) keeps the valid first char
        as `ROLE_TEXT` and stops deleting after the duplicate.
      - `KIND_INSERTION` (`intended='e', typed='er'`) keeps `'e'` and deletes
        only the extra `'r'` (+ spillover).
      - `KIND_LEXICAL_SLIP` (`'their'` vs `'there'`) and `KIND_DOUBLING_SHIFT`
        backspace only back to the divergence point rather than wiping valid
        leading characters.
    """
    reaction_pause_ms = _validate_pause_ms(reaction_pause_ms, "reaction_pause_ms")
    reorient_pause_ms = _validate_pause_ms(reorient_pause_ms, "reorient_pause_ms")

    prefix_len = minimal_correction_prefix_len(
        edit,
        instant_stutter_single_delete=instant_stutter_single_delete,
        preserve_prefix=preserve_prefix,
    )

    events: list[ScriptEvent] = [
        ScriptEvent(ms.OP_TYPE, char=ch, role=ms.ROLE_TEXT)
        for ch in edit.typed[:prefix_len]
    ]
    events.extend(
        ScriptEvent(ms.OP_TYPE, char=ch, role=ms.ROLE_TYPO)
        for ch in edit.typed[prefix_len:]
    )
    events.extend(
        ScriptEvent(ms.OP_TYPE, char=ch, role=ms.ROLE_TEXT)
        for ch in spillover
    )
    events.append(
        ScriptEvent(
            ms.OP_PAUSE,
            duration_ms=float(reaction_pause_ms),
            role=ms.ROLE_TYPO,
            tag="typo_detect",
        )
    )
    delete_count = (len(edit.typed) - prefix_len) + len(spillover)
    if delete_count:
        events.append(
            ScriptEvent(
                ms.OP_DELETE,
                count=delete_count,
                role=ms.ROLE_CORRECTION,
                tag="typo_backspace",
            )
        )
    if reorient_pause_ms > 0.0:
        events.append(
            ScriptEvent(
                ms.OP_PAUSE,
                duration_ms=float(reorient_pause_ms),
                role=ms.ROLE_CORRECTION,
                tag="typo_reorient",
            )
        )
    retype_str = edit.intended[prefix_len:] + spillover
    events.extend(
        ScriptEvent(ms.OP_TYPE, char=ch, role=ms.ROLE_CORRECTION)
        for ch in retype_str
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
            if edit.index < 0:
                raise ValueError(
                    f"edit index must be >= 0, got {edit.index}"
                )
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
            tag="typo_detect",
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
        if not (
            is_grapheme_safe_span(flawed, prefix, len(flawed))
            and is_grapheme_safe_span(original, prefix, prefix)
        ):
            raise ValueError("correction would split or delete a multi-codepoint grapheme")
        events: list[ScriptEvent] = [self._reaction_pause(ms.ROLE_CORRECTION)]

        delete_count = len(flawed) - prefix
        if delete_count:
            events.append(
                ScriptEvent(
                    ms.OP_DELETE,
                    count=delete_count,
                    role=ms.ROLE_CORRECTION,
                    tag="typo_backspace",
                )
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
    ("where", "were"),
    ("here", "hear"),
    ("know", "no"),
    ("right", "write"),
    ("piece", "peace"),
    ("break", "brake"),
    ("quiet", "quite"),
    ("through", "threw"),
    ("cite", "sight", "site"),
    ("bare", "bear"),
    ("allowed", "aloud"),
    ("role", "roll"),
    ("ensure", "insure"),
    ("farther", "further"),
    ("stationary", "stationery"),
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


@dataclass(frozen=True, slots=True)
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
        if "'" in replacement and (
            TYPOGRAPHIC_APOSTROPHE in word
            or (TYPOGRAPHIC_APOSTROPHE in text and "'" not in text)
        ):
            replacement = replacement.replace("'", TYPOGRAPHIC_APOSTROPHE)

        new_text = text[:match.start()] + replacement + text[match.end():]
        return new_text, Substitution(match.start(), word, replacement)


# Curated bidirectional English synonym / register-draft substitution groups
# used by rich-mode non-verbatim revisions (zero-LLM, deterministic).
DRAFT_SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("important", "significant", "major", "crucial", "essential"),
    ("however", "still", "though", "nevertheless"),
    ("shows", "demonstrates", "reveals", "indicates"),
    ("show", "demonstrate", "reveal", "indicate"),
    ("shown", "demonstrated", "revealed", "indicated"),
    ("use", "utilize", "employ", "apply"),
    ("uses", "utilizes", "employs", "applies"),
    ("using", "utilizing", "employing", "applying"),
    ("used", "utilized", "employed", "applied"),
    ("because", "since"),
    ("often", "usually", "frequently", "commonly"),
    ("evidence", "proof", "support"),
    ("process", "method", "approach", "procedure"),
    ("writing", "drafting", "composing"),
    ("document", "essay", "paper", "manuscript"),
    ("actually", "truly", "genuinely", "really"),
    ("depends", "relies", "rests"),
    ("person", "writer", "author", "individual"),
    ("people", "writers", "individuals", "readers"),
    ("leaves", "creates", "produces"),
    ("traces", "signals", "markers", "clues"),
    ("finished", "completed", "final", "polished"),
    ("records", "captures", "logs", "preserves"),
    ("record", "capture", "log", "preserve"),
    ("thinking", "planning", "reflecting"),
    ("stopped", "paused", "halted"),
    ("makes", "renders", "keeps"),
    ("make", "create", "build", "produce"),
    ("made", "created", "built", "produced"),
    ("worth", "useful", "valuable"),
    ("collecting", "gathering", "recording", "capturing"),
    ("clear", "evident", "obvious", "apparent"),
    ("clearly", "plainly", "evidently", "distinctly"),
    ("large", "big", "broad", "substantial"),
    ("small", "minor", "modest", "brief"),
    ("good", "strong", "effective", "solid"),
    ("bad", "weak", "poor", "flawed"),
    ("many", "numerous", "several", "multiple"),
    ("very", "quite", "highly", "rather"),
    ("also", "furthermore", "additionally", "moreover"),
    ("change", "shift", "alter", "modify"),
    ("changes", "shifts", "alters", "modifies"),
    ("changed", "shifted", "altered", "modified"),
    ("different", "distinct", "varied", "separate"),
    ("same", "identical", "similar", "matching"),
    ("new", "recent", "fresh", "novel"),
    ("old", "earlier", "prior", "previous"),
    ("first", "initial", "opening", "primary"),
    ("last", "final", "closing"),
    ("help", "assist", "aid"),
    ("helps", "assists", "aids"),
    ("find", "identify", "discover", "locate"),
    ("found", "identified", "discovered", "observed"),
    ("think", "believe", "consider", "assume"),
    ("need", "require", "demand"),
    ("needs", "requires", "demands"),
    ("work", "effort", "task"),
    ("part", "portion", "section", "segment"),
    ("time", "period", "duration", "interval"),
    ("problem", "issue", "challenge", "difficulty"),
    ("result", "outcome", "effect", "finding"),
    ("results", "outcomes", "effects", "findings"),
    ("point", "claim", "detail", "aspect"),
    ("idea", "concept", "notion", "thought"),
    ("study", "analysis", "research", "review"),
    ("studies", "analyses", "reviews"),
    ("data", "figures", "numbers"),
    ("system", "model", "framework", "structure"),
    ("pattern", "trend", "habit"),
    ("real", "actual", "genuine", "true"),
    ("careful", "thorough", "close", "steady"),
    ("simple", "basic", "plain", "direct"),
    ("complex", "intricate", "detailed", "involved"),
    ("always", "consistently", "regularly", "invariably"),
    ("never", "rarely", "seldom"),
    ("quickly", "rapidly", "swiftly"),
    ("slowly", "gradually", "steadily"),
    ("begin", "start", "open", "launch"),
    ("begins", "starts", "opens"),
    ("end", "finish", "conclude"),
    ("keep", "maintain", "retain", "hold"),
    ("give", "provide", "offer", "supply"),
    ("gives", "provides", "offers", "supplies"),
    ("explain", "describe", "clarify", "outline"),
    ("note", "observe", "mention", "remark"),
    ("noted", "observed", "mentioned", "remarked"),
    ("suggest", "imply", "propose"),
    ("suggests", "implies", "proposes"),
    ("written", "composed", "drafted", "authored"),
    ("submitted", "presented", "delivered", "provided"),
    ("reason", "cause", "basis"),
    ("reasoning", "logic", "rationale", "argument"),
    ("conclusions", "findings", "outcomes"),
    ("students", "learners", "scholars"),
    ("professor", "instructor", "lecturer", "teacher"),
    ("question", "inquiry", "topic"),
    ("answer", "response", "reply", "solution"),
    ("example", "instance", "case", "sample"),
    ("group", "set", "class", "cohort"),
    ("level", "degree", "tier", "stage"),
    ("rate", "pace", "speed", "tempo"),
    ("order", "sequence", "series"),
    ("word", "term", "phrase", "token"),
    ("words", "terms", "phrases", "tokens"),
    ("sentence", "clause", "statement", "line"),
    ("sentences", "clauses", "statements", "lines"),
    ("paragraph", "passage", "block"),
    ("text", "prose", "copy"),
    ("pause", "hesitation", "delay"),
    ("pauses", "hesitations", "delays"),
    ("gap", "break", "interval"),
    ("gaps", "breaks", "intervals"),
    ("error", "mistake", "slip", "fault"),
    ("errors", "mistakes", "slips", "faults"),
    ("short", "brief", "concise", "compact"),
    ("long", "extended", "lengthy"),
    ("high", "elevated", "steep"),
    ("low", "modest", "mild", "light"),
    ("fast", "rapid", "quick", "swift"),
    ("slow", "gradual", "measured", "unhurried"),
    ("main", "primary", "central", "key"),
    ("true", "accurate", "valid"),
    ("false", "wrong", "incorrect"),
    ("possible", "feasible", "plausible", "likely"),
    ("certain", "specific", "particular", "definite"),
    ("common", "typical", "familiar"),
    ("rare", "uncommon", "unusual", "scarce"),
    ("while", "whereas", "although"),
    ("therefore", "thus", "hence"),
    ("instead", "rather", "alternatively"),
    ("perhaps", "maybe", "possibly"),
    ("almost", "nearly", "virtually"),
    ("enough", "sufficient", "adequate"),
    ("without", "lacking", "missing"),
    ("within", "inside", "during"),
    ("across", "throughout"),
    ("between", "among", "amid"),
    ("asked", "requested", "inquired"),
    ("promised", "agreed", "planned"),
    ("piece", "work", "sample"),
    ("asymmetry", "difference", "contrast", "imbalance"),
    ("care", "attention", "focus", "effort"),
    ("quiet", "calm", "steady", "gentle"),
    ("comprehension", "understanding", "grasp"),
    ("terminology", "vocabulary", "language", "phrasing"),
)


def _build_draft_synonym_table() -> dict[str, tuple[str, ...]]:
    merged: dict[str, list[str]] = {}
    for group in DRAFT_SYNONYM_GROUPS:
        for word in group:
            bucket = merged.setdefault(word, [])
            for other in group:
                if other != word and other not in bucket:
                    bucket.append(other)
    return {word: tuple(others) for word, others in merged.items()}


DRAFT_SYNONYMS: dict[str, tuple[str, ...]] = _build_draft_synonym_table()


def draft_synonym_for(word: str, rng: random.Random) -> Optional[str]:
    """Return a capitalization-preserving alternate draft word, or None."""
    if not word or not word.isascii() or not word.isalpha():
        return None
    options = DRAFT_SYNONYMS.get(word.lower())
    if not options:
        return None
    replacement = _match_case(word, rng.choice(options))
    if replacement == word:
        return None
    return replacement
