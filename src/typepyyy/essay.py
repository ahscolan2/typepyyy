"""Sentence-group reviews for essay composition, before motor timing is assigned."""

import math
import random
import re

from typepyyy import error_models as errors
from typepyyy import macro_scripter as ms

# These are simulation choices, not fitted population parameters. Keep rewrites
# local to the current line, even if a sentence spans most of a paragraph.
MAX_TAIL = 48
_SPACE = re.compile(r"\s*")
_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_PHRASING = {
    "can": "could",
    "could": "can",
    "is": "seems to be",
    "are": "seem to be",
    "cannot": "can't",
    "can't": "cannot",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "won't": "will not",
    "should": "ought to",
    "because": "mainly because",
    "often": "in many cases",
    "helps": "can help",
    "shows": "seems to show",
}
_OPTIONAL = frozenset(
    "also quite very really fairly rather often simply usually generally "
    "especially particularly sometimes clearly probably perhaps".split()
)


class EssayPlanner:
    """Make a review decision once per group, independent of the typo stream."""

    def __init__(self, seed: int | None, revision_rate: float):
        self._schedule = random.Random(None if seed is None else seed ^ 0x45535341)
        self._draft = random.Random(None if seed is None else seed ^ 0x44524146)
        self._rate = revision_rate
        self._sentences = 0
        self._next = self._group_length()

    def _group_length(self) -> int:
        return self._schedule.choices((2, 3, 4), weights=(4, 4, 2))[0]

    def review(
        self, text: str, start: int | None, end: int, events: list[ms.ScriptEvent]
    ) -> bool:
        """Replace a clean draft span before the review, then restore the target."""
        if start is None:
            return False
        self._sentences += 1
        if self._sentences < 2:
            return False
        gap = _SPACE.match(text, end)
        at_end = gap.end() == len(text)
        paragraph = ms.MacroScripter._paragraph_trailing(text, end, gap.end())
        if self._sentences < self._next and not (paragraph or at_end):
            return False

        self._sentences = 0
        self._next = self._group_length()
        median = 6700 if paragraph else 4300
        pause = self._schedule.lognormvariate(math.log(median), 0.42)
        cut = None
        if self._draft.random() < self._rate:
            cut = self._plant_draft(text, start, end, events)
        if cut is None and at_end:
            # There is no next keystroke to replay a trailing planning pause.
            return False
        events.append(ms.ScriptEvent(
            ms.OP_PAUSE, duration_ms=min(15000, max(2000, pause)),
            role=ms.ROLE_REVIEW, tag="essay_review",
        ))
        if cut is not None:
            offset, count = cut
            events.append(ms.ScriptEvent(
                ms.OP_DELETE, count=count, role=ms.ROLE_REVISION_DELETE,
                tag="revision_backspace",
            ))
            recovery = self._draft.lognormvariate(math.log(520), 0.45)
            events.append(ms.ScriptEvent(
                ms.OP_PAUSE, duration_ms=min(3000, max(120, recovery)),
                role=ms.ROLE_REVISION_RETYPE, tag="revision_retype",
            ))
            events.extend(
                ms.ScriptEvent(ms.OP_TYPE, char=ch, role=ms.ROLE_REVISION_RETYPE)
                for ch in text[offset:end]
            )
        return True

    def _plant_draft(
        self, text: str, start: int, end: int, events: list[ms.ScriptEvent]
    ) -> tuple[int, int] | None:
        """Return the target cut and *draft* Backspace count, or leave it alone.

        The suffix index stops at earlier edits and gaps. Only ordinary text
        and its pauses may be rewritten, so error counts and repairs stay valid.
        """
        indices: dict[int, int] = {}
        pos = end
        for i in range(len(events) - 1, -1, -1):
            event = events[i]
            if pos <= max(start, end - MAX_TAIL) or event.role != ms.ROLE_TEXT:
                break
            if event.op == ms.OP_PAUSE:
                continue
            if event.op != ms.OP_TYPE or event.char in "\r\n\t\u2028\u2029":
                break
            pos -= 1
            indices[pos] = i

        candidates = []
        for word in _WORD.finditer(text, pos, end):
            a, b = word.span()
            if a > start and not text[a - 1].isspace():
                continue
            if b < end and text[b] not in " .,;:!?":
                continue
            core = word.group()
            if not core.islower() and not (a == start and core.istitle()):
                continue
            if not errors.is_grapheme_safe_span(text, a, end):
                continue
            alt = errors.draft_synonym_for(core, self._draft)
            if alt:
                candidates.append((a, b, alt))
            phrase = _PHRASING.get(core.lower())
            if phrase:
                candidates.append((a, b, phrase.capitalize() if core.istitle() else phrase))
            if a > start and core in _OPTIONAL and text[b:b + 1] == " " and b + 1 < end:
                candidates.append((a, b + 1, ""))

        if not candidates:
            # Abandon a continuation without introducing English into other scripts.
            if (
                end - 1 not in indices or text[end - 1] != "."
                or not text[start:end].isascii() or " " not in text[start:end]
                or not text[end - 2].isalpha()
            ):
                return None
            candidates.append((end - 1, end, self._draft.choice(ms._PERIOD_TO_CLAUSE_DRAFTS)))
        a, b, draft = self._draft.choice(candidates)
        count = len(draft) + end - b
        if count > MAX_TAIL or not count:
            return None
        events[indices[a]:indices[b - 1] + 1] = [
            ms.ScriptEvent(ms.OP_TYPE, char=ch) for ch in draft
        ]
        return a, count
