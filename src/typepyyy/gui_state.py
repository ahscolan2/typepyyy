"""Tk-free state, schema, validation, and formatting helpers for the GUI.

Also shared with the CLI (e.g. preset parameter parsing) without importing
Tkinter or any optional live-replay emitter dependency.
"""

import argparse
from dataclasses import dataclass
import importlib
import importlib.util
import math
import sys
from typing import Any, Callable, Optional

from typepyyy import diagnostics
from typepyyy import macro_scripter as ms
from typepyyy import pipeline, presets
from typepyyy import timing_engine as te
from typepyyy.presets import (
    DEFAULT_GUI_BROWSER_CHANNEL,
    PARAGRAPH,
    default_parameter_strings as default_parameter_strings,
    get_default_browser_profile_dir,
)
from typepyyy.timing_engine import (
    AR1_PHI,
    DEFAULT_TARGET_AUTOCORRELATION,
    MAX_FATIGUE_RATE,
)

WINDOW_TITLE = "Typepyyy"
DEFAULT_TEXT = PARAGRAPH

# Poll interval for results coming back from the worker thread, ms.
POLL_MS = 60

# Maximum time close() waits for a cancelled worker before destroying root.
CLOSE_TIMEOUT_S = 10.0

# Cap huge JSON/replay text inserted into tk.Text so rendering cannot freeze
# the UI thread during a live replay countdown.
MAX_PREVIEW_CHARS = 512_000

# Confirm before inserting very large files into the Tk text editor widget.
LARGE_FILE_CONFIRM_CHARS = 512_000

# Cap log widget history so long-running GUI sessions stay responsive.
MAX_LOG_LINES = 1000

# Safe numeric bounds for live-replay timing options (aligned with main.py).
MIN_EMIT_SPEED = 1e-4
MAX_EMIT_SPEED = 1e4
MAX_EMIT_MAX_GAP_S = 86_400.0
MIN_EDITOR_TIMEOUT_S = 1.0
MAX_EDITOR_TIMEOUT_S = 86_400.0


def compute_window_geometry(
    screen_w: int, screen_h: int
) -> tuple[int, int, int, int]:
    """Return `(min_w, min_h, width, height)` clamped to screen dimensions."""
    min_w = min(760, screen_w)
    min_h = min(620, screen_h, max(400, screen_h - 60))
    width = min(screen_w, max(min_w, min(1000, screen_w - 80)))
    height = min(screen_h, max(min_h, min(780, screen_h - 100)))
    return min_w, min_h, width, height


def default_mono_font(platform: str = sys.platform) -> tuple[str, int]:
    """Return a clean cross-platform monospace font specification."""
    if platform == "win32":
        return ("Consolas", 10)
    if platform == "darwin":
        return ("Menlo", 10)
    return ("DejaVu Sans Mono", 10)


MONO = default_mono_font()

PROFILES: tuple[str, ...] = te.PROFILE_NAMES
PROFILE_DEFAULT = "average"

OUTPUT_FORMATS = (
    ("json", "JSON record (machine-readable)"),
    ("replay", "Writing replay (readable)"),
    ("replay-full", "Every keystroke, one per line"),
)
DEFAULT_FORMAT = "json"
FORMAT_EXTENSIONS = {"json": ".json", "replay": ".txt", "replay-full": ".txt"}

# Live replay is an optional feature with its own dependencies (the CLI's
# [docs] and [desktop] extras); the generator itself needs neither.
EMIT_EXTRAS = {
    "docs": (
        "playwright",
        'pip install ".[docs]", then playwright install chromium',
    ),
    "desktop": ("pynput", 'pip install ".[desktop]"'),
}
EMIT_TARGETS = tuple(EMIT_EXTRAS)


class ParameterValidationError(ValueError):
    """Validation failure annotated with the offending GUI tab and field key."""

    def __init__(
        self,
        message: str,
        *,
        tab: str = "model",
        field_key: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.tab = tab
        self.field_key = field_key


def _default_browser_profile() -> str:
    """Resolve the default browser profile path lazily without filesystem I/O."""
    return str(get_default_browser_profile_dir())


# -- parameter rules ---------------------------------------------------------


def _integer(raw: str) -> int:
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{raw!r} is not an integer") from None


def _number(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{raw!r} is not a number") from None
    if not math.isfinite(value):
        raise ValueError("must be a finite number")
    return value + 0.0


def _typo_model_name(raw: str) -> str:
    return raw.strip().lower()


def _typo_model(value: str) -> Optional[str]:
    if value in ms.TYPO_MODELS:
        return None
    options = " or ".join(repr(name) for name in ms.TYPO_MODELS)
    return f"must be {options}, got {value!r}"


def _probability(value: float) -> Optional[str]:
    if 0.0 <= value <= 1.0:
        return None
    return f"must be in [0, 1], got {value}"


def _positive(value: float) -> Optional[str]:
    if value > 0:
        return None
    return f"must be positive, got {value}"


def _non_negative(value: float) -> Optional[str]:
    if value >= 0.0:
        return None
    return f"must be 0 or more, got {value}"


def _fatigue_range(value: float) -> Optional[str]:
    if 0.0 <= value <= MAX_FATIGUE_RATE:
        return None
    return f"must be in [0, {MAX_FATIGUE_RATE}], got {value}"


def _below_1(value: float) -> Optional[str]:
    if 0.0 <= value < 1.0:
        return None
    return f"must be in [0, 1), got {value}"


def _autocorrelation(value: float) -> Optional[str]:
    if 0.0 <= value < AR1_PHI:
        return None
    return f"must be in [0, {AR1_PHI}), got {value}"


@dataclass(frozen=True)
class Field:
    """One model parameter: how to label it, parse it, and check it."""

    key: str
    label: str
    default: str
    hint: str
    parse: Callable[[str], Any]
    check: Optional[Callable[[Any], Optional[str]]] = None
    blank_is_default: bool = False
    choices: tuple[str, ...] = ()


GENERATOR_FIELDS: tuple[Field, ...] = (
    Field(
        key="seed",
        label="Seed",
        default="",
        hint="integer; blank for a random run (e.g. 42)",
        parse=_integer,
        check=_non_negative,
    ),
    Field(
        key="typo_rate",
        label="Typo rate",
        default=str(ms.TYPO_RATE),
        hint="per character, 0-1",
        parse=_number,
        check=_probability,
        blank_is_default=True,
    ),
    Field(
        key="typo_model",
        label="Typo model",
        default=ms.TYPO_MODEL_DEFAULT,
        hint="neighbor or rich; rich adds the cognitive error kinds",
        parse=_typo_model_name,
        check=_typo_model,
        blank_is_default=True,
        choices=tuple(ms.TYPO_MODELS),
    ),
    Field(
        key="composition",
        label="Composition",
        default=ms.COMPOSITION_DEFAULT,
        hint="Essay adds a review after 2-4 sentences",
        parse=lambda raw: raw.strip().lower(),
        check=lambda value: None if value in ms.COMPOSITIONS else "choose standard or essay",
        blank_is_default=True,
        choices=ms.COMPOSITIONS,
    ),
    Field(
        key="r_burst_probability",
        label="Revision probability",
        default=str(ms.R_BURST_PROBABILITY),
        hint="0-1; chance a burst ends in a rewrite",
        parse=_number,
        check=_probability,
        blank_is_default=True,
    ),
    Field(
        key="structural_revision_rate",
        label="Structural revision rate",
        default=str(ms.STRUCTURAL_REVISION_RATE),
        hint="0-1, per sentence or per review in essay mode",
        parse=_number,
        check=_probability,
        blank_is_default=True,
    ),
    Field(
        key="session_chars",
        label="Session length",
        default="",
        hint="characters; blank for 20-90 real minutes",
        parse=_integer,
        check=_positive,
    ),
    Field(
        key="target_autocorrelation",
        label="Rhythm autocorrelation",
        default="",
        hint=(
            f"blank for {DEFAULT_TARGET_AUTOCORRELATION}; "
            f"must be under {AR1_PHI}"
        ),
        parse=_number,
        check=_autocorrelation,
    ),
    Field(
        key="polling_hz",
        label="Keyboard polling (Hz)",
        default="0",
        hint="0 disables the simulated clock. Try 125 or 1000 Hz.",
        parse=lambda raw: pipeline.validate_polling_hz(_number(raw)),
        blank_is_default=True,
    ),
    Field(
        key="fatigue_rate",
        label="Fatigue rate",
        default=str(te.FATIGUE_RATE),
        hint=f"0-{MAX_FATIGUE_RATE}; slowdown added per 10 min of typing",
        parse=_number,
        check=_fatigue_range,
        blank_is_default=True,
    ),
    Field(
        key="warmup_strength",
        label="Warmup strength",
        default=str(te.WARMUP_STRENGTH),
        hint="0-1; initial slowness, gone in about a minute",
        parse=_number,
        check=_below_1,
        blank_is_default=True,
    ),
    Field(
        key="familiarity_boost",
        label="Familiarity boost",
        default=str(te.FAMILIARITY_BOOST),
        hint="0-1; speedup on digraphs already typed in this document",
        parse=_number,
        check=_below_1,
        blank_is_default=True,
    ),
)


def collect_parameters(raw: dict[str, str]) -> dict[str, Any]:
    """Turn the raw field strings into keyword arguments for generate_full_output."""
    if raw["profile"] not in PROFILES:
        raise ParameterValidationError(
            f"Profile: choose one of {', '.join(PROFILES)}",
            tab="model",
            field_key="profile",
        )
    kwargs: dict[str, Any] = {"profile": raw["profile"]}
    for field in GENERATOR_FIELDS:
        text = raw.get(field.key, field.default).strip()
        if not text:
            if not field.blank_is_default:
                kwargs[field.key] = None
            continue
        try:
            value = field.parse(text)
        except ValueError as exc:
            raise ParameterValidationError(
                f"{field.label}: {exc}",
                tab="model",
                field_key=field.key,
            ) from None
        if field.check is not None:
            problem = field.check(value)
            if problem is not None:
                raise ParameterValidationError(
                    f"{field.label}: {problem}",
                    tab="model",
                    field_key=field.key,
                )
        kwargs[field.key] = value
    return kwargs


# -- emission options --------------------------------------------------------


def default_emit_options() -> dict[str, Any]:
    """The untouched GUI emission controls (off by default; Chrome for Docs)."""
    return presets.default_emit_options()


def collect_emit_options(raw: dict[str, Any]) -> Optional[argparse.Namespace]:
    """Turn the emission controls into the namespace main.emit_record consumes."""
    if not raw["enabled"]:
        return None
    target = raw["target"]
    if target not in EMIT_TARGETS:
        raise ParameterValidationError(
            f"Unknown replay target: {target!r}",
            tab="replay",
            field_key="target",
        )

    speed_text = raw["emit_speed"].strip() or "1.0"
    try:
        speed = _number(speed_text)
    except ValueError as exc:
        raise ParameterValidationError(
            f"Emission speed: {exc}",
            tab="replay",
            field_key="emit_speed",
        ) from None
    if speed < MIN_EMIT_SPEED or speed > MAX_EMIT_SPEED:
        raise ParameterValidationError(
            f"Emission speed: must be in [{MIN_EMIT_SPEED:g}, {MAX_EMIT_SPEED:g}], got {speed}",
            tab="replay",
            field_key="emit_speed",
        )

    gap_text = raw["emit_max_gap_s"].strip()
    max_gap_s: Optional[float] = None
    if gap_text:
        try:
            max_gap_s = _number(gap_text)
        except ValueError as exc:
            raise ParameterValidationError(
                f"Silence cap: {exc}",
                tab="replay",
                field_key="emit_max_gap_s",
            ) from None
        if max_gap_s < 0.0 or max_gap_s > MAX_EMIT_MAX_GAP_S:
            raise ParameterValidationError(
                f"Silence cap: must be in [0, {MAX_EMIT_MAX_GAP_S:g}], got {max_gap_s}",
                tab="replay",
                field_key="emit_max_gap_s",
            )

    if target == "docs":
        doc_id = raw["doc_id"].strip()
        if not doc_id:
            raise ParameterValidationError(
                "Doc ID: required for Google Docs emission",
                tab="replay",
                field_key="doc_id",
            )
        docs_emitter = importlib.import_module("typepyyy.docs_emitter")
        try:
            docs_emitter.normalize_doc_id(doc_id)
        except ValueError as exc:
            raise ParameterValidationError(
                f"Doc ID: {exc}",
                tab="replay",
                field_key="doc_id",
            ) from None

        browser_profile = raw["browser_profile"].strip() or _default_browser_profile()
        browser_channel = raw.get("browser_channel", DEFAULT_GUI_BROWSER_CHANNEL)
        if browser_channel not in ("chromium", "chrome", "msedge"):
            raise ParameterValidationError(
                "Browser: choose chromium, chrome, or msedge",
                tab="replay",
                field_key="browser_channel",
            )
        try:
            timeout = _number(str(raw.get("editor_timeout_s", "300")).strip() or "300")
        except ValueError as exc:
            raise ParameterValidationError(
                f"Editor timeout: {exc}",
                tab="replay",
                field_key="editor_timeout_s",
            ) from None
        if timeout < MIN_EDITOR_TIMEOUT_S or timeout > MAX_EDITOR_TIMEOUT_S:
            raise ParameterValidationError(
                f"Editor timeout: must be in [{MIN_EDITOR_TIMEOUT_S:g}, {MAX_EDITOR_TIMEOUT_S:g}], got {timeout}",
                tab="replay",
                field_key="editor_timeout_s",
            )
        headless = bool(raw.get("headless", False))
    else:
        # Desktop mode ignores Docs-only controls (which are disabled in the UI).
        doc_id = ""
        browser_profile = _default_browser_profile()
        browser_channel = DEFAULT_GUI_BROWSER_CHANNEL
        timeout = 300.0
        headless = False

    return argparse.Namespace(
        emit=target,
        doc_id=doc_id or None,
        emit_speed=speed,
        emit_max_gap_s=max_gap_s,
        headless=headless,
        browser_profile=browser_profile,
        browser_channel=browser_channel,
        editor_timeout_s=timeout,
    )


def emit_support() -> dict[str, tuple[bool, str]]:
    """Whether each emission target's dependency is importable."""
    support = {}
    for target, (module, install) in EMIT_EXTRAS.items():
        available = importlib.util.find_spec(module) is not None
        support[target] = (available, "" if available else install)
    return support


# -- output & live estimates -------------------------------------------------


def render_output(record: dict[str, Any], fmt: str) -> str:
    """Serialise `record` in one of the CLI's output formats."""
    main_mod = importlib.import_module("typepyyy.main")
    return main_mod.render_record(record, fmt)


def _format_preview_text(record: dict[str, Any], fmt: str) -> str:
    """Render output for the preview widget, truncating huge payloads safely."""
    rendered = render_output(record, fmt).removesuffix("\n")
    if len(rendered) > MAX_PREVIEW_CHARS:
        return (
            rendered[:MAX_PREVIEW_CHARS]
            + "\n\n... [Preview truncated for responsiveness; click Save output... "
            "to write the complete file.]"
        )
    return rendered


def format_profile_hint(profile: str) -> str:
    """Return the human-readable description for a skill profile."""
    try:
        return te.get_profile(profile).description
    except ValueError:
        return ""


def _safe_float(raw: Any, default: float, *, low: float = 0.0, high: Optional[float] = None) -> float:
    text = str(raw).strip() if raw is not None else ""
    if not text:
        return default
    try:
        val = float(text)
    except ValueError:
        return default
    if not math.isfinite(val) or val < low:
        return default
    if high is not None and val > high:
        return default
    return val


def safe_emit_timing_options(
    raw_emit: dict[str, Any],
) -> tuple[float, Optional[float], Optional[str], float]:
    """Safely extract `(speed, max_gap_s, target, initial_delay_s)` for estimates."""
    if not raw_emit.get("enabled"):
        return 1.0, None, None, 0.0
    target = raw_emit.get("target")
    if target not in EMIT_TARGETS:
        target = None
    speed = _safe_float(
        raw_emit.get("emit_speed"), 1.0, low=MIN_EMIT_SPEED, high=MAX_EMIT_SPEED
    )
    gap_text = str(raw_emit.get("emit_max_gap_s", "")).strip()
    max_gap_s: Optional[float] = None
    if gap_text:
        parsed_gap = _safe_float(gap_text, -1.0, low=0.0, high=MAX_EMIT_MAX_GAP_S)
        if parsed_gap >= 0.0:
            max_gap_s = parsed_gap
    initial_delay_s = (
        diagnostics.DESKTOP_INITIAL_DELAY_S if target == "desktop" else 0.0
    )
    return speed, max_gap_s, target, initial_delay_s


def _float_matches(meta_value: Any, current_value: float) -> bool:
    """True when `meta_value` is a finite number matching `current_value`."""
    if isinstance(meta_value, bool) or not isinstance(meta_value, (int, float)):
        return False
    value = float(meta_value)
    if not math.isfinite(value):
        return False
    return math.isclose(value, current_value, rel_tol=1e-6, abs_tol=1e-9)


def record_matches_inputs(
    record: Optional[dict[str, Any]],
    text: str,
    raw_params: dict[str, str],
) -> bool:
    """True when `record` matches `text` and all generator input fields."""
    if not isinstance(record, dict):
        return False
    if record.get("target_text") != text:
        return False
    keystrokes = record.get("keystrokes")
    if not isinstance(keystrokes, list) or not keystrokes:
        return False
    meta = record.get("metadata")
    if not isinstance(meta, dict):
        return False

    merged = default_parameter_strings()
    merged.update({key: str(val) for key, val in raw_params.items()})
    try:
        parsed = collect_parameters(merged)
    except ValueError:
        return False

    expected_profile = parsed["profile"]
    expected_typo_model = parsed.get("typo_model", ms.TYPO_MODEL_DEFAULT)
    expected_typo_rate = float(parsed.get("typo_rate", ms.TYPO_RATE))
    expected_r_burst = float(
        parsed.get("r_burst_probability", ms.R_BURST_PROBABILITY)
    )
    expected_struct_rev = float(
        parsed.get("structural_revision_rate", ms.STRUCTURAL_REVISION_RATE)
    )
    expected_seed = parsed.get("seed")
    expected_session_chars = parsed.get("session_chars")
    expected_acf = (
        DEFAULT_TARGET_AUTOCORRELATION
        if parsed.get("target_autocorrelation") is None
        else float(parsed["target_autocorrelation"])
    )
    expected_fatigue = float(parsed.get("fatigue_rate", te.FATIGUE_RATE))
    expected_warmup = float(parsed.get("warmup_strength", te.WARMUP_STRENGTH))
    expected_familiarity = float(
        parsed.get("familiarity_boost", te.FAMILIARITY_BOOST)
    )

    if not _float_matches(meta.get("polling_hz", 0.0), parsed.get("polling_hz", 0.0)):
        return False
    if meta.get("profile") != expected_profile:
        return False
    if meta.get("composition", ms.COMPOSITION_DEFAULT) != parsed.get(
        "composition", ms.COMPOSITION_DEFAULT
    ):
        return False

    record_typo_model = meta.get("typo_model")
    if (
        not isinstance(record_typo_model, str)
        or record_typo_model.strip().lower() != expected_typo_model
    ):
        return False

    if expected_seed is not None:
        record_seed = meta.get("seed")
        if (
            isinstance(record_seed, bool)
            or not isinstance(record_seed, int)
            or record_seed != expected_seed
        ):
            return False

    record_session_chars = meta.get("session_chars")
    if expected_session_chars is None:
        if record_session_chars is not None:
            return False
    else:
        if (
            isinstance(record_session_chars, bool)
            or not isinstance(record_session_chars, int)
            or record_session_chars != expected_session_chars
        ):
            return False

    for key, expected_val in (
        ("typo_rate", expected_typo_rate),
        ("r_burst_probability", expected_r_burst),
        ("structural_revision_rate", expected_struct_rev),
        ("target_autocorrelation", expected_acf),
        ("fatigue_rate", expected_fatigue),
        ("warmup_strength", expected_warmup),
        ("familiarity_boost", expected_familiarity),
    ):
        if not _float_matches(meta.get(key), expected_val):
            return False

    return True


def estimate_duration_for_gui(
    text: str,
    raw_params: dict[str, str],
    raw_emit: dict[str, Any],
    *,
    record: Optional[dict[str, Any]] = None,
) -> tuple[float, bool]:
    """Return `(duration_s, is_exact)` for live GUI display."""
    speed, max_gap_s, _target, initial_delay_s = safe_emit_timing_options(raw_emit)
    selected_profile = raw_params.get("profile", PROFILE_DEFAULT)
    typo_rate = _safe_float(raw_params.get("typo_rate"), ms.TYPO_RATE, low=0.0, high=1.0)
    r_burst = _safe_float(
        raw_params.get("r_burst_probability"),
        ms.R_BURST_PROBABILITY,
        low=0.0,
        high=1.0,
    )
    struct_rev = _safe_float(
        raw_params.get("structural_revision_rate"),
        ms.STRUCTURAL_REVISION_RATE,
        low=0.0,
        high=1.0,
    )

    if record is not None and record_matches_inputs(record, text, raw_params):
        try:
            exact = diagnostics.estimate_replay_duration_s(
                record,
                speed=speed,
                max_gap_s=max_gap_s,
                initial_delay_s=initial_delay_s,
            )
            return exact, True
        except ValueError:
            pass

    if not text:
        return 0.0, False

    profile = selected_profile
    if profile not in PROFILES:
        profile = PROFILE_DEFAULT
    try:
        session_chars = int(str(raw_params.get("session_chars", "")).strip())
    except ValueError:
        session_chars = 0
    is_essay = raw_params.get("composition", "").strip().lower() == "essay"
    est = diagnostics.estimate_typing_duration_s(
        len(text),
        profile,
        emit_speed=speed,
        emit_max_gap_s=max_gap_s,
        typo_rate=typo_rate,
        r_burst_probability=r_burst,
        structural_revision_rate=0 if is_essay else struct_rev,
        session_chars=session_chars if session_chars > 0 else None,
        initial_delay_s=initial_delay_s,
    )
    if is_essay:
        # A rate per review is much cheaper than a whole-sentence rewrite
        # at the same rate. Approximate a short replacement and its Backspaces.
        sentences = sum(
            ms.MacroScripter._context_after(word) == "sentence" for word in text.split()
        )
        if sentences >= 2:
            reviews = max(1.0, sentences / 2.8)
            planning = 4.3 if max_gap_s is None else min(4.3, max_gap_s)
            rewrite = 20 * 60 / (te.PROFILES[profile].target_wpm * 5)
            est += reviews * (planning + struct_rev * rewrite) / speed
    return est, False


def format_char_count_status(
    text: str,
    raw_params: dict[str, str],
    raw_emit: dict[str, Any],
    *,
    record: Optional[dict[str, Any]] = None,
    estimate: Optional[tuple[float, bool]] = None,
) -> str:
    """Format the Text-tab footer with char count, word count, and duration."""
    chars = len(text)
    words = len(text.split())
    if chars == 0:
        return "0 characters | 0 words"
    dur_s, is_exact = (
        estimate
        if estimate is not None
        else estimate_duration_for_gui(text, raw_params, raw_emit, record=record)
    )
    human = diagnostics.format_duration_human(dur_s)
    if is_exact:
        return f"{chars} characters | {words} words | replay {human}"
    return f"{chars} characters | {words} words | est. ~{human}"


def format_emit_hint(
    raw_emit: dict[str, Any],
    support: dict[str, tuple[bool, str]],
    text: str,
    raw_params: dict[str, str],
    *,
    record: Optional[dict[str, Any]] = None,
    estimate: Optional[tuple[float, bool]] = None,
) -> str:
    """Format the Live-replay tab hint including availability, duration, and staleness."""
    if not raw_emit.get("enabled"):
        return ""
    target = raw_emit.get("target", "desktop")
    available, install = support.get(target, (False, ""))
    if not available:
        return f"'{target}' emission is not installed. Enable it with: {install}"

    dur_s, is_exact = (
        estimate
        if estimate is not None
        else estimate_duration_for_gui(text, raw_params, raw_emit, record=record)
    )
    human = diagnostics.format_duration_human(dur_s)
    if text:
        dur_text = (
            f"Exact replay duration: {human}"
            if is_exact
            else f"Estimated replay duration: ~{human}"
        )
    else:
        dur_text = ""

    stale_notice = (
        " Existing record is out of date; regenerate to replay current inputs."
        if record is not None and not is_exact
        else ""
    )

    if target == "desktop":
        base = (
            "Focus the destination editor during the five-second countdown. "
            "Press Esc or Stop replay to cancel."
        )
        if dur_text:
            return f"{base} {dur_text} (includes 5s countdown).{stale_notice}"
        return f"{base}{stale_notice}"
    if dur_text:
        return f"{dur_text}.{stale_notice}"
    return stale_notice.strip()
