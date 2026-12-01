"""Built-in writing setups and per-user storage paths for Typepyyy."""

import contextlib
from dataclasses import dataclass, field
import os
from pathlib import Path
import stat
import sys
from typing import Any

from typepyyy import __version__
from typepyyy import macro_scripter as ms
from typepyyy import timing_engine as te

APP_NAME = "Typepyyy"

# Default browser channel for the desktop GUI (uses installed Chrome so the
# packaged Windows EXE does not require bundled Playwright Chromium binaries).
DEFAULT_GUI_BROWSER_CHANNEL = "chrome"

PARAGRAPH = (
    "On Saturday morning, our neighborhood library opened its doors for a small "
    "community workshop. A dozen people gathered around a long table, each carrying "
    "a notebook and an idea they wanted to explore. Maya brought sketches for a "
    "garden, while Leo described a simple website that could help neighbors share "
    "tools. We spent the first hour asking questions, comparing plans, and correcting "
    "details that seemed clear at first but needed another look. By lunchtime, the "
    "table was covered with notes, arrows, and a few crossed-out sentences. Nobody "
    "had finished a perfect project, but everyone had made something more useful "
    "than the idea they arrived with. We agreed to meet again next month, bring "
    "our progress, and leave plenty of room for new suggestions."
)
CHECK_TEXT = (
    f"Hello Google Docs! Testing Typepyyy [v{__version__}]: "
    "100% real (keystrokes) + #symbols."
)


def _ensure_private_dir(path: Path) -> Path:
    """Create `path` and restrict permissions to owner-only on POSIX.

    Refuses symlinks before creating or tightening permissions so a symlinked
    directory target is never modified.
    """
    if path.is_symlink():
        raise OSError(f"Refusing symlink directory: {path}")
    if os.name == "posix":
        if not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.mkdir(path, 0o700)
        except FileExistsError:
            pass
        st = os.lstat(path)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise OSError(f"Refusing non-directory or symlink path: {path}")
        if (
            hasattr(os, "O_NOFOLLOW")
            and hasattr(os, "O_DIRECTORY")
            and hasattr(os, "fchmod")
        ):
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
            try:
                st_fd = os.fstat(fd)
                if not stat.S_ISDIR(st_fd.st_mode):
                    raise OSError(f"Refusing non-directory path: {path}")
                with contextlib.suppress(OSError):
                    os.fchmod(fd, 0o700)
            finally:
                os.close(fd)
        else:
            with contextlib.suppress(OSError):
                os.chmod(path, 0o700)
        return path

    path.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or not path.is_dir():
        raise OSError(f"Refusing non-directory or symlink path: {path}")
    return path


def _resolve_base_data_dir() -> Path:
    """Return the platform-appropriate per-user data directory root."""
    override = os.environ.get("TYPEPYYY_DATA_DIR", "").strip()
    if override:
        if "\x00" in override:
            raise ValueError("TYPEPYYY_DATA_DIR must not contain NUL bytes")
        override_path = Path(override)
        if override_path.is_absolute():
            return override_path

    if sys.platform == "win32":
        local_appdata = os.environ.get("LOCALAPPDATA", "").strip()
        if local_appdata and "\x00" not in local_appdata:
            candidate = Path(local_appdata)
            if candidate.is_absolute():
                return candidate
        return Path.home() / "AppData" / "Local"

    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support"

    xdg = os.environ.get("XDG_DATA_HOME", "").strip()
    if xdg and "\x00" not in xdg:
        candidate = Path(xdg)
        if candidate.is_absolute():
            return candidate
    return Path.home() / ".local" / "share"


def get_app_data_dir(*, create: bool = False) -> Path:
    """Return Typepyyy's per-user application data directory.

    By default this is a pure path lookup with no filesystem side effects; pass
    `create=True` at write time to create the directory with owner-only POSIX
    permissions.
    """
    path = _resolve_base_data_dir() / APP_NAME
    if create:
        _ensure_private_dir(path)
    return path


def get_default_browser_profile_dir(*, create: bool = False) -> Path:
    path = get_app_data_dir(create=create) / "browser_profile"
    if create:
        _ensure_private_dir(path)
    return path


def get_default_output_dir(*, create: bool = False) -> Path:
    path = get_app_data_dir(create=create) / "output"
    if create:
        _ensure_private_dir(path)
    return path


def default_parameter_strings() -> dict[str, str]:
    """Default generator field strings shared by presets and the GUI."""
    return {
        "profile": "average",
        "seed": "",
        "typo_rate": str(ms.TYPO_RATE),
        "typo_model": ms.TYPO_MODEL_DEFAULT,
        "r_burst_probability": str(ms.R_BURST_PROBABILITY),
        "structural_revision_rate": str(ms.STRUCTURAL_REVISION_RATE),
        "session_chars": "",
        "target_autocorrelation": "",
        "fatigue_rate": str(te.FATIGUE_RATE),
        "warmup_strength": str(te.WARMUP_STRENGTH),
        "familiarity_boost": str(te.FAMILIARITY_BOOST),
    }


def default_emit_options() -> dict[str, Any]:
    """Default GUI emission controls (single source of truth for presets and GUI)."""
    return {
        "enabled": False,
        "target": "desktop",
        "doc_id": "",
        "emit_speed": "1.0",
        "emit_max_gap_s": "",
        "headless": False,
        "browser_profile": str(get_default_browser_profile_dir()),
        "browser_channel": DEFAULT_GUI_BROWSER_CHANNEL,
        "editor_timeout_s": "300",
    }


def _validate_preset_parameters(slug: str, parameters: dict[str, Any]) -> None:
    valid_keys = frozenset(default_parameter_strings())
    unknown = sorted(set(parameters) - valid_keys)
    if unknown:
        raise ValueError(
            f"Preset {slug!r} has unknown parameter key(s): {', '.join(unknown)}"
        )
    if "profile" in parameters:
        te.get_profile(str(parameters["profile"]))


@dataclass(frozen=True)
class Preset:
    slug: str
    name: str
    description: str
    sample_text: str = PARAGRAPH
    parameters: dict[str, Any] = field(default_factory=dict)
    emit_enabled: bool = False
    emit_speed: float = 1.0
    emit_max_gap_s: float | None = None

    def __post_init__(self) -> None:
        _validate_preset_parameters(self.slug, self.parameters)

    def to_gui_parameters(self) -> dict[str, str]:
        _validate_preset_parameters(self.slug, self.parameters)
        values = default_parameter_strings()
        values.update(
            {
                key: "" if value is None else str(value)
                for key, value in self.parameters.items()
            }
        )
        return values

    def to_gui_emit_options(self) -> dict[str, Any]:
        options = default_emit_options()
        options.update(
            {
                "enabled": self.emit_enabled,
                "emit_speed": str(self.emit_speed),
                "emit_max_gap_s": (
                    "" if self.emit_max_gap_s is None else str(self.emit_max_gap_s)
                ),
            }
        )
        return options


BUILTIN_PRESETS = (
    Preset(
        "preview",
        "Preview only",
        "Generate and save a record without typing into an editor.",
    ),
    Preset(
        "confirmed",
        "Confirmed Google Docs",
        "Verified paragraph replay settings: corrections and pauses at 2.5x speed.",
        sample_text="\n\n" + PARAGRAPH,
        parameters={"seed": 23, "typo_rate": 0.06},
        emit_enabled=True,
        emit_speed=2.5,
    ),
    Preset(
        "slower",
        "Slower writing",
        "Half the replay speed of the confirmed setup, with its pauses preserved.",
        parameters={"seed": 23, "typo_rate": 0.06},
        emit_enabled=True,
        emit_speed=1.25,
    ),
    Preset(
        "breaks",
        "Writing with breaks",
        "Slower writing with a break after roughly 240 characters; pauses last up to 20 seconds.",
        parameters={"seed": 23, "typo_rate": 0.06, "session_chars": 240},
        emit_enabled=True,
        emit_speed=1.25,
        emit_max_gap_s=25.0,
    ),
    Preset(
        "quick-verify",
        "Quick editor check",
        "Short punctuation, symbol, and typo-correction sample for checking live editors.",
        sample_text=CHECK_TEXT,
        parameters={"seed": 42, "typo_rate": 0.06},
        emit_enabled=True,
        emit_speed=2.5,
    ),
    Preset(
        "novice-draft",
        "Novice careful draft",
        "Beginner or careful draft (~26 WPM): rich errors, frequent revisions, and noticeable fatigue.",
        parameters={
            "profile": "novice",
            "typo_rate": "0.05",
            "typo_model": "rich",
            "r_burst_probability": "0.30",
            "structural_revision_rate": "0.10",
            "fatigue_rate": "0.05",
        },
        emit_enabled=False,
    ),
    Preset(
        "natural-essay",
        "Natural essay (average, rich)",
        "Everyday adult essay drafting (~52 WPM): balanced rhythm with rich errors and natural revisions.",
        parameters={
            "profile": "average",
            "typo_rate": "0.035",
            "typo_model": "rich",
            "r_burst_probability": "0.22",
            "structural_revision_rate": "0.08",
        },
        emit_enabled=False,
    ),
    Preset(
        "fast-composer",
        "Fast touch typist",
        "Proficient touch typist (~74 WPM): rich errors, steady bursts, and stronger digraph familiarity.",
        parameters={
            "profile": "fast",
            "typo_rate": "0.03",
            "typo_model": "rich",
            "r_burst_probability": "0.18",
            "structural_revision_rate": "0.06",
            "familiarity_boost": "0.10",
        },
        emit_enabled=False,
    ),
    Preset(
        "expert-sprint",
        "Expert speed typist",
        "High-speed touch typist (~100 WPM): rich errors, rapid flow, light warmup, and strong familiarity.",
        parameters={
            "profile": "expert",
            "typo_rate": "0.025",
            "typo_model": "rich",
            "r_burst_probability": "0.12",
            "structural_revision_rate": "0.04",
            "warmup_strength": "0.06",
            "familiarity_boost": "0.12",
        },
        emit_enabled=False,
    ),
)


def list_presets() -> list[Preset]:
    return list(BUILTIN_PRESETS)


def get_preset(name: str) -> Preset:
    for preset in BUILTIN_PRESETS:
        if name.casefold() in (preset.slug.casefold(), preset.name.casefold()):
            return preset
    raise KeyError(f"Unknown setup: {name}")
