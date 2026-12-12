"""Generate synthetic writing-process records from text.

The optional ``--emit`` flag replays a record into Google Docs or a focused
desktop editor. Those integrations load their dependencies only when used.
"""

import argparse
import errno
import importlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
from typing import Callable, Optional

from typepyyy import __version__
from typepyyy import diagnostics
from typepyyy import gui_state
from typepyyy import macro_scripter as ms
from typepyyy import pipeline, replay
from typepyyy import timing_engine as te
from typepyyy.presets import (
    get_default_browser_profile_dir,
    get_preset,
    list_presets,
)

# Every record carries this so generated data can always be identified as
# synthetic, wherever it ends up.
WATERMARK = {
    "generated_by": "Typepyyy-Research",
    "purpose": "detection_training",
    "synthetic_research_data": True,
    "schema_version": 2,
}

# Safety ceiling on loaded input text files (10 MiB) to prevent accidental
# memory exhaustion during record expansion.
MAX_INPUT_BYTES = 10 * 1024 * 1024

# Safe numeric bounds for live-replay timing options (preventing float overflow
# or underflow when scaling timelines or converting timeouts to milliseconds).
MIN_EMIT_SPEED = 1e-4
MAX_EMIT_SPEED = 1e4
MAX_EMIT_MAX_GAP_S = 86_400.0
MIN_EDITOR_TIMEOUT_S = 1.0
MAX_EDITOR_TIMEOUT_S = 86_400.0

_ESCAPED_AT_RE = re.compile(r"\\+@")


def load_text(text_arg: str, *, max_bytes: int = MAX_INPUT_BYTES) -> str:
    """Return the literal argument, or the contents of @path.

    A leading '@' means "read from this file". Prefix with a backslash to pass
    literal text starting with '@' (each leading backslash before '@' escapes
    one level: ``\\@foo`` -> ``@foo``, ``\\\\@foo`` -> ``\\@foo``).
    """
    if _ESCAPED_AT_RE.match(text_arg):
        return text_arg[1:]
    if text_arg.startswith("@"):
        raw_path = text_arg[1:]
        if not raw_path or not raw_path.strip():
            raise ValueError("missing file path after '@'")
        if "\x00" in raw_path:
            raise ValueError("text file path must not contain NUL bytes")
        path = Path(raw_path).expanduser()
        flags = (
            os.O_RDONLY
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_BINARY", 0)
        )
        try:
            fd = os.open(path, flags)
        except FileNotFoundError:
            raise FileNotFoundError(f"text file not found: {path}") from None
        except IsADirectoryError:
            raise ValueError(
                f"text path is a directory, not a file: {path}"
            ) from None
        except PermissionError:
            if path.is_dir():
                raise ValueError(
                    f"text path is a directory, not a file: {path}"
                ) from None
            raise

        try:
            st = os.fstat(fd)
            if stat.S_ISDIR(st.st_mode):
                raise ValueError(
                    f"text path is a directory, not a file: {path}"
                )
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"text path is not a regular file: {path}")
            if max_bytes > 0 and st.st_size > max_bytes:
                raise ValueError(
                    f"text file {path} is {st.st_size:,} bytes, exceeding the "
                    f"{max_bytes:,}-byte limit"
                )
        except BaseException:
            os.close(fd)
            raise

        with os.fdopen(fd, "rb") as handle:
            if max_bytes > 0:
                raw = handle.read(max_bytes + 1)
                if len(raw) > max_bytes:
                    raise ValueError(
                        f"text file {path} exceeds the {max_bytes:,}-byte limit"
                    )
            else:
                raw = handle.read()

        try:
            return (
                raw.decode("utf-8-sig")
                .replace("\r\n", "\n")
                .replace("\r", "\n")
            )
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"text file {path} is not valid UTF-8: {exc}"
            ) from None
    return text_arg


def generate_full_output(
    text: str,
    profile: str = "average",
    seed: Optional[int] = None,
    typo_rate: float = ms.TYPO_RATE,
    r_burst_probability: float = ms.R_BURST_PROBABILITY,
    session_chars: Optional[int] = None,
    target_autocorrelation: Optional[float] = None,
    structural_revision_rate: float = ms.STRUCTURAL_REVISION_RATE,
    fatigue_rate: float = te.FATIGUE_RATE,
    warmup_strength: float = te.WARMUP_STRENGTH,
    familiarity_boost: float = te.FAMILIARITY_BOOST,
    typo_model: str = ms.TYPO_MODEL_DEFAULT,
    polling_hz: float = 0.0,
    composition: str = ms.COMPOSITION_DEFAULT,
) -> dict:
    """Generate one watermarked synthetic record for `text`."""
    record = pipeline.generate(
        text=text,
        profile=profile,
        seed=seed,
        typo_rate=typo_rate,
        r_burst_probability=r_burst_probability,
        session_chars=session_chars,
        target_autocorrelation=target_autocorrelation,
        structural_revision_rate=structural_revision_rate,
        fatigue_rate=fatigue_rate,
        warmup_strength=warmup_strength,
        familiarity_boost=familiarity_boost,
        typo_model=typo_model,
        polling_hz=polling_hz,
        composition=composition,
    )
    return {**WATERMARK, **record}


def render_record(
    record: dict,
    output_format: str,
    *,
    ensure_ascii: bool = False,
) -> str:
    """Serialise `record` in the requested output format."""
    if output_format == "json":
        return (
            json.dumps(
                record, indent=2, ensure_ascii=ensure_ascii, allow_nan=False
            )
            + "\n"
        )
    if output_format == "replay":
        return replay.render(record) + "\n"
    if output_format == "replay-full":
        return replay.render(record, full=True) + "\n"
    raise ValueError(f"unknown output format {output_format!r}")


def summary_line(record: dict) -> str:
    """One-line summary shared by CLI --verbose and GUI status/log."""
    stats = record["statistics"]
    return (
        f"{record['metadata']['input_chars']} chars, "
        f"{stats['keystrokes']} keystrokes, "
        f"{stats['backspaces']} backspaces, "
        f"{stats['session_gaps']} session gaps, "
        f"{stats['wpm_active']:.1f} WPM active, "
        f"lag-1 autocorrelation {stats['lag1_autocorrelation']:.3f}"
    )


def _write_exclusive_posix(path: Path, payload: str) -> None:
    """Atomically create a new file on POSIX filesystems without hard links."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        fd = os.open(path, flags, 0o600)
    except FileExistsError:
        raise FileExistsError(
            f"{path} already exists; pass --force to overwrite"
        ) from None
    handle = None
    try:
        handle = os.fdopen(fd, "w", encoding="utf-8", newline="\n")
        with handle:
            handle.write(payload)
    except BaseException:
        if handle is None:
            os.close(fd)
        path.unlink(missing_ok=True)
        raise


def write_output(path: Path, payload: str, *, overwrite: bool = False) -> None:
    """Write UTF-8 output without truncating an existing file on failure."""
    path = Path(path)
    if path.is_dir():
        raise IsADirectoryError(f"{path} is a directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent,
            prefix=".typepyyy-", suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
        if overwrite:
            os.replace(temporary, path)
            temporary = None
        else:
            # Windows rename refuses an existing destination and works on
            # FAT/exFAT. On POSIX try os.link first for atomic publish, and
            # fall back to O_CREAT|O_EXCL when the filesystem does not support
            # hard links (e.g. FAT32, exFAT, SMB/CIFS, FUSE).
            try:
                if os.name == "nt":
                    os.rename(temporary, path)
                    temporary = None
                else:
                    os.link(temporary, path)
            except FileExistsError:
                raise FileExistsError(
                    f"{path} already exists; pass --force to overwrite"
                ) from None
            except OSError as exc:
                if os.name != "nt" and exc.errno in (
                    errno.EPERM,
                    errno.EOPNOTSUPP,
                    errno.ENOTSUP,
                    errno.EXDEV,
                    errno.EMLINK,
                ):
                    _write_exclusive_posix(path, payload)
                else:
                    raise
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _polling_hz(value: str) -> float:
    try:
        return pipeline.validate_polling_hz(float(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _positive_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number, got {value!r}") from None
    if not math.isfinite(number) or number <= 0.0:
        raise argparse.ArgumentTypeError(
            f"must be finite and greater than 0, got {value}"
        )
    return number + 0.0


def _non_negative_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number, got {value!r}") from None
    if not math.isfinite(number) or number < 0.0:
        raise argparse.ArgumentTypeError(
            f"must be finite and 0 or greater, got {value}"
        )
    return number + 0.0


def _bounded_float(
    *,
    low: float,
    high: float,
    low_inclusive: bool = True,
    high_inclusive: bool = True,
) -> Callable[[str], float]:
    """Build an argparse validator for finite floats within a safe numeric range."""
    lo_sym = "[" if low_inclusive else "("
    hi_sym = "]" if high_inclusive else ")"

    def _validate(value: str) -> float:
        try:
            number = float(value)
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"expected a number, got {value!r}"
            ) from None
        if not math.isfinite(number):
            raise argparse.ArgumentTypeError(f"must be finite, got {value}")
        too_low = number < low if low_inclusive else number <= low
        too_high = number > high if high_inclusive else number >= high
        if too_low or too_high:
            raise argparse.ArgumentTypeError(
                f"must be finite and in {lo_sym}{low:g}, {high:g}{hi_sym}, got {value}"
            )
        return number + 0.0

    return _validate


def _non_negative_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer, got {value!r}") from None
    if number < 0:
        raise argparse.ArgumentTypeError(
            f"must be 0 or greater, got {value}"
        )
    return number


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer, got {value!r}") from None
    if number <= 0:
        raise argparse.ArgumentTypeError(
            f"must be greater than 0, got {value}"
        )
    return number


class _TrackingStoreAction(argparse.Action):
    """Store an option value while recording that it was explicitly passed."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        explicit = getattr(namespace, "_explicit_args", None)
        if explicit is None:
            explicit = set()
            namespace._explicit_args = explicit
        explicit.add(self.dest)


class _TypepyyyArgumentParser(argparse.ArgumentParser):
    """ArgumentParser enforcing --text unless --list-presets is requested."""

    def parse_args(self, args=None, namespace=None):
        ns = super().parse_args(args, namespace)
        if not ns.list_presets and ns.text is None:
            self.error("the following arguments are required: --text/-t")
        return ns


def format_preset_list() -> str:
    """Format all built-in presets with slug, name, profile, and description."""
    lines = []
    for preset in list_presets():
        profile = preset.to_gui_parameters()["profile"]
        lines.append(
            f"{preset.slug:<16}  {preset.name:<30}  [{profile:<7}]  {preset.description}"
        )
    return "\n".join(lines) + "\n"


def apply_preset_to_args(args: argparse.Namespace) -> None:
    """Apply a named preset's generator and replay-timing defaults for unset flags."""
    preset_name = getattr(args, "preset", None)
    if preset_name is None:
        return
    try:
        preset = get_preset(preset_name)
    except KeyError as exc:
        available = ", ".join(p.slug for p in list_presets())
        raise ValueError(
            f"{exc.args[0]} (available presets: {available})"
        ) from None
    preset_kwargs = gui_state.collect_parameters(preset.to_gui_parameters())
    explicit = getattr(args, "_explicit_args", frozenset())
    for key, value in preset_kwargs.items():
        if key not in explicit:
            setattr(args, key, value)
    if "emit_speed" not in explicit:
        args.emit_speed = preset.emit_speed
    if "emit_max_gap_s" not in explicit:
        args.emit_max_gap_s = preset.emit_max_gap_s


def build_parser() -> argparse.ArgumentParser:
    parser = _TypepyyyArgumentParser(
        prog="typepyyy",
        description=(
            "Generate synthetic writing-process data (keystroke timings, "
            "pauses, typos, revisions) for detector training."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  typepyyy --text "Hello world."
  typepyyy --text "@essay.txt" --profile fast --seed 42
  typepyyy --text "@essay.txt" --preset essay --format replay --stats
  typepyyy --list-presets
  typepyyy --text "@essay.txt" --output record.json
  typepyyy --text "@essay.txt" --emit docs --doc-id 1AbCdEfGh
  typepyyy --text "@essay.txt" --emit desktop
        """,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--text", "-t", default=None,
        help="Text to simulate, or @file.txt to read it from a file",
    )
    parser.add_argument(
        "--preset", default=None,
        help=(
            "Load generator and replay-timing defaults (--emit-speed, "
            "--emit-max-gap-s) from a named preset (see --list-presets) "
            "without auto-enabling --emit; explicit CLI flags take precedence"
        ),
    )
    parser.add_argument(
        "--list-presets", action="store_true",
        help="Print all built-in writing presets and exit",
    )
    parser.add_argument(
        "--profile", "-p",
        action=_TrackingStoreAction,
        choices=list(te.PROFILE_NAMES),
        default="average",
        help=(
            "Typing skill profile: novice (~26 WPM), slow (~35), average (~52), "
            "fast (~74), expert (~100) (default: average)"
        ),
    )
    parser.add_argument(
        "--seed", "-s",
        action=_TrackingStoreAction,
        type=_non_negative_int,
        default=None,
        help="Non-negative random seed; the same seed reproduces the same record exactly",
    )
    parser.add_argument(
        "--format", "-F", choices=["json", "replay", "replay-full"],
        default="json",
        help=(
            "json: the machine-readable record. replay: a readable account of "
            "the writing process. replay-full: the same with one line per "
            "keystroke (default: json)"
        ),
    )
    parser.add_argument(
        "--output", "-o", default=None,
        help="Write here instead of stdout",
    )
    parser.add_argument(
        "--force", "-f", action="store_true",
        help="Overwrite the output file if it already exists",
    )
    parser.add_argument(
        "--typo-rate",
        action=_TrackingStoreAction,
        type=_bounded_float(low=0.0, high=1.0),
        default=ms.TYPO_RATE,
        help=f"Per-character typo probability (default: {ms.TYPO_RATE})",
    )
    parser.add_argument(
        "--typo-model",
        action=_TrackingStoreAction,
        choices=list(ms.TYPO_MODELS),
        default=ms.TYPO_MODEL_DEFAULT,
        help=(
            "Error repertoire the typo budget is spent on: 'neighbor' is the "
            "single-character neighbour-key slip; 'rich' enables all 16 error "
            "kinds (neighbor, omission, insertion, exchange, stutter, "
            "hand_mirror, anticipation, perseveration, shift_miss, "
            "shift_sticky, lexical_slip, space_swap, space_omit, punct_neighbor, "
            "digit_neighbor, doubling_shift) plus delayed spillover, false starts, "
            f"and word-boundary revisions (default: {ms.TYPO_MODEL_DEFAULT})"
        ),
    )
    parser.add_argument(
        "--composition",
        action=_TrackingStoreAction,
        choices=ms.COMPOSITIONS,
        default=ms.COMPOSITION_DEFAULT,
        help="Use 'essay' to pause and reconsider wording every 2-4 sentences (default: standard)",
    )
    parser.add_argument(
        "--r-burst-probability",
        action=_TrackingStoreAction,
        type=_bounded_float(low=0.0, high=1.0),
        default=ms.R_BURST_PROBABILITY,
        help=(
            "Probability a burst ends in a revision "
            f"(default: {ms.R_BURST_PROBABILITY})"
        ),
    )
    parser.add_argument(
        "--structural-revision-rate",
        action=_TrackingStoreAction,
        type=_bounded_float(low=0.0, high=1.0),
        default=ms.STRUCTURAL_REVISION_RATE,
        help=(
            "Chance of a rewrite per sentence in standard mode or per review "
            f"in essay mode (default: {ms.STRUCTURAL_REVISION_RATE}; 0 disables)"
        ),
    )
    parser.add_argument(
        "--session-chars",
        action=_TrackingStoreAction,
        type=_positive_int,
        default=None,
        help=(
            "Force a writing session to end after this many characters. "
            "By default a session runs 20-90 minutes of composition, so "
            "short texts contain no session gaps."
        ),
    )
    parser.add_argument(
        "--polling-hz",
        action=_TrackingStoreAction,
        type=_polling_hz,
        default=0.0,
        help="Simulate a keyboard reporting clock in Hz (e.g. 125 or 1000, default 0 disables)",
    )
    parser.add_argument(
        "--target-autocorrelation",
        action=_TrackingStoreAction,
        type=_bounded_float(low=0.0, high=te.AR1_PHI, high_inclusive=False),
        default=None,
        help=(
            "Target lag-1 autocorrelation of the motor inter-key intervals "
            f"(default: {te.DEFAULT_TARGET_AUTOCORRELATION}). "
            f"Must be below {te.AR1_PHI}."
        ),
    )
    parser.add_argument(
        "--fatigue-rate",
        action=_TrackingStoreAction,
        type=_bounded_float(low=0.0, high=te.MAX_FATIGUE_RATE),
        default=te.FATIGUE_RATE,
        help=(
            "Fraction per ten minutes of active typing by which motor "
            "intervals inflate with fatigue "
            f"(default: {te.FATIGUE_RATE}; 0-{te.MAX_FATIGUE_RATE}; 0 disables)"
        ),
    )
    parser.add_argument(
        "--warmup-strength",
        action=_TrackingStoreAction,
        type=_bounded_float(low=0.0, high=1.0, high_inclusive=False),
        default=te.WARMUP_STRENGTH,
        help=(
            "Initial fractional slowness of motor intervals, decaying over "
            f"roughly the first minute (default: {te.WARMUP_STRENGTH}; "
            "0 disables)"
        ),
    )
    parser.add_argument(
        "--familiarity-boost",
        action=_TrackingStoreAction,
        type=_bounded_float(low=0.0, high=1.0, high_inclusive=False),
        default=te.FAMILIARITY_BOOST,
        help=(
            "Speedup on digraphs already typed in this document "
            f"(default: {te.FAMILIARITY_BOOST}; 0 disables)"
        ),
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Print a summary to stderr",
    )
    parser.add_argument(
        "--stats", action="store_true",
        help="Print a multi-line realism diagnostics report to stderr",
    )
    parser.add_argument(
        "--emit", choices=["docs", "desktop"], default=None,
        help=(
            "After writing the record, replay it live: 'docs' types it into "
            "the Google Doc named by --doc-id, 'desktop' types it into the "
            "focused window of this machine. Optional feature; needs the "
            'matching extra (pip install ".[docs]" or ".[desktop]"). '
            "Default: off."
        ),
    )
    parser.add_argument(
        "--doc-id", default=None,
        help="Google Docs document URL or ID; required with --emit docs",
    )
    parser.add_argument(
        "--emit-speed",
        action=_TrackingStoreAction,
        type=_bounded_float(low=MIN_EMIT_SPEED, high=MAX_EMIT_SPEED),
        default=1.0,
        help=(
            "Playback speed multiplier for --emit "
            f"(default: 1.0; range {MIN_EMIT_SPEED:g}-{MAX_EMIT_SPEED:g})"
        ),
    )
    parser.add_argument(
        "--emit-max-gap-s",
        action=_TrackingStoreAction,
        type=_bounded_float(low=0.0, high=MAX_EMIT_MAX_GAP_S),
        default=None,
        help=(
            "Shorten silences longer than this to exactly this many seconds "
            "during --emit (default: keep the record's faithful timing)"
        ),
    )
    parser.add_argument(
        "--headless", action="store_true",
        help=(
            "Run the browser without a window for --emit docs. Logging into "
            "Google needs a visible window, so run once without this flag."
        ),
    )
    parser.add_argument(
        "--browser-profile", default=None,
        help=(
            "Persistent browser profile directory for --emit docs, so the "
            "Google login survives between runs (default: per-user Typepyyy "
            "browser_profile directory)"
        ),
    )
    parser.add_argument(
        "--browser-channel", choices=["chromium", "chrome", "msedge"],
        default="chromium",
        help="Browser for --emit docs (default: Playwright's chromium)",
    )
    parser.add_argument(
        "--editor-timeout-s",
        type=_bounded_float(low=MIN_EDITOR_TIMEOUT_S, high=MAX_EDITOR_TIMEOUT_S),
        default=300.0,
        help=(
            "Seconds to allow for sign-in and editor readiness "
            f"(default: 300; range {MIN_EDITOR_TIMEOUT_S:g}-{MAX_EDITOR_TIMEOUT_S:g})"
        ),
    )
    return parser


def emit_record(
    record: dict,
    args: argparse.Namespace,
    *,
    should_abort: Optional[Callable[[], bool]] = None,
    on_status: Optional[Callable[[str], None]] = None,
) -> dict:
    """Replay `record` into a live editor, per the --emit CLI options."""
    callbacks = {}
    if should_abort is not None:
        callbacks["should_abort"] = should_abort
    if on_status is not None:
        callbacks["on_status"] = on_status
    if args.emit == "docs":
        if not args.doc_id or not args.doc_id.strip():
            raise ValueError("--doc-id is required with --emit docs")
        docs_emitter = importlib.import_module("typepyyy.docs_emitter")

        profile_dir = args.browser_profile
        if profile_dir is None:
            profile_dir = str(get_default_browser_profile_dir())

        return docs_emitter.emit_to_google_docs(
            record,
            doc_id=args.doc_id,
            speed=args.emit_speed,
            max_gap_s=args.emit_max_gap_s,
            headless=args.headless,
            profile_dir=profile_dir,
            browser_channel=getattr(args, "browser_channel", "chromium"),
            editor_timeout_s=getattr(args, "editor_timeout_s", 300.0),
            **callbacks,
        )
    if args.emit != "desktop":
        raise ValueError(f"unknown emission target {args.emit!r}")
    desktop_emitter = importlib.import_module("typepyyy.desktop_emitter")

    return desktop_emitter.emit_to_desktop(
        record,
        speed=args.emit_speed,
        max_gap_s=args.emit_max_gap_s,
        **callbacks,
    )


def _write_stderr(message: str) -> None:
    """Write a line to stderr safely even when stderr is None or non-UTF-8."""
    stream = sys.stderr
    if stream is None:
        return
    text = f"{message}\n"
    try:
        stream.write(text)
        stream.flush()
    except UnicodeEncodeError:
        encoding = getattr(stream, "encoding", None) or "ascii"
        safe = text.encode(encoding, errors="replace").decode(
            encoding, errors="replace"
        )
        try:
            stream.write(safe)
            stream.flush()
        except OSError:
            pass
    except OSError:
        pass


def main(argv: Optional[list] = None) -> int:
    reconfigure_stdout = getattr(sys.stdout, "reconfigure", None)
    if reconfigure_stdout is not None:
        try:
            reconfigure_stdout(encoding="utf-8")
        except (ValueError, OSError):
            pass
    reconfigure_stderr = getattr(sys.stderr, "reconfigure", None)
    if reconfigure_stderr is not None:
        try:
            reconfigure_stderr(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass
    args = build_parser().parse_args(argv)

    try:
        if args.list_presets:
            if sys.stdout is None:
                _write_stderr("error: stdout is not available")
                return 1
            sys.stdout.write(format_preset_list())
            sys.stdout.flush()
            return 0

        apply_preset_to_args(args)

        if args.emit == "docs":
            if not args.doc_id or not args.doc_id.strip():
                raise ValueError("--doc-id is required with --emit docs")
            docs_emitter = importlib.import_module("typepyyy.docs_emitter")

            # Validate doc_id/URL upfront before generating or writing output.
            docs_emitter.normalize_doc_id(args.doc_id)
            if args.browser_profile is not None and not args.browser_profile.strip():
                raise ValueError("--browser-profile must not be empty")

        out_path: Optional[Path] = None
        if args.output is not None:
            if not args.output.strip():
                raise ValueError("--output path must not be empty")
            out_path = Path(args.output)
            if out_path.is_dir():
                raise IsADirectoryError(f"{out_path} is a directory")
            if (out_path.exists() or out_path.is_symlink()) and not args.force:
                raise FileExistsError(
                    f"{args.output} already exists; pass --force to overwrite"
                )
        elif sys.stdout is None:
            raise OSError(
                "stdout is not available; pass --output to write to a file"
            )

        text = load_text(args.text)

        if not text:
            raise ValueError("input text is empty; nothing to generate")

        record = generate_full_output(
            text=text,
            profile=args.profile,
            seed=args.seed,
            typo_rate=args.typo_rate,
            typo_model=args.typo_model,
            composition=args.composition,
            polling_hz=args.polling_hz,
            r_burst_probability=args.r_burst_probability,
            session_chars=args.session_chars,
            target_autocorrelation=args.target_autocorrelation,
            structural_revision_rate=args.structural_revision_rate,
            fatigue_rate=args.fatigue_rate,
            warmup_strength=args.warmup_strength,
            familiarity_boost=args.familiarity_boost,
        )

        # Escape C1 controls / BiDi overrides when printing JSON directly to a TTY.
        stdout_is_tty = (
            out_path is None
            and sys.stdout is not None
            and getattr(sys.stdout, "isatty", lambda: False)()
        )
        payload = render_record(
            record,
            args.format,
            ensure_ascii=(args.format == "json" and stdout_is_tty),
        )

        if out_path is not None:
            write_output(out_path, payload, overwrite=args.force)
            _write_stderr(f"Wrote {out_path}")
        else:
            if sys.stdout is None:
                raise OSError(
                    "stdout is not available; pass --output to write to a file"
                )
            sys.stdout.write(payload)
            sys.stdout.flush()

        if args.verbose:
            _write_stderr(summary_line(record))

        if args.stats:
            _write_stderr(
                diagnostics.format_realism_report(
                    record,
                    emit_speed=args.emit_speed,
                    emit_max_gap_s=args.emit_max_gap_s,
                    emit_target=args.emit,
                )
            )

        if args.emit:
            summary = emit_record(record, args)
            _write_stderr(f"emission: {summary}")
            if summary.get("aborted"):
                return 130

    except (
        FileNotFoundError, FileExistsError, ValueError, TypeError, OSError,
        ImportError, RuntimeError, OverflowError,
    ) as exc:
        _write_stderr(f"error: {exc}")
        return 1
    except KeyboardInterrupt:
        return 130

    return 0


if __name__ == "__main__":
    sys.exit(main())
