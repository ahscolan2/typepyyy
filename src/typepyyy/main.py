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
import sys
import tempfile
from typing import Callable, Optional

from typepyyy import __version__
from typepyyy import macro_scripter as ms
from typepyyy import pipeline, replay
from typepyyy import timing_engine as te
from typepyyy.presets import get_default_browser_profile_dir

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
        path = Path(raw_path).expanduser()
        if path.is_dir():
            raise ValueError(f"text path is a directory, not a file: {path}")
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            raise FileNotFoundError(f"text file not found: {path}") from None
        if max_bytes > 0 and size > max_bytes:
            raise ValueError(
                f"text file {path} is {size:,} bytes, exceeding the "
                f"{max_bytes:,}-byte limit"
            )
        try:
            return path.read_text(encoding="utf-8-sig")
        except FileNotFoundError:
            raise FileNotFoundError(f"text file not found: {path}") from None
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
        fd = os.open(path, flags, 0o666)
    except FileExistsError:
        raise FileExistsError(
            f"{path} already exists; pass --force to overwrite"
        ) from None
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
    except BaseException:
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
        else:
            # Windows rename refuses an existing destination and works on
            # FAT/exFAT. On POSIX try os.link first for atomic publish, and
            # fall back to O_CREAT|O_EXCL when the filesystem does not support
            # hard links (e.g. FAT32, exFAT, SMB/CIFS, FUSE).
            try:
                publish = os.rename if os.name == "nt" else os.link
                publish(temporary, path)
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


def _positive_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number, got {value!r}") from None
    if not math.isfinite(number) or number <= 0.0:
        raise argparse.ArgumentTypeError(
            f"must be finite and greater than 0, got {value}"
        )
    return number


def _non_negative_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number, got {value!r}") from None
    if not math.isfinite(number) or number < 0.0:
        raise argparse.ArgumentTypeError(
            f"must be finite and 0 or greater, got {value}"
        )
    return number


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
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
        "--text", "-t", required=True,
        help="Text to simulate, or @file.txt to read it from a file",
    )
    parser.add_argument(
        "--profile", "-p", choices=["slow", "average", "fast"], default="average",
        help="Typing speed profile (default: average, ~52 WPM)",
    )
    parser.add_argument(
        "--seed", "-s", type=_non_negative_int, default=None,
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
        "--typo-rate", type=float, default=ms.TYPO_RATE,
        help=f"Per-character typo probability (default: {ms.TYPO_RATE})",
    )
    parser.add_argument(
        "--typo-model", choices=list(ms.TYPO_MODELS),
        default=ms.TYPO_MODEL_DEFAULT,
        help=(
            "Error repertoire the typo budget is spent on: 'neighbor' is the "
            "single-character neighbour-key slip, 'rich' adds exchanges, "
            "stutters, anticipations and perseverations from error_models "
            f"(default: {ms.TYPO_MODEL_DEFAULT})"
        ),
    )
    parser.add_argument(
        "--r-burst-probability", type=float, default=ms.R_BURST_PROBABILITY,
        help=(
            "Probability a burst ends in a revision "
            f"(default: {ms.R_BURST_PROBABILITY})"
        ),
    )
    parser.add_argument(
        "--structural-revision-rate", type=float,
        default=ms.STRUCTURAL_REVISION_RATE,
        help=(
            "Probability at each completed sentence of deleting the whole "
            "sentence - possibly across burst and paragraph boundaries - and "
            f"retyping it (default: {ms.STRUCTURAL_REVISION_RATE}; 0 disables)"
        ),
    )
    parser.add_argument(
        "--session-chars", type=int, default=None,
        help=(
            "Force a writing session to end after this many characters. "
            "By default a session runs 20-90 minutes of composition, so "
            "short texts contain no session gaps."
        ),
    )
    parser.add_argument(
        "--target-autocorrelation", type=float, default=None,
        help=(
            "Target lag-1 autocorrelation of the motor inter-key intervals "
            f"(default: {te.DEFAULT_TARGET_AUTOCORRELATION}). "
            f"Must be below {te.AR1_PHI}."
        ),
    )
    parser.add_argument(
        "--fatigue-rate", type=float, default=te.FATIGUE_RATE,
        help=(
            "Fraction per ten minutes of active typing by which motor "
            "intervals inflate with fatigue "
            f"(default: {te.FATIGUE_RATE}; 0-{te.MAX_FATIGUE_RATE}; 0 disables)"
        ),
    )
    parser.add_argument(
        "--warmup-strength", type=float, default=te.WARMUP_STRENGTH,
        help=(
            "Initial fractional slowness of motor intervals, decaying over "
            f"roughly the first minute (default: {te.WARMUP_STRENGTH}; "
            "0 disables)"
        ),
    )
    parser.add_argument(
        "--familiarity-boost", type=float, default=te.FAMILIARITY_BOOST,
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
        "--emit-speed", type=_positive_float, default=1.0,
        help="Playback speed multiplier for --emit (default: 1.0)",
    )
    parser.add_argument(
        "--emit-max-gap-s", type=_non_negative_float, default=None,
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
        "--editor-timeout-s", type=_positive_float, default=300.0,
        help="Seconds to allow for sign-in and editor readiness (default: 300)",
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


def main(argv: Optional[list] = None) -> int:
    reconfigure_stdout = getattr(sys.stdout, "reconfigure", None)
    if reconfigure_stdout is not None:
        try:
            reconfigure_stdout(encoding="utf-8")
        except (ValueError, OSError):
            pass
    args = build_parser().parse_args(argv)

    try:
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

        text = load_text(args.text)

        if not text:
            raise ValueError("input text is empty; nothing to generate")

        record = generate_full_output(
            text=text,
            profile=args.profile,
            seed=args.seed,
            typo_rate=args.typo_rate,
            typo_model=args.typo_model,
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
            print(f"Wrote {out_path}", file=sys.stderr)
        else:
            sys.stdout.write(payload)
            sys.stdout.flush()

        if args.verbose:
            print(summary_line(record), file=sys.stderr)

        if args.emit:
            summary = emit_record(record, args)
            print(f"emission: {summary}", file=sys.stderr)
            if summary.get("aborted"):
                return 130

    except (
        FileNotFoundError, FileExistsError, ValueError, TypeError, OSError,
        ImportError, RuntimeError, OverflowError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130

    return 0


if __name__ == "__main__":
    sys.exit(main())
