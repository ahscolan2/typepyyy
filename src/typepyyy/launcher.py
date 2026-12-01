"""Typepyyy - Frozen Desktop Application Launcher.

Copyright (c) 2026 Project Typepyyy
Licensed under the MIT License. See LICENSE for details.

Entry point for the PyInstaller-packaged Windows executable (and `typepyyy-gui`).
Handles windowed-mode stdio sanitization, log rotation, crash reporting, and
an offline --self-test verification switch.
"""

import argparse
import atexit
import contextlib
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import threading
import traceback
from typing import Any, Optional

from typepyyy import __version__, presets

# Rotate stdout/stderr/crash logs once they exceed 2 MiB.
MAX_LOG_BYTES = 2 * 1024 * 1024

# Restrict Win32 DLL loading to %SystemRoot%\System32 to prevent DLL hijacking.
_LOAD_LIBRARY_SEARCH_SYSTEM32 = 0x00000800


def _ensure_owned_private_dir(path: Path, uid: int) -> bool:
    """Create or validate a non-symlink POSIX directory owned by `uid` with mode 0o700."""
    try:
        if path.is_symlink():
            return False
        try:
            os.mkdir(path, 0o700)
        except FileExistsError:
            pass
        st = os.lstat(path)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            return False
        if st.st_uid != uid:
            return False
        if (
            hasattr(os, "O_NOFOLLOW")
            and hasattr(os, "O_DIRECTORY")
            and hasattr(os, "fchmod")
        ):
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
            try:
                st_fd = os.fstat(fd)
                if not stat.S_ISDIR(st_fd.st_mode) or st_fd.st_uid != uid:
                    return False
                os.fchmod(fd, 0o700)
            finally:
                os.close(fd)
        else:
            os.chmod(path, 0o700)
        return True
    except OSError:
        return False


def _rotate_log(log_path: Path) -> None:
    """Rotate `log_path` to `<name>.1`, refusing symlinks on source or backup."""
    if log_path.is_symlink():
        raise OSError(f"Refusing to rotate symlink log file: {log_path}")
    backup = log_path.with_name(log_path.name + ".1")
    if backup.is_symlink():
        raise OSError(f"Refusing to rotate log onto symlink backup: {backup}")
    os.replace(log_path, backup)


def _ensure_private_parent_dir(parent: Path) -> None:
    """Create missing parent dirs without traversing symlinks and tighten POSIX mode."""
    if parent.is_symlink():
        raise OSError(f"Refusing symlink log directory: {parent}")

    missing: list[Path] = []
    cursor = parent
    while not cursor.exists():
        if cursor.is_symlink():
            raise OSError(f"Refusing symlink ancestor directory: {cursor}")
        missing.append(cursor)
        if cursor.parent == cursor:
            break
        cursor = cursor.parent

    if cursor.is_symlink():
        raise OSError(f"Refusing symlink ancestor directory: {cursor}")
    if not cursor.is_dir():
        raise OSError(f"Refusing non-directory ancestor: {cursor}")

    # Reject symlinked non-root ancestor directories (e.g. link_dir/existing_sub)
    # while still allowing OS top-level symlinks such as /var -> private/var on macOS.
    root_anchor = Path(cursor.anchor) if cursor.anchor else None
    for ancestor in cursor.parents:
        if ancestor == root_anchor or ancestor.parent == ancestor:
            continue
        if root_anchor is not None and ancestor.parent == root_anchor:
            continue
        if ancestor.is_symlink():
            raise OSError(f"Refusing symlink ancestor directory: {ancestor}")

    if os.name == "posix":
        uid = os.getuid()
        for part in reversed(missing):
            if not _ensure_owned_private_dir(part, uid):
                raise OSError(f"Unsafe log directory: {part}")
        if not missing:
            if (
                hasattr(os, "O_NOFOLLOW")
                and hasattr(os, "O_DIRECTORY")
                and hasattr(os, "fchmod")
            ):
                fd = os.open(parent, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
                try:
                    st_fd = os.fstat(fd)
                    if not stat.S_ISDIR(st_fd.st_mode):
                        raise OSError(f"Refusing non-directory log path: {parent}")
                    with contextlib.suppress(OSError):
                        os.fchmod(fd, 0o700)
                finally:
                    os.close(fd)
            else:
                with contextlib.suppress(OSError):
                    os.chmod(parent, 0o700)
    else:
        for part in reversed(missing):
            part.mkdir(exist_ok=True)
            if part.is_symlink() or not part.is_dir():
                raise OSError(f"Refusing symlink log directory: {part}")


def _open_private_append(log_path: Path):
    """Open `log_path` for UTF-8 append, creating with 0o600 on POSIX.

    Rejects symlinks on the log path, its parent/ancestor directories, and its
    rotation backup, and passes ``O_NOFOLLOW`` on POSIX.
    """
    _ensure_private_parent_dir(log_path.parent)

    if log_path.is_symlink():
        raise OSError(f"Refusing to open symlink log file: {log_path}")

    try:
        st = os.lstat(log_path)
    except FileNotFoundError:
        st = None

    if st is not None:
        if stat.S_ISLNK(st.st_mode):
            raise OSError(f"Refusing to open symlink log file: {log_path}")
        if not stat.S_ISREG(st.st_mode):
            raise OSError(f"Refusing to open non-regular log path: {log_path}")
        if st.st_size >= MAX_LOG_BYTES:
            _rotate_log(log_path)

    if os.name == "posix":
        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_APPEND
            | getattr(os, "O_NOFOLLOW", 0)
        )
        fd = os.open(log_path, flags, 0o600)
        try:
            st_fd = os.fstat(fd)
            if not stat.S_ISREG(st_fd.st_mode):
                raise OSError(f"Refusing non-regular log descriptor: {log_path}")
            if hasattr(os, "fchmod"):
                with contextlib.suppress(OSError):
                    os.fchmod(fd, 0o600)
        except BaseException:
            os.close(fd)
            raise
        return os.fdopen(fd, mode="a", encoding="utf-8", errors="replace")

    if log_path.is_symlink():
        raise OSError(f"Refusing to open symlink log file: {log_path}")
    return open(log_path, mode="a", encoding="utf-8", errors="replace")


class SafeStream(io.TextIOBase):
    """A thread-safe text stream replacement for sys.stdout/sys.stderr when frozen."""

    def __init__(self, log_path: Optional[Path] = None, name: str = "SafeStream"):
        super().__init__()
        self._name = name
        self._log_path = log_path
        self._lock = threading.RLock()
        self._file = None
        self._bytes_written = 0
        if log_path is not None:
            try:
                self._file = _open_private_append(log_path)
                self._bytes_written = self._current_file_size()
            except OSError:
                self._file = None
                self._bytes_written = 0

    def _current_file_size(self) -> int:
        if self._file is None:
            return 0
        try:
            return int(os.fstat(self._file.fileno()).st_size)
        except (OSError, ValueError, AttributeError):
            return 0

    def _rotate_locked(self) -> None:
        if self._log_path is None:
            return
        if self._file is not None:
            with contextlib.suppress(OSError, ValueError):
                self._file.close()
            self._file = None
        try:
            _rotate_log(self._log_path)
            self._file = _open_private_append(self._log_path)
            self._bytes_written = self._current_file_size()
        except OSError:
            self._file = None
            self._bytes_written = 0

    @property
    def name(self) -> str:
        return self._name

    def writable(self) -> bool:
        return not self.closed

    def write(self, s: str) -> int:
        if not s:
            return 0
        with self._lock:
            if self.closed:
                return 0
            if self._file is not None:
                try:
                    self._file.write(s)
                    self._file.flush()
                    self._bytes_written += len(s.encode("utf-8", errors="replace"))
                except (OSError, ValueError):
                    pass
                else:
                    if (
                        self._log_path is not None
                        and self._bytes_written >= MAX_LOG_BYTES
                    ):
                        self._rotate_locked()
        return len(s)

    def flush(self) -> None:
        with self._lock:
            if self.closed or self._file is None:
                return
            try:
                self._file.flush()
            except (OSError, ValueError):
                pass

    def isatty(self) -> bool:
        return False

    def reconfigure(self, **kwargs) -> None:
        with self._lock:
            if self._file is not None and not self.closed:
                with contextlib.suppress(Exception):
                    self._file.reconfigure(**kwargs)

    @property
    def encoding(self) -> str:
        if self._file is not None:
            return getattr(self._file, "encoding", None) or "utf-8"
        return "utf-8"

    @property
    def errors(self) -> str:
        if self._file is not None:
            return getattr(self._file, "errors", None) or "replace"
        return "replace"

    def close(self) -> None:
        with self._lock:
            if self._file is not None:
                try:
                    self._file.close()
                except (OSError, ValueError):
                    pass
                self._file = None
            super().close()


def _resolve_log_dir() -> Optional[Path]:
    """Return a writable logs directory without crashing on read-only storage."""
    try:
        app_dir = presets.get_app_data_dir(create=False)
        if app_dir.is_symlink():
            raise OSError(f"Refusing symlink application data directory: {app_dir}")
        if not app_dir.parent.exists():
            app_dir.parent.mkdir(parents=True, exist_ok=True)
        if os.name == "posix":
            uid = os.getuid()
            if not _ensure_owned_private_dir(app_dir, uid):
                raise OSError(f"Unsafe application data directory: {app_dir}")
            log_dir = app_dir / "logs"
            if log_dir.is_symlink():
                raise OSError(f"Refusing symlink log directory: {log_dir}")
            if not _ensure_owned_private_dir(log_dir, uid):
                raise OSError(f"Unsafe log directory: {log_dir}")
        else:
            app_dir.mkdir(parents=True, exist_ok=True)
            if app_dir.is_symlink() or not app_dir.is_dir():
                raise OSError(f"Refusing symlink application data directory: {app_dir}")
            log_dir = app_dir / "logs"
            if log_dir.is_symlink():
                raise OSError(f"Refusing symlink log directory: {log_dir}")
            log_dir.mkdir(parents=True, exist_ok=True)
            if log_dir.is_symlink() or not log_dir.is_dir():
                raise OSError(f"Refusing symlink log directory: {log_dir}")
        return log_dir
    except OSError:
        pass

    if os.name == "posix":
        uid = os.getuid()
        temp_root = Path(tempfile.gettempdir()).resolve()
        user_dir = temp_root / f"typepyyy-{uid}"
        logs_dir = user_dir / "logs"
        if _ensure_owned_private_dir(user_dir, uid) and _ensure_owned_private_dir(
            logs_dir, uid
        ):
            return logs_dir
        try:
            fallback = Path(tempfile.mkdtemp(prefix="typepyyy-logs-", dir=temp_root))
            os.chmod(fallback, 0o700)
            return fallback
        except OSError:
            return None

    try:
        fallback = Path(tempfile.gettempdir()) / "Typepyyy" / "logs"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback
    except OSError:
        return None


def _write_crash_log(log_dir: Optional[Path], exc_info=None) -> Optional[Path]:
    """Append a timestamped traceback entry to crash.log."""
    if log_dir is None:
        return None
    crash_log = log_dir / "crash.log"
    timestamp = datetime.now(timezone.utc).isoformat()
    try:
        with _open_private_append(crash_log) as handle:
            handle.write(
                f"\n=== Typepyyy {__version__} Crash Log ({timestamp}) ===\n"
            )
            if exc_info is not None:
                traceback.print_exception(*exc_info, file=handle)
            else:
                traceback.print_exc(file=handle)
        return crash_log
    except OSError:
        return None


def _show_fatal_error_dialog(message: str) -> None:
    """Show a user-visible dialog on fatal startup errors in windowed mode."""
    if sys.platform == "win32":
        with contextlib.suppress(Exception):
            import ctypes
            from ctypes import wintypes

            user32 = ctypes.WinDLL(
                "user32",
                use_last_error=True,
                winmode=_LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
            message_box = user32.MessageBoxW
            message_box.argtypes = (
                wintypes.HWND,
                wintypes.LPCWSTR,
                wintypes.LPCWSTR,
                wintypes.UINT,
            )
            message_box.restype = ctypes.c_int
            message_box(None, message, "Typepyyy failed to start", 0x10)
            return
    with contextlib.suppress(Exception):
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        try:
            messagebox.showerror("Typepyyy failed to start", message)
        finally:
            root.destroy()


def _reconstruct_text(keystrokes: list[dict[str, Any]]) -> str:
    """Replay keystroke events into the resulting text buffer."""
    buffer: list[str] = []
    for event in keystrokes:
        kind = event.get("kind")
        if kind == "backspace":
            if buffer:
                buffer.pop()
        elif kind == "key":
            char = event.get("char")
            if char is not None:
                buffer.append(char)
    return "".join(buffer)


def sanitize_frozen_environment() -> Optional[Path]:
    """Ensure standard streams, writable log paths, and thread excepthook exist."""
    log_dir = _resolve_log_dir()

    if sys.stdout is None:
        stream = SafeStream(
            (log_dir / "typepyyy-stdout.log") if log_dir else None,
            name="stdout",
        )
        sys.stdout = stream
        atexit.register(stream.close)

    if sys.stderr is None:
        stream = SafeStream(
            (log_dir / "typepyyy-stderr.log") if log_dir else None,
            name="stderr",
        )
        sys.stderr = stream
        atexit.register(stream.close)

    if sys.stdin is None:
        sys.stdin = io.StringIO("")

    def _thread_excepthook(args: threading.ExceptHookArgs) -> None:
        _write_crash_log(
            log_dir, (args.exc_type, args.exc_value, args.exc_traceback)
        )
        if sys.stderr is not None:
            traceback.print_exception(
                args.exc_type, args.exc_value, args.exc_traceback, file=sys.stderr
            )

    threading.excepthook = _thread_excepthook
    return log_dir


def run_self_test(output_path: Path) -> int:
    """Harmless offline self-test verifying runtime dependencies and generation.

    Does not perform OS input dispatch or launch any browser.
    Returns 0 on success, 1 on failure, and writes full evidence atomically to
    `output_path`.
    """
    is_frozen = bool(getattr(sys, "frozen", False))
    evidence: dict[str, Any] = {
        "version": __version__,
        "frozen": is_frozen,
        "executable": sys.executable,
        "python_version": sys.version,
        "imports": {},
        "generation": {},
        "tkinter": {},
        "success": False,
    }
    success = True
    errors: list[str] = []

    # Core runtime dependencies are always required; optional emitter packages
    # are required in frozen builds and reported as optional on minimal installs.
    required_modules = ["numpy", "wcwidth", "tkinter"]
    optional_modules = ["pynput.keyboard", "playwright.sync_api"]

    for mod_name in required_modules + optional_modules:
        is_required = mod_name in required_modules or is_frozen
        try:
            mod = __import__(mod_name, fromlist=["*"])
            evidence["imports"][mod_name] = {
                "available": True,
                "required": is_required,
                "version": getattr(mod, "__version__", "available"),
            }
        except Exception as exc:
            evidence["imports"][mod_name] = {
                "available": False,
                "required": is_required,
                "error": str(exc),
            }
            if is_required:
                success = False
                errors.append(f"Import {mod_name} failed: {exc}")

    # Verify Playwright Node driver round trip when Playwright is installed.
    if evidence["imports"]["playwright.sync_api"]["available"]:
        try:
            from playwright.sync_api import sync_playwright

            with sync_playwright() as driver:
                context = driver.request.new_context()
                context.dispose()
                driver_ok = driver.chromium.name == "chromium"
                evidence["playwright_driver"] = driver_ok
                if not driver_ok:
                    success = False
                    errors.append(
                        f"Playwright driver returned unexpected browser name: {driver.chromium.name!r}"
                    )
        except Exception as exc:
            success = False
            evidence["playwright_driver"] = False
            errors.append(f"Playwright driver failed: {exc}")
    else:
        evidence["playwright_driver"] = "skipped (playwright not installed)"

    sample_text = (
        "Typepyyy self-test verification: keystroke reconstruction, timing models, "
        "and offline generation are operational."
    )
    try:
        from typepyyy import main as main_mod
        from typepyyy import timing_engine

        profiles_evidence: dict[str, dict[str, Any]] = {}
        default_record: Optional[dict[str, Any]] = None
        all_profiles_match = True

        for profile_name in timing_engine.PROFILE_NAMES:
            try:
                record = main_mod.generate_full_output(
                    sample_text, profile=profile_name, seed=42
                )
                keystrokes = record.get("keystrokes", [])
                reconstructed = _reconstruct_text(keystrokes)
                matches = reconstructed == sample_text
                stats = record.get("statistics", {})
                profiles_evidence[profile_name] = {
                    "keystroke_count": len(keystrokes),
                    "reconstructed_text_matches": matches,
                    "wpm_active": stats.get("wpm_active"),
                }
                if profile_name == "average":
                    default_record = record
                if not matches:
                    all_profiles_match = False
                    success = False
                    errors.append(
                        f"Keystroke reconstruction mismatch for profile "
                        f"{profile_name!r}: produced {len(reconstructed)} chars, "
                        f"expected {len(sample_text)}"
                    )
            except Exception as exc:
                all_profiles_match = False
                success = False
                profiles_evidence[profile_name] = {
                    "error": str(exc),
                    "reconstructed_text_matches": False,
                }
                errors.append(
                    f"Generation check failed for profile {profile_name!r}: {exc}"
                )

        if not profiles_evidence:
            all_profiles_match = False
            success = False
            errors.append("Generation check found no typing profiles to verify")

        evidence["generation"] = {
            "sample_text": sample_text,
            "keystroke_count": (
                len(default_record.get("keystrokes", []))
                if default_record is not None
                else 0
            ),
            "reconstructed_text_matches": all_profiles_match,
            "statistics": (
                default_record.get("statistics", {})
                if default_record is not None
                else {}
            ),
            "profiles": profiles_evidence,
        }
    except Exception as exc:
        success = False
        evidence["generation"] = {
            "error": str(exc),
            "reconstructed_text_matches": False,
            "profiles": {},
        }
        errors.append(f"Generation check failed: {exc}")

    # Tkinter initialization and preset wiring check.
    root = None
    try:
        import tkinter as tk

        from typepyyy import gui

        root = tk.Tk()
        root.withdraw()
        app = gui.Application(root)
        evidence["setups"] = []
        for preset in presets.list_presets():
            app.setup.set(preset.name)
            app._apply_setup()
            gui.collect_parameters(app._raw_parameters())
            gui.collect_emit_options(app._raw_emit_options())
            evidence["setups"].append(preset.slug)
        root.update_idletasks()
        root.destroy()
        root = None
        evidence["tkinter"] = {
            "initialized": True,
            "destroyed": True,
        }
    except Exception as exc:
        success = False
        evidence["tkinter"] = {
            "initialized": False,
            "error": str(exc),
        }
        errors.append(f"Tkinter root test failed: {exc}")
    finally:
        if root is not None:
            with contextlib.suppress(Exception):
                root.destroy()

    evidence["success"] = success
    if errors:
        evidence["errors"] = errors

    try:
        from typepyyy import main as main_mod

        main_mod.write_output(
            output_path,
            json.dumps(evidence, indent=2, allow_nan=False) + "\n",
            overwrite=True,
        )
    except Exception as exc:
        print(
            f"ERROR: Failed to write self-test report to {output_path}: {exc}",
            file=sys.stderr,
        )
        return 1

    return 0 if success else 1


def build_launcher_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="typepyyy-gui",
        description="Launch the Typepyyy desktop application.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--self-test",
        nargs="?",
        const="",
        default=None,
        metavar="OUTPUT_JSON",
        help="Run the offline self-test and write a JSON report instead of launching the GUI.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    """Entry point for the packaged Typepyyy application."""
    was_windowed = sys.stdout is None or sys.stderr is None
    log_dir = sanitize_frozen_environment()

    args = build_launcher_parser().parse_args(argv)

    if args.self_test is not None:
        if args.self_test:
            output_json = Path(args.self_test)
        else:
            if log_dir is not None:
                base = log_dir
            else:
                try:
                    base = Path(tempfile.mkdtemp(prefix="typepyyy-selftest-"))
                    if os.name == "posix":
                        os.chmod(base, 0o700)
                except OSError as exc:
                    print(
                        f"ERROR: Failed to create self-test directory: {exc}",
                        file=sys.stderr,
                    )
                    return 1
            output_json = base / "self-test-result.json"
        return run_self_test(output_json)

    try:
        from typepyyy import gui

        return gui.main()
    except Exception as exc:
        crash_log = _write_crash_log(log_dir)
        if sys.stderr is not None:
            traceback.print_exc(file=sys.stderr)
        if was_windowed or getattr(sys, "frozen", False):
            log_hint = f"\n\nDetails were saved to:\n{crash_log}" if crash_log else ""
            _show_fatal_error_dialog(f"{type(exc).__name__}: {exc}{log_hint}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
