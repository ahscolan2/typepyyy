"""Typepyyy - Standalone Windows Executable Builder.

Copyright (c) 2026 Project Typepyyy
Licensed under the MIT License. See LICENSE for details.

Automation script to compile Typepyyy into a self-contained Windows executable
using PyInstaller and Typepyyy.spec.

Usage:
    python build_exe.py
    python build_exe.py --clean
    python build_exe.py --onedir
    python build_exe.py --debug-console
    python build_exe.py --check-only
"""

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Optional

REQUIRED_MODULES = [
    "numpy",
    "wcwidth",
    "tkinter",
    "pynput",
    "playwright",
    "PyInstaller",
]
TRACKED_PACKAGES = ("typepyyy", "numpy", "wcwidth", "pynput", "playwright", "pyinstaller")


def check_prerequisites() -> bool:
    """Verify Windows OS, interpreter version, Tk native bindings, and build deps."""
    print("=== Typepyyy Windows Build Diagnostics ===")
    print(f"Platform: {sys.platform}")
    print(f"Python interpreter: {sys.executable} (version {sys.version.split()[0]})")

    if sys.platform != "win32":
        print(
            "ERROR: Building Typepyyy standalone executable requires Windows.",
            file=sys.stderr,
        )
        return False

    missing = []
    for mod in REQUIRED_MODULES:
        if importlib.util.find_spec(mod) is None:
            missing.append(mod)
        else:
            print(f"  [OK] Required module '{mod}' found.")

    if "tkinter" not in missing:
        try:
            importlib.import_module("_tkinter")
            print("  [OK] Native '_tkinter' extension loaded.")
        except Exception as exc:
            missing.append(f"_tkinter ({exc})")

    if missing:
        print(
            f"ERROR: Missing required dependencies: {', '.join(missing)}",
            file=sys.stderr,
        )
        print('Install them via: python -m pip install -e ".[build]"', file=sys.stderr)
        return False

    return True


def compute_sha256(file_path: Path) -> str:
    """Compute the SHA-256 hexadecimal hash of a file."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _resolve_safe_git(repo_root: Path) -> Optional[str]:
    """Locate `git` on PATH, rejecting executables inside the repo or CWD."""
    git_bin = shutil.which("git")
    if not git_bin:
        return None
    git_path = Path(git_bin).resolve()
    forbidden = {repo_root.resolve(), Path.cwd().resolve()}
    if any(
        git_path.parent == root or root in git_path.parents for root in forbidden
    ):
        return None
    return str(git_path)


def _git_provenance(repo_root: Path) -> tuple[Optional[str], Optional[bool]]:
    """Return `(commit_sha, is_dirty)` including untracked files, or `(None, None)`."""
    git_bin = _resolve_safe_git(repo_root)
    if git_bin is None:
        return None, None
    try:
        revision = subprocess.run(  # noqa: S603
            [git_bin, "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status_output = subprocess.run(  # noqa: S603
            [git_bin, "status", "--porcelain"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return revision, bool(status_output)
    except (OSError, subprocess.CalledProcessError):
        return None, None


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def build_executable(
    spec_path: Path,
    dist_dir: Path,
    work_dir: Path,
    clean: bool = False,
    debug_console: bool = False,
    onedir: bool = False,
) -> int:
    """Invoke PyInstaller to build Typepyyy.exe from a trusted spec file.

    PyInstaller executes the spec file as Python code, so ``spec_path`` must
    refer to an existing regular file from a trusted source.
    """
    if not spec_path.exists():
        print(f"ERROR: Spec file not found at {spec_path}", file=sys.stderr)
        return 1
    if not spec_path.is_file():
        print(
            f"ERROR: Spec path must be an existing regular file: {spec_path}",
            file=sys.stderr,
        )
        return 1
    spec_path = spec_path.resolve()
    if not spec_path.is_file():
        print(
            f"ERROR: Spec path must be an existing regular file: {spec_path}",
            file=sys.stderr,
        )
        return 1

    repo_root = Path(__file__).parent.resolve()
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        str(spec_path),
        "--distpath",
        str(dist_dir),
        "--workpath",
        str(work_dir),
        "--noconfirm",
    ]
    if clean:
        cmd.append("--clean")

    env = os.environ.copy()
    env["TYPEPYYY_CONSOLE"] = "1" if debug_console else "0"
    env["TYPEPYYY_ONEDIR"] = "1" if onedir else "0"
    if debug_console:
        print("Building with debug console enabled (TYPEPYYY_CONSOLE=1).")
    else:
        print("Building windowed executable (console=False).")
    if onedir:
        print("Building directory distribution (TYPEPYYY_ONEDIR=1).")

    print("\nExecuting PyInstaller command:")
    print(" ".join(cmd))
    print("-" * 50)

    result = subprocess.run(  # noqa: S603
        cmd, check=False, env=env, cwd=repo_root
    )
    print("-" * 50)

    if result.returncode != 0:
        print(
            f"ERROR: PyInstaller failed with exit code {result.returncode}",
            file=sys.stderr,
        )
        return result.returncode

    artifact_name = spec_path.stem
    exe_name = f"{artifact_name}.exe"
    exe_path = (
        dist_dir / artifact_name / exe_name
        if onedir
        else dist_dir / exe_name
    )
    if not exe_path.exists():
        print(f"ERROR: Build completed but {exe_path} was not found.", file=sys.stderr)
        return 1

    digest = compute_sha256(exe_path)
    checksum_path = dist_dir / f"{exe_name}.sha256"
    rel_target = f"{artifact_name}/{exe_name}" if onedir else exe_name
    checksum_path.write_text(
        f"{digest} *{rel_target}\n", encoding="utf-8", newline="\n"
    )

    licenses_src = repo_root / "THIRD_PARTY_LICENSES.txt"
    if licenses_src.exists():
        shutil.copy2(licenses_src, dist_dir / "THIRD_PARTY_LICENSES.txt")

    revision, dirty = _git_provenance(repo_root)
    build_info = {
        "name": artifact_name,
        "version": _package_version("typepyyy"),
        "source_commit": revision,
        "source_modified": dirty,
        "debug_console": debug_console,
        "onedir": onedir,
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "sha256": digest,
        "dependencies": {
            package: _package_version(package) for package in TRACKED_PACKAGES
        },
    }
    (dist_dir / "build-info.json").write_text(
        json.dumps(build_info, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    size_mb = exe_path.stat().st_size / (1024 * 1024)
    print("\nSUCCESS: Built standalone executable:")
    print(f"  Path:     {exe_path.resolve()}")
    print(f"  Size:     {size_mb:.2f} MB")
    print(f"  SHA256:   {digest}")
    print(f"  Checksum: {checksum_path.resolve()}")
    print("\nRuntime Notes:")
    print(f"  - Launching {exe_name} runs the Tkinter GUI (typepyyy.gui.main()).")
    print("  - Application logs, saved records, and browser profiles are stored in:")
    print(r"    %LOCALAPPDATA%\Typepyyy")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build self-contained Windows executable for Typepyyy."
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Pass --clean to PyInstaller to clear its build cache.",
    )
    parser.add_argument(
        "--debug-console",
        action="store_true",
        help="Build with an attached console window for debugging.",
    )
    parser.add_argument(
        "--onedir",
        action="store_true",
        help="Build a one-folder distribution instead of a single-file EXE (eases relinking bundled libraries).",
    )
    parser.add_argument(
        "--spec",
        default="Typepyyy.spec",
        help=(
            "Path to a trusted PyInstaller spec file (default: Typepyyy.spec). "
            "Must be an existing regular file; PyInstaller executes spec files as Python."
        ),
    )
    parser.add_argument(
        "--dist-dir",
        default="dist",
        help="Directory where compiled executable will be placed (default: dist).",
    )
    parser.add_argument(
        "--work-dir",
        default="build",
        help="Directory for temporary compilation files (default: build).",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Check prerequisites without running the build.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if not check_prerequisites():
        return 1

    if args.check_only:
        print("\nPrerequisites check completed successfully.")
        return 0

    repo_root = Path(__file__).parent.resolve()
    spec_path = (repo_root / args.spec).resolve()
    dist_dir = (repo_root / args.dist_dir).resolve()
    work_dir = (repo_root / args.work_dir).resolve()

    return build_executable(
        spec_path=spec_path,
        dist_dir=dist_dir,
        work_dir=work_dir,
        clean=args.clean,
        debug_console=args.debug_console,
        onedir=args.onedir,
    )


if __name__ == "__main__":
    sys.exit(main())
