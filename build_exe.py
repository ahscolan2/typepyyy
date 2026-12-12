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
import ast
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Optional

REQUIRED_MODULES = [
    "typepyyy",
    "numpy",
    "wcwidth",
    "tkinter",
    "pynput",
    "playwright",
    "PyInstaller",
]
TRACKED_PACKAGES = ("typepyyy", "numpy", "wcwidth", "pynput", "playwright", "pyinstaller")


def _parse_source_version(init_path: Path) -> str:
    """Extract `__version__` string literal from `src/typepyyy/__init__.py`."""
    tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == "__version__"
                    and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)
                ):
                    return node.value.value
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "__version__"
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            return node.value.value
    raise RuntimeError(f"Could not locate __version__ in {init_path}")


def _version_to_win32_dotted(version_str: str) -> str:
    """Convert PEP 440 version string to a dotted 4-part Win32 version string."""
    match = re.match(
        r"^(\d+)\.(\d+)(?:\.(\d+))?(?:\.(\d+))?", version_str.strip()
    )
    if not match:
        raise ValueError(
            f"Cannot derive Win32 version 4-tuple from {version_str!r}"
        )
    parts = tuple(int(part) if part is not None else 0 for part in match.groups())
    return ".".join(str(part) for part in parts)


def _parse_manifest_version(manifest_path: Path) -> str:
    """Extract `assemblyIdentity` version attribute from `Typepyyy.manifest`."""
    manifest_text = manifest_path.read_text(encoding="utf-8")
    match = re.search(
        r'<assemblyIdentity\b[^>]*\bversion="([^"]+)"', manifest_text
    )
    if not match:
        raise RuntimeError(
            f"Could not locate assemblyIdentity version in {manifest_path}"
        )
    return match.group(1)


def _infer_spec_artifact_name(spec_path: Path) -> Optional[str]:
    """Parse literal `EXE(..., name=...)` from a PyInstaller spec if present."""
    try:
        tree = ast.parse(spec_path.read_text(encoding="utf-8"), filename=str(spec_path))
    except (OSError, SyntaxError):
        return None
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "EXE"
        ):
            for kw in node.keywords:
                if (
                    kw.arg == "name"
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, str)
                    and kw.value.value.strip()
                ):
                    return kw.value.value.strip()
    return None


def check_prerequisites(repo_root: Optional[Path] = None) -> bool:
    """Verify Windows OS, interpreter version, Tk native bindings, version sync, and build deps."""
    print("=== Typepyyy Windows Build Diagnostics ===")
    print(f"Platform: {sys.platform}")
    print(f"Python interpreter: {sys.executable} (version {sys.version.split()[0]})")

    if sys.platform != "win32":
        print(
            "ERROR: Building Typepyyy standalone executable requires Windows.",
            file=sys.stderr,
        )
        return False

    if sys.version_info < (3, 10):
        print("ERROR: Python 3.10 or newer is required.", file=sys.stderr)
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

    root = (repo_root or Path(__file__).parent).resolve()
    init_path = root / "src" / "typepyyy" / "__init__.py"
    manifest_path = root / "Typepyyy.manifest"
    try:
        typepyyy_mod = importlib.import_module("typepyyy")
        imported_version = getattr(typepyyy_mod, "__version__", None)
        if not isinstance(imported_version, str) or not imported_version.strip():
            raise RuntimeError("imported 'typepyyy' module has no valid __version__")
        source_version = _parse_source_version(init_path)
    except Exception as exc:
        print(
            f"ERROR: Could not verify installed 'typepyyy' version against {init_path}: {exc}",
            file=sys.stderr,
        )
        return False

    if imported_version != source_version:
        print(
            f"ERROR: Imported typepyyy version ({imported_version!r}) does not match "
            f"{init_path} ({source_version!r}). Reinstall with: "
            'python -m pip install -e ".[build]"',
            file=sys.stderr,
        )
        return False
    installed_version = _package_version("typepyyy")
    if installed_version != source_version:
        print(
            f"ERROR: Package metadata version {installed_version!r} differs from "
            f"source version {source_version!r}. Reinstall the build environment.",
            file=sys.stderr,
        )
        return False
    print(f"  [OK] Installed 'typepyyy' {imported_version} matches source tree.")

    if not manifest_path.is_file():
        print(
            f"ERROR: Windows manifest not found at {manifest_path}",
            file=sys.stderr,
        )
        return False
    try:
        manifest_version = _parse_manifest_version(manifest_path)
        expected_manifest_version = _version_to_win32_dotted(source_version)
    except Exception as exc:
        print(
            f"ERROR: Could not verify {manifest_path}: {exc}",
            file=sys.stderr,
        )
        return False

    if manifest_version != expected_manifest_version:
        print(
            f"ERROR: {manifest_path.name} assemblyIdentity version "
            f"({manifest_version!r}) does not match expected "
            f"{expected_manifest_version!r} (from {source_version!r}).",
            file=sys.stderr,
        )
        return False
    print(f"  [OK] {manifest_path.name} version {manifest_version} matches source tree.")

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

    inferred_name = _infer_spec_artifact_name(spec_path)
    candidates: list[str] = []
    for candidate in (inferred_name, spec_path.stem, "Typepyyy"):
        if candidate and candidate not in candidates:
            candidates.append(candidate)

    artifact_name = candidates[0]
    exe_name = f"{artifact_name}.exe"
    exe_path = (
        dist_dir / artifact_name / exe_name
        if onedir
        else dist_dir / exe_name
    )
    for candidate in candidates:
        cand_exe_name = f"{candidate}.exe"
        cand_path = (
            dist_dir / candidate / cand_exe_name
            if onedir
            else dist_dir / cand_exe_name
        )
        if cand_path.exists():
            artifact_name = candidate
            exe_name = cand_exe_name
            exe_path = cand_path
            break
    if not exe_path.exists():
        print(f"ERROR: Build completed but {exe_path} was not found.", file=sys.stderr)
        return 1

    digest = compute_sha256(exe_path)
    checksum_path = dist_dir / f"{exe_name}.sha256"
    rel_target = f"{artifact_name}/{exe_name}" if onedir else exe_name
    checksum_path.write_text(
        f"{digest} *{rel_target}\n", encoding="utf-8", newline="\n"
    )

    for filename in ("LICENSE", "THIRD_PARTY_LICENSES.txt"):
        shutil.copy2(repo_root / filename, dist_dir / filename)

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
    print(f"  - Launching {exe_name} runs the Tkinter GUI (typepyyy.launcher.main()).")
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
        default=None,
        help=(
            "Path to a trusted PyInstaller spec file (default: Typepyyy.spec in "
            "the repository root; relative paths resolve against the current "
            "working directory). Must be an existing regular file; PyInstaller "
            "executes spec files as Python."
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

    repo_root = Path(__file__).parent.resolve()
    spec_path = (
        (repo_root / "Typepyyy.spec").resolve()
        if args.spec is None
        else Path(args.spec).resolve()
    )
    if args.check_only:
        if not spec_path.is_file():
            print(f"ERROR: Expected a regular spec file at {spec_path}", file=sys.stderr)
            return 1
        print("\nPrerequisites check completed successfully.")
        return 0
    dist_dir = Path(args.dist_dir).resolve()
    work_dir = Path(args.work_dir).resolve()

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
