# -*- mode: python ; coding: utf-8 -*-
# Typepyyy - PyInstaller Spec File
# Copyright (c) 2026 Project Typepyyy
# Licensed under the MIT License. See LICENSE and THIRD_PARTY_LICENSES.txt.

import ast
import importlib.metadata
import os
import re
import sys

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_submodules,
    copy_metadata,
)


def _parse_package_version(init_path):
    """Extract `__version__` string literal from `src/typepyyy/__init__.py`."""
    with open(init_path, encoding="utf-8") as handle:
        tree = ast.parse(handle.read(), filename=init_path)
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


def _version_to_win32(version_str):
    """Convert PEP 440 version string to Win32 4-tuple and dotted 4-part string."""
    match = re.match(
        r"^(\d+)\.(\d+)(?:\.(\d+))?(?:\.(\d+))?", version_str.strip()
    )
    if not match:
        raise ValueError(
            f"Cannot derive Win32 version 4-tuple from {version_str!r}"
        )
    parts = tuple(int(part) if part is not None else 0 for part in match.groups())
    return parts, ".".join(str(part) for part in parts)


def _parse_manifest_version(manifest_path):
    """Extract `assemblyIdentity` version attribute from `Typepyyy.manifest`."""
    with open(manifest_path, encoding="utf-8") as handle:
        manifest_text = handle.read()
    match = re.search(
        r'<assemblyIdentity\b[^>]*\bversion="([^"]+)"', manifest_text
    )
    if not match:
        raise RuntimeError(
            f"Could not locate assemblyIdentity version in {manifest_path}"
        )
    return match.group(1)


repo_root = os.path.abspath(SPECPATH)
src_root = os.path.join(repo_root, "src")
if src_root in sys.path:
    if sys.path[0] != src_root:
        sys.path.remove(src_root)
        sys.path.insert(0, src_root)
else:
    sys.path.insert(0, src_root)

package_version = _parse_package_version(
    os.path.join(src_root, "typepyyy", "__init__.py")
)
version_tuple, version_dotted = _version_to_win32(package_version)

manifest_path = os.path.join(repo_root, "Typepyyy.manifest")
if not os.path.exists(manifest_path):
    raise RuntimeError(f"Required Windows manifest not found: {manifest_path}")
manifest_version = _parse_manifest_version(manifest_path)
if manifest_version != version_dotted:
    raise RuntimeError(
        f"Typepyyy.manifest assemblyIdentity version {manifest_version!r} "
        f"does not match package version {version_dotted!r} "
        f"(derived from {package_version!r})"
    )

# Data files bundled inside the executable / distribution directory.
datas = [
    (os.path.join(repo_root, "LICENSE"), "."),
    (os.path.join(repo_root, "THIRD_PARTY_LICENSES.txt"), "."),
    (os.path.join(repo_root, "README.md"), "."),
]
binaries = []

# Bundle pynput's wheel metadata (which contains LGPL-3.0 / GPL-3.0 license
# notices referenced by THIRD_PARTY_LICENSES.txt). Fall back gracefully only
# when evaluating the spec without pynput installed (e.g., non-Windows checks).
try:
    datas.extend(copy_metadata("pynput"))
except (importlib.metadata.PackageNotFoundError, ImportError):
    if sys.platform == "win32":
        raise

# Playwright driver support: separate native binaries (.exe/.dll/.pyd/.so) from
# non-binary driver scripts/resources so PyInstaller processes binaries properly.
_BINARY_EXTS = (".exe", ".dll", ".pyd", ".so", ".dylib")
for src_file, dest_dir in collect_data_files("playwright", include_py_files=False):
    if src_file.lower().endswith(_BINARY_EXTS):
        binaries.append((src_file, dest_dir))
    else:
        datas.append((src_file, dest_dir))

# Hidden imports required across emitters, core engine, and dynamic dependencies.
hiddenimports = [
    # Core runtime dependencies
    "numpy",
    "numpy.random",
    "wcwidth",
    # Tkinter
    "tkinter",
    "tkinter.ttk",
    "tkinter.filedialog",
    "tkinter.messagebox",
    # Pynput backends: pynput/__init__.py eagerly imports both keyboard and
    # mouse submodules at import time, so both Win32 backends must be bundled.
    "pynput",
    "pynput.keyboard",
    "pynput.keyboard._win32",
    "pynput.mouse",
    "pynput.mouse._win32",
    # Playwright API (Google Docs emitter)
    *collect_submodules("playwright"),
    # Typepyyy package modules
    *collect_submodules("typepyyy"),
]

# Exclude developer, testing, and linting tooling from the release binary.
excludes = [
    "pytest",
    "_pytest",
    "ruff",
    "IPython",
    "jupyter",
]

a = Analysis(
    [os.path.join(src_root, "typepyyy", "launcher.py")],
    pathex=[src_root],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

console_mode = (
    os.environ.get("TYPEPYYY_CONSOLE", "0").strip().lower() in ("1", "true", "yes")
)
onedir_mode = (
    os.environ.get("TYPEPYYY_ONEDIR", "0").strip().lower() in ("1", "true", "yes")
)

version_info = None
if sys.platform == "win32":
    from PyInstaller.utils.win32.versioninfo import (
        FixedFileInfo,
        StringFileInfo,
        StringStruct,
        StringTable,
        VarFileInfo,
        VarStruct,
        VSVersionInfo,
    )

    version_info = VSVersionInfo(
        ffi=FixedFileInfo(
            filevers=version_tuple,
            prodvers=version_tuple,
            mask=0x3F,
            flags=0x0,
            OS=0x40004,
            fileType=0x1,
            subtype=0x0,
            date=(0, 0),
        ),
        kids=[
            StringFileInfo(
                [
                    StringTable(
                        "040904B0",
                        [
                            StringStruct("CompanyName", "Project Typepyyy"),
                            StringStruct(
                                "FileDescription",
                                "Typepyyy synthetic writing-process generator and editor replay app",
                            ),
                            StringStruct("FileVersion", version_dotted),
                            StringStruct("InternalName", "Typepyyy"),
                            StringStruct(
                                "LegalCopyright",
                                "Copyright (c) 2026 Project Typepyyy (MIT); bundles third-party components (see THIRD_PARTY_LICENSES.txt)",
                            ),
                            StringStruct("OriginalFilename", "Typepyyy.exe"),
                            StringStruct("ProductName", "Typepyyy"),
                            StringStruct("ProductVersion", version_dotted),
                        ],
                    )
                ]
            ),
            VarFileInfo([VarStruct("Translation", [0x0409, 1200])]),
        ],
    )

if onedir_mode:
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="Typepyyy",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=console_mode,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
        manifest=manifest_path if os.path.exists(manifest_path) else None,
        version=version_info,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        upx_exclude=[],
        name="Typepyyy",
    )
else:
    exe = EXE(
        pyz,
        a.scripts,
        a.binaries,
        a.datas,
        [],
        name="Typepyyy",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        upx_exclude=[],
        runtime_tmpdir=None,
        console=console_mode,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
        manifest=manifest_path if os.path.exists(manifest_path) else None,
        version=version_info,
    )
