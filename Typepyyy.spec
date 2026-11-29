# -*- mode: python ; coding: utf-8 -*-
# Typepyyy - PyInstaller Spec File
# Copyright (c) 2026 Project Typepyyy
# Licensed under the MIT License. See LICENSE and THIRD_PARTY_LICENSES.txt.

import os
import sys

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

repo_root = os.path.abspath(SPECPATH)
src_root = os.path.join(repo_root, "src")

# Data files bundled inside the executable / distribution directory.
datas = [
    (os.path.join(repo_root, "LICENSE"), "."),
    (os.path.join(repo_root, "THIRD_PARTY_LICENSES.txt"), "."),
    (os.path.join(repo_root, "README.md"), "."),
]
binaries = []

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

manifest_path = os.path.join(repo_root, "Typepyyy.manifest")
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
            filevers=(2, 2, 0, 0),
            prodvers=(2, 2, 0, 0),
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
                            StringStruct("FileVersion", "2.2.0.0"),
                            StringStruct("InternalName", "Typepyyy"),
                            StringStruct(
                                "LegalCopyright",
                                "Copyright (c) 2026 Project Typepyyy (MIT); bundles third-party components (see THIRD_PARTY_LICENSES.txt)",
                            ),
                            StringStruct("OriginalFilename", "Typepyyy.exe"),
                            StringStruct("ProductName", "Typepyyy"),
                            StringStruct("ProductVersion", "2.2.0.0"),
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
