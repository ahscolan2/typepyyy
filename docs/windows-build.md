# Building Typepyyy for Windows

This guide explains how to build and verify the self-contained Windows
executable (`Typepyyy.exe`) from source.

## Prerequisites & Installation

Building requires Windows and Python 3.10+. Install Typepyyy with packaging
dependencies:

```powershell
python -m pip install -e ".[build]"
```

For Google Docs replay from a source installation, install Playwright's Chromium
browser:

```powershell
python -m playwright install chromium
```

Note: The standalone executable does not bundle browser binaries; it can use
your installed Google Chrome or Microsoft Edge browser.

## Building the Executable

Run the build automation script:

```powershell
python build_exe.py
```

Options:

- `--clean`: Clears the PyInstaller cache before compiling.
- `--debug-console`: Builds an executable with an attached console window (`TYPEPYYY_CONSOLE=1`).
- `--onedir`: Builds an unpacked directory distribution (`dist\Typepyyy\Typepyyy.exe`, `TYPEPYYY_ONEDIR=1`), which makes replacing or relinking bundled libraries such as `pynput` straightforward.
- `--spec PATH`: Path to a trusted PyInstaller spec file (default: `Typepyyy.spec`). Only pass trusted spec files, as PyInstaller executes spec files as Python code.
- `--dist-dir PATH`: Output directory for built artifacts (default: `dist`).
- `--work-dir PATH`: Temporary PyInstaller build directory (default: `build`).
- `--check-only`: Verify Windows OS, Python, native `_tkinter`, and build dependencies without compiling.

### Dynamic Version Resource & Provenance

`Typepyyy.spec` dynamically derives the executable's Windows version resource
by AST-parsing `__version__` from
[src/typepyyy/__init__.py](../src/typepyyy/__init__.py) and converting it into
a Win32 4-tuple (`FixedFileInfo`) and dotted 4-part `FileVersion` /
`ProductVersion` strings (`VSVersionInfo`). Updating `__version__` in
`src/typepyyy/__init__.py`, `pyproject.toml`, and the `assemblyIdentity`
`version` attribute in [Typepyyy.manifest](../Typepyyy.manifest) (e.g.,
`2.3.0.0`) keeps all version metadata in sync without editing `Typepyyy.spec`
(both `Typepyyy.spec` and `build_exe.py` verify that `Typepyyy.manifest`
matches `<version>.0`).

`build_exe.py` records Git provenance (`source_commit`, `source_modified`) in
`build-info.json` using a `git` executable resolved strictly outside the
repository root and current working directory.

The build outputs:

- `dist\Typepyyy.exe` — Self-contained windowed application (with embedded `asInvoker` UAC/DPI manifest and dynamically derived version resource).
- `dist\Typepyyy.exe.sha256` — SHA-256 checksum file alongside the executable.
- `dist\build-info.json` — Package version, source revision, dirty-tree status (including untracked files), build flags, SHA-256 digest, and exact dependency versions.
- `dist\LICENSE` — Project license.
- `dist\THIRD_PARTY_LICENSES.txt` — Third-party software notices, including LGPL-3.0 relinking instructions for `pynput`.

## Automated CI Builds & Verification

GitHub Actions automatically builds `Typepyyy.exe` on `windows-latest`, runs
`Typepyyy.exe --self-test`, checks the SHA-256 hash, and publishes GitHub
Artifact Attestations on tagged releases (`v*`).

To verify a downloaded release in PowerShell:

```powershell
Get-FileHash .\Typepyyy.exe -Algorithm SHA256
Get-Content .\Typepyyy.exe.sha256
```

## Runtime, Data Paths & Log Security

The executable runs without an existing Python environment via
[src/typepyyy/launcher.py](../src/typepyyy/launcher.py). User data is stored
under `%LOCALAPPDATA%\Typepyyy` (or `%TYPEPYYY_DATA_DIR%\Typepyyy` when
`TYPEPYYY_DATA_DIR` is set to an absolute base directory; relative paths in
`TYPEPYYY_DATA_DIR` are rejected):

- `logs/` — Rotated standard output (`typepyyy-stdout.log`), error streams (`typepyyy-stderr.log`), timestamped crash logs (`crash.log`), and default `--self-test` reports (`self-test-result.json`).
- `output/` — Default destination for generated datasets and records.
- `browser_profile/` — Persistent browser profile retaining Google Docs login sessions.

### Launcher log rotation and hardening (`launcher.py`)

In windowed/frozen mode (`sys.stdout` or `sys.stderr` is `None`), `launcher.py`
installs thread-safe `SafeStream` replacements, assigns an empty `StringIO` to
`sys.stdin`, routes uncaught worker-thread exceptions to `crash.log`, and
displays a native error dialog on fatal startup failures. Log writes enforce:

- **2 MiB log rotation:** `typepyyy-stdout.log`, `typepyyy-stderr.log`, and
  `crash.log` automatically rotate to `<name>.1` once they reach 2 MiB
  (`MAX_LOG_BYTES = 2 * 1024 * 1024`), both on open and live during
  `SafeStream.write()`.
- **Symlink & file-type rejection:** `launcher.py` refuses symlinks on the
  application data directory, `logs/` directory, log files, and `.1` rotation
  backups, and refuses non-regular log paths.
- **POSIX private permissions & safe fallback:** When `typepyyy-gui` runs on
  POSIX, log directories are verified as owner-owned `0700` directories and log
  files are opened with `O_NOFOLLOW` and `0600` permissions. If the default
  data directory is unwritable, `launcher.py` falls back to an owner-verified
  per-user temp directory (`<tmp>/typepyyy-<uid>/logs` or `mkdtemp`).

## Replay & Self-Test

- **Desktop Replay**: Types directly into your existing editor window (Notepad, VS Code, browser, etc.) with a 5-second preparation countdown, realistic Shift chords, 1 ms `timeBeginPeriod(1)` timer resolution, Caps Lock warning, up to 2 s pre-start modifier-lift wait, and automatic focus-change / self-window cancellation.
- **Google Docs Replay**: Controls local Google Chrome or Microsoft Edge via DevTools Protocol with the Chromium sandbox enabled, URL/origin verification active, realistic `ShiftLeft`/`ShiftRight` dispatch, and up to 30 s post-typing save confirmation.
- **Stopping**: Press `Esc`, click **Stop replay**, or switch windows on Windows.
- **5-Profile Self-Test**: Run `Typepyyy.exe --self-test report.json` (or omit the path to write `%LOCALAPPDATA%\Typepyyy\logs\self-test-result.json`) to verify:
  1. Runtime imports (`numpy`, `wcwidth`, `tkinter`, `pynput.keyboard`, `playwright.sync_api`).
  2. Playwright Node driver round trip without launching a browser or making network requests.
  3. Offline generation and exact keystroke reconstruction across all **5 typing profiles** (`novice`, `slow`, `average`, `fast`, `expert`) plus `typo_model="rich"`, as well as `replay.render()`, `diagnostics.format_realism_report()`, and `emit_common.iter_execution_timeline()`.
  4. Tkinter initialization, validation of all **10 built-in GUI setups** and reconstruction of the essay example with review pauses.

For more details on replay features and development workflows, see the
[Replay Guide](replay.md) and [Development Guide](development.md).
