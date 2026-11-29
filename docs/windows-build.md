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

The build outputs:

- `dist\Typepyyy.exe` — Self-contained windowed application (with embedded `asInvoker` UAC/DPI manifest and version resource).
- `dist\Typepyyy.exe.sha256` — SHA-256 checksum file alongside the executable.
- `dist\build-info.json` — Source revision, dirty-tree status (including untracked files), build flags, and exact dependency versions.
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

## Runtime & Data Paths

The executable runs without an existing Python environment. User data is stored
under `%LOCALAPPDATA%\Typepyyy`:

- `logs/` — Rotated standard output (`typepyyy-stdout.log`), error streams (`typepyyy-stderr.log`), timestamped crash logs (`crash.log`), and default `--self-test` reports (`self-test-result.json`).
- `output/` — Default destination for generated datasets and records.
- `browser_profile/` — Persistent browser profile retaining Google Docs login sessions.

## Replay & Self-Test

- **Desktop Replay**: Types directly into your existing editor window (Notepad, VS Code, browser, etc.) with a 5-second preparation countdown.
- **Google Docs Replay**: Controls local Google Chrome or Microsoft Edge via DevTools Protocol with the Chromium sandbox enabled and URL/origin verification active.
- **Stopping**: Press `Esc`, click **Stop replay**, or switch windows on Windows.
- **Self-Test**: Run `Typepyyy.exe --self-test report.json` to verify runtime imports (`numpy`, `wcwidth`, `tkinter`, `pynput`, `playwright`), the Playwright Node driver round trip (without launching a browser or making network requests), offline keystroke reconstruction, and all built-in GUI setups.

For more details on replay features and development workflows, see the
[Replay Guide](replay.md) and [Development Guide](development.md).
