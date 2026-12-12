# Development and testing

From the repository, with a virtual environment active:

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check .
python -m typepyyy.benchmark --seeds 4 --repeat 1 --skip-tracking
```

Statistical tests run by default. For a shorter iteration, use
`python -m pytest -q -m "not slow"`, then run the full suite before submitting a
model change. GUI tests need Tk and a display (`-m "not gui"` skips GUI tests
on headless environments); skipped GUI tests do not establish that the app works
on that environment.

## Running the benchmark

Measure all 5 typing profiles (`novice`, `slow`, `average`, `fast`, `expert`),
realism diagnostics, and autocorrelation tracking with:

```sh
python -m typepyyy.benchmark
```

Useful benchmark options:

- `--seeds N`: seeds per profile (default `40`; tracking uses `min(seeds, max(seeds // 4, 4))`).
- `--repeat N`: repeats of the prose corpus (default `3`).
- `--typo-model {neighbor,rich}`: choose error model (`neighbor` default, or `rich`).
- `--skip-tracking`: skip the 5-corpus autocorrelation tracking table.
- `--json`: emit structured strict RFC-8259 JSON for automated checks or comparisons.

`python benchmark.py` at the repository root is a thin wrapper delegating to
`typepyyy.benchmark:main`.

## Continuous integration

CI runs tests on Windows (Python 3.10–3.14), macOS (Python 3.12), and Linux
(Python 3.12, under `xvfb-run` when available). It installs the built wheel
before running `pytest`, verifies installing from the built `.tar.gz` sdist and
optional extras resolution (`docs,desktop`), smoke-tests the `typepyyy` entry
point and `python -m typepyyy.benchmark`, runs Ruff
(`E4, E7, E9, F, B, S, RUF`), and compiles + self-tests `Typepyyy.exe` on
`windows-latest`.

The frozen `--self-test` verifies dependency imports, the Playwright Node
driver round trip (offline, no browser launch), exact keystroke reconstruction
across all **5 typing profiles** (`novice`, `slow`, `average`, `fast`,
`expert`) plus `typo_model="rich"`, offline `replay.render()`,
`diagnostics.format_realism_report()`, `emit_common.iter_execution_timeline()`,
and all **10 built-in GUI setups**.

Automated green tests confirm timing logic, protocol contracts, and validation,
but do not prove live-editor correctness in Google Docs or Word. Local
live-editor checks are tracked separately in [live-testing.md](live-testing.md).

## Editor smoke test

Use a disposable blank document. Repeat this sequence for each editor/backend you
change, at normal speed and a moderate accelerated speed:

1. Replay a short plain sentence with a fixed seed. Compare the resulting text
   with `target_text` in the saved record.
2. Include repeated letters, uppercase/lowercase transitions, consecutive
   capitals/acronyms (to exercise continuous Shift holds), quotes, shifted
   symbols, and paragraph breaks. Include Unicode used by the intended documents.
3. Raise the typo and revision rates (and try `--typo-model rich`) to exercise
   Backspace bursts, auto-repeat wipes, and retyping. Use `--session-chars`
   with `--emit-max-gap-s` to exercise a session gap quickly.
4. Stop during the countdown, typing, and a gap. Check that typing stops and no
   character or Shift keys remain held. On Windows, verify Caps Lock warnings
   and focus-switch cancellation. Start another replay to check recovery.
5. For Google Docs, check a fresh login, reused profile, read-only document,
   closed tab, and post-typing save confirmation. Reopen the document after a
   successful run to check saved content.

Record the editor/browser version, OS, keyboard layout, generator revision,
options, and observed result. Distinguish key-dispatch success, visible text
correctness, and saved-document correctness.

## Code map

| File | Responsibility |
| --- | --- |
| `src/typepyyy/__init__.py` | Single source of truth for `__version__` (also dynamically parsed by `Typepyyy.spec`) |
| `src/typepyyy/main.py`, `src/typepyyy/__main__.py` | CLI parser (`--profile`, `--preset`, `--list-presets`, `--stats`, `--emit`), watermarking, and atomic file output |
| `src/typepyyy/gui.py` | Tkinter desktop app (10 setups, 5 profiles, Preview/Summary/Log tabs, Replay record, Reset defaults, worker queue) |
| `src/typepyyy/essay.py` | Seeded sentence groups, rereading pauses and bounded changes to draft wording |
| `src/typepyyy/gui_state.py` | Tk-free GUI parameter schema, field validation (`ParameterValidationError`), and live replay-duration formatting (shared with CLI presets) |
| `src/typepyyy/diagnostics.py` | Tk-free realism summary (`summarize_realism`, `format_realism_report`) and linear-time replay-duration estimators using the shared normalized timeline shared by `--stats` and GUI |
| `src/typepyyy/launcher.py` | Packaged app entry point (`typepyyy-gui`), windowed stream sanitization, 2 MiB symlink-safe log rotation, crash logging, and 5-profile / 9-setup `--self-test` |
| `src/typepyyy/presets.py` | 10 built-in writing setups and per-user data/profile/output paths (`TYPEPYYY_DATA_DIR`, `%LOCALAPPDATA%`, macOS/XDG paths) |
| `src/typepyyy/macro_scripter.py`, `src/typepyyy/error_models.py` | Editing actions, P/R-bursts, false starts, word-boundary revisions, and 16-kind cognitive/motor errors (`neighbor` and `rich`) |
| `src/typepyyy/timing_engine.py` | 5 `TypingProfile` tiers, QWERTY geometry, shifted-Gamma dwell, four-component AR(1) motor intervals, Shift lead/lag, backspace bursts and auto-repeat |
| `src/typepyyy/pipeline.py` | Absolute timeline, reconstruction checks, 43-key `statistics`, and top-level `error_kinds` |
| `src/typepyyy/replay.py` | Readable replay rendering with diagnostics header, pause role labels, optional `show_timings`, and terminal sanitization |
| `src/typepyyy/emit_common.py` | Shared keystroke/Shift execution timeline (`iter_execution_timeline`), high-res `perf_counter` + Windows `timeBeginPeriod(1)` + stall-slip guard (`run_timeline`), and Unicode validation |
| `src/typepyyy/docs_emitter.py`, `src/typepyyy/desktop_emitter.py` | Browser (CDP + ShiftLeft/ShiftRight + save confirmation) and OS (`pynput` + focus/Caps Lock/modifier/Wayland guards) key dispatch |
| `src/typepyyy/benchmark.py` | 5-profile statistical realism and autocorrelation benchmark (`python -m typepyyy.benchmark`, `--json`, `--typo-model`) |
| `build_exe.py`, `Typepyyy.spec`, `Typepyyy.manifest` | Windows executable packaging, dynamic version derivation from `src/typepyyy/__init__.py`, provenance metadata, and UAC/DPI manifest |
| `main.py`, `gui.py`, `benchmark.py` | Thin repo-checkout wrappers delegating to `src/typepyyy/` |

## Packaging and version hygiene

- Bump package version in `src/typepyyy/__init__.py`, `pyproject.toml`, and
  the `assemblyIdentity` `version` attribute in `Typepyyy.manifest` (4-part
  Win32 format, e.g. `2.3.0.0`). `Typepyyy.spec` parses `__version__` from
  `src/typepyyy/__init__.py` via Python's `ast` module automatically to
  populate the Win32 `VSVersionInfo` resource and asserts that
  `Typepyyy.manifest` matches, so the spec file never needs manual version
  edits.
- Keep generated records in `datasets/` and browser login profiles out of
  commits.
- If changing a schema, parameter, or emitter contract, update the relevant
  reference page ([model.md](model.md), [record-format.md](record-format.md),
  [replay.md](replay.md), or [windows-build.md](windows-build.md)) alongside
  the code and tests.
