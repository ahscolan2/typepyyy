# Development and testing

From the repository, with a virtual environment active:

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check .
python benchmark.py --seeds 4 --repeat 1 --skip-tracking
```

Statistical tests run by default. For a shorter iteration, use
`python -m pytest -q -m "not slow"`, then run the full suite before submitting a
model change. GUI tests need Tk and a display (`-m "not gui"` skips GUI tests
on headless environments); skipped GUI tests do not establish that the app works
on that environment.

CI runs tests on Windows (Python 3.10–3.14), macOS (Python 3.12), and Linux
(Python 3.12). It installs the built wheel before running `pytest`, verifies
`sdist`/`wheel` packaging, smoke-tests the `typepyyy` entry point and benchmark,
runs Ruff (`E4, E7, E9, F, B, S, RUF`), and compiles + self-tests `Typepyyy.exe`
on `windows-latest`. Automated green tests confirm timing logic, protocol
contracts, and validation, but do not prove live-editor correctness in Google
Docs or Word. Local live-editor checks are tracked separately.

## Editor smoke test

Use a disposable blank document. Repeat this sequence for each editor/backend you
change, at normal speed and a moderate accelerated speed:

1. Replay a short plain sentence with a fixed seed. Compare the resulting text
   with `target_text` in the saved record.
2. Include repeated letters, uppercase/lowercase transitions, quotes, shifted
   symbols, and paragraph breaks. Include Unicode used by the intended documents.
3. Raise the typo and revision rates to exercise Backspace and retyping. Use
   `--session-chars` with `--emit-max-gap-s` to exercise a session gap quickly.
4. Stop during the countdown, typing, and a gap. Check that typing stops and no
   keys remain held. Start another replay to check recovery.
5. For Google Docs, check a fresh login, reused profile, read-only document, and
   closed tab. Reopen the document after a successful run to check saved content.

Record the editor/browser version, OS, keyboard layout, generator revision,
options, and observed result. Distinguish key-dispatch success, visible text
correctness, and saved-document correctness.

## Code map

| File | Responsibility |
| --- | --- |
| `src/typepyyy/main.py`, `src/typepyyy/gui.py` | CLI/GUI input, output, and replay controls |
| `src/typepyyy/launcher.py` | Packaged app entry point, stream sanitization, crash logging, `--self-test` |
| `src/typepyyy/presets.py` | Built-in writing setups and per-user data/profile/output paths |
| `src/typepyyy/macro_scripter.py`, `src/typepyyy/error_models.py` | Editing actions and corrected errors |
| `src/typepyyy/timing_engine.py` | Motor intervals and key holds |
| `src/typepyyy/pipeline.py` | Absolute timeline, reconstruction checks, statistics |
| `src/typepyyy/replay.py` | Readable replay rendering with terminal sanitization |
| `src/typepyyy/emit_common.py` | Replay scheduling and Unicode validation shared by both backends |
| `src/typepyyy/docs_emitter.py`, `src/typepyyy/desktop_emitter.py` | Browser and OS key dispatch |
| `src/typepyyy/benchmark.py` | Statistical measurements on fixed samples |
| `build_exe.py`, `Typepyyy.spec`, `Typepyyy.manifest` | Windows executable packaging, provenance metadata, and UAC/DPI manifest |
| `main.py`, `gui.py`, `benchmark.py` | Thin repo-checkout wrappers delegating to `src/typepyyy/` |

Keep generated records in `datasets/` and browser login profiles out of commits.
If changing a schema or parameter, update the relevant reference page alongside
the code and tests.
