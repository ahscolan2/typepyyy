# Typepyyy

Generate synthetic typing records from text, inspect the writing process, and
optionally replay it into Google Docs or a desktop editor. Records model five
typing skill tiers with realistic key holds, pauses, Shift-key chords,
backspace bursts, corrected typos, revisions, and session breaks. JSON output
is watermarked as synthetic research data.

## Windows app

Download **Typepyyy.exe** (and **Typepyyy.exe.sha256**) from
[Releases](https://github.com/ahscolan2/typepyyy/releases/latest).
Verify the download in PowerShell before running:

```powershell
Get-FileHash .\Typepyyy.exe -Algorithm SHA256
Get-Content .\Typepyyy.exe.sha256
```

Releases built by GitHub Actions also publish build provenance attestations
(`gh attestation verify Typepyyy.exe --repo ahscolan2/typepyyy`).

Open `Typepyyy.exe`, enter your text, and choose a writing setup. Python is included.

| Setup (`--preset` slug) | Profile | Behavior |
| --- | --- | --- |
| Preview only (`preview`) | `average` | Generate and save a record without live typing; the default |
| Confirmed Google Docs (`confirmed`) | `average` | Verified paragraph replay settings: corrections and pauses at 2.5x speed |
| Slower writing (`slower`) | `average` | Half the replay speed of the confirmed setup (1.25x), with pauses preserved |
| Writing with breaks (`breaks`) | `average` | Slower writing (1.25x) with breaks after ~240 characters; gaps capped at 25 s (20 s playback) |
| Quick editor check (`quick-verify`) | `average` | Short punctuation, symbol, and typo-correction sample at 2.5x for checking live editors |
| Novice careful draft (`novice-draft`) | `novice` | Beginner or careful draft (~26 WPM): rich errors, frequent revisions, higher fatigue (preview-only) |
| Essay drafting (`essay`) | `average` | Pause every 2–4 sentences, reread and sometimes replace a word or phrase. Starts in preview at 1×. |
| Natural essay (average, rich) (`natural-essay`) | `average` | Everyday adult essay drafting (~52 WPM): balanced rhythm with rich errors and revisions (preview-only) |
| Fast touch typist (`fast-composer`) | `fast` | Proficient touch typist (~74 WPM): rich errors, steady bursts, stronger digraph familiarity (preview-only) |
| Expert speed typist (`expert-sprint`) | `expert` | High-speed touch typist (~100 WPM): rich errors, rapid flow, light warmup, strong familiarity (preview-only) |

Selecting a setup keeps your text. **Use example text** loads its sample.
Use **Generate preview** (or **Generate and type…** when live replay is enabled)
to build a record, inspect the **Preview** and **Summary** tabs, and click
**Replay record** to replay the already-generated record without regenerating
it. For live desktop typing, focus your editor during the five-second
countdown. **Esc**, **Stop replay**, or switching windows on Windows stops it.

The app types into your existing browser or editor. Open Google Docs in your
normal browser to use your existing login. See [build instructions](docs/windows-build.md)
to compile the EXE, [THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt) for
bundled library notices (including LGPL-3.0 relinking details for `pynput`), and
[live-test results](docs/live-testing.md) for what was checked.

## Try essay drafting

Choose **Writing setup → Essay drafting**. Enter a few sentences or click
**Use example text**, then **Generate preview**. Look for `(review)` in the
replay. The **Summary** tab shows how fast the whole piece will play, including
time spent thinking and correcting mistakes. Enable **Live replay** to send it
to a blank document.

```sh
typepyyy --preset essay --seed 42 -t "We walked. This is a good example. We waited." --format replay --stats
```

This run types “We walked. This is a good case.”, pauses for about 4.3 seconds,
backspaces over “case.” and finishes with “example. We waited.” The simulator
works offline. Its English wording rules can change the end of the most recent
sentence. It leaves earlier paragraphs alone. The older `natural-essay` setup
keeps its original rhythm with scattered edits.

Profile speeds describe uninterrupted typing. For example, the 123-word
workshop paragraph took a median 4 min 12 s in the essay setup at 1× over
seeds 0–19. That is about 36 WPM using five characters per word, or 29 actual
words per minute. Choose **slow** for longer typing intervals or reduce the
replay speed to stretch both the typing and the pauses.

## Install

Python 3.10+ is required. Run these commands from this repository:

```sh
python -m venv .venv
```

Activate the environment:

- Windows PowerShell: `.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

```sh
python -m pip install -e .
```

The app uses NumPy for timing and `wcwidth` for readable replay layout and
Unicode grapheme boundaries. Editor replay uses [optional dependencies](docs/replay.md).

## Generate a record

```sh
typepyyy --text "Hello world. This is a test." --seed 42
typepyyy --text "@essay.txt" --profile fast --seed 42 --output record.json
typepyyy --text "@essay.txt" --preset natural-essay --seed 42 --stats --output record.json
typepyyy --list-presets
```

Input files must be UTF-8 plain text; export Word or PDF content to text first.
Quote `"@essay.txt"` so the command also works in PowerShell. A seed reproduces a
record when the text, options, generator, and dependency versions are the same.
Unseeded runs store their chosen seed in the record.

Five empirically differentiated typing skill profiles are built in: `novice`
(~26 WPM), `slow` (~35 WPM), `average` (~52 WPM, default), `fast` (~74 WPM),
and `expert` (~100 WPM). Rather than scaling every timing uniformly, each tier
adjusts speed, dwell, variance, rollover overlap, Shift lead/lag, backspace-burst
cadence, and fluent burst length independently.

Inspect a readable replay instead of JSON:

```sh
typepyyy --text "@essay.txt" --seed 42 --format replay
```

`replay` includes a kinematics/pause/burst diagnostics header, groups ordinary
typing, and labels typos, corrections, pauses, and revisions. `replay-full`
shows every keystroke. Neither format opens an editor.

Useful options:

| Option | Use |
| --- | --- |
| `--profile novice`, `slow`, `average`, `fast`, or `expert` | Choose typing skill tier (~26 to ~100 WPM); default `average` |
| `--preset SLUG_OR_NAME` | Load generator and replay-timing defaults from one of the 10 built-in setups. Explicit options override defaults. Live typing requires `--emit`. |
| `--list-presets` | Print all 10 built-in presets with slug, name, profile, and description, then exit |
| `--composition essay` | Add grouped rereading to custom settings. See [how essay reviews work](docs/model.md#essay-drafting). |
| `--typo-model rich` | Enable 16 cognitive/motor error kinds, delayed spillover, false starts, and word-boundary revisions |
| `--polling-hz 125` | Simulate keyboard reports every 8 ms with jitter. The default of 0 disables this model. |
| `--session-chars 500` | Insert session boundaries in a short sample |
| `--output PATH` | Save output; add `--force` to replace an existing file |
| `--verbose` | Print a one-line summary to stderr |
| `--stats` | Print a multi-line realism diagnostics report and replay duration estimate to stderr |
| `--version` | Print installed Typepyyy version |
| `--help` | List all options and defaults |

Prefix literal text starting with `@` with a backslash (`--text "\@name"`, or
`--text '\@name'` on POSIX shells; `\\@name` yields literal `\@name`).
All CLI examples also work with `python -m typepyyy` or `python main.py`.

## Desktop app

```sh
typepyyy-gui
```

Or run `python gui.py` from a source checkout (`typepyyy-gui` runs via
`typepyyy.launcher:main`, which also provides `--self-test` and crash logging).
It requires Tk (`python -m tkinter` checks whether your Python includes it).

Key GUI capabilities:

- **10 built-in setups & 5 skill profiles** with live profile descriptions.
- **Estimated replay time** displayed live in the **Text** footer and **Live replay**
  tab as you edit text or change parameters (switching to the exact duration once
  a record is generated).
- **Summary tab** showing full realism diagnostics (speed, dwell/IKI medians,
  rollover, lag-1 autocorrelation, bursts, error breakdown, pause counts, and
  replay duration) with a **Copy seed** button; **Preview** also includes **Copy output**.
- **Replay record** to replay the already-generated record after inspecting it or
  adjusting replay speed/cap, without regenerating a new seed.
- **Reset defaults** on the **Model** tab to restore default generator parameters.
- Keyboard shortcuts: `Ctrl+Enter` (`Cmd+Enter` on macOS) to generate and
  `Ctrl+S` (`Cmd+S` on macOS) to save.

## Type into an editor

Start with a new, blank document. Replay sends real editing actions with
realistic Shift-key kinematics (continuous Shift holds on acronyms, left/right
Shift selection, and early rollover Shift release) and rapid backspace-burst
timings. Google Docs replay moves to the end of the document
(`Control+End` / `Meta+ArrowDown`), appends, and waits for save confirmation;
desktop replay types at the current focused cursor. Keep the target focused and
avoid typing during the run.

Google Docs:

```sh
python -m pip install -e ".[docs]"
python -m playwright install chromium
typepyyy --text "Hello world." --seed 42 -o record.json --emit docs --doc-id YOUR_DOCUMENT_ID
```

Browser replay launches with the Chromium sandbox explicitly enabled and verifies
the browser stays on the requested Google Docs URL before and during keystroke
dispatch. If Google rejects automated browser sign-in, log in interactively in a
visible browser or use desktop replay into your normal browser window.

Desktop editor such as Word or Notepad:

```sh
python -m pip install -e ".[desktop]"
typepyyy --text "Hello world." --seed 42 -o record.json --force --emit desktop
```

Desktop replay gives you five seconds to focus the editor; **Esc** stops it.
The GUI also provides **Stop replay**, which stops typing while preserving the
generated record to save.

See [editor replay](docs/replay.md) for browser login, timing controls, Shift
kinematics, and troubleshooting. Automated tests verify event contracts; editor
features such as autocorrect, smart quotes, and automatic lists can change live
results.

## Reference and development

- [Record format](docs/record-format.md): schema, timing fields, `error_kinds`, and 43 statistics keys.
- [Model](docs/model.md): 5 skill tiers, biomechanical timing, 16-kind rich errors, and benchmarking.
- [Editor replay](docs/replay.md): text replay diagnostics, Google Docs/desktop replay, and troubleshooting.
- [Live-test results](docs/live-testing.md): verified editor runs, runtime guards, and frozen self-test checks.
- [Windows EXE build](docs/windows-build.md): compiling, verifying, and running `Typepyyy.exe`.
- [Development and testing](docs/development.md): code map, test suite, benchmark, and editor smoke test.
