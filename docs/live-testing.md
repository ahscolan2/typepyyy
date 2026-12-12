# Live editor checks

## Essay drafting in Chrome on 12 December 2026

The [local test](../tests/test_live_browser.py) used Quill 2.0.3 in Chrome
158.0.8127.109 with the essay preset and seed 42. The editor showed
`We walked. This is a good case.` during the review. Five Backspaces removed
`case.` before the writer typed `example. We waited.`. The scheduled review
was 4.333 seconds at 1×. Each complete run had 55 edits.

| Replay | Elapsed | Text after reopening the saved editor |
| --- | --- | --- |
| 1× complete | 21.12 s | `We walked. This is a good example. We waited.` |
| 2.5× complete | 8.45 s | `We walked. This is a good example. We waited.` |
| 1× cancelled during review | 9.94 s | `We walked. This is a good case.` |
| 2.5× cancelled during review | 4.23 s | `We walked. This is a good case.` |

No keys remained down. The editor saved to local browser storage. These
checks cover the browser dispatch path. The desktop and cloud observations
below belong to earlier builds.

## Windows desktop replay on 12 December 2026

The packaged Windows app built from `617ac8a` passed the following checks
using **Quick editor check**, **Use example text**, seed 42 and 2.5× speed.
The desktop backend typed into Notepad and a new private Google Doc in
signed-in Chrome. The separate `--emit docs` backend was outside this test.

The current example produced 86 keystrokes including three Backspaces.
A complete run in each editor took 9.2 seconds after the countdown and
dispatched 172 non-modifier events. The reopened files matched all 80
characters, including capitalization and symbols.

```text
Hello Google Docs! Testing Typepyyy [v2.4.0]: 100% real (keystrokes) + #symbols.
```

| Editor | Observed during typing | Separate Esc test and readback |
| --- | --- | --- |
| Notepad | `Hello Gop` became `Hello Go`. | Esc stopped after 36 events in 2.3 seconds. Saving and reopening in a new window preserved `Hello Google Doc`. |
| Google Docs | `Gop` became `Go` and `Td` became `T` before the intended word continued. | Esc stopped after 62 events in 4.1 seconds. The second line contained `Hello Google Docs! Testing` followed by one space. |

To repeat the cloud check, wait for **Saved to Drive**, close the document
tab, reopen the same document in a fresh tab and download both TXT and
DOCX copies. The plain text export dropped the final space on the stopped
line. The DOCX paragraph preserved it with `xml:space="preserve"`. Compare
paragraph text without trimming when checking whitespace. Inspecting this
export did not test Microsoft Word itself.

## Earlier desktop tests recorded by the project

Google Docs in a normal, logged-in Chrome window on Windows 11 accepted both
desktop replay samples below. The paragraph output was visually confirmed,
exercising real typing, mistakes, Backspace corrections, punctuation, and
pauses.

| Sample | Settings | Recorded result |
| --- | --- | --- |
| Short punctuation sample | average rhythm, seed 42, typo rate 0.06, replay speed 2.5 | 89 keystrokes, 5 backspaces, 178 dispatches; completed in 11.22 s |
| Community workshop paragraph | average rhythm, seed 23, typo rate 0.06, replay speed 2.5 | 1,023 keystrokes, 134 backspaces, 2,046 dispatches; completed in 123.02 s |

The **Confirmed Google Docs** setup preserves the paragraph settings. Its
example begins with two blank lines because the original test appended below
the short sample. Selecting a setup does not replace the user's text.

The **Slower writing** and **Writing with breaks** setups are slower live-replay
variations to tune in your editor; four additional preview-only setups
(**Novice careful draft**, **Natural essay (average, rich)**, **Fast touch
typist**, and **Expert speed typist**) exercise the 5-profile `rich` model and
can be switched to live replay in the GUI.

### Packaged Windows app

The one-file Windows executable was verified outside the source directory
through its visible GUI. Preview generation and setup selection worked;
selecting a setup preserved the existing text and loading an example required
an explicit button click.

The **Quick editor check** typed the exact punctuation sample into a scratch
Notepad document: 178 key events in 11.2 seconds. Esc stopped another run after
125 events in 8.7 seconds, leaving a partial sentence. A subsequent run
completed with the exact sample again.

The frozen `--self-test` verifies dependency imports (`numpy`, `wcwidth`,
`tkinter`, `pynput`, `playwright`), offline exact keystroke reconstruction
across all **5 typing profiles** (`novice`, `slow`, `average`, `fast`,
`expert`), all **10 built-in GUI setups**, and a Playwright Node driver round
trip without a network request or browser launch. It runs in CI on
`windows-latest` as part of every build.

## Live-replay runtime guards and platform notes

When conducting live-editor checks, note the active timing and safety behaviors
built into both emitters (see [editor replay](replay.md) for full details):

- **Realistic Shift kinematics (`iter_execution_timeline`):** Both desktop and
  Google Docs emitters schedule profile-aware `ShiftLeft`/`ShiftRight` lead and
  lag, hold Shift continuously across consecutive shifted characters (e.g.,
  acronyms with flight `<= 600 ms`), and release Shift early during
  shifted-to-unshifted rollovers to prevent Shift bleed.
- **High-resolution dispatch (`run_timeline`):** Dispatches against
  `time.perf_counter()` with a 2 ms hybrid yield/spin window, Windows 1 ms
  timer resolution (`winmm.timeBeginPeriod(1)`), and a 40 ms soft stall-slip
  guard so OS or IPC stalls do not trigger 0 ms catch-up bursts.
- **Windows desktop guards:** Warns if Caps Lock is ON, waits up to 2.0 seconds
  for physically held `Shift`/`Ctrl`/`Alt`/`Win` keys to be released before
  typing begins, and cancels automatically if focus stays on Typepyyy, no
  window is focused, or foreground focus switches away.
- **macOS desktop monitoring:** Tracks frontmost application PID via Quartz
  `CGWindowListCopyWindowInfo` (with AppKit `NSWorkspace` fallback) and warns
  if the `Esc` listener fails to start due to missing Accessibility / Input
  Monitoring permissions.
- **Linux Wayland note:** If `WAYLAND_DISPLAY` is set, desktop replay warns
  that Wayland compositors may block global `Esc` cancellation and synthetic
  typing via `pynput`; test under an X11/XWayland session or use `--emit docs`.
- **Google Docs save confirmation:** After typing finishes, `docs_emitter`
  waits for Google Docs' 1.2 s debounce and polls up to 30 seconds for a
  newly observed saved state or a fresh `2xx` `/document/.../save` response
  for the requested document,
  raising an error if saving is not confirmed.

Automated browser login was rejected by Google in the tested environment. The
verified route uses desktop replay into a normal browser window. The Google
Docs browser integration and Microsoft Word were outside the local Quill test.

## Reproducible local browser test

The opt-in test uses installed Chrome, a fresh profile, Playwright's Chromium
sandbox and Quill 2.0.3. It serves the editor from local files, blocks other
page requests and saves the Quill document in the test context's local storage.
No Google account or operating-system keystrokes are involved.

With the virtual environment active, run these PowerShell commands from the
repository. The temporary directory keeps npm dependencies out of the source.

```powershell
python -m pip install -e ".[dev,docs]"
$quill = Join-Path ([System.IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
npm.cmd install --prefix $quill --ignore-scripts --no-audit --no-fund quill@2.0.3
$env:TYPEPYYY_QUILL_DIST = Join-Path $quill 'node_modules/quill/dist'
python -m pytest -q -s tests/test_live_browser.py
```

On Windows with Chrome 158.0.8127.109 the rich sample at seed 3 and typo rate
0.13 took about 15.5 seconds at 1x and 6.2 seconds at 2.5x. The test compared
all 32 edits, including five Backspaces, and the reopened text in both runs.

```text
NASA! A café.
Book 42?
```

The first correction went from `NZS` back to `N` and then to `NASA`.
A separate cancellation during an uppercase chord left only `N` with no keys
held. After reload the next replay appended `ext.`, and the saved document
reopened as `Next.`. These results cover the browser dispatch path in
`replay_in_page`. They do not verify Google sign-in or cloud persistence.
