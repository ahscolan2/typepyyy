# Live editor checks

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

## Packaged Windows app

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
`expert`), all **9 built-in GUI setups**, and a Playwright Node driver round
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
  visible saved indicator or a fresh `2xx` `/document/.../save` response,
  raising an error if saving is not confirmed.

Automated browser login was rejected by Google in the tested environment. The
verified route uses desktop replay into a normal browser window. The direct
browser backend and Microsoft Word have not been verified live.
