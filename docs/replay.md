# Editor replay

`--emit` generates a record, writes the selected output, then sends the record's
editing actions to an editor. `--format replay` and `--format replay-full` only
render a plain-text explanation; they do not type anything. The CLI generates
from `--text` on each run rather than accepting a saved JSON record as input
(in the GUI, **Replay record** lets you replay an already-generated record
without regenerating it).

Use a blank document for the first test. Google Docs replay jumps to the end
of the document (`Control+End` / `Meta+ArrowDown`) and appends; desktop replay
types at the current focused cursor. Replay uses Backspace for corrections and
revisions. Existing selections, automatic lists, smart quotes, autocorrect, and
input methods can change the result.

In **Essay drafting**, a `(review)` pause can leave a temporary draft in the
editor for several seconds. Stopping during that pause keeps the draft as
typed. Replay starts from the beginning, so check or clear the partial text
before running it again.

Both live emitters pre-validate the keystroke sequence before opening a browser
or touching the keyboard. If typos or revisions delete within a multi-codepoint
Unicode grapheme cluster (combining accents, emoji skin-tone modifiers, ZWJ/ZWNJ
sequences, Indic conjuncts, Hangul jamo, or regional indicator flags), replay
rejects the run because editors delete entire grapheme clusters on Backspace.
Unsupported control, separator, and BiDi format characters (other than LF and
Tab) are likewise rejected. Desktop replay (`--emit desktop`) also rejects
non-BMP / astral Unicode characters (`ord(char) > 0xFFFF`, such as emoji)
because `pynput` / Win32 `KEYEVENTF_UNICODE` cannot reliably synthesize
single-event astral code points; use Google Docs replay (`--emit docs`) or
remove astral characters. Disable typos and revisions or supply precomposed
text if hit by grapheme deletion limits.

## Text replay (`--format replay` and `replay-full`)

[replay.py](../src/typepyyy/replay.py) renders a human-readable account of any
generated record without launching an editor:

- **Diagnostics header:** Computed by `replay.compute_diagnostics(record)`
  (compatible with both current and legacy records), summarizing `kinematics`
  (dwell mean/median, motor IKI mean/median, lag-1 `r`), `rollover` (count,
  percentage, mean overlap ms), `pauses` (total count, `thinking`/`typo`/
  `revision` breakdown, `>=2s` count, total pause duration, and percentage of
  active time), and `bursts` (fluency burst count, mean/max chars, and
  backspace burst count).
- **Pause role labels:** Non-text pauses are annotated inline with their role
  — `pause ... (typo)` for `typo`/`correction` pauses and
  `pause ... (revision)` for `revision`/`revision_delete`/`revision_retype`
  pauses — while ordinary thinking pauses keep plain `pause ...`.
- **Inline per-keystroke timings (`show_timings`):** In Python, calling
  `replay.render(record, full=True, show_timings=True)` appends
  `[dwell Xms, iki Yms]` and `[rollover -Zms]` tags to single-keystroke rows
  in full mode.
- **Terminal sanitization:** By default (`sanitize_final=True`), ANSI escape
  sequences, control characters, and BiDi overrides in the metadata header and
  trailing `Final text` block are neutralized into visible Unicode control
  pictures.

## Google Docs

Install the browser backend from the repository:

```sh
python -m pip install -e ".[docs]"
python -m playwright install chromium
```

Create a blank Google Doc that you can edit, then pass its ID or full URL:

```sh
typepyyy --text "Hello world. This is a replay test." --seed 42 -o record.json --emit docs --doc-id YOUR_DOCUMENT_ID
```

The browser launches with the Chromium sandbox explicitly enabled
(`chromium_sandbox=True`) and verifies the page remains on the requested
`https://docs.google.com/document/...` URL before and during keystroke replay
(returning `"reason": "url_changed"` if the tab navigates away). Multi-account
URLs (`/document/u/<n>/d/<id>/edit`), Google Workspace domain-scoped URLs
(`/a/<domain>/document/d/<id>/edit`), optional trailing `/` (`/edit/`), and
leading/trailing clipboard whitespace are accepted; read-only published-to-web
URLs (`/document/d/e/...`) and non-edit paths such as `/preview`, `/export`,
`/copy`, `/view` and `/pub` are rejected.

The window opens visibly by default so you can sign in when prompted. The
default wait for the editor is five minutes; increase it with
`--editor-timeout-s 600` if needed. Both the CLI and GUI store the persistent
browser profile in the per-user Typepyyy data directory by default
(`%LOCALAPPDATA%\Typepyyy\browser_profile` on Windows,
`~/Library/Application Support/Typepyyy/browser_profile` on macOS,
`~/.local/share/Typepyyy/browser_profile` on Linux, with `0700` permissions on
POSIX) so login cookies are never dropped into the current working directory.

The GUI defaults to desktop replay; its Google Docs backend defaults to
installed Chrome (`--browser-channel chrome`), while the CLI defaults to
Playwright's bundled Chromium (`--browser-channel chromium`).

| Option | Use |
| --- | --- |
| `--doc-id ID_OR_URL` | Target document; requires edit access |
| `--browser-channel chromium` | Bundled Chromium (CLI default) |
| `--browser-channel chrome` | Installed Google Chrome (GUI default) |
| `--browser-channel msedge` | Installed Microsoft Edge |
| `--browser-profile PATH` | Use a separate persistent profile directory |
| `--editor-timeout-s SECONDS` | Positive time allowed for login/editor readiness |
| `--headless` | Hide the browser; use after establishing login visibly |

**CDP key dispatch and save confirmation:**

- Keystrokes are dispatched over the Chrome DevTools Protocol (`rawKeyDown` /
  `char` with `unmodifiedText` / `keyUp`), including realistic `ShiftLeft`
  (`location=1`, `nativeVirtualKeyCode=160`) and `ShiftRight` (`location=2`,
  `nativeVirtualKeyCode=161`) events from `iter_execution_timeline()`. Rollover
  `keyUp` payloads match real Chromium modifier state: trailing `keyUp` after
  early Shift release is emitted unshifted (`modifiers=0`), while `keyUp` of an
  unshifted key while Shift is already held carries `modifiers=8` and the
  shifted US-QWERTY key name. Playwright's event loop is pumped periodically
  during idle waits and after gaps so browser closes and URL drift are detected
  promptly.
- After typing finishes, Typepyyy waits 1.2 seconds (chunked in 100 ms
  cancel-responsive slices) for Google Docs' client debounce and then polls for
  up to **30 seconds** until Google Docs confirms saving: either a fresh `2xx`
  `/document/.../save` HTTP response for the target `doc_id` whose **request**
  began after the last editing keydown, including while the last keys were
  being released, or
  a positive saved indicator (`.docs-save-indicator-badge` with a positive
  `Saved` aria-label and without saving/offline/error classes, or `Saved to
  Drive` / `All changes saved` selectors) while no saving, offline,
  reconnecting, or error indicator is visible and no post-typing `/save`
  request is still in-flight. A badge already visible before typing must pass
  through a saving state to count as a new confirmation. Clearing an offline
  or error indicator alone cannot confirm a save. A later failed write
  invalidates an earlier success. Leaving the document while waiting aborts
  confirmation. The summary dictionary reports `"saved":
  true|false`; if saving is not confirmed within 30 seconds,
  `emit_to_google_docs()` raises a `RuntimeError` advising you to inspect the
  document before replaying again to avoid duplicate text.

Google may reject automated browser sign-in in some environments ("This browser
or app may not be secure"). If this occurs, try installed Chrome or Edge with the
matching `--browser-channel` flag, or switch to desktop replay into your normal
browser window. Use a dedicated profile directory, and close any existing
Typepyyy browser instance before reusing the same profile. Headless mode cannot
be used for initial interactive login.

Keep the editing surface active during replay. **Ctrl+C** in the terminal,
clicking **Stop replay** in the GUI, or closing the replay browser stops the run
and releases any held keys/Shift modifiers. When stopped early or when emission
fails, the generated record is preserved and can still be saved.

## Desktop editors

```sh
python -m pip install -e ".[desktop]"
typepyyy --text "Hello world." --seed 42 -o record.json --force --emit desktop
```

Open a blank document in Word, Notepad, or another editor. During the
five-second countdown, click its text area and release any modifier keys (and
ensure Caps Lock is off). **Esc** stops replay during the countdown or typing,
and the GUI also provides **Stop replay**. Held character and Shift keys are
always released on exit or cancellation.

Platform-specific safety guards and notes:

- **Windows:**
  - **Caps Lock warning:** Before typing starts, Typepyyy checks Caps Lock
    state (`GetKeyState(VK_CAPITAL)`) and prints a warning if Caps Lock is ON
    (since typed letters will have inverted case).
  - **Pre-start modifier-lift wait and safe abort:** Before typing starts,
    Typepyyy checks whether `Shift`, `Ctrl`, `Alt`, or `Win` is physically held
    (`GetAsyncKeyState`) and waits up to **2.0 seconds** for held modifiers to
    be released. If any modifier key is still held after 2.0 seconds, replay
    aborts cleanly (`reason`: `modifiers_held`) instead of typing into held
    shortcuts. During replay, Typepyyy also checks for Ctrl, Alt or Win
    before sending each keydown and stops if any of them is held.
  - **Focus monitoring:** Leaving focus on Typepyyy itself (including the CLI
    console window via `GetConsoleWindow()`), having no active foreground
    window, or switching to another window during typing cancels replay
    automatically (`reason`: `self_window`, `no_target_window`, or
    `focus_changed`).
- **macOS:** Focus monitoring tracks `(owner_pid, window_number)` via Quartz
  `CGWindowListCopyWindowInfo` (filtering zero-area helper windows so switching
  between two windows of the same application is detected, and avoiding stale
  `NSWorkspace` state in CLI processes without an `NSRunLoop`), falling back to
  AppKit `NSWorkspace` inside an Objective-C autorelease pool when available.
  On macOS and Windows the emitter rechecks foreground focus before every
  keydown, including Shift. It throttles idle polling to about 25 ms.
  The macOS check also recognizes the parent process of a CLI session.
  Requires macOS Accessibility / Input Monitoring permissions; Typepyyy warns
  if the `Esc` listener fails to start.
- **Linux (Wayland note):** When `WAYLAND_DISPLAY` is set, Typepyyy prints a
  warning that Wayland compositors commonly block global `Esc` cancellation and
  synthetic desktop typing via `pynput`. Use an X11/XWayland session or
  `--emit docs` if desktop typing or `Esc` cancellation is blocked. Automatic
  focus-change monitoring is not available on Linux.

Keys and Shift modifiers are recorded in cleanup tracking *before* OS press
dispatch so even `KeyboardInterrupt` never leaves keys stuck OS-wide, and the
`Esc` listener is always cleaned up in `finally`. The backend uses US-QWERTY
key mapping (`pynput` `Key.shift_l` / `Key.shift_r` for left/right Shift) and
rejects non-BMP / astral Unicode (`ord(char) > 0xFFFF`) before countdown. Test
a short sample containing your actual punctuation and language before a long
replay.

## Timing and execution kinematics

### Playback speed and silence cap

The default speed is `1.0`. `--emit-speed 2` halves the scheduled timings,
including key holds. Values between zero and one slow playback down.

`--emit-max-gap-s 5` caps silence between keys at five seconds **before**
applying the speed multiplier. At speed 2, that cap becomes 2.5 seconds in
playback. Capping gaps does not independently shorten key holds. The JSON
record keeps its original timings regardless of playback settings. Use
`--stats` (or check the GUI **Text** / **Live replay** tabs) to see the
computed replay duration for any `--emit-speed` and `--emit-max-gap-s`.

For a quick test, add `--emit-speed 3 --emit-max-gap-s 1`. Very high speeds may
overwhelm the editor or backend.

### Realistic Shift kinematics (`iter_execution_timeline`)

Both live emitters execute records through
`emit_common.iter_execution_timeline(..., realistic_shift=True)` rather than
wrapping each shifted keystroke in instantaneous 0 ms Shift press/release pairs:

- **Profile-aware right-skewed Beta lead and lag:** Shift goes down
  deterministically ahead of the first shifted character (within the profile's
  `shift_lead_range_ms`) and releases after the final shifted keyup (within
  `shift_lag_range_ms`), sampled from a right-skewed `Beta(2.0, 2.8)`
  distribution gently modulated by the shifted key's dwell relative to typical
  ~115 ms dwell (clamped inside `[lo, hi]`), and clamped strictly after any
  preceding unshifted keydown, earlier release of the same physical key (e.g.,
  `"aA"`), and previous Shift release.
- **Continuous Shift holds on acronyms:** Consecutive shifted characters (such
  as `"NASA"` or `"?!"`) with flight `<= 600 ms` share a single continuous
  Shift hold.
- **Early rollover Shift release:** When a shifted character rolls over into a
  following unshifted character (`next_down <= shifted_keyup`), Shift releases
  between the two keydowns so Shift never bleeds onto the lowercase key.
- **Consistent per-record Shift-side persona and same-pinky avoidance:** Each
  record seeds one consistent Shift persona — either Left-Shift dominant (~96%
  Left Shift) or opposite-hand alternating (~95% opposite hand), with
  alternating probability increasing by skill tier (`5%` `novice`, `12%`
  `slow`, `28%` `average`, `65%` `fast`, `88%` `expert`). Continuous shifted
  runs containing right-pinky keys (`P`, `)`, `_`, `+`, `{`, `}`, `:`, `"`,
  `?`, `|`, e.g., `"AP"`, `"A:"`, `"A?"`) prefer `ShiftLeft`, and alternating
  typists avoid holding `ShiftLeft` on left-pinky runs, preventing impossible
  same-pinky Shift chords.
- The returned `dispatched` counter counts keystroke down/up events (excluding
  Shift modifier events) so totals remain `2 * len(keystrokes)` on a full run.

### High-resolution clock and stall-slip guard (`run_timeline`)

`emit_common.run_timeline()` dispatches events against `time.perf_counter()`:

- **Hybrid sleep/spin precision:** Sleeps coarsely in interruptible slices
  (capped at 50 ms for responsive abort polling) and enters a 2 ms yield/spin
  final window (`_SPIN_THRESHOLD_S = 0.002`) so sub-millisecond timing is not
  blurred by coarse OS sleep jitter.
- **Windows 1 ms timer resolution:** On Windows, active replay requests 1 ms
  system timer granularity via `winmm.timeBeginPeriod(1)` and always releases
  it with `timeEndPeriod(1)` on exit.
- **Soft stall-slip guard (`max_slip_s = 0.04` s):** If an OS scheduling pause
  or IPC hiccup delays an event more than 40 ms past its scheduled target, the
  replay origin advances by the slip amount so subsequent keystrokes preserve
  natural spacing instead of firing in a 0 ms catch-up burst.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Output file already exists | Choose another path or add `--force` |
| Missing Playwright browser | Run `python -m playwright install chromium` in the same environment |
| Google sign-in rejected | Use installed Chrome/Edge via `--browser-channel`, or desktop replay |
| Google Docs save not confirmed within 30 s | Check the open document and network connection before replaying again to avoid duplicate text |
| Unicode cluster or control character rejected | Live replay rejects deletions inside multi-codepoint clusters and unsupported control/format characters. Remove clusters or set typo/revision rates to 0. |
| Editor never appears | Complete login, check document permissions, verify URL matches the document, and increase `--editor-timeout-s` |
| Browser profile is in use | Close the other browser using it or choose another profile directory |
| Caps Lock warning / inverted letter case | Turn Caps Lock off before desktop replay starts |
| Wayland desktop typing or `Esc` blocked (Linux) | Wayland compositors restrict `pynput`; switch to an X11/XWayland session or use `--emit docs` |
| Typed text differs | Start blank; check focus, Caps Lock, selection, autocorrect, automatic formatting, and keyboard layout |
| Editor replay fails after generation | The generated record was written to disk or kept in GUI memory first; inspect that saved record and the reported error |

See [live-test results](live-testing.md) and compare your saved document with
`target_text` when trying a new editor.
