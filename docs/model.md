# Model and parameters

Typepyyy models a possible sequence of editing actions and motor timings for
supplied text. It does not infer how that text was actually written. Matching a
few timing statistics does not establish that a record represents a particular
writer or population.

The [macro scripter](../src/typepyyy/macro_scripter.py) and
[error models](../src/typepyyy/error_models.py) choose high-level editing
actions, the [timing engine](../src/typepyyy/timing_engine.py) assigns motor
intervals and key holds, and the [pipeline](../src/typepyyy/pipeline.py) joins
them onto a single monotonic clock while verifying exact text reconstruction.

## Generation options

| CLI option | Default | Effect and accepted range |
| --- | --- | --- |
| `--profile` | `average` | Typing skill tier: `novice`, `slow`, `average`, `fast`, or `expert` (see below) |
| `--preset` | none | Load generator defaults from one of the 9 built-in setups (`--list-presets`); explicit CLI flags override |
| `--typo-rate` | `0.03` | Error probability at eligible positions; 0–1 |
| `--typo-model` | `neighbor` | `neighbor` for adjacent-key slips, or `rich` for the 11-kind cognitive/motor repertoire |
| `--r-burst-probability` | `0.20` | Chance a burst ends in a revision burst; 0–1 |
| `--structural-revision-rate` | `0.08` | Chance of sentence-level delete-and-retype at a completed sentence; 0–1 |
| `--session-chars` | automatic | Positive integer character budget per writing session |
| `--target-autocorrelation` | `0.35` | Target lag-1 autocorrelation of log motor intervals; `0 <= value < 0.9` |
| `--fatigue-rate` | `0.03` | Fractional motor interval increase per 10 minutes of active motor time; 0–10 |
| `--warmup-strength` | `0.10` | Initial fractional slowness decaying over the first ~minute; `0 <= value < 1` |
| `--familiarity-boost` | `0.08` | Asymptotic speedup for previously typed digraphs; `0 <= value < 1` |

Set any error, revision, or within-document parameter to zero to disable that
mechanism. Set both revision probabilities to zero to disable both kinds of
revision. Achieved timing statistics are approximate and depend on text
composition and sample length.

## Skill profiles

Five empirically differentiated `TypingProfile` tiers are defined in
[timing_engine.py](../src/typepyyy/timing_engine.py). Rather than scaling every
timing uniformly by one factor, each tier sets distinct motor speed, decoupled
dwell, noise scale, rollover frequency, Shift timing, backspace-burst cadence,
reach sensitivity, fluent burst length, and delayed-detection spillover:

- **Decoupled dwell (Dhakal et al., CHI 2018):** Key-hold duration changes
  modestly from novice to expert (128 ms → 96 ms, ~1.3x) even while motor speed
  spans nearly 4x (~26 → ~100 WPM). All tiers share a 40 ms physical dwell
  floor.
- **Biomechanical differentiation:** Faster touch typists show tighter motor
  noise (`sigma_e`), stronger hand-alternation and bigram speedups, smaller row
  reach and Shift penalties, higher cross-hand rollover probability, shorter
  same-finger flight clearance, faster rhythmic backspace bursts, longer fluent
  P-bursts, and more frequent delayed-detection spillover.

| Parameter | `novice` | `slow` | `average` | `fast` | `expert` |
| --- | --- | --- | --- | --- | --- |
| Target WPM (keystroke clock) | ~26 | ~35 | ~52 | ~74 | ~100 |
| `iki_multiplier` | 2.00 | 1.50 | 1.00 | 0.70 | 0.52 |
| Dwell mean ± SD (ms, floor 40) | 128 ± 28 | 122 ± 23 | 116 ± 20 | 106 ± 17 | 96 ± 15 |
| Motor noise `sigma_e` (Gumbel) | 0.30 | 0.26 | 0.22 | 0.19 | 0.16 |
| Rollover prob / overlap (ms) | 5% (5–18) | 15% (5–24) | 30% (5–30) | 50% (8–42) | 66% (12–56) |
| Bigram boost scale | 0.40 | 0.70 | 1.00 | 1.15 | 1.25 |
| Hand-alternation factor | 1.06 | 1.00 | 0.98 | 0.94 | 0.90 |
| Row-reach scale | 1.50 | 1.25 | 1.00 | 0.85 | 0.70 |
| Shift acquisition penalty | 1.34x | 1.25x | 1.18x | 1.12x | 1.08x |
| Shift lead / lag range (ms) | 85–180 / 45–110 | 55–125 / 30–75 | 35–85 / 18–52 | 25–62 / 14–40 | 18–46 / 10–32 |
| Backspace burst factor | 0.55 | 0.42 | 0.34 | 0.29 | 0.26 |
| Min same-finger flight (ms) | 55 | 40 | 28 | 20 | 15 |
| P-burst words (`rich` mode) | 4–7 | 6–10 | 8–13 | 10–16 | 12–19 |
| Delayed spillover prob (`rich`) | 0.22 | 0.30 | 0.40 | 0.50 | 0.58 |

## Actions and errors

### Bursts and revisions

In default `neighbor` mode, fluent P-bursts are sampled at 8–13 words and
revision R-bursts at 3–7 words. In `rich` mode, P-bursts scale with
`profile.p_burst_range` (4–7 words for `novice` up to 12–19 words for
`expert`), and R-bursts use shorter ranges for slower profiles (2–4 words for
`novice`, 2–5 for `slow`, 3–7 for `average`/`fast`/`expert`).

- **Standard R-bursts:** Delete 40–100% of the burst's completed text after a
  400–1,500 ms revision pause, pause again, and retype it verbatim. In `rich`
  mode, deletion spans **snap to the nearest grapheme-safe word boundary** so
  writers erase whole words rather than cutting mid-word.
- **False starts (`rich` mode):** On 35% of `rich`-mode R-bursts, the writer
  instead types a short abandoned phrasing before the upcoming word (e.g.,
  `"However "`, `"actually "`, sometimes truncated mid-word), pauses, deletes
  it completely, pauses, and continues with the target text.
- **Structural revisions:** At completed sentences (probability
  `--structural-revision-rate`, default 0.08), the writer deletes and retypes
  the sentence within the current session, with a 30% chance of reaching back
  across a paragraph break into the preceding sentence. Common abbreviations
  (such as `Mr.`, `Dr.`, `e.g.`, `i.e.`, `U.S.`, `Ph.D.`) and dotted
  initialisms do not trigger false sentence boundaries; closing quotes and
  brackets after terminators are skipped when classifying boundaries.

### Error models (`neighbor` vs `rich`)

`neighbor` (the default) introduces adjacent-key substitutions (preserving
shifted uppercase neighbors such as `:` for shifted `P`/`L`), followed by a
uniform `300–800 ms` reaction pause, a single Backspace, and immediate
retyping.

`--typo-model rich` enables an extended, grapheme-safe taxonomy of **11 error
kinds** defined across [error_models.py](../src/typepyyy/error_models.py) and
[macro_scripter.py](../src/typepyyy/macro_scripter.py), weighted by skill tier:

| Error kind | Mechanism |
| --- | --- |
| `neighbor` | Adjacent QWERTY key substitution (preserving shifted uppercase neighbors) |
| `omission` | Skipped letter, caught on the following letter |
| `insertion` | Fat-finger adjacent key struck alongside the intended character |
| `exchange` | Adjacent-letter transposition with realistic case matching |
| `stutter` | Key-bounce duplicate across the extended 22-letter set (`etaoinshrdlcumwfgypbvk`); instant stutters with no spillover delete only the single duplicate keystroke |
| `hand_mirror` | Homologous opposite-hand QWERTY key slip (`q`↔`p`, `w`↔`o`, `e`↔`i`, `r`↔`u`, `t`↔`y`, `s`↔`l`, `d`↔`k`, `f`↔`j`, `g`↔`h`, `v`↔`m`, `b`↔`n`) |
| `anticipation` | Within-word letter pulled from 2–3 positions ahead (case-matched) |
| `perseveration` | Within-word letter repeated from 1–2 positions behind (case-matched) |
| `shift_miss` | Dropped Shift on an uppercase letter (typing lowercase instead) |
| `shift_sticky` | Shift held too long onto a lowercase letter immediately following an uppercase letter |
| `lexical_slip` | Self-corrected homophone/word confusion from 30 English confusion sets (e.g., `their`/`there`/`they're`, `your`/`you're`, `its`/`it's`, `then`/`than`, `affect`/`effect`), matching capitalization and straight/typographic apostrophes |

Additional `rich`-mode cognitive and behavioral mechanisms:

- **Skill-weighted error mix:** Novices skew toward `neighbor`, `omission`, and
  `shift_miss`; fast and expert typists skew toward `exchange`, `shift_sticky`,
  `hand_mirror`, and `insertion`.
- **Delayed detection spillover:** With probability `profile.spillover_prob`
  (0.22 `novice` → 0.58 `expert`), the writer continues typing 1–4 grapheme-safe
  characters (weights 0.48, 0.28, 0.16, 0.08; or a trailing space after a
  `lexical_slip`) before noticing the typo, backspacing through both the error
  and spillover, and retyping them.
- **Lognormal reaction & reorientation pauses:** Reaction pauses before
  backspacing follow a right-skewed lognormal distribution with medians scaling
  from ~580 ms (`novice`) down to ~255 ms (`expert`), bounded to
  `[120 ms, 2,500 ms]`. After backspacing (except on single-delete instant
  stutters), an optional brief reorientation pause (`[35 ms, 450 ms]`) fires
  with probability 0.18 after 1 deletion or 0.38 after 2+ deletions.
- **Pre-word cognitive load:** Long/complex words (≥ 9 characters containing
  letters) can trigger a brief pre-word hesitation pause (lognormal median
  ~156 ms) when no pause just occurred.
- **Within-session error fatigue:** Typo probability inflates mildly by +4% per
  1,000 characters typed in the current session (capped at +30%) and resets on
  each `SESSION_GAP`.

The resulting typo-keystroke fraction need not equal `--typo-rate`, and
`error_kinds` counts error *events* while `typo_keystrokes` counts mistyped
characters.

### Pauses and sessions

Inside a burst, pauses occur at clause, sentence, and paragraph boundaries with
probabilities 0.2, 0.4, and 1.0 (ordinary word boundaries add no separate
pause). Windows CRLF (`\r\n`) is treated as one indivisible logical newline so
pauses and session gaps never split `\r` from `\n`. Burst endings without a
revision or boundary pause also insert a sentence-scale pause. Pause durations
are lognormal with medians of approximately 90 ms (word), 181 ms (clause),
493 ms (sentence), and 1,097 ms (paragraph).

Automatic sessions use a character budget drawn from 20–90 nominal minutes at
160 characters/minute (a character-count proxy, not wall-clock duration).
Session gaps sample 3, 5, 8, 11, or 13 minutes with weights 0.22, 0.28, 0.24,
0.16, and 0.10, plus ±15% jitter. Every sampled pause or session gap is capped
at 15 minutes (`900,000 ms`).

## Motor timing

### QWERTY geometry and biomechanical base delays

The keyboard model assigns every US-QWERTY base key to its hand, finger (with
unified left- and right-index fingers so cross-column index pairs such as `rt`
or `un` are classified as same-finger), and physical `(row, col)` coordinates
(`KEY_POSITIONS`). Starting from Salthouse's (1986) four baselines — alternate
hand (136 ms), same hand with different fingers (168 ms), same finger (218 ms),
and space (120 ms) — `_effective_base()` applies:

- **Spacebar word-onset asymmetry:** Word-to-space transitions run faster
  (`0.94x`), double spaces run slightly faster (`0.90x`), and space-to-word
  onsets run slower (`1.28x`) to capture word-initiation overhead.
- **Hand alternation & same-hand roll asymmetry:** Opposite-hand pairs scale by
  `profile.hand_alt_factor` (`1.06` novice → `0.90` expert). Same-hand
  different-finger pairs favor inward rolls toward the index finger (`0.94x`)
  over outward rolls (`1.06x`).
- **Same-key repeats vs same-finger reaches:** Same-key repeats speed up
  (`0.76x`), while distinct keys on the same finger incur row- and
  column-distance penalties (+4% to +34%+).
- **Row-reach and weak-finger penalties:** Off-home reaches scale by
  `profile.row_reach_scale`: inner index `g`/`h` (+2%), top alpha (+3%),
  bottom alpha (+6%), Enter (+10%), Tab/`[`/`]`/`\` (+12%), Backspace (+16%),
  and number row (+18%, dropping to +4% on consecutive digit runs via digit-run
  adaptation). Pinky (+7%) and ring (+3%) targets add skill-scaled finger
  weakness overhead.
- **Graded bigram and trigram speedups:** Three frequency tiers of English
  bigrams (up to 34%, 24%, and 12% speedup) plus common English trigrams (up to
  8%), all scaled by `profile.bigram_boost_scale`.
- **Shift continuity:** Acquiring Shift on the first shifted character applies
  `profile.shift_penalty` (`1.34x` novice → `1.08x` expert); continuing a held
  Shift across consecutive shifted characters drops to `1.04x`; releasing Shift
  back to an unshifted key applies `1.05x`.
- **Calibration and bounds:** The engine applies `WPM_CALIBRATION = 1.735`,
  `profile.iki_multiplier`, and a minor per-profile prose-baseline normalization
  so each tier lands near its `target_wpm` on English prose while preserving
  relative biomechanical contrasts. Single motor intervals are bounded to
  `[15 ms, 60,000 ms]`.

### Backspace bursts and OS auto-repeat

Consecutive Backspace actions do not use prose digraph timing:

- **Rhythmic tapping burst:** From the second Backspace onward (`bs_index >= 1`),
  intervals switch to `BASE_DELAY_SAME_FINGER * WPM_CALIBRATION * profile.backspace_burst_factor`
  with tighter motor variance and shorter dwells (`0.68x`).
- **Hardware key-repeat regime:** For long deletions (`run_length >= 7`),
  strokes from index 5 up to the final 1–2 characters enter a steady `41–49 ms`
  OS auto-repeat cadence with holds just above the 40 ms dwell floor, followed
  by a 1–2 stroke deceleration brake (`1.14x` / `1.32x`) at the end of the wipe.
- **Return-to-home slowing:** The first resumed character after any Backspace
  run pays a return-to-home multiplier (`1.22 + 0.10 * profile.row_reach_scale`).
- **Physical same-finger clearance:** Consecutive non-thumb presses on the same
  finger enforce `iki >= prev_dwell + profile.min_same_finger_flight_ms` (half
  that clearance for same-key vertical rebounds) so same-finger clipping in the
  pipeline never collapses a key's dwell below the 40 ms floor.

### Two-timescale AR(1) and WPM-drift compensation

Per keystroke `i`, motor intervals are sampled in log space:

```text
log(iki_i) = log(effective_base_i) + (a_i - 0.5 * var_a) + (e_i - mu_e)
a_i = a_fast_i + a_slow_i
```

- **Two-timescale latent tempo (`a_i`):** Combines a fast keystroke-momentum
  AR(1) component (`phi_fast = 0.70 * phi`) and a slow arousal/flow-wave AR(1)
  component (`phi_slow = 1 - 0.75 * (1 - phi)`), weighted so exact lag-1
  persistence equals `phi` (default `AR1_PHI = 0.90`) while sustaining natural
  slower decay across lags 2 and 5.
- **Right-skewed motor noise (`e_i`):** Centered Gumbel noise with scale
  `profile.sigma_e` (Migdal & Rosenberger 2019).
- **WPM-drift compensation:** Subtracting `0.5 * var_a` (for the Gaussian
  latent state) and `mu_e = lgamma(1 - sigma_e) - sigma_e * euler_gamma` (for
  the Gumbel noise) keeps `E[iki_i]` invariant to `--target-autocorrelation`
  and `sigma_e` so raising autocorrelation does not inflate or deflate WPM.
- **Sequence calibration:** `TimingEngine.calibrate()` runs in O(1) memory over
  the typed character stream (when ≥ 30 characters) so multi-character
  backspace bursts do not bias prose autocorrelation calibration.

### Shifted-Gamma dwell, weak AR(1), and rollover

Key holds are sampled from a **shifted Gamma distribution** above
`dwell_floor_ms` (40 ms), shape/scale matched to each profile's
`(dwell_mean_ms, dwell_std_ms)` and capped at
`dwell_mean_ms + 4.2 * dwell_std_ms`. Excess dwell above the floor is modulated
by:

- **Key-class biomechanics:** Home-row center (`0.96x`), top/bottom alpha
  (`1.02x`), initial Backspace (`1.06x`, burst Backspace `0.68x`), Space
  (`1.07x`), pinky keys (`1.08x`), number/shifted symbol keys (`1.10x`), and
  Enter (`1.15x`).
- **Weak dwell AR(1) and mild pace coupling:** A stationary dwell AR(1) state
  (`phi = 0.55`, `sigma = 0.11`) plus `0.30 * clamp(a_i, -0.8, 0.8)` with
  variance-drift compensation, creating a realistic mild positive dwell–IKI
  correlation without forcing dwell to collapse at high WPM.
- **Cross-hand rollover:** When `0 < iki - prev_dwell <= 40 ms` across
  opposite-hand or thumb transitions, rollover fires with probability
  `profile.rollover_prob`, extending the previous key's hold by
  `profile.rollover_overlap_range`. Both same-key and same-finger overlaps are
  clipped in the pipeline so one finger never holds two keys simultaneously.

### Within-document dynamics

Warmup decays exponentially with a 25-second time constant (`WARMUP_TAU_MS`).
Fatigue grows linearly with motor time (within-document multiplier capped at
100x). Both reset after a session gap, while physical digraph, Shift, and
backspace-burst context reset after pauses and session gaps. Digraph
familiarity persists across sessions within the same document, approaching
`familiarity_boost` smoothly via `familiarity_boost * (1 - 0.5**count)`.

These constants describe this implementation. They are modeling and calibration
choices, not guarantees of human realism or independently validated population
estimates.

## Measure current behavior

Run the 5-profile statistical realism and autocorrelation benchmark via the
installed module (or `python benchmark.py` from a repository checkout):

```sh
python -m typepyyy.benchmark
```

Useful options:

| Option | Default | Effect |
| --- | --- | --- |
| `--seeds N` | `40` | Number of seeds per profile (tracking uses `min(seeds, max(seeds // 4, 4))`, i.e., 10 per cell at default 40) |
| `--repeat N` | `3` | Number of times to repeat the prose corpus |
| `--typo-model {neighbor,rich}` | `neighbor` | Benchmark either `neighbor` or `rich` error dynamics |
| `--skip-tracking` | off | Skip the autocorrelation tracking matrix |
| `--json` | off | Emit strict RFC-8259 JSON instead of formatted tables |

The benchmark reports:

1. **Per-profile kinematics (all 5 skill tiers):** Keystroke WPM, active WPM,
   dwell mean/SD/skewness, and motor IKI mean/median/P90/skewness/CV.
2. **Temporal and behavioral realism:** Multi-lag autocorrelation (lag-1, lag-2,
   lag-5), dwell–IKI correlation, rollover rate, deletion ratio, 5 ms floor-bin
   density, and session IKI CV/skewness/kurtosis.
3. **Realism diagnostics (PASS/WARN):** Monotone keystroke WPM and rollover
   across the 5 profiles, dwell invariance vs WPM scaling, average session IKI
   shape, monotone ACF decay, floor-bin density `< 2%`, and `0%` same-finger
   rollover.
4. **Autocorrelation tracking:** Emitted lag-1 autocorrelation across five text
   corpora (`English prose`, `Same-finger heavy`, `Alternation heavy`,
   `Punctuation/caps heavy`, `Digits/code heavy`) at targets `0.35`, `0.50`,
   and `0.65`.

Bracketed ranges are observed minima and maxima across seeds, not confidence
intervals. For a quick check or JSON export:

```sh
python -m typepyyy.benchmark --seeds 4 --repeat 1 --skip-tracking
python -m typepyyy.benchmark --seeds 10 --typo-model rich --json
```
