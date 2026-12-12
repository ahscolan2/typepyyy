# Record format

The JSON format is intended for analysis and replay. Output conforms strictly to
RFC-8259 JSON (no `NaN` or `Infinity`). Times are in milliseconds, relative to
the start of the generated record, quantized to three decimal places so
serialized keystroke timings and summary statistics remain strictly consistent.

## Top-level fields

| Field | Type | Meaning |
| --- | --- | --- |
| `generated_by` | `string` | `"Typepyyy-Research"` |
| `purpose` | `string` | `"detection_training"` |
| `synthetic_research_data` | `bool` | Always `true` in CLI and GUI output |
| `schema_version` | `int` | `2` |
| `metadata` | `object` | Resolved generation options (`profile` among the 5 tiers, `seed`, rates, dynamics), input character and word counts |
| `statistics` | `object` | 43 flat `int`/`float` summary metrics covering durations, speed, timing quantiles, rollover, edits, pauses, and bursts |
| `error_kinds` | `object` | Map of injected error kind name to event count (`dict[str, int]`); empty `{}` when no typos occurred *(additive in v2)* |
| `macro_script` | `array` | Ordered typing, deletion, pause, and session-gap operations |
| `keystrokes` | `array` | Characters and Backspaces on an absolute clock |
| `intervals` | `array` | Explicit pauses and session gaps on the same clock |
| `target_text` | `string` | Original input text |

**Backwards compatibility (`schema_version: 2`):** Top-level `error_kinds` and
the 25 expanded `statistics` keys are strictly additive. Existing consumers
reading the original v2 top-level fields and 18 core `statistics` keys continue
to work unchanged, and `typepyyy.diagnostics` / `typepyyy.replay` handle legacy
v2 records that omit `error_kinds`, `intervals`, or newer `statistics` keys.

`typepyyy.main.generate_full_output()` adds the synthetic watermark fields to
the record returned by `typepyyy.pipeline.generate()`. Use the former when
generating records through Python.

When keyboard polling is enabled, `metadata.polling_hz` records the simulated
report frequency. Zero disables this simulation and omits the optional field.
Reproduction requires the same generator revision, runtime and options.

In essay mode, `metadata.composition` is `"essay"`. Its absence means
`standard`. A pause with role `review` counts toward thinking pauses.
Draft words use the ordinary `text` role, followed by `revision_delete`
and `revision_retype` when the writer decides to change them.

## Error kinds

`error_kinds` records how many typo *events* of each kind were injected by the
macro scripter during generation. In default `neighbor` mode only `"neighbor"`
appears. In rich mode, keys come from the 16-kind taxonomy.
`neighbor`, `omission`, `insertion`, `exchange`, `stutter`, `hand_mirror`,
`anticipation`, `perseveration`, `shift_miss`, `shift_sticky`, `lexical_slip`,
`space_swap`, `space_omit`, `punct_neighbor`, `digit_neighbor`, and `doubling_shift`.

An entry in `error_kinds` counts error *events*, which can differ from
`statistics.typo_keystrokes` (e.g., an `exchange` or `lexical_slip` counts as
one event in `error_kinds` but multiple `typo` keystrokes).

## Operations and keystrokes

Each `macro_script` entry has `op` and `role`, plus one payload:

| `op` | Payload |
| --- | --- |
| `TYPE` | `char`: one Python character |
| `DELETE` | `count`: number of characters to remove from the end |
| `PAUSE` | `duration_ms` |
| `SESSION_GAP` | `duration_ms` |

Each `keystrokes` entry contains:

| Field | Meaning |
| --- | --- |
| `index` | Zero-based position in the keystroke list |
| `kind` | `key` or `backspace` |
| `char` | One character for a key; `null` for Backspace |
| `keydown_ms`, `keyup_ms` | Absolute press and release times |
| `dwell_ms` | Time held down: `keyup_ms - keydown_ms` |
| `iki_ms` | Time since the previous keydown, including deliberate pauses |
| `motor_iki_ms` | Motor component of that interval, excluding deliberate pauses |
| `flight_ms` | Current keydown minus previous keyup; negative means overlap |
| `role` | `text`, `typo`, `correction`, `revision_delete`, or `revision_retype` |

The first keystroke has no predecessor: its `iki_ms`, `motor_iki_ms`, and
`flight_ms` are zero. The first key after a session gap also has zero
`motor_iki_ms`; its full `iki_ms` still includes the break. Overlapping
opposite-hand holds are expected, so process keydown and keyup events in
timestamp order for live replay. Neither the same physical key nor the same
physical finger overlaps itself.

An `intervals` entry has `kind` (`pause` or `session_gap`), `start_ms`,
`duration_ms`, and `role`. Pauses and gaps also affect the keystroke timestamps;
do not add their durations a second time when replaying that clock.
Use the explicit intervals for pause lengths. Key release and finger
clearance constraints can also affect the time between keydowns.

## Statistics

`statistics` contains **43 flat `int`/`float` keys** (18 original v2 keys plus
25 additive keys). No nested objects or arrays appear inside `statistics`.

### Time and speed (5 keys)

| Key | Type | Added | Meaning |
| --- | --- | --- | --- |
| `total_time_ms` | `float` | v2 | Total wall-clock span of the record including session gaps |
| `active_time_ms` | `float` | v2 | `total_time_ms - session_gap_ms` (includes thinking pauses, corrections, and revisions) |
| `session_gap_ms` | `float` | v2 | Sum of `session_gap` interval durations |
| `wpm_active` | `float` | v2 | `(len(target_text) / 5) / (active_time_ms / 60_000)` |
| `wpm_wall_clock` | `float` | v2 | `(len(target_text) / 5) / (total_time_ms / 60_000)` |

### Counts and edits (12 keys)

| Key | Type | Added | Meaning |
| --- | --- | --- | --- |
| `keystrokes` | `int` | v2 | Total keystroke events (`character_keystrokes + backspaces`) |
| `character_keystrokes` | `int` | v2 | Count of `kind == "key"` events |
| `backspaces` | `int` | v2 | Count of `kind == "backspace"` events |
| `pauses` | `int` | v2 | Count of `kind == "pause"` intervals (excludes session gaps) |
| `session_gaps` | `int` | v2 | Count of `kind == "session_gap"` intervals |
| `typo_keystrokes` | `int` | v2 | Count of keystrokes with `role == "typo"` |
| `revision_deleted_chars` | `int` | v2 | Total characters removed by `DELETE` ops with `role == "revision_delete"` |
| `deletion_ratio` | `float` | v2 | `backspaces / character_keystrokes` (rounded to 4 decimals) |
| `correction_backspaces` | `int` | additive | Count of Backspace keystrokes with `role == "correction"` |
| `backspace_bursts` | `int` | additive | Number of contiguous runs of Backspace keystrokes |
| `mean_backspace_burst_len` | `float` | additive | Mean length of contiguous Backspace runs (0.0 if none) |
| `max_backspace_burst_len` | `int` | additive | Length of the longest contiguous Backspace run (0 if none) |

### Inter-key, dwell, and rollover timing (15 keys)

| Key | Type | Added | Meaning |
| --- | --- | --- | --- |
| `mean_iki_ms` | `float` | v2 | Mean positive `iki_ms` over keystrokes after index 0 |
| `mean_motor_iki_ms` | `float` | v2 | Mean positive `motor_iki_ms` (excludes index 0 and post-session-gap resumes) |
| `mean_dwell_ms` | `float` | v2 | Mean `dwell_ms` over character keystrokes (falls back to all events only if no character keystrokes exist) |
| `lag1_autocorrelation` | `float` | v2 | Pooled within-session lag-1 autocorrelation of `log(motor_iki_ms)` over consecutive character-to-character transitions |
| `rollover_keystrokes` | `int` | v2 | Count of strictly negative quantized `flight_ms` values |
| `rollover_rate` | `float` | additive | `rollover_keystrokes / (keystrokes - 1)` when `keystrokes >= 2`, else `0.0` |
| `median_iki_ms` | `float` | additive | Median (50th percentile) of positive `iki_ms` values |
| `p90_iki_ms` | `float` | additive | 90th percentile of positive `iki_ms` values |
| `p95_iki_ms` | `float` | additive | 95th percentile of positive `iki_ms` values |
| `std_iki_ms` | `float` | additive | Population standard deviation of positive `iki_ms` values |
| `median_motor_iki_ms` | `float` | additive | Median of positive `motor_iki_ms` values |
| `p90_motor_iki_ms` | `float` | additive | 90th percentile of positive `motor_iki_ms` values |
| `p95_motor_iki_ms` | `float` | additive | 95th percentile of positive `motor_iki_ms` values |
| `median_dwell_ms` | `float` | additive | Median of character-keystroke `dwell_ms` values |
| `std_dwell_ms` | `float` | additive | Population standard deviation of character-keystroke `dwell_ms` values |

Dwell summaries (`mean_dwell_ms`, `median_dwell_ms`, `std_dwell_ms`) exclude
Backspaces whenever character keystrokes are present so OS auto-repeat
Backspace ticks do not distort human finger key-hold statistics. Likewise,
`lag1_autocorrelation` splits segments at session gaps and Backspace bursts so
hardware repeat cadence and independent sessions do not bias the prose rhythm
estimate.

### Pause breakdown (9 keys, all additive)

All pause statistics are computed strictly over `kind == "pause"` intervals and
exclude `session_gap` intervals.

| Key | Type | Meaning |
| --- | --- | --- |
| `total_pause_ms` | `float` | Sum of all pause durations |
| `mean_pause_ms` | `float` | Mean pause duration (0.0 if no pauses) |
| `median_pause_ms` | `float` | Median pause duration |
| `p90_pause_ms` | `float` | 90th percentile pause duration |
| `thinking_pauses` | `int` | Count of pauses with `role == "text"` |
| `typo_pauses` | `int` | Count of pauses with `role` in `{"typo", "correction"}` |
| `revision_pauses` | `int` | Count of pauses with `role` in `{"revision_delete", "revision_retype"}` |
| `long_pauses_2s` | `int` | Count of pauses with `duration_ms >= 2000.0` |
| `pause_time_ratio` | `float` | `min(1.0, total_pause_ms / active_time_ms)` rounded to 4 decimals |

### Fluency bursts (2 keys, all additive)

| Key | Type | Meaning |
| --- | --- | --- |
| `burst_count` | `int` | Contiguous character-production bursts terminated by a Backspace, an IKI `>= 2000 ms`, or a session gap |
| `mean_burst_chars` | `float` | Mean character count per fluency burst (0.0 if none) |

`metadata.input_words` uses whitespace-separated words, so it is not the word
count used by the WPM formula (`len(target_text) / 5`). Pass `--stats` on the
CLI (or inspect the GUI **Summary** tab) for a formatted multi-line diagnostics
report computed by [diagnostics.py](../src/typepyyy/diagnostics.py).

## Check a record

Generation checks both the macro script and keystroke stream against the target.
To independently reconstruct saved JSON:

```python
import json

with open("record.json", encoding="utf-8") as source:
    record = json.load(source)

buffer = []
for key in record["keystrokes"]:
    if key["kind"] == "backspace":
        if buffer:
            buffer.pop()
    else:
        buffer.append(key["char"])
assert "".join(buffer) == record["target_text"]
```

This verifies a plain-text buffer. It does not verify what a live editor saved.
Schema version describes record structure; archive the generator revision and
dependency versions alongside datasets when exact regeneration matters.
