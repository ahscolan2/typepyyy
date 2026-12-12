"""Tkinter interface for generating records and replaying them in editors.

Uses the same generator as the CLI. Workers run as plain functions without any
references to Tk widgets and report through a queue; only the main thread
touches widgets. Launch with ``typepyyy-gui`` or ``python gui.py``.
"""

import argparse
import contextlib
from datetime import datetime, timezone
import gc
import importlib.util  # noqa: F401 - re-exported for test monkeypatching
from pathlib import Path
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import traceback
from typing import Any, Optional

import numpy.random  # noqa: F401 - preload on main thread before worker starts

from typepyyy import diagnostics
from typepyyy import docs_emitter as docs_emitter
from typepyyy import macro_scripter as ms  # noqa: F401 - re-exported
from typepyyy import timing_engine as te  # noqa: F401 - re-exported
from typepyyy.gui_state import (
    CLOSE_TIMEOUT_S as CLOSE_TIMEOUT_S,
    DEFAULT_FORMAT as DEFAULT_FORMAT,
    DEFAULT_GUI_BROWSER_CHANNEL as DEFAULT_GUI_BROWSER_CHANNEL,
    DEFAULT_TEXT as DEFAULT_TEXT,
    EMIT_EXTRAS as EMIT_EXTRAS,
    EMIT_TARGETS as EMIT_TARGETS,
    FORMAT_EXTENSIONS as FORMAT_EXTENSIONS,
    GENERATOR_FIELDS as GENERATOR_FIELDS,
    LARGE_FILE_CONFIRM_CHARS as LARGE_FILE_CONFIRM_CHARS,
    MAX_LOG_LINES as MAX_LOG_LINES,
    MAX_PREVIEW_CHARS as MAX_PREVIEW_CHARS,
    MONO as MONO,
    OUTPUT_FORMATS as OUTPUT_FORMATS,
    POLL_MS as POLL_MS,
    PROFILE_DEFAULT as PROFILE_DEFAULT,
    PROFILES as PROFILES,
    WINDOW_TITLE as WINDOW_TITLE,
    Field as Field,
    ParameterValidationError as ParameterValidationError,
    _autocorrelation as _autocorrelation,
    _below_1 as _below_1,
    _default_browser_profile as _default_browser_profile,
    _fatigue_range as _fatigue_range,
    _format_preview_text as _format_preview_text,
    _integer as _integer,
    _non_negative as _non_negative,
    _number as _number,
    _positive as _positive,
    _probability as _probability,
    _typo_model as _typo_model,
    _typo_model_name as _typo_model_name,
    collect_emit_options as collect_emit_options,
    collect_parameters as collect_parameters,
    compute_window_geometry as compute_window_geometry,
    default_emit_options as default_emit_options,
    default_mono_font as default_mono_font,
    emit_support as emit_support,
    estimate_duration_for_gui as estimate_duration_for_gui,
    format_char_count_status,
    format_emit_hint,
    format_profile_hint,
    record_matches_inputs as record_matches_inputs,
    render_output as render_output,
    safe_emit_timing_options,
)
from typepyyy.main import (
    MAX_INPUT_BYTES as MAX_INPUT_BYTES,
    emit_record as emit_record,
    generate_full_output as generate_full_output,
    load_text as load_text,
    render_record as render_record,
    summary_line as summary_line,
    write_output as write_output,
)
from typepyyy.presets import (
    PARAGRAPH as PARAGRAPH,
    default_parameter_strings as default_parameter_strings,
    get_default_browser_profile_dir as get_default_browser_profile_dir,
    get_default_output_dir as get_default_output_dir,
    get_preset as get_preset,
    list_presets as list_presets,
)
from typepyyy.timing_engine import (
    AR1_PHI as AR1_PHI,
    DEFAULT_TARGET_AUTOCORRELATION as DEFAULT_TARGET_AUTOCORRELATION,
    MAX_FATIGUE_RATE as MAX_FATIGUE_RATE,
)


# -- worker ------------------------------------------------------------------


def _run_worker(
    results: "queue.Queue[tuple]",
    stop_requested: threading.Event,
    text: str,
    kwargs: dict[str, Any],
    emit_ns: Optional[argparse.Namespace],
    preview_fmt: str,
    run_id: int = 0,
    existing_record: Optional[dict[str, Any]] = None,
) -> None:
    """Background worker free of any references to Tk widgets or variables."""
    if existing_record is None:
        try:
            record = generate_full_output(text=text, **kwargs)
            preview = _format_preview_text(record, preview_fmt)
        except Exception as exc:  # surfaced in the dialog, not swallowed
            results.put((run_id, "error", exc, None))
            return
        results.put(
            (run_id, "record", (record, preview_fmt, preview), emit_ns is not None)
        )
    else:
        record = existing_record

    if emit_ns is None:
        results.put((run_id, "done", None, None))
        return
    if stop_requested.is_set():
        results.put(
            (
                run_id,
                "done",
                None,
                {"aborted": True, "dispatched": 0, "duration_s": 0.0},
            )
        )
        return
    try:
        results.put((run_id, "status", "Preparing live replay...", None))
        emission = emit_record(
            record,
            emit_ns,
            should_abort=stop_requested.is_set,
            on_status=lambda message: results.put((run_id, "status", message, None)),
        )
    except Exception as exc:
        results.put((run_id, "emission_error", exc, None))
    else:
        results.put((run_id, "done", None, emission))


# -- widgets -----------------------------------------------------------------


class ParameterRow:
    """One labelled entry or readonly combobox, built from a Field."""

    def __init__(self, parent: tk.Widget, row: int, field: Field):
        self.field = field
        self.variable = tk.StringVar(value=field.default)

        ttk.Label(parent, text=field.label).grid(
            row=row, column=0, sticky="w", padx=(0, 8), pady=3
        )
        if field.choices:
            self.entry: tk.Widget = ttk.Combobox(
                parent,
                textvariable=self.variable,
                values=list(field.choices),
                state="readonly",
                width=14,
            )
        else:
            self.entry = ttk.Entry(parent, textvariable=self.variable, width=16)
        self.entry.grid(row=row, column=1, sticky="w", pady=3)
        ttk.Label(parent, text=field.hint, foreground="grey").grid(
            row=row, column=2, sticky="w", padx=(8, 0), pady=3
        )


class Application(ttk.Frame):
    def __init__(self, master: tk.Tk):
        super().__init__(master, padding=12)
        self.grid(row=0, column=0, sticky="nsew")
        master.columnconfigure(0, weight=1)
        master.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(3, weight=1)

        self._results: "queue.Queue[tuple]" = queue.Queue()
        self._record: Optional[dict[str, Any]] = None
        self._busy = False
        self._closing = False
        self._withdrawn = False
        self._suppress_traces = False
        self._recovering_from_ui_error = False
        self._run_id = 0
        self._close_deadline: Optional[float] = None
        self._close_job: Optional[str] = None
        self._stop_requested = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._support = emit_support()
        self._shortcut_sequences: list[str] = []
        self._text_shortcut_sequences: list[str] = []
        self._traces: list[tuple[tk.Variable, str]] = []

        self._build_setups()
        self._settings = ttk.Notebook(self)
        self._settings.grid(row=1, column=0, sticky="nsew")
        self._input_page = ttk.Frame(self._settings, padding=8)
        self._model_page = ttk.Frame(self._settings, padding=8)
        self._replay_page = ttk.Frame(self._settings, padding=8)
        for page, title in (
            (self._input_page, "Text"),
            (self._model_page, "Model"),
            (self._replay_page, "Live replay"),
        ):
            page.columnconfigure(0, weight=1)
            page.rowconfigure(0, weight=1)
            self._settings.add(page, text=title)
        self._build_input()
        self._build_parameters(self._model_page)
        self._build_emission(self._replay_page)
        self._build_actions()
        self._result_tabs = ttk.Notebook(self)
        self._result_tabs.grid(row=3, column=0, sticky="nsew", pady=(10, 0))
        self._build_preview()
        self._build_summary()
        self._build_status()
        self._bind_live_traces()
        self._bind_shortcuts()
        self._update_emit_state()
        self._update_duration_estimates()

        self._drain_job: Optional[str] = self.after(POLL_MS, self._drain)
        self.bind("<Destroy>", self._on_destroy)

    def _cancel_timer(self, attr: str) -> None:
        job = getattr(self, attr, None)
        if job is not None:
            try:
                self.after_cancel(job)
            except tk.TclError:
                pass
            setattr(self, attr, None)

    @contextlib.contextmanager
    def _suppressing_traces(self):
        previous = self._suppress_traces
        self._suppress_traces = True
        try:
            yield
        finally:
            self._suppress_traces = previous

    def _add_trace(self, var: tk.Variable, callback: Any) -> None:
        cbname = var.trace_add("write", callback)
        self._traces.append((var, cbname))

    def _remove_traces(self) -> None:
        for var, cbname in self._traces:
            with contextlib.suppress(tk.TclError):
                var.trace_remove("write", cbname)
        self._traces.clear()

    def _on_destroy(self, event: tk.Event) -> None:
        if event.widget is not self:
            return
        self._closing = True
        self._run_id += 1
        self._stop_requested.set()
        self._cancel_timer("_drain_job")
        self._cancel_timer("_close_job")
        self._remove_traces()
        self._unbind_shortcuts()
        self.rows.clear()
        gc.collect()

    def _bind_shortcuts(self) -> None:
        root = self.winfo_toplevel()
        bindings = [
            ("<Control-s>", self._shortcut_save),
            ("<Control-S>", self._shortcut_save),
            ("<Control-Return>", self._shortcut_generate),
        ]
        text_generate_sequences = ["<Control-Return>"]
        if sys.platform == "darwin":
            bindings.extend(
                [
                    ("<Command-s>", self._shortcut_save),
                    ("<Command-S>", self._shortcut_save),
                    ("<Command-Return>", self._shortcut_generate),
                ]
            )
            text_generate_sequences.append("<Command-Return>")
        for sequence, handler in bindings:
            with contextlib.suppress(tk.TclError):
                root.bind(sequence, handler)
                self._shortcut_sequences.append(sequence)
        # Also bind directly on `text_input` so returning "break" fires before
        # Tk's Text class <Return> binding and never inserts a stray newline.
        for sequence in text_generate_sequences:
            with contextlib.suppress(tk.TclError):
                self.text_input.bind(sequence, self._shortcut_generate)
                self._text_shortcut_sequences.append(sequence)

    def _unbind_shortcuts(self) -> None:
        if self._shortcut_sequences:
            with contextlib.suppress(tk.TclError):
                root = self.winfo_toplevel()
                for sequence in self._shortcut_sequences:
                    with contextlib.suppress(tk.TclError):
                        root.unbind(sequence)
            self._shortcut_sequences.clear()
        if self._text_shortcut_sequences:
            with contextlib.suppress(tk.TclError):
                if hasattr(self, "text_input") and self.text_input.winfo_exists():
                    for sequence in self._text_shortcut_sequences:
                        with contextlib.suppress(tk.TclError):
                            self.text_input.unbind(sequence)
            self._text_shortcut_sequences.clear()

    def _shortcut_save(self, _event: tk.Event) -> str:
        if not self._closing and self.winfo_exists():
            self._save()
        return "break"

    def _shortcut_generate(self, _event: tk.Event) -> str:
        if not self._closing and self.winfo_exists():
            self._generate()
        return "break"

    def _bind_live_traces(self) -> None:
        def _on_param_change(*_args: Any) -> None:
            if self._suppress_traces or self._closing or not self.winfo_exists():
                return
            self._update_duration_estimates()

        def _on_emit_change(*_args: Any) -> None:
            if self._suppress_traces or self._closing or not self.winfo_exists():
                return
            self._update_duration_estimates()
            if self._record is not None:
                self._refresh_summary()

        self._add_trace(self.profile, lambda *_a: self._on_profile_changed())
        for row in self.rows.values():
            self._add_trace(row.variable, _on_param_change)
        self._add_trace(self.emit_speed, _on_emit_change)
        self._add_trace(self.emit_max_gap, _on_emit_change)

    # -- layout --------------------------------------------------------------

    def _build_setups(self) -> None:
        bar = ttk.Frame(self)
        bar.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        bar.columnconfigure(1, weight=1)
        ttk.Label(bar, text="Writing setup").grid(row=0, column=0, padx=(0, 8))
        self.setup = tk.StringVar(value=get_preset("preview").name)
        self._setup_combo = ttk.Combobox(
            bar, textvariable=self.setup, values=[p.name for p in list_presets()],
            state="readonly", width=30,
        )
        self._setup_combo.grid(row=0, column=1, sticky="w")
        self._setup_combo.bind("<<ComboboxSelected>>", self._apply_setup)
        self._sample_button = ttk.Button(
            bar, text="Use example text", command=self._use_example
        )
        self._sample_button.grid(row=0, column=2, padx=(8, 0))
        self.setup_description = tk.StringVar(value=get_preset("preview").description)
        ttk.Label(bar, textvariable=self.setup_description, wraplength=720).grid(
            row=1, column=0, columnspan=3, sticky="w", pady=(6, 0),
        )

    def _apply_setup(self, _event: Optional[tk.Event] = None) -> None:
        if self._busy:
            return
        preset = get_preset(self.setup.get())
        parameters = preset.to_gui_parameters()
        emit_opts = preset.to_gui_emit_options()
        with self._suppressing_traces():
            self.profile.set(parameters["profile"])
            self.profile_hint.set(format_profile_hint(parameters["profile"]))
            for key, row in self.rows.items():
                row.variable.set(parameters[key])
            self.emit_enabled.set(emit_opts["enabled"])
            self.emit_target.set(emit_opts["target"])
            self.emit_speed.set(emit_opts["emit_speed"])
            self.emit_max_gap.set(emit_opts["emit_max_gap_s"])
            self.setup_description.set(preset.description)
        self._update_emit_state()
        self.status.set(f"{preset.name} selected. Your text is unchanged.")

    def _use_example(self) -> None:
        if self._busy:
            return
        self.text_input.delete("1.0", "end")
        self.text_input.insert("1.0", get_preset(self.setup.get()).sample_text)
        self._update_char_count()
        if self._record is not None and not self._record_is_current():
            self.status.set(
                "Loaded example text. Previous record is out of date; regenerate to replay."
            )

    def _build_input(self) -> None:
        frame = ttk.Frame(self._input_page)
        frame.grid(row=0, column=0, sticky="nsew")
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)

        self.text_input = tk.Text(frame, height=10, wrap="word", font=MONO, undo=True)
        self.text_input.grid(row=0, column=0, sticky="nsew")
        self.text_input.insert("1.0", DEFAULT_TEXT)

        scroll = ttk.Scrollbar(frame, command=self.text_input.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.text_input.configure(yscrollcommand=scroll.set)

        buttons = ttk.Frame(frame)
        buttons.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        buttons.columnconfigure(2, weight=1)
        self._load_button = ttk.Button(
            buttons, text="Load text file…", command=self._load_file
        )
        self._load_button.grid(row=0, column=0, sticky="w")
        self._clear_button = ttk.Button(
            buttons, text="Clear", command=self._clear_text
        )
        self._clear_button.grid(row=0, column=1, sticky="w", padx=(6, 0))
        self.char_count = tk.StringVar()
        ttk.Label(buttons, textvariable=self.char_count, foreground="grey").grid(
            row=0, column=2, sticky="e"
        )
        self.text_input.bind("<<Modified>>", self._text_modified)
        self._update_char_count()

    def _build_parameters(self, parent: tk.Widget) -> None:
        frame = ttk.Frame(parent)
        frame.grid(row=0, column=0, sticky="nsew")
        frame.columnconfigure(2, weight=1)

        ttk.Label(frame, text="Typing rhythm").grid(
            row=0, column=0, sticky="w", padx=(0, 8), pady=3
        )
        self.profile = tk.StringVar(value=PROFILE_DEFAULT)
        self._profile_combo = ttk.Combobox(
            frame,
            textvariable=self.profile,
            values=list(PROFILES),
            state="readonly",
            width=14,
        )
        self._profile_combo.grid(row=0, column=1, sticky="w", pady=3)
        self.profile_hint = tk.StringVar(value=format_profile_hint(PROFILE_DEFAULT))
        ttk.Label(
            frame,
            textvariable=self.profile_hint,
            foreground="grey",
            wraplength=520,
            justify="left",
        ).grid(row=0, column=2, sticky="w", padx=(8, 0), pady=3)

        self.rows: dict[str, ParameterRow] = {}
        for index, field in enumerate(GENERATOR_FIELDS, start=1):
            self.rows[field.key] = ParameterRow(frame, index, field)

        self.reset_defaults_button = ttk.Button(
            frame, text="Reset defaults", command=self._reset_defaults
        )
        self.reset_defaults_button.grid(
            row=len(GENERATOR_FIELDS) + 1,
            column=0,
            columnspan=2,
            sticky="w",
            pady=(8, 0),
        )

    def _on_profile_changed(self, _event: Optional[tk.Event] = None) -> None:
        if self._suppress_traces or self._closing or not self.winfo_exists():
            return
        self.profile_hint.set(format_profile_hint(self.profile.get()))
        self._update_duration_estimates()

    def _reset_defaults(self) -> None:
        if self._busy:
            return
        defaults = default_parameter_strings()
        with self._suppressing_traces():
            self.profile.set(defaults["profile"])
            self.profile_hint.set(format_profile_hint(defaults["profile"]))
            for key, row in self.rows.items():
                row.variable.set(defaults[key])
        self._update_duration_estimates()
        self.status.set("Model parameters reset to defaults.")

    def _build_output_options(self, parent: tk.Widget) -> None:
        frame = ttk.Frame(parent)
        frame.grid(row=0, column=0, columnspan=2, sticky="ew")
        frame.columnconfigure(len(OUTPUT_FORMATS), weight=1)

        self.format = tk.StringVar(value=DEFAULT_FORMAT)
        for index, (value, label) in enumerate(OUTPUT_FORMATS):
            ttk.Radiobutton(
                frame,
                text=label,
                value=value,
                variable=self.format,
                command=self._refresh_view,
            ).grid(row=0, column=index, sticky="w", padx=(0, 12), pady=2)

        self.copy_output_button = ttk.Button(
            frame, text="Copy output", command=self._copy_output, state="disabled"
        )
        self.copy_output_button.grid(row=0, column=len(OUTPUT_FORMATS), sticky="e")

    def _build_emission(self, parent: tk.Widget) -> None:
        frame = ttk.Frame(parent)
        frame.grid(row=0, column=0, sticky="nsew")
        frame.columnconfigure(2, weight=1)

        self.emit_enabled = tk.BooleanVar(value=False)
        self._emit_check = ttk.Checkbutton(
            frame,
            text="Replay the finished record into an editor",
            variable=self.emit_enabled,
            command=self._update_emit_state,
        )
        self._emit_check.grid(row=0, column=0, columnspan=3, sticky="w")

        ttk.Label(frame, text="Target").grid(
            row=1, column=0, sticky="w", padx=(0, 8), pady=3
        )
        self.emit_target = tk.StringVar(value="desktop")
        self._emit_target_combo = ttk.Combobox(
            frame,
            textvariable=self.emit_target,
            values=list(EMIT_TARGETS),
            state="readonly",
            width=10,
        )
        self._emit_target_combo.grid(row=1, column=1, sticky="w", pady=3)
        self._emit_target_combo.bind(
            "<<ComboboxSelected>>", self._update_emit_state
        )
        ttk.Label(
            frame, text="docs = a Google Doc; desktop = the focused window",
            foreground="grey",
        ).grid(row=1, column=2, sticky="w", padx=(8, 0), pady=3)

        ttk.Label(frame, text="Doc URL or ID").grid(
            row=2, column=0, sticky="w", padx=(0, 8), pady=3
        )
        self.doc_id = tk.StringVar()
        self._doc_id_entry = ttk.Entry(frame, textvariable=self.doc_id, width=26)
        self._doc_id_entry.grid(row=2, column=1, sticky="w", pady=3)
        ttk.Label(frame, text="paste the full document URL", foreground="grey").grid(
            row=2, column=2, sticky="w", padx=(8, 0), pady=3
        )

        ttk.Label(frame, text="Speed").grid(
            row=3, column=0, sticky="w", padx=(0, 8), pady=3
        )
        self.emit_speed = tk.StringVar(value="1.0")
        self._speed_entry = ttk.Entry(
            frame, textvariable=self.emit_speed, width=10
        )
        self._speed_entry.grid(row=3, column=1, sticky="w", pady=3)
        ttk.Label(
            frame, text="1.0 is the record's own timing; 2.0 is twice as fast",
            foreground="grey",
        ).grid(row=3, column=2, sticky="w", padx=(8, 0), pady=3)

        ttk.Label(frame, text="Silence cap").grid(
            row=4, column=0, sticky="w", padx=(0, 8), pady=3
        )
        self.emit_max_gap = tk.StringVar()
        self._gap_entry = ttk.Entry(
            frame, textvariable=self.emit_max_gap, width=10
        )
        self._gap_entry.grid(row=4, column=1, sticky="w", pady=3)
        ttk.Label(
            frame, text="seconds; blank keeps the faithful timing",
            foreground="grey",
        ).grid(row=4, column=2, sticky="w", padx=(8, 0), pady=3)

        self.headless = tk.BooleanVar(value=False)
        self._headless_check = ttk.Checkbutton(
            frame,
            text="Headless browser (log in once without this first)",
            variable=self.headless,
        )
        self._headless_check.grid(row=5, column=0, columnspan=3, sticky="w")

        ttk.Label(frame, text="Browser profile").grid(
            row=6, column=0, sticky="w", padx=(0, 8), pady=3
        )
        self.browser_profile = tk.StringVar(value=_default_browser_profile())
        self._profile_entry = ttk.Entry(
            frame, textvariable=self.browser_profile, width=26
        )
        self._profile_entry.grid(row=6, column=1, sticky="w", pady=3)
        self._profile_browse = ttk.Button(
            frame, text="Browse…", command=self._browse_profile
        )
        self._profile_browse.grid(row=6, column=2, sticky="w", padx=(8, 0), pady=3)

        ttk.Label(frame, text="Browser").grid(row=7, column=0, sticky="w", pady=3)
        self.browser_channel = tk.StringVar(value=DEFAULT_GUI_BROWSER_CHANNEL)
        self._browser_combo = ttk.Combobox(
            frame, textvariable=self.browser_channel,
            values=["chromium", "chrome", "msedge"], state="readonly", width=14,
        )
        self._browser_combo.grid(row=7, column=1, sticky="w", pady=3)
        ttk.Label(
            frame,
            text="Chrome and Edge use installed browsers; chromium requires Playwright Chromium",
            foreground="grey",
        ).grid(row=7, column=2, sticky="w", padx=(8, 0), pady=3)
        ttk.Label(frame, text="Sign-in timeout").grid(row=8, column=0, sticky="w", pady=3)
        self.editor_timeout = tk.StringVar(value="300")
        self._timeout_entry = ttk.Entry(
            frame, textvariable=self.editor_timeout, width=10
        )
        self._timeout_entry.grid(row=8, column=1, sticky="w", pady=3)
        ttk.Label(
            frame, text="seconds to sign in and open the editor", foreground="grey"
        ).grid(row=8, column=2, sticky="w", padx=(8, 0), pady=3)
        self._emit_hint_var = tk.StringVar()
        ttk.Label(
            frame, textvariable=self._emit_hint_var, foreground="grey",
            wraplength=720, justify="left",
        ).grid(row=9, column=0, columnspan=3, sticky="w", pady=(6, 0))

        self._update_emit_state()

    def _build_actions(self) -> None:
        bar = ttk.Frame(self)
        bar.grid(row=2, column=0, sticky="w", pady=(12, 0))

        self.generate_button = ttk.Button(
            bar, text="Generate preview", command=self._generate
        )
        self.generate_button.pack(side="left")
        self.replay_button = ttk.Button(
            bar, text="Replay record", command=self._replay_record, state="disabled"
        )
        self.replay_button.pack(side="left", padx=(8, 0))
        self.save_button = ttk.Button(
            bar, text="Save output…", command=self._save, state="disabled"
        )
        self.save_button.pack(side="left", padx=(8, 0))
        self.stop_button = ttk.Button(
            bar, text="Stop replay", command=self._stop, state="disabled"
        )
        self.stop_button.pack(side="left", padx=(8, 0))
        self.overwrite_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            bar, text="Overwrite existing files",
            variable=self.overwrite_var,
        ).pack(side="left", padx=(12, 0))

    def _build_preview(self) -> None:
        frame = ttk.Frame(self._result_tabs, padding=8)
        self._preview_page = frame
        self._result_tabs.add(frame, text="Preview")
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(1, weight=1)
        self._build_output_options(frame)

        self.output = tk.Text(
            frame, wrap="none", font=MONO, height=8, state="disabled"
        )
        self.output.grid(row=1, column=0, sticky="nsew")

        y_scroll = ttk.Scrollbar(frame, command=self.output.yview)
        y_scroll.grid(row=1, column=1, sticky="ns")
        x_scroll = ttk.Scrollbar(
            frame, orient="horizontal", command=self.output.xview
        )
        x_scroll.grid(row=2, column=0, sticky="ew")
        self.output.configure(
            yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set
        )

    def _build_summary(self) -> None:
        frame = ttk.Frame(self._result_tabs, padding=8)
        self._summary_page = frame
        self._result_tabs.add(frame, text="Summary")
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(1, weight=1)

        toolbar = ttk.Frame(frame)
        toolbar.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        toolbar.columnconfigure(0, weight=1)
        ttk.Label(
            toolbar,
            text="Realism diagnostics for the latest generated record",
            foreground="grey",
        ).grid(row=0, column=0, sticky="w")
        self.copy_seed_button = ttk.Button(
            toolbar, text="Copy seed", command=self._copy_seed, state="disabled"
        )
        self.copy_seed_button.grid(row=0, column=1, sticky="e")

        self.summary_text = tk.Text(
            frame, height=8, wrap="word", font=MONO, state="disabled"
        )
        self.summary_text.grid(row=1, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(frame, command=self.summary_text.yview)
        scroll.grid(row=1, column=1, sticky="ns")
        self.summary_text.configure(yscrollcommand=scroll.set)

    def _build_status(self) -> None:
        frame = ttk.Frame(self._result_tabs, padding=8)
        self._log_page = frame
        self._result_tabs.add(frame, text="Log")
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)

        self.log = tk.Text(
            frame, height=5, wrap="word", font=MONO, state="disabled"
        )
        self.log.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(frame, command=self.log.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.log.configure(yscrollcommand=scroll.set)

        self.status = tk.StringVar(value="Ready.")
        ttk.Label(self, textvariable=self.status, foreground="grey").grid(
            row=4, column=0, sticky="w", pady=(8, 0)
        )

    # -- raw state -------------------------------------------------------------

    def _current_text(self) -> str:
        return self.text_input.get("1.0", "end-1c")

    def _raw_parameters(self) -> dict[str, str]:
        if not hasattr(self, "profile") or not hasattr(self, "rows"):
            return default_parameter_strings()
        raw = {"profile": self.profile.get()}
        for key, row in self.rows.items():
            raw[key] = row.variable.get()
        return raw

    def _raw_emit_options(self) -> dict[str, Any]:
        if not hasattr(self, "emit_enabled"):
            return default_emit_options()
        return {
            "enabled": self.emit_enabled.get(),
            "target": self.emit_target.get(),
            "doc_id": self.doc_id.get(),
            "emit_speed": self.emit_speed.get(),
            "emit_max_gap_s": self.emit_max_gap.get(),
            "headless": self.headless.get(),
            "browser_profile": self.browser_profile.get(),
            "browser_channel": self.browser_channel.get(),
            "editor_timeout_s": self.editor_timeout.get(),
        }

    def _focus_validation_error(self, exc: ValueError) -> None:
        """Select the offending settings tab and focus the failing control."""
        tab = getattr(exc, "tab", None)
        field_key = getattr(exc, "field_key", None)
        page_map = {
            "text": self._input_page,
            "model": self._model_page,
            "replay": self._replay_page,
        }
        page = page_map.get(tab)
        if page is not None:
            with contextlib.suppress(tk.TclError):
                self._settings.select(page)

        widget: Optional[tk.Widget] = None
        if field_key == "profile":
            widget = self._profile_combo
        elif field_key in self.rows:
            widget = self.rows[field_key].entry
        elif field_key == "target":
            widget = self._emit_target_combo
        elif field_key == "doc_id":
            widget = self._doc_id_entry
        elif field_key == "emit_speed":
            widget = self._speed_entry
        elif field_key == "emit_max_gap_s":
            widget = self._gap_entry
        elif field_key == "browser_channel":
            widget = self._browser_combo
        elif field_key == "editor_timeout_s":
            widget = self._timeout_entry
        elif field_key == "browser_profile":
            widget = self._profile_entry

        if widget is not None:
            with contextlib.suppress(tk.TclError):
                widget.focus_set()

    # -- emission & busy controls ----------------------------------------------

    def set_emit_support(self, support: dict[str, tuple[bool, str]]) -> None:
        """Replace the detected emission availability and refresh the controls."""
        self._support = support
        self._update_emit_state()

    def _set_state(self, widgets: list[tk.Widget], state: str) -> None:
        for widget in widgets:
            widget.configure(state=state)

    def _record_is_current(self) -> bool:
        if self._record is None or not hasattr(self, "text_input"):
            return False
        return record_matches_inputs(
            self._record, self._current_text(), self._raw_parameters()
        )

    def _can_replay_existing(self) -> bool:
        if self._busy or self._record is None:
            return False
        if not self.emit_enabled.get():
            return False
        if not self._record_is_current():
            return False
        target = self.emit_target.get()
        available, _install = self._support.get(target, (False, ""))
        return available

    def _refresh_record_action_buttons(self) -> None:
        has_record = self._record is not None
        seed = (
            self._record.get("metadata", {}).get("seed")
            if isinstance(self._record, dict)
            else None
        )
        has_seed = isinstance(seed, int) and not isinstance(seed, bool)

        if hasattr(self, "save_button"):
            self.save_button.configure(
                state="normal" if (has_record and not self._busy) else "disabled"
            )
        if hasattr(self, "replay_button"):
            self.replay_button.configure(
                state="normal" if self._can_replay_existing() else "disabled"
            )
        if hasattr(self, "copy_output_button"):
            self.copy_output_button.configure(
                state="normal" if (has_record and not self._busy) else "disabled"
            )
        if hasattr(self, "copy_seed_button"):
            self.copy_seed_button.configure(
                state="normal" if (has_seed and not self._busy) else "disabled"
            )

    def _set_busy_controls(self, busy: bool, *, emitting: bool = False) -> None:
        self._setup_combo.configure(state="disabled" if busy else "readonly")
        self._sample_button.configure(state="disabled" if busy else "normal")
        self.generate_button.configure(state="disabled" if busy else "normal")
        self._load_button.configure(state="disabled" if busy else "normal")
        self._clear_button.configure(state="disabled" if busy else "normal")
        self.text_input.configure(state="disabled" if busy else "normal")
        self._profile_combo.configure(state="disabled" if busy else "readonly")
        self.reset_defaults_button.configure(state="disabled" if busy else "normal")
        self._emit_check.configure(state="disabled" if busy else "normal")
        for row in self.rows.values():
            idle_state = "readonly" if row.field.choices else "normal"
            row.entry.configure(state="disabled" if busy else idle_state)
        if busy:
            self.save_button.configure(state="disabled")
            self.replay_button.configure(state="disabled")
            if hasattr(self, "copy_output_button"):
                self.copy_output_button.configure(state="disabled")
            if hasattr(self, "copy_seed_button"):
                self.copy_seed_button.configure(state="disabled")
            self.stop_button.configure(state="normal" if emitting else "disabled")
            self._set_state(
                [
                    self._emit_target_combo,
                    self._speed_entry,
                    self._gap_entry,
                    self._doc_id_entry,
                    self._headless_check,
                    self._profile_entry,
                    self._profile_browse,
                    self._timeout_entry,
                    self._browser_combo,
                ],
                "disabled",
            )
        else:
            self.stop_button.configure(state="disabled")
            self._update_emit_state()
            self._refresh_record_action_buttons()

    def _update_duration_estimates(self) -> None:
        if not hasattr(self, "text_input") or not hasattr(self, "char_count"):
            return
        text = self._current_text()
        raw_params = self._raw_parameters()
        raw_emit = self._raw_emit_options()
        estimate = estimate_duration_for_gui(
            text, raw_params, raw_emit, record=self._record
        )
        self.char_count.set(
            format_char_count_status(
                text,
                raw_params,
                raw_emit,
                record=self._record,
                estimate=estimate,
            )
        )
        if hasattr(self, "_emit_hint_var"):
            self._emit_hint_var.set(
                format_emit_hint(
                    raw_emit,
                    self._support,
                    text,
                    raw_params,
                    record=self._record,
                    estimate=estimate,
                )
            )
        self._refresh_record_action_buttons()

    def _update_emit_state(self, _event: Optional[tk.Event] = None) -> None:
        if self._busy:
            return
        enabled = self.emit_enabled.get()
        if hasattr(self, "generate_button"):
            self.generate_button.configure(
                text="Generate and type…" if enabled else "Generate preview"
            )
        target = self.emit_target.get()
        available, _install = self._support.get(target, (False, ""))

        self._emit_target_combo.configure(
            state="readonly" if enabled else "disabled"
        )
        live = enabled and available
        self._set_state(
            [self._speed_entry, self._gap_entry],
            "normal" if live else "disabled",
        )
        self._set_state(
            [
                self._doc_id_entry,
                self._headless_check,
                self._profile_entry,
                self._profile_browse,
                self._timeout_entry,
            ],
            "normal" if (live and target == "docs") else "disabled",
        )
        self._browser_combo.configure(
            state="readonly" if (live and target == "docs") else "disabled"
        )

        self._update_duration_estimates()
        self._refresh_record_action_buttons()
        if self._record is not None and hasattr(self, "summary_text"):
            self._refresh_summary()

    # -- actions ---------------------------------------------------------------

    def _browse_profile(self) -> None:
        if self._busy:
            return
        run_id = self._run_id
        path = filedialog.askdirectory(title="Browser profile directory")
        if path and self._dialog_current(run_id):
            self.browser_profile.set(path)

    def _update_char_count(self) -> None:
        self._update_duration_estimates()

    def _text_modified(self, _event: tk.Event) -> None:
        if self.text_input.edit_modified():
            self._update_char_count()
            self.text_input.edit_modified(False)

    def _clear_text(self) -> None:
        if self._busy:
            return
        self.text_input.delete("1.0", "end")
        self._update_char_count()
        if self._record is not None:
            self.status.set(
                "Text cleared. Previous record is out of date; regenerate to replay."
            )

    def _load_file(self) -> None:
        if self._busy:
            return
        run_id = self._run_id
        path = filedialog.askopenfilename(
            title="Load text from a file",
            filetypes=[("Text files", "*.txt *.md"), ("All files", "*.*")],
        )
        if not path or not self._dialog_current(run_id):
            return
        try:
            content = load_text(f"@{path}", max_bytes=MAX_INPUT_BYTES)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Could not read the file", str(exc))
            return
        if len(content) > LARGE_FILE_CONFIRM_CHARS:
            proceed = messagebox.askyesno(
                "Large file",
                (
                    f"{Path(path).name} contains {len(content):,} characters "
                    f"(over {LARGE_FILE_CONFIRM_CHARS:,}). Loading very large "
                    "files into the editor may feel slow. Continue?"
                ),
            )
            if not self._dialog_current(run_id):
                return
            if not proceed:
                self.status.set("Cancelled loading large file.")
                return
        self.text_input.delete("1.0", "end")
        self.text_input.insert("1.0", content)
        self._update_char_count()
        stale_suffix = (
            " (previous record is out of date; regenerate to replay)"
            if self._record is not None and not self._record_is_current()
            else ""
        )
        self.status.set(
            f"Loaded {len(content)} characters from {Path(path).name}{stale_suffix}"
        )
        self._log(f"loaded @{path}")

    def _worker_alive(self) -> bool:
        return self._worker_thread is not None and self._worker_thread.is_alive()

    def _start_worker(self) -> None:
        try:
            self._worker_thread.start()
        except (RuntimeError, OSError) as exc:
            self._worker_thread = None
            self._busy = False
            self._set_busy_controls(False)
            self.status.set("Worker could not start.")
            messagebox.showerror("Worker could not start", str(exc))

    def _dialog_current(self, run_id: int) -> bool:
        """Modal dialogs pump Tk, so a run or shutdown may have intervened."""
        return (
            not self._closing and run_id == self._run_id
            and not self._busy and not self._worker_alive() and bool(self.winfo_exists())
        )

    def _generate(self) -> None:
        if self._closing or self._busy or self._worker_alive():
            return

        text = self._current_text()
        if not text:
            messagebox.showwarning("Nothing to generate", "Enter some text first.")
            return

        try:
            kwargs = collect_parameters(self._raw_parameters())
            emit_ns = collect_emit_options(self._raw_emit_options())
            if emit_ns is not None:
                available, install = self._support.get(
                    emit_ns.emit, (False, "")
                )
                if not available:
                    raise ParameterValidationError(
                        f"'{emit_ns.emit}' emission is not installed. "
                        f"Enable it with: {install}",
                        tab="replay",
                        field_key="target",
                    )
        except ValueError as exc:
            self._focus_validation_error(exc)
            messagebox.showerror("Check the parameters", str(exc))
            self._log(f"error: {exc}")
            return

        self._run_id += 1
        run_id = self._run_id
        self._busy = True
        self._stop_requested.clear()
        self._set_busy_controls(True, emitting=emit_ns is not None)
        self.status.set(f"Generating {len(text)} characters…")
        self._log(
            f"generating {len(text)} characters "
            f"(profile={kwargs['profile']}, seed={kwargs.get('seed')})…"
        )

        # Pass only plain non-Tk values into a top-level function so the worker
        # thread never holds a reference to `Application` or its tk.Variables.
        self._worker_thread = threading.Thread(
            target=_run_worker,
            args=(
                self._results,
                self._stop_requested,
                text,
                kwargs,
                emit_ns,
                self.format.get(),
                run_id,
            ),
            daemon=True,
        )
        self._start_worker()

    def _replay_record(self) -> None:
        if self._closing or self._busy or self._worker_alive():
            return
        record = self._record
        if record is None:
            messagebox.showinfo("Nothing to replay", "Generate a record first.")
            return
        if not self._record_is_current():
            run_id = self._run_id
            proceed = messagebox.askyesno(
                "Record out of date",
                (
                    "The text or model parameters have changed since this record "
                    "was generated. Replay the previously generated record anyway?"
                ),
            )
            if not self._dialog_current(run_id):
                return
            if not proceed:
                self.status.set(
                    "Replay cancelled. Generate a new record to match current inputs."
                )
                return

        try:
            emit_ns = collect_emit_options(self._raw_emit_options())
            if emit_ns is None:
                raise ParameterValidationError(
                    "Enable live replay before replaying an existing record.",
                    tab="replay",
                    field_key="target",
                )
            available, install = self._support.get(emit_ns.emit, (False, ""))
            if not available:
                raise ParameterValidationError(
                    f"'{emit_ns.emit}' emission is not installed. "
                    f"Enable it with: {install}",
                    tab="replay",
                    field_key="target",
                )
        except ValueError as exc:
            self._focus_validation_error(exc)
            messagebox.showerror("Check the parameters", str(exc))
            self._log(f"error: {exc}")
            return

        self._run_id += 1
        run_id = self._run_id
        self._busy = True
        self._stop_requested.clear()
        self._set_busy_controls(True, emitting=True)
        self.status.set("Replaying existing record…")
        self._log(
            f"replaying existing record "
            f"(target={emit_ns.emit}, speed={emit_ns.emit_speed:g}x)…"
        )

        self._worker_thread = threading.Thread(
            target=_run_worker,
            args=(
                self._results,
                self._stop_requested,
                record.get("target_text", ""),
                {},
                emit_ns,
                self.format.get(),
                run_id,
                record,
            ),
            daemon=True,
        )
        self._start_worker()

    def _stop(self) -> None:
        self._stop_requested.set()
        self.stop_button.configure(state="disabled")
        self.status.set("Stopping replay…")

    def close(self) -> None:
        """Let replay release held keys and close its browser before exiting."""
        self._stop_requested.set()
        if not self._closing:
            self._closing = True
            self._run_id += 1
            self._close_deadline = time.monotonic() + CLOSE_TIMEOUT_S
            self._cancel_timer("_drain_job")
        self._cancel_timer("_close_job")
        if not self.winfo_exists():
            return
        root = self.winfo_toplevel()
        worker = self._worker_thread
        if (
            worker is not None
            and worker.is_alive()
            and self._close_deadline is not None
            and time.monotonic() < self._close_deadline
        ):
            if not self._withdrawn:
                root.withdraw()
                self._withdrawn = True
            self._close_job = self.after(POLL_MS, self.close)
        else:
            self._worker_thread = None
            root.destroy()

    def _set_preview_text(self, text: str) -> None:
        self.output.configure(state="normal")
        self.output.delete("1.0", "end")
        self.output.insert("1.0", text)
        self.output.configure(state="disabled")

    def _set_summary_text(self, text: str) -> None:
        self.summary_text.configure(state="normal")
        self.summary_text.delete("1.0", "end")
        self.summary_text.insert("1.0", text)
        self.summary_text.configure(state="disabled")

    def _refresh_summary(self) -> None:
        if not hasattr(self, "summary_text"):
            return
        record = self._record
        if record is None:
            self._set_summary_text("")
            return
        speed, max_gap_s, target, _delay = safe_emit_timing_options(
            self._raw_emit_options()
        )
        report = diagnostics.format_realism_report(
            record,
            emit_speed=speed,
            emit_max_gap_s=max_gap_s,
            emit_target=target,
        )
        self._set_summary_text(report)

    def _copy_seed(self) -> None:
        if self._busy or self._record is None:
            return
        seed = self._record.get("metadata", {}).get("seed")
        if not isinstance(seed, int) or isinstance(seed, bool):
            return
        self.clipboard_clear()
        self.clipboard_append(str(seed))
        self.status.set(f"Copied seed {seed} to clipboard.")

    def _copy_output(self) -> None:
        if self._busy or self._record is None:
            return
        fmt = self.format.get()
        payload = render_output(self._record, fmt)
        self.clipboard_clear()
        self.clipboard_append(payload)
        self.status.set(f"Copied {fmt} output to clipboard.")

    def _drain(self) -> None:
        self._drain_job = None
        if self._closing or not self.winfo_exists():
            return
        try:
            if self._recovering_from_ui_error and not self._worker_alive():
                self._worker_thread = None
                self._recovering_from_ui_error = False
                self._busy = False
                self._set_busy_controls(False)
            while True:
                item = self._results.get_nowait()
                if len(item) == 4:
                    msg_run_id, status, payload, emission = item
                    if msg_run_id != self._run_id:
                        continue
                else:
                    status, payload, emission = item
                if self._closing or not self.winfo_exists():
                    return
                if status == "status":
                    self.status.set(str(payload))
                    self._log(str(payload))
                    continue
                if status == "record":
                    record, rendered_fmt, pre_rendered = payload
                    self._record = record
                    if rendered_fmt == self.format.get():
                        self._set_preview_text(pre_rendered)
                    else:
                        self._refresh_view()
                    self._refresh_summary()
                    self._update_duration_estimates()
                    self.save_button.configure(
                        state="disabled" if emission else "normal"
                    )
                    self.stop_button.configure(
                        state=(
                            "normal"
                            if (emission and not self._stop_requested.is_set())
                            else "disabled"
                        )
                    )
                    line = summary_line(record)
                    self.status.set(line)
                    self._log(line)
                    continue
                if status in ("error", "emission_error"):
                    title = (
                        "Replay failed"
                        if status == "emission_error"
                        else "Generation failed"
                    )
                    detail = (
                        " The generated record is still available to save."
                        if status == "emission_error"
                        else ""
                    )
                    self.status.set(title + "." + detail)
                    self._log(f"error: {type(payload).__name__}: {payload}")
                    try:
                        # Keep `_busy` set until the modal dialog returns so
                        # shortcuts cannot re-enter while messagebox pumps Tk.
                        if not self._closing and self.winfo_exists():
                            messagebox.showerror(
                                title, f"{type(payload).__name__}: {payload}{detail}",
                            )
                    finally:
                        if self._worker_alive():
                            self._recovering_from_ui_error = True
                        else:
                            self._worker_thread = None
                            self._busy = False
                            if not self._closing and self.winfo_exists():
                                self._set_busy_controls(False)
                    continue
                if self._worker_alive():
                    # The terminal queue message can precede actual thread exit.
                    self._recovering_from_ui_error = True
                else:
                    self._busy = False
                    self._worker_thread = None
                    self._set_busy_controls(False)
                if emission is not None:
                    reason = emission.get("reason")
                    if reason == "focus_changed":
                        msg = "Replay stopped because window focus changed. Record available to save."
                    elif reason == "no_target_window":
                        msg = "Replay stopped: no target editor window was focused. Record available to save."
                    elif reason == "self_window":
                        msg = "Replay stopped: Typepyyy remained focused. Focus your editor first."
                    elif reason == "url_changed":
                        msg = "Replay stopped because the document changed. Check the original before retrying."
                    elif reason == "modifiers_held":
                        msg = "Replay stopped because a modifier key was held. Release it and try again."
                    elif emission.get("aborted"):
                        msg = "Replay stopped. Record available to save."
                    else:
                        msg = "Replay complete. Record available to save."
                    self.status.set(msg)
                    self._log(f"emission: {emission}")
        except queue.Empty:
            pass
        except Exception as exc:
            # Never allow an unexpected UI error to permanently kill polling,
            # while avoiding unlocking controls while a worker thread is alive.
            self._run_id += 1
            self._stop_requested.set()
            worker_alive = self._worker_alive()
            if worker_alive:
                self._recovering_from_ui_error = True
            else:
                self._worker_thread = None
                self._recovering_from_ui_error = False
                self._busy = False
            with contextlib.suppress(Exception):
                self._log(f"ui error: {type(exc).__name__}: {exc}")
            if worker_alive:
                with contextlib.suppress(Exception):
                    self.stop_button.configure(state="disabled")
                with contextlib.suppress(Exception):
                    self.status.set("Stopping after UI error…")
            else:
                with contextlib.suppress(Exception):
                    self._set_busy_controls(False)
        finally:
            if not self._closing and self.winfo_exists():
                self._drain_job = self.after(POLL_MS, self._drain)

    def _refresh_view(self) -> None:
        if self._record is None:
            return
        self._set_preview_text(
            _format_preview_text(self._record, self.format.get())
        )

    def _save(self) -> None:
        if self._busy:
            return
        record = self._record
        if record is None:
            messagebox.showinfo("Nothing to save", "Generate a record first.")
            return

        fmt = self.format.get()
        extension = FORMAT_EXTENSIONS[fmt]
        try:
            initial_dir = str(get_default_output_dir(create=True))
        except (OSError, ValueError):
            initial_dir = str(Path.home())

        run_id = self._run_id
        path = filedialog.asksaveasfilename(
            title="Save output",
            defaultextension=extension,
            initialfile=f"typepyyy-record{extension}",
            initialdir=initial_dir,
            filetypes=[(f"{fmt} output", f"*{extension}"), ("All files", "*.*")],
            confirmoverwrite=False,
        )
        if not path or not self._dialog_current(run_id):
            return
        out_path = Path(path)
        if out_path.is_dir():
            messagebox.showerror(
                "Could not save",
                f"{out_path.name} is a directory. Choose a file name instead.",
            )
            return
        overwrite = self.overwrite_var.get()
        if (out_path.exists() or out_path.is_symlink()) and not overwrite:
            if not messagebox.askyesno(
                "File exists", f"{out_path.name} already exists. Overwrite it?"
            ):
                return
            if not self._dialog_current(run_id):
                return
            overwrite = True
        try:
            write_output(out_path, render_output(record, fmt), overwrite=overwrite)
        except FileExistsError as exc:
            if out_path.exists() or out_path.is_symlink():
                messagebox.showerror(
                    "Could not save",
                    f"{out_path.name} already exists. Enable 'Overwrite existing files' to replace it.",
                )
            else:
                messagebox.showerror("Could not save", str(exc))
            return
        except (OSError, ValueError) as exc:
            messagebox.showerror("Could not save", str(exc))
            return
        self.status.set(f"Saved to {out_path.name}")
        self._log(f"wrote {out_path}")

    def _log(self, line: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", line + "\n")
        num_lines = int(self.log.index("end-1c").split(".")[0]) - 1
        excess = num_lines - MAX_LOG_LINES
        if excess > 0:
            self.log.delete("1.0", f"{excess + 1}.0")
        self.log.see("end")
        self.log.configure(state="disabled")


def _install_tk_exception_handler(root: tk.Tk) -> None:
    """Log unhandled Tk callback exceptions with timestamps to stderr."""
    def _report(exc_type, exc_value, exc_tb) -> None:
        if sys.stderr is not None:
            timestamp = datetime.now(timezone.utc).isoformat()
            with contextlib.suppress(OSError):
                sys.stderr.write(
                    f"\n=== Unhandled Tk exception ({timestamp}) ===\n"
                )
                traceback.print_exception(exc_type, exc_value, exc_tb, file=sys.stderr)
                sys.stderr.flush()
        with contextlib.suppress(Exception):
            messagebox.showerror(
                "Unexpected error",
                f"{exc_type.__name__}: {exc_value}",
            )

    root.report_callback_exception = _report  # type: ignore[assignment]


def main() -> int:
    root = tk.Tk()
    _install_tk_exception_handler(root)
    root.title(WINDOW_TITLE)
    screen_w = root.winfo_screenwidth()
    screen_h = root.winfo_screenheight()
    min_w, min_h, width, height = compute_window_geometry(screen_w, screen_h)
    root.minsize(min_w, min_h)
    root.geometry(f"{width}x{height}")
    app = Application(root)
    root.protocol("WM_DELETE_WINDOW", app.close)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
