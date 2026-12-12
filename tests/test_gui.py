"""Tests for gui - the tkinter desktop application.

The widgets are thin shells around collect_parameters / collect_emit_options
and main's own generator functions, so the rules - defaults matching the CLI,
range validation, format mapping, the optional-emitter wiring - are tested
against those functions directly, without a window. The window itself is
built only where display-dependent behaviour matters (dialogs, the
enable/disable state of the emission controls), and every such test skips
cleanly when tkinter or a display is unavailable.
"""

import math
import subprocess
import sys
import time

import pytest

from typepyyy import gui_state
from typepyyy import main

try:
    import tkinter as tk
    from typepyyy import gui
except ImportError:
    tk = None  # type: ignore[assignment]
    gui = None  # type: ignore[assignment]

TEXT = "Academic integrity matters.\nSecond line."

CLI_EMIT_KEYS = (
    "emit", "doc_id", "emit_speed", "emit_max_gap_s", "headless",
    "browser_profile", "browser_channel", "editor_timeout_s",
)


@pytest.fixture
def dialogs(monkeypatch):
    """Capture messagebox calls instead of popping a (blocking) dialog."""
    if tk is None or gui is None:
        pytest.skip("tkinter is not available")
    calls = []
    monkeypatch.setattr(
        gui.messagebox, "showerror",
        lambda *a, **k: calls.append(("showerror", a, k)),
    )
    monkeypatch.setattr(
        gui.messagebox, "showwarning",
        lambda *a, **k: calls.append(("showwarning", a, k)),
    )
    monkeypatch.setattr(
        gui.messagebox, "showinfo",
        lambda *a, **k: calls.append(("showinfo", a, k)),
    )
    monkeypatch.setattr(
        gui.messagebox, "askyesno",
        lambda *a, **k: calls.append(("askyesno", a, k)) or True,
    )
    return calls


@pytest.fixture(scope="module")
def root():
    """One Tk interpreter for all window tests.

    Tk interpreters are cheap but not free - spinning up one per test on
    Windows intermittently fails with a TclError that looks like a missing
    display - so they all share this one.
    """
    if tk is None or gui is None:
        pytest.skip("tkinter is not available")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display available")
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def app(root, dialogs):
    """A real Application in the shared withdrawn window."""
    application = gui.Application(root)
    yield application
    application.destroy()


def pump(app, timeout=15.0):
    """Run the event loop until the worker's record has been drained."""
    root = app.winfo_toplevel()
    deadline = time.monotonic() + timeout
    while app._busy and time.monotonic() < deadline:
        root.update()
        time.sleep(0.01)
    return app._record


# --- parameter collection ----------------------------------------------------


def test_defaults_match_the_cli_parser():
    args = main.build_parser().parse_args(["-t", "x"])
    raw = gui_state.default_parameter_strings()
    assert raw["profile"] == args.profile
    kwargs = gui_state.collect_parameters(raw)
    # Every default the window ships, interpreted as the CLI would.
    assert kwargs == {
        "profile": args.profile,
        "seed": args.seed,
        "typo_rate": args.typo_rate,
        "typo_model": args.typo_model,
        "composition": args.composition,
        "r_burst_probability": args.r_burst_probability,
        "structural_revision_rate": args.structural_revision_rate,
        "session_chars": args.session_chars,
        "target_autocorrelation": args.target_autocorrelation,
        "fatigue_rate": args.fatigue_rate,
        "warmup_strength": args.warmup_strength,
        "familiarity_boost": args.familiarity_boost,
        "polling_hz": args.polling_hz,
    }


def test_a_bogus_typo_model_is_rejected_with_a_message():
    raw = gui_state.default_parameter_strings()
    raw["typo_model"] = "cognitive"
    with pytest.raises(ValueError, match="'neighbor' or 'rich'"):
        gui_state.collect_parameters(raw)


def test_collect_parameters_parses_every_field():
    raw = gui_state.default_parameter_strings()
    raw.update({
        "profile": "fast",
        "seed": "42",
        "typo_rate": "0.05",
        "typo_model": "Rich",
        "composition": "Essay",
        "r_burst_probability": "0.4",
        "structural_revision_rate": "0.0",
        "session_chars": "500",
        "target_autocorrelation": "0.2",
        "fatigue_rate": "0.1",
        "warmup_strength": "0.0",
        "familiarity_boost": "0.15",
        "polling_hz": "125",
    })
    assert gui_state.collect_parameters(raw) == {
        "profile": "fast",
        "seed": 42,
        "typo_rate": 0.05,
        "typo_model": "rich",
        "composition": "essay",
        "r_burst_probability": 0.4,
        "structural_revision_rate": 0.0,
        "session_chars": 500,
        "target_autocorrelation": 0.2,
        "fatigue_rate": 0.1,
        "warmup_strength": 0.0,
        "familiarity_boost": 0.15,
        "polling_hz": 125.0,
    }


@pytest.mark.parametrize(
    "key, bad, fragment",
    [
        ("seed", "four", "Seed"),
        ("polling_hz", "0.01", "Keyboard polling"),
        ("typo_rate", "1.5", "Typo rate"),
        ("typo_rate", "-0.1", "Typo rate"),
        ("typo_rate", "often", "Typo rate"),
        ("r_burst_probability", "2.0", "Revision probability"),
        ("r_burst_probability", "-1", "Revision probability"),
        ("structural_revision_rate", "1.5", "Structural revision rate"),
        ("structural_revision_rate", "-0.1", "Structural revision rate"),
        ("session_chars", "0", "Session length"),
        ("session_chars", "-100", "Session length"),
        ("session_chars", "1.5", "Session length"),
        # The timing engine requires [0, phi) with phi = 0.9, so 0.9 itself
        # is out - the dialog must catch this before generation does.
        ("target_autocorrelation", "0.9", "Rhythm autocorrelation"),
        ("target_autocorrelation", "-0.5", "Rhythm autocorrelation"),
        ("fatigue_rate", "-0.01", "Fatigue rate"),
        ("fatigue_rate", "fast", "Fatigue rate"),
        ("warmup_strength", "1.0", "Warmup strength"),
        ("warmup_strength", "-0.5", "Warmup strength"),
        ("familiarity_boost", "1.0", "Familiarity boost"),
        ("familiarity_boost", "-0.2", "Familiarity boost"),
    ],
)
def test_collect_parameters_rejects_out_of_range_values(key, bad, fragment):
    raw = gui_state.default_parameter_strings()
    raw[key] = bad
    with pytest.raises(ValueError, match=fragment):
        gui_state.collect_parameters(raw)


# --- format mapping ------------------------------------------------------------


@pytest.fixture
def record():
    return main.generate_full_output(TEXT, seed=1)


def test_gui_default_format_matches_the_cli_default():
    args = main.build_parser().parse_args(["-t", "x"])
    assert gui_state.DEFAULT_FORMAT == args.format


@pytest.mark.parametrize("fmt", ["json", "replay", "replay-full"])
def test_render_output_matches_the_cli_rendering(record, fmt):
    assert gui_state.render_output(record, fmt) == main.render_record(record, fmt)


def test_every_format_choice_matches_a_cli_format():
    parser = main.build_parser()
    format_action = next(a for a in parser._actions if a.dest == "format")
    for value, _label in gui_state.OUTPUT_FORMATS:
        assert value in format_action.choices
        assert value in gui_state.FORMAT_EXTENSIONS


def test_summary_line_matches_the_cli_verbose_format(record):
    stats = record["statistics"]
    expected = (
        f"{record['metadata']['input_chars']} chars, "
        f"{stats['keystrokes']} keystrokes, "
        f"{stats['backspaces']} backspaces, "
        f"{stats['session_gaps']} session gaps, "
        f"{stats['wpm_active']:.1f} WPM active, "
        f"lag-1 autocorrelation {stats['lag1_autocorrelation']:.3f}"
    )
    assert main.summary_line(record) == expected


# --- determinism wiring --------------------------------------------------------


def test_gui_code_path_reproduces_the_cli_record():
    raw = gui_state.default_parameter_strings()
    raw["seed"] = "42"
    kwargs = gui_state.collect_parameters(raw)
    via_gui = main.generate_full_output(TEXT, **kwargs)
    via_cli = main.generate_full_output(
        TEXT,
        profile="average",
        seed=42,
        session_chars=None,
        target_autocorrelation=None,
    )
    assert via_gui == via_cli


def test_the_same_seed_gives_the_same_record_twice():
    kwargs = gui_state.collect_parameters(
        {**gui_state.default_parameter_strings(), "seed": "7"}
    )
    assert main.generate_full_output(TEXT, **kwargs) == main.generate_full_output(
        TEXT, **kwargs
    )


# --- emission options ----------------------------------------------------------


def test_emission_off_by_default_like_the_cli():
    assert gui_state.collect_emit_options(gui_state.default_emit_options()) is None


def test_emit_namespace_matches_the_cli_parser_shape():
    raw = gui_state.default_emit_options()
    raw.update({
        "enabled": True,
        "target": "docs",
        "doc_id": "abc123",
        "emit_speed": "2.0",
        "emit_max_gap_s": "0.5",
        "headless": True,
        "browser_profile": "some-profile",
    })
    ns = gui_state.collect_emit_options(raw)
    cli = main.build_parser().parse_args([
        "-t", "x", "--emit", "docs", "--doc-id", "abc123",
        "--emit-speed", "2.0", "--emit-max-gap-s", "0.5", "--headless",
        "--browser-profile", "some-profile",
        "--browser-channel", "chrome",
    ])
    assert vars(ns) == {key: getattr(cli, key) for key in CLI_EMIT_KEYS}


def test_emit_desktop_needs_no_doc_id():
    raw = gui_state.default_emit_options()
    raw.update({"enabled": True, "target": "desktop"})
    ns = gui_state.collect_emit_options(raw)
    assert ns.emit == "desktop"
    assert ns.doc_id is None


@pytest.mark.parametrize(
    "patch, fragment",
    [
        ({"target": "docs", "doc_id": "   "}, "Doc ID"),
        ({"emit_speed": "0"}, "Emission speed"),
        ({"emit_speed": "-2"}, "Emission speed"),
        ({"emit_speed": "quick"}, "Emission speed"),
        ({"emit_max_gap_s": "-0.1"}, "Silence cap"),
        ({"emit_max_gap_s": "soon"}, "Silence cap"),
    ],
)
def test_collect_emit_options_rejects_bad_values(patch, fragment):
    raw = gui_state.default_emit_options()
    raw.update({"enabled": True, "target": "docs", "doc_id": "abc123"})
    raw.update(patch)
    with pytest.raises(ValueError, match=fragment):
        gui_state.collect_emit_options(raw)


def test_browser_profile_default_is_writable_user_storage():
    from typepyyy.presets import get_default_browser_profile_dir

    assert gui_state.default_emit_options()["browser_profile"] == str(
        get_default_browser_profile_dir()
    )


# --- emitter availability ------------------------------------------------------


def _fake_find_spec(available):
    return lambda module: object() if module in available else None


def test_emit_support_reports_installed_extras(monkeypatch):
    monkeypatch.setattr(
        gui_state.importlib.util, "find_spec", _fake_find_spec({"playwright", "pynput"})
    )
    support = gui_state.emit_support()
    assert support == {"docs": (True, ""), "desktop": (True, "")}


def test_emit_support_points_at_the_pip_command_when_missing(monkeypatch):
    monkeypatch.setattr(gui_state.importlib.util, "find_spec", _fake_find_spec(set()))
    support = gui_state.emit_support()
    for target in ("docs", "desktop"):
        available, install = support[target]
        assert not available
        assert "pip install" in install


# --- the window itself ---------------------------------------------------------


@pytest.mark.gui
def test_window_builds_with_cli_defaults(app):
    assert app.profile.get() == "average"
    assert app.format.get() == gui.DEFAULT_FORMAT
    assert app._record is None
    # Emission is off and its controls start disabled, like the CLI.
    assert app.emit_enabled.get() is False
    assert str(app._doc_id_entry.cget("state")) == "disabled"
    assert str(app._speed_entry.cget("state")) == "disabled"


@pytest.mark.gui
def test_a_bad_parameter_shows_a_dialog_and_does_not_start_work(app, dialogs):
    app.rows["typo_rate"].variable.set("9")
    app._generate()
    assert [kind for kind, *_ in dialogs] == ["showerror"]
    assert "Typo rate" in dialogs[0][1][1]
    assert app._busy is False
    assert app._record is None


@pytest.mark.gui
def test_emitting_without_a_doc_id_shows_a_dialog(app, dialogs):
    app.set_emit_support({"docs": (True, ""), "desktop": (True, "")})
    app.emit_enabled.set(True)
    app.emit_target.set("docs")
    app._generate()
    assert [kind for kind, *_ in dialogs] == ["showerror"]
    assert "Doc ID" in dialogs[0][1][1]
    assert app._busy is False


@pytest.mark.gui
def test_emit_controls_follow_availability(app):
    app.set_emit_support({
        "docs": (True, ""),
        "desktop": (False, "pip install '.[desktop]'"),
    })
    app.emit_enabled.set(True)

    app.emit_target.set("docs")
    app._update_emit_state()
    assert str(app._doc_id_entry.cget("state")) == "normal"
    assert str(app._speed_entry.cget("state")) == "normal"

    # Picking an uninstalled target disables its controls and says why.
    app.emit_target.set("desktop")
    app._update_emit_state()
    assert str(app._doc_id_entry.cget("state")) == "disabled"
    assert str(app._speed_entry.cget("state")) == "disabled"
    assert "pip install" in app._emit_hint_var.get()


@pytest.mark.gui
def test_emit_controls_sleep_while_the_checkbox_is_off(app):
    app.set_emit_support({"docs": (True, ""), "desktop": (True, "")})
    app.emit_enabled.set(False)
    app._update_emit_state()
    for widget in (
        app._emit_target_combo,
        app._doc_id_entry,
        app._speed_entry,
        app._gap_entry,
        app._headless_check,
        app._profile_entry,
        app._profile_browse,
    ):
        assert str(widget.cget("state")) == "disabled"


@pytest.mark.gui
def test_desktop_target_disables_the_docs_only_fields(app):
    app.set_emit_support({"docs": (True, ""), "desktop": (True, "")})
    app.emit_enabled.set(True)
    app.emit_target.set("desktop")
    app._update_emit_state()
    assert str(app._speed_entry.cget("state")) == "normal"
    assert str(app._gap_entry.cget("state")) == "normal"
    for widget in (app._doc_id_entry, app._headless_check, app._profile_entry):
        assert str(widget.cget("state")) == "disabled"


@pytest.mark.gui
def test_generation_through_the_window_matches_the_cli(app, dialogs):
    app.rows["seed"].variable.set("11")
    app._generate()
    got = pump(app)
    assert got is not None, (
        f"no result pumped; dialogs={dialogs} busy={app._busy} "
        f"queued={app._results.qsize()} params={app._raw_parameters()!r}"
    )
    assert dialogs == []
    assert app._record == main.generate_full_output(gui.DEFAULT_TEXT, seed=11)
    assert "keystrokes" in app.status.get()
    assert gui.summary_line(app._record) in app.log.get("1.0", "end")
    assert app._busy is False
    # The preview shows the selected format and Save becomes available.
    assert app._record["target_text"] == gui.DEFAULT_TEXT
    assert len(app.output.get("1.0", "end").strip()) > 0
    assert str(app.save_button.cget("state")) == "normal"


@pytest.mark.gui
def test_gui_stop_button_signals_abort_and_disables_itself(app):
    app._stop_requested.clear()
    app.stop_button.configure(state="normal")
    app._stop()
    assert app._stop_requested.is_set() is True
    assert str(app.stop_button.cget("state")) == "disabled"
    assert app.status.get() == "Stopping replay…"


@pytest.mark.gui
def test_gui_replay_preserves_record_and_enables_save_on_abort(app, monkeypatch):
    def fake_emit(record, emit_ns, should_abort=None, on_status=None):
        if on_status:
            on_status("Dispatching test keystrokes…")
        return {
            "emitter": "desktop",
            "dispatched": 12,
            "aborted": True,
            "duration_s": 0.4,
        }

    monkeypatch.setattr(gui, "emit_record", fake_emit)
    app.set_emit_support({"docs": (True, ""), "desktop": (True, "")})
    app.emit_enabled.set(True)
    app.emit_target.set("desktop")
    app._update_emit_state()
    app.rows["seed"].variable.set("5")

    app._generate()
    pump(app)

    assert app._busy is False
    assert app._record is not None
    assert app._record["target_text"] == gui.DEFAULT_TEXT
    assert str(app.save_button.cget("state")) == "normal"
    assert str(app.stop_button.cget("state")) == "disabled"
    assert str(app.generate_button.cget("state")) == "normal"
    assert "Replay stopped. Record available to save." in app.status.get()
    assert "Dispatching test keystrokes…" in app.log.get("1.0", "end")
    assert len(app.output.get("1.0", "end").strip()) > 0


@pytest.mark.gui
def test_gui_replay_preserves_record_and_shows_dialog_on_emission_error(
    app, dialogs, monkeypatch
):
    def fake_emit_fail(record, emit_ns, should_abort=None, on_status=None):
        if on_status:
            on_status("Connecting to target editor…")
        raise RuntimeError("simulated editor connection failure")

    monkeypatch.setattr(gui, "emit_record", fake_emit_fail)
    app.set_emit_support({"docs": (True, ""), "desktop": (True, "")})
    app.emit_enabled.set(True)
    app.emit_target.set("desktop")
    app._update_emit_state()
    app.rows["seed"].variable.set("6")

    app._generate()
    pump(app)

    assert app._busy is False
    assert app._record is not None
    assert app._record["target_text"] == gui.DEFAULT_TEXT
    assert str(app.save_button.cget("state")) == "normal"
    assert str(app.stop_button.cget("state")) == "disabled"
    assert str(app.generate_button.cget("state")) == "normal"

    assert len(dialogs) == 1
    kind, args, _ = dialogs[0]
    assert kind == "showerror"
    assert args[0] == "Replay failed"
    assert "simulated editor connection failure" in args[1]
    assert "The generated record is still available to save." in args[1]

    assert "Replay failed. The generated record is still available to save." in app.status.get()
    assert len(app.output.get("1.0", "end").strip()) > 0


@pytest.mark.gui
def test_gui_replay_completion_updates_status_and_enables_save(app, monkeypatch):
    def fake_emit_success(record, emit_ns, should_abort=None, on_status=None):
        return {
            "emitter": "desktop",
            "dispatched": 40,
            "aborted": False,
            "duration_s": 1.0,
        }

    monkeypatch.setattr(gui, "emit_record", fake_emit_success)
    app.set_emit_support({"docs": (True, ""), "desktop": (True, "")})
    app.emit_enabled.set(True)
    app.emit_target.set("desktop")
    app._update_emit_state()
    app.rows["seed"].variable.set("7")

    app._generate()
    pump(app)

    assert app._busy is False
    assert app._record is not None
    assert "Replay complete. Record available to save." in app.status.get()
    assert str(app.save_button.cget("state")) == "normal"
    assert str(app.stop_button.cget("state")) == "disabled"
    assert str(app.generate_button.cget("state")) == "normal"


@pytest.mark.gui
def test_gui_close_sets_stop_event(app, monkeypatch):
    # Keep the shared Tk interpreter alive for fixture teardown.
    monkeypatch.setattr(app.winfo_toplevel(), "destroy", lambda: None)
    app._stop_requested.clear()
    app.close()
    assert app._stop_requested.is_set() is True


@pytest.mark.gui
def test_setup_applies_live_settings_without_replacing_text(app):
    app.text_input.delete("1.0", "end")
    app.text_input.insert("1.0", "My own paragraph.")
    app.setup.set("Confirmed Google Docs")
    app._apply_setup()
    assert app._current_text() == "My own paragraph."
    options = gui.collect_emit_options(app._raw_emit_options())
    assert options.emit == "desktop"
    assert options.emit_speed == 2.5
    assert app.rows["seed"].variable.get() == "23"
    assert "type" in app.generate_button.cget("text")
    app.setup.set("Preview only")
    app._apply_setup()
    assert gui.collect_emit_options(app._raw_emit_options()) is None


@pytest.mark.gui
def test_setup_example_is_explicit(app):
    app.setup.set("Quick editor check")
    app._apply_setup()
    assert app._current_text() == gui.DEFAULT_TEXT
    app._use_example()
    assert app._current_text().startswith("Hello Google Docs!")


@pytest.mark.gui
def test_gui_close_while_busy_cancels_drain_and_suppresses_post_close_dialogs(
    app, dialogs, monkeypatch
):
    import threading

    entered = threading.Event()
    gate = threading.Event()

    def slow_emit(*_a, **_k):
        entered.set()
        gate.wait(timeout=2.0)
        raise RuntimeError("late error after close")

    monkeypatch.setattr(gui, "emit_record", slow_emit)
    destroyed = []
    monkeypatch.setattr(app.winfo_toplevel(), "destroy", lambda: destroyed.append(True))

    app.set_emit_support({"docs": (True, ""), "desktop": (True, "")})
    app.emit_enabled.set(True)
    app.emit_target.set("desktop")
    app._update_emit_state()
    app._generate()

    # Worker must not capture a bound reference to `app`.
    worker = app._worker_thread
    assert worker is not None
    assert worker._target is gui._run_worker
    # Wait until the worker is actually inside slow_emit before closing so
    # close() exercises the busy-worker deferral path deterministically.
    assert entered.wait(timeout=5.0), "worker did not enter slow_emit"

    app.close()
    assert app._closing is True
    assert app._drain_job is None
    assert app._close_job is not None
    assert destroyed == []
    gate.set()
    worker.join(timeout=5.0)
    app._drain()
    # No modal dialog may appear after close().
    assert dialogs == []
    # Once the worker has exited, the deferred close completes cleanly.
    app.close()
    assert destroyed == [True]
    assert app._worker_thread is None


@pytest.mark.gui
def test_gui_save_handles_directory_and_avoids_cli_force_wording(
    app, dialogs, monkeypatch, tmp_path
):
    app._record = main.generate_full_output("Hello.", seed=1)
    monkeypatch.setattr(
        gui.filedialog, "asksaveasfilename", lambda **_k: str(tmp_path)
    )
    app._save()
    assert dialogs and dialogs[-1][0] == "showerror"
    assert "directory" in dialogs[-1][1][1].lower()

    existing = tmp_path / "taken.json"
    existing.write_text("old", encoding="utf-8")
    monkeypatch.setattr(
        gui.filedialog, "asksaveasfilename", lambda **_k: str(existing)
    )
    # Simulate race where FileExistsError is raised inside write_output.
    monkeypatch.setattr(
        gui, "write_output",
        lambda *_a, **_k: (_ for _ in ()).throw(FileExistsError("exists")),
    )
    app.overwrite_var.set(True)
    app._save()
    assert "--force" not in dialogs[-1][1][1]
    assert "Overwrite existing files" in dialogs[-1][1][1]


# --- gui_state isolation, 5 profiles, Summary tab, QoL & reliability ---------


def test_gui_state_is_tk_and_emitter_free():
    from typepyyy import timing_engine as te

    assert gui_state.PROFILES == te.PROFILE_NAMES
    assert gui_state.default_mono_font("win32") == ("Consolas", 10)
    assert gui_state.default_mono_font("darwin") == ("Menlo", 10)
    assert gui_state.default_mono_font("linux") == ("DejaVu Sans Mono", 10)

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, typepyyy.gui_state; "
                "assert 'tkinter' not in sys.modules; "
                "assert 'typepyyy.docs_emitter' not in sys.modules; "
                "assert 'typepyyy.desktop_emitter' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.gui
def test_five_profiles_and_live_profile_hint(app):
    from typepyyy import timing_engine as te

    assert tuple(app._profile_combo.cget("values")) == te.PROFILE_NAMES
    assert app.profile_hint.get() == te.get_profile("average").description

    for name in te.PROFILE_NAMES:
        app.profile.set(name)
        assert app.profile_hint.get() == te.get_profile(name).description

    app.setup.set("Novice careful draft")
    app._apply_setup()
    assert app.profile.get() == "novice"
    assert app.rows["typo_model"].variable.get() == "rich"
    assert app.profile_hint.get() == te.get_profile("novice").description


@pytest.mark.gui
def test_changing_setup_keeps_editor_and_missing_support_is_actionable(app, dialogs):
    app.set_emit_support({"docs": (False, "pip install .[docs]"), "desktop": (True, "")})
    app.emit_target.set("docs")
    app.doc_id.set("Scratch")
    app.setup.set("Essay drafting")
    app._apply_setup()
    assert app.emit_target.get() == "docs" and app.doc_id.get() == "Scratch"
    assert app.rows["composition"].variable.get() == "essay"
    assert str(app.rows["composition"].entry.cget("state")) == "readonly"
    assert not app.emit_enabled.get()
    app.setup.set("Confirmed Google Docs")
    app._apply_setup()
    assert app.emit_enabled.get() and app.emit_target.get() == "docs"
    app.doc_id.set("")
    app._generate()
    assert not app._busy and "pip install .[docs]" in dialogs[-1][1][1]
    assert "not installed" in app._emit_hint_var.get()
    assert not app._available_emit_options()["enabled"]


@pytest.mark.gui
def test_typo_model_is_readonly_combobox_even_after_busy_cycle(app):
    row = app.rows["typo_model"]
    assert isinstance(row.entry, gui.ttk.Combobox)
    assert tuple(row.entry.cget("values")) == ("neighbor", "rich")
    assert str(row.entry.cget("state")) == "readonly"

    app._set_busy_controls(True)
    assert str(row.entry.cget("state")) == "disabled"
    app._set_busy_controls(False)
    assert str(row.entry.cget("state")) == "readonly"
    assert str(app.rows["seed"].entry.cget("state")) == "normal"


@pytest.mark.gui
def test_summary_tab_copy_seed_and_copy_output(app, dialogs):
    tab_titles = [app._result_tabs.tab(i, "text") for i in range(app._result_tabs.index("end"))]
    assert "Preview" in tab_titles
    assert "Summary" in tab_titles
    assert "Log" in tab_titles
    assert str(app.copy_seed_button.cget("state")) == "disabled"
    assert str(app.copy_output_button.cget("state")) == "disabled"

    app.rows["seed"].variable.set("42")
    app._generate()
    pump(app)
    assert dialogs == []

    summary_content = app.summary_text.get("1.0", "end")
    assert "Profile:" in summary_content
    assert "Seed: 42" in summary_content
    assert "Timing (ms):" in summary_content
    assert "Replay est.:" in summary_content
    assert str(app.copy_seed_button.cget("state")) == "normal"
    assert str(app.copy_output_button.cget("state")) == "normal"

    app._copy_seed()
    assert app.clipboard_get() == "42"
    app._copy_output()
    assert '"target_text"' in app.clipboard_get()


@pytest.mark.gui
def test_live_pre_gen_and_exact_post_gen_duration_estimates(app):
    from typepyyy import diagnostics

    app.set_emit_support({"docs": (True, ""), "desktop": (True, "")})
    app.emit_enabled.set(True)
    app.emit_target.set("desktop")
    app._update_emit_state()

    # Pre-generation estimate appears in both footer and Live replay hint.
    assert "characters" in app.char_count.get()
    assert "est. ~" in app.char_count.get()
    assert "Estimated replay duration: ~" in app._emit_hint_var.get()
    assert "5s countdown" in app._emit_hint_var.get()

    app.profile.set("novice")
    novice_footer = app.char_count.get()
    app.profile.set("expert")
    expert_footer = app.char_count.get()
    assert novice_footer != expert_footer

    # Post-generation switches to exact replay duration matching diagnostics.
    app.emit_enabled.set(False)
    app._update_emit_state()
    app.rows["seed"].variable.set("12")
    app._generate()
    pump(app)

    exact_1x = diagnostics.format_duration_human(
        diagnostics.estimate_replay_duration_s(app._record, speed=1.0)
    )
    assert f"replay {exact_1x}" in app.char_count.get()

    app.emit_enabled.set(True)
    app.emit_target.set("desktop")
    app.emit_speed.set("2.0")
    app._update_emit_state()
    exact_desktop_2x = diagnostics.format_duration_human(
        diagnostics.estimate_replay_duration_s(
            app._record, speed=2.0, initial_delay_s=5.0
        )
    )
    assert f"Exact replay duration: {exact_desktop_2x}" in app._emit_hint_var.get()


@pytest.mark.gui
def test_reset_defaults_restores_all_model_parameters(app):
    from typepyyy import timing_engine as te

    app.profile.set("expert")
    app.rows["seed"].variable.set("999")
    app.rows["typo_rate"].variable.set("0.25")
    app.rows["typo_model"].variable.set("rich")
    app.rows["fatigue_rate"].variable.set("0.09")

    app._reset_defaults()

    defaults = gui.default_parameter_strings()
    assert app.profile.get() == defaults["profile"]
    assert app.profile_hint.get() == te.get_profile(defaults["profile"]).description
    for key, row in app.rows.items():
        assert row.variable.get() == defaults[key]


@pytest.mark.gui
def test_replay_record_replays_existing_record_without_regenerating(
    app, dialogs, monkeypatch
):
    assert str(app.replay_button.cget("state")) == "disabled"
    app.rows["seed"].variable.set("15")
    app._generate()
    original_record = pump(app)
    assert original_record is not None

    # Enable desktop replay -> Replay record button activates.
    app.set_emit_support({"docs": (True, ""), "desktop": (True, "")})
    app.emit_enabled.set(True)
    app.emit_target.set("desktop")
    app._update_emit_state()
    assert str(app.replay_button.cget("state")) == "normal"

    import threading

    seen = {}
    entered = threading.Event()
    gate = threading.Event()

    def fail_generate(**_kwargs):
        raise AssertionError("generate_full_output must not be called by Replay record")

    def fake_emit(record, emit_ns, should_abort=None, on_status=None):
        seen["record"] = record
        seen["speed"] = emit_ns.emit_speed
        entered.set()
        gate.wait(timeout=5.0)
        return {"emitter": "desktop", "dispatched": 10, "aborted": False, "duration_s": 0.2}

    monkeypatch.setattr(gui, "generate_full_output", fail_generate)
    monkeypatch.setattr(gui, "emit_record", fake_emit)

    app.emit_speed.set("2.0")
    app._replay_record()
    assert app._worker_thread is not None
    assert entered.wait(timeout=5.0)
    assert app._worker_thread._target is gui._run_worker
    gate.set()
    pump(app)

    assert dialogs == []
    assert seen["record"] is original_record
    assert seen["speed"] == 2.0
    assert "Replay complete. Record available to save." in app.status.get()


@pytest.mark.gui
def test_stale_run_id_messages_are_ignored_and_live_worker_blocks_reentry(app, dialogs):
    import threading

    app._run_id = 5
    # Enqueue stale messages from an earlier run_id.
    app._results.put((4, "status", "stale status", None))
    app._results.put((4, "error", RuntimeError("stale error"), None))
    app._drain()
    assert dialogs == []
    assert app.status.get() != "stale status"

    # Refuse _generate() while a worker thread is still alive even if _busy is False.
    release = threading.Event()
    blocker = threading.Thread(target=release.wait, args=(5.0,), daemon=True)
    blocker.start()
    try:
        app._busy = False
        app._worker_thread = blocker
        app._generate()
        assert app._worker_thread is blocker
        assert app._busy is False
    finally:
        release.set()
        blocker.join(timeout=5.0)
        app._worker_thread = None


@pytest.mark.gui
def test_large_file_load_requires_confirmation(app, monkeypatch, tmp_path):
    big = tmp_path / "huge.txt"
    big.write_text("a" * (gui.LARGE_FILE_CONFIRM_CHARS + 10), encoding="utf-8")
    monkeypatch.setattr(gui.filedialog, "askopenfilename", lambda **_k: str(big))

    # Declining confirmation leaves editor text unchanged.
    prompts = []
    monkeypatch.setattr(
        gui.messagebox,
        "askyesno",
        lambda *a, **k: prompts.append(a) or False,
    )
    app._load_file()
    assert len(prompts) == 1
    assert "Large file" in prompts[0][0]
    assert app._current_text() == gui.DEFAULT_TEXT

    # Accepting confirmation loads the file.
    monkeypatch.setattr(gui.messagebox, "askyesno", lambda *a, **k: True)
    app._load_file()
    assert len(app._current_text()) == gui.LARGE_FILE_CONFIRM_CHARS + 10


@pytest.mark.gui
def test_validation_error_jumps_to_offending_tab(app, dialogs):
    # Start on Text tab; bad model parameter jumps to Model tab.
    app._settings.select(app._input_page)
    app.rows["typo_rate"].variable.set("9")
    app._generate()
    assert app._settings.select() == str(app._model_page)
    assert dialogs[-1][0] == "showerror"
    assert dialogs[-1][1][0] == "Check the parameters"

    # Fix model parameter, switch to Text tab, bad Docs config jumps to Live replay tab.
    app.rows["typo_rate"].variable.set("0.03")
    app._settings.select(app._input_page)
    app.set_emit_support({"docs": (True, ""), "desktop": (True, "")})
    app.emit_enabled.set(True)
    app.emit_target.set("docs")
    app.doc_id.set("")
    app._generate()
    assert app._settings.select() == str(app._replay_page)
    assert dialogs[-1][0] == "showerror"
    assert "Doc ID" in dialogs[-1][1][1]


@pytest.mark.gui
def test_destroying_child_widget_does_not_trigger_app_destroy(app):
    temp_label = gui.ttk.Label(app, text="ephemeral")
    temp_label.destroy()
    app.winfo_toplevel().update()
    assert app._closing is False
    assert len(app.rows) == len(gui.GENERATOR_FIELDS)


def test_estimate_duration_for_gui_invalidates_stale_exact_duration_on_model_edits():
    from typepyyy import gui_state

    text = "Short sample paragraph for duration estimate invalidation."
    raw_params = gui_state.default_parameter_strings()
    raw_emit = gui_state.default_emit_options()
    rec = main.generate_full_output(text, **gui_state.collect_parameters(raw_params))

    exact_s, is_exact = gui_state.estimate_duration_for_gui(
        text, raw_params, raw_emit, record=rec
    )
    assert is_exact is True
    assert exact_s > 0.0

    # Equivalent formatting / case still matches the cached record.
    equiv = dict(raw_params, typo_rate="0.030", typo_model="Neighbor")
    equiv_s, equiv_exact = gui_state.estimate_duration_for_gui(
        text, equiv, raw_emit, record=rec
    )
    assert equiv_exact is True
    assert equiv_s == pytest.approx(exact_s)

    # Editing any of the four model parameters must invalidate the stale exact
    # duration and fall back to a live heuristic estimate.
    for key, edited_value in (
        ("typo_rate", "0.15"),
        ("typo_model", "rich"),
        ("r_burst_probability", "0.55"),
        ("structural_revision_rate", "0.35"),
    ):
        changed = dict(raw_params, **{key: edited_value})
        est_s, changed_exact = gui_state.estimate_duration_for_gui(
            text, changed, raw_emit, record=rec
        )
        assert changed_exact is False, f"{key}={edited_value!r} should invalidate exact duration"
        assert est_s > 0.0


@pytest.mark.gui
def test_control_return_on_text_input_triggers_generate_and_breaks_without_newline(
    app, monkeypatch
):
    import sys

    app.text_input.delete("1.0", "end")
    app.text_input.insert("1.0", "Keep single line")
    calls: list[str] = []
    monkeypatch.setattr(app, "_generate", lambda: calls.append("generate"))

    # Widget bindtag must precede the Text class so returning "break" blocks
    # Tk's built-in <Return> handler from inserting a stray newline.
    tags = app.text_input.bindtags()
    assert tags.index(str(app.text_input)) < tags.index("Text")

    sequences = ["<Control-Return>"]
    if sys.platform == "darwin":
        sequences.append("<Command-Return>")

    for idx, seq in enumerate(sequences, start=1):
        script = app.text_input.bind(seq)
        assert script, f"{seq} must be bound directly on text_input"
        assert '"break"' in script
        tokens = script.split("[", 1)[1].split("]", 1)[0].split()
        cmd_name = tokens[0]
        args = [str(app.text_input) if tok == "%W" else "0" for tok in tokens[1:]]
        result = app.text_input.tk.call(cmd_name, *args)
        assert result == "break"
        assert len(calls) == idx
        assert app._current_text() == "Keep single line"
        assert "\n" not in app._current_text()


@pytest.mark.gui
def test_gui_live_traces_invalidate_exact_footer_when_typo_controls_change(app):
    app.rows["seed"].variable.set("19")
    app._generate()
    pump(app)
    assert "replay " in app.char_count.get()

    app.rows["typo_rate"].variable.set("0.20")
    assert "est. ~" in app.char_count.get()

    app.rows["typo_rate"].variable.set(gui.default_parameter_strings()["typo_rate"])
    assert "replay " in app.char_count.get()

    app.rows["typo_model"].variable.set("rich")
    assert "est. ~" in app.char_count.get()


# --- desktop validation, 11-field stale detection, geometry & worker tests ---


def test_desktop_mode_ignores_disabled_docs_only_fields():
    raw = gui_state.default_emit_options()
    raw.update({
        "enabled": True,
        "target": "desktop",
        "doc_id": "   ",
        "headless": True,
        "browser_profile": "",
        "browser_channel": "not-a-browser",
        "editor_timeout_s": "-999",
    })
    ns = gui_state.collect_emit_options(raw)
    assert ns is not None
    assert ns.emit == "desktop"
    assert ns.doc_id is None
    assert ns.headless is False
    assert ns.browser_channel == gui_state.DEFAULT_GUI_BROWSER_CHANNEL
    assert ns.editor_timeout_s == 300.0


def test_collect_emit_options_enforces_safe_bounds_and_normalizes_negative_zero():
    for patch, fragment in (
        ({"emit_speed": "1e-310"}, "Emission speed"),
        ({"emit_speed": "1e306"}, "Emission speed"),
        ({"emit_max_gap_s": "1e306"}, "Silence cap"),
        ({"editor_timeout_s": "0.5"}, "Editor timeout"),
        ({"editor_timeout_s": "1e306"}, "Editor timeout"),
    ):
        raw = gui_state.default_emit_options()
        raw.update({"enabled": True, "target": "docs", "doc_id": "abc123"})
        raw.update(patch)
        with pytest.raises(ValueError, match=fragment):
            gui_state.collect_emit_options(raw)

    raw_zero = gui_state.default_emit_options()
    raw_zero.update({"enabled": True, "target": "desktop", "emit_max_gap_s": "-0.0"})
    ns = gui_state.collect_emit_options(raw_zero)
    assert ns is not None
    assert ns.emit_max_gap_s == 0.0
    assert math.copysign(1.0, ns.emit_max_gap_s) > 0.0


def test_record_matches_inputs_checks_text_and_all_eleven_generator_fields():
    text = "Short sample paragraph for verifying all eleven model fields."
    raw_params = gui_state.default_parameter_strings()
    raw_params.update({"seed": "42", "session_chars": "200", "target_autocorrelation": "0.25"})
    raw_emit = gui_state.default_emit_options()
    rec = main.generate_full_output(text, **gui_state.collect_parameters(raw_params))

    assert gui_state.record_matches_inputs(rec, text, raw_params) is True
    assert gui_state.estimate_duration_for_gui(text, raw_params, raw_emit, record=rec)[1] is True

    # Editing text invalidates match.
    assert gui_state.record_matches_inputs(rec, text + "!", raw_params) is False

    # Editing ANY of the 11 generator fields invalidates both record_matches_inputs and is_exact.
    edits = (
        ("profile", "fast"),
        ("typo_model", "rich"),
        ("typo_rate", "0.12"),
        ("r_burst_probability", "0.50"),
        ("structural_revision_rate", "0.30"),
        ("seed", "99"),
        ("session_chars", "300"),
        ("session_chars", ""),
        ("target_autocorrelation", "0.40"),
        ("target_autocorrelation", ""),
        ("fatigue_rate", "0.08"),
        ("warmup_strength", "0.25"),
        ("familiarity_boost", "0.20"),
        ("polling_hz", "125"),
    )
    for key, value in edits:
        changed = dict(raw_params, **{key: value})
        assert gui_state.record_matches_inputs(rec, text, changed) is False, (
            f"{key}={value!r} should invalidate record match"
        )
        _dur, is_exact = gui_state.estimate_duration_for_gui(
            text, changed, raw_emit, record=rec
        )
        assert is_exact is False, f"{key}={value!r} should invalidate exact duration"

    # Unparseable field values also invalidate cleanly without raising.
    assert gui_state.record_matches_inputs(
        rec, text, dict(raw_params, fatigue_rate="invalid")
    ) is False


def test_format_char_count_status_and_emit_hint_wording_and_staleness():
    text = "One two three four."
    raw_params = gui_state.default_parameter_strings()
    raw_params["seed"] = "7"
    raw_emit = gui_state.default_emit_options()
    raw_emit.update({"enabled": True, "target": "desktop"})
    support = {"docs": (True, ""), "desktop": (True, "")}

    # Exact word count must never carry a misleading "~" prefix.
    pre_status = gui_state.format_char_count_status(text, raw_params, raw_emit)
    assert "| 4 words |" in pre_status
    assert "~4 words" not in pre_status
    assert "est. ~" in pre_status

    rec = main.generate_full_output(text, **gui_state.collect_parameters(raw_params))
    exact_hint = gui_state.format_emit_hint(
        raw_emit, support, text, raw_params, record=rec
    )
    assert "Exact replay duration:" in exact_hint
    assert "out of date" not in exact_hint

    # Changing a parameter or text marks the existing record out of date.
    stale_hint = gui_state.format_emit_hint(
        raw_emit, support, text + " Five.", raw_params, record=rec
    )
    assert "Estimated replay duration: ~" in stale_hint
    assert "out of date" in stale_hint


def test_compute_window_geometry_clamps_for_small_high_dpi_screens():
    assert gui_state.compute_window_geometry(1920, 1080) == (760, 620, 1000, 780)
    min_w, min_h, width, height = gui_state.compute_window_geometry(853, 480)
    assert min_w == 760
    assert min_h == 420
    assert width <= 853 and height <= 480

    min_w2, min_h2, width2, height2 = gui_state.compute_window_geometry(640, 480)
    assert min_w2 == 640
    assert min_h2 == 420
    assert width2 <= 640 and height2 <= 480

    # Extremely small screens (screen_h < 400) must still clamp min_h <= screen_h.
    min_w3, min_h3, width3, height3 = gui_state.compute_window_geometry(320, 300)
    assert min_w3 == 320
    assert min_h3 == 300
    assert width3 == 320 and height3 == 300


def test_gui_worker_and_tk_exception_handler_via_stubbed_tkinter():
    """Exercise gui._run_worker and _install_tk_exception_handler without _tkinter."""
    import os
    from pathlib import Path

    src_root = str(Path(__file__).resolve().parent.parent / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = (
        f"{src_root}{os.pathsep}{env['PYTHONPATH']}"
        if env.get("PYTHONPATH")
        else src_root
    )
    script = r"""
import argparse
import io
import queue
import sys
import threading
import types

# Install lightweight tkinter stub so typepyyy.gui imports headlessly.
tk_mod = types.ModuleType("tkinter")
tk_mod.TclError = type("TclError", (Exception,), {})
tk_mod.Tk = type("Tk", (), {})
tk_mod.Widget = type("Widget", (), {})
tk_mod.Event = type("Event", (), {})
tk_mod.Variable = type("Variable", (), {})
ttk_mod = types.ModuleType("tkinter.ttk")
ttk_mod.Frame = type("Frame", (), {})
fd_mod = types.ModuleType("tkinter.filedialog")
mb_mod = types.ModuleType("tkinter.messagebox")
mb_calls = []
mb_mod.showerror = lambda *a, **k: mb_calls.append((a, k))
tk_mod.ttk = ttk_mod
tk_mod.filedialog = fd_mod
tk_mod.messagebox = mb_mod
sys.modules["tkinter"] = tk_mod
sys.modules["tkinter.ttk"] = ttk_mod
sys.modules["tkinter.filedialog"] = fd_mod
sys.modules["tkinter.messagebox"] = mb_mod

from typepyyy import gui

# 1. Preview generation emits record then done.
q = queue.Queue()
stop = threading.Event()
gui._run_worker(q, stop, "Hello worker.", {"profile": "average", "seed": 1}, None, "json", run_id=10)
items = [q.get_nowait(), q.get_nowait()]
assert items[0][0] == 10 and items[0][1] == "record" and items[0][3] is False
assert items[1] == (10, "done", None, None)
record = items[0][2][0]

# 2. Pre-aborted replay skips emit_record cleanly.
q2 = queue.Queue()
stop2 = threading.Event()
stop2.set()
emit_ns = argparse.Namespace(emit="desktop", emit_speed=1.0, emit_max_gap_s=None)
gui._run_worker(q2, stop2, "Hello worker.", {}, emit_ns, "json", run_id=11, existing_record=record)
item = q2.get_nowait()
assert item[0] == 11 and item[1] == "done" and item[3]["aborted"] is True

# 3. Emission error emits emission_error without crashing.
q3 = queue.Queue()
stop3 = threading.Event()
gui.emit_record = lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("emit boom"))
gui._run_worker(q3, stop3, "Hello worker.", {}, emit_ns, "json", run_id=12, existing_record=record)
status_item = q3.get_nowait()
err_item = q3.get_nowait()
assert status_item[1] == "status"
assert err_item[0] == 12 and err_item[1] == "emission_error" and "emit boom" in str(err_item[2])

# 4. _install_tk_exception_handler logs UTC ISO-8601 timestamp + traceback.
buf = io.StringIO()
sys.stderr = buf
root = types.SimpleNamespace()
gui._install_tk_exception_handler(root)
try:
    raise ValueError("tk callback boom")
except ValueError:
    root.report_callback_exception(*sys.exc_info())
stderr_out = buf.getvalue()
assert "Unhandled Tk exception" in stderr_out
assert "T" in stderr_out and "tk callback boom" in stderr_out
assert mb_calls and "tk callback boom" in mb_calls[0][0][1]

# 5. Application._drain() UI-error recovery never lets secondary UI failures
# escape or unlock controls while a worker thread is still alive.
class _DummyButton:
    def __init__(self):
        self.states = []
    def configure(self, **kw):
        self.states.append(kw.get("state"))

class _FakeApp:
    _drain = gui.Application._drain
    _worker_alive = gui.Application._worker_alive

    def __init__(self):
        self._drain_job = None
        self._closing = False
        self._busy = True
        self._recovering_from_ui_error = False
        self._run_id = 1
        self._stop_requested = threading.Event()
        self._worker_thread = None
        self._results = queue.Queue()
        self.stop_button = _DummyButton()
        self.busy_calls = []
        self.after_calls = []
        self.status = types.SimpleNamespace(
            set=lambda _v: (_ for _ in ()).throw(RuntimeError("broken status"))
        )

    def winfo_exists(self):
        return True

    def after(self, delay, fn):
        self.after_calls.append((delay, fn))
        return "job-1"

    def _log(self, _line):
        raise tk_mod.TclError("broken log widget")

    def _set_busy_controls(self, busy, **kw):
        self.busy_calls.append(busy)

gate = threading.Event()
worker = threading.Thread(target=gate.wait, args=(5.0,), daemon=True)
worker.start()
try:
    fake = _FakeApp()
    fake._worker_thread = worker
    fake._results.put((1, "status", "hello", None))
    # Both status.set (RuntimeError) and _log (TclError) fail, yet _drain must
    # not raise, must keep _busy=True while worker is alive, and reschedule polling.
    fake._drain()
    assert fake._busy is True
    assert fake._recovering_from_ui_error is True
    assert fake._stop_requested.is_set() is True
    assert fake.busy_calls == []
    assert fake.stop_button.states == ["disabled"]
    assert fake._drain_job == "job-1"

    # Once the worker exits, the next _drain tick unlocks controls cleanly.
    gate.set()
    worker.join(timeout=5.0)
    fake._drain()
    assert fake._busy is False
    assert fake._recovering_from_ui_error is False
    assert fake._worker_thread is None
    assert fake.busy_calls == [False]
finally:
    gate.set()
    worker.join(timeout=5.0)

# 6. Modal showerror keeps _busy=True until messagebox.showerror returns.
fake_err = _FakeApp()
fake_err.status = types.SimpleNamespace(set=lambda _v: None)
fake_err._log = lambda _v: None
busy_inside = []
mb_mod.showerror = lambda *_a, **_k: busy_inside.append(fake_err._busy)
fake_err._results.put((1, "error", RuntimeError("gen fail"), None))
fake_err._drain()
assert busy_inside == [True]
assert fake_err._busy is False
assert fake_err.busy_calls == [False]
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.gui
def test_gui_stale_record_disables_replay_and_confirms_on_direct_call(app, dialogs, monkeypatch):
    app.set_emit_support({"docs": (True, ""), "desktop": (True, "")})
    app.rows["seed"].variable.set("21")
    app._generate()
    pump(app)

    app.emit_enabled.set(True)
    app.emit_target.set("desktop")
    app._update_emit_state()
    assert str(app.replay_button.cget("state")) == "normal"

    # Editing any of the 11 fields (e.g., fatigue_rate) disables Replay record.
    app.rows["fatigue_rate"].variable.set("0.09")
    assert str(app.replay_button.cget("state")) == "disabled"
    assert "out of date" in app._emit_hint_var.get()

    # Invoking _replay_record directly asks confirmation and cancels if declined.
    monkeypatch.setattr(gui.messagebox, "askyesno", lambda *a, **k: False)
    app._replay_record()
    assert app._busy is False
    assert "cancelled" in app.status.get().lower()

    # Clear text also disables Replay record and notes staleness.
    app._clear_text()
    assert str(app.replay_button.cget("state")) == "disabled"
    assert "out of date" in app.status.get().lower()


@pytest.mark.gui
def test_gui_stop_button_stays_disabled_when_stop_requested_before_record(app):
    rec = main.generate_full_output("Hello.", seed=1)
    app._busy = True
    app._run_id = 3
    app._stop_requested.set()
    app.stop_button.configure(state="disabled")
    app._results.put((3, "record", (rec, "json", "{}"), True))
    app._drain()
    assert str(app.stop_button.cget("state")) == "disabled"


@pytest.mark.gui
def test_gui_close_withdraws_root_only_once_while_waiting_for_worker(app, monkeypatch):
    import threading

    withdraw_count = 0
    orig_withdraw = app.winfo_toplevel().withdraw

    def spy_withdraw():
        nonlocal withdraw_count
        withdraw_count += 1
        return orig_withdraw()

    monkeypatch.setattr(app.winfo_toplevel(), "withdraw", spy_withdraw)
    monkeypatch.setattr(app.winfo_toplevel(), "destroy", lambda: None)

    gate = threading.Event()
    worker = threading.Thread(target=gate.wait, args=(5.0,), daemon=True)
    worker.start()
    try:
        app._worker_thread = worker
        app.close()
        app.close()
        assert withdraw_count == 1
    finally:
        gate.set()
        worker.join(timeout=5.0)
        app.close()


@pytest.mark.gui
def test_gui_caps_lock_save_shortcut_and_parent_file_save_error_and_log_cap(
    app, dialogs, monkeypatch, tmp_path
):
    root = app.winfo_toplevel()
    assert root.bind("<Control-S>")
    if sys.platform == "darwin":
        assert root.bind("<Command-S>")

    # Parent path is a regular file -> FileExistsError must not suggest Overwrite existing files.
    app._record = main.generate_full_output("Hello.", seed=1)
    blocking_file = tmp_path / "not_a_dir"
    blocking_file.write_text("file", encoding="utf-8")
    target = blocking_file / "record.json"
    monkeypatch.setattr(gui.filedialog, "asksaveasfilename", lambda **_k: str(target))
    app._save()
    assert dialogs and dialogs[-1][0] == "showerror"
    assert "Overwrite existing files" not in dialogs[-1][1][1]

    # Log history is capped at MAX_LOG_LINES.
    for idx in range(gui.MAX_LOG_LINES + 25):
        app._log(f"entry-{idx}")
    lines = [line for line in app.log.get("1.0", "end-1c").splitlines() if line]
    assert len(lines) == gui.MAX_LOG_LINES
    assert lines[-1] == f"entry-{gui.MAX_LOG_LINES + 24}"


@pytest.mark.gui
def test_gui_drain_keeps_busy_during_error_dialog_and_waits_for_live_worker_on_ui_error(
    app, monkeypatch
):
    import threading

    # 1. During messagebox.showerror for worker errors, _busy must remain True.
    busy_inside_dialog: list[bool] = []
    monkeypatch.setattr(
        gui.messagebox,
        "showerror",
        lambda *_a, **_k: busy_inside_dialog.append(app._busy),
    )
    app._busy = True
    app._run_id = 7
    app._set_busy_controls(True)
    app._results.put((7, "error", RuntimeError("gen fail"), None))
    app._drain()
    assert busy_inside_dialog == [True]
    assert app._busy is False

    # 2. On unexpected UI exception in _drain while worker is alive, controls stay
    # locked until the worker exits, then unlock on the next _drain tick.
    gate = threading.Event()
    worker = threading.Thread(target=gate.wait, args=(5.0,), daemon=True)
    worker.start()
    try:
        app._busy = True
        app._run_id = 8
        app._worker_thread = worker
        app._set_busy_controls(True, emitting=True)
        with monkeypatch.context() as mp:
            mp.setattr(
                app.status,
                "set",
                lambda _v: (_ for _ in ()).throw(RuntimeError("ui glitch")),
            )
            app._results.put((8, "status", "trigger", None))
            app._drain()
            assert app._busy is True
            assert app._recovering_from_ui_error is True
            assert app._stop_requested.is_set() is True

        gate.set()
        worker.join(timeout=5.0)
        app._drain()
        assert app._busy is False
        assert app._recovering_from_ui_error is False
        assert app._worker_thread is None
    finally:
        gate.set()
        worker.join(timeout=5.0)


def test_session_setting_includes_capped_breaks_in_gui_estimate():
    setup = gui_state.presets.get_preset("breaks")
    params = setup.to_gui_parameters()
    options = setup.to_gui_emit_options()
    text = "word " * 140
    estimate, _ = gui_state.estimate_duration_for_gui(text, params, options)
    params["session_chars"] = ""
    continuous, _ = gui_state.estimate_duration_for_gui(text, params, options)
    assert estimate - continuous == pytest.approx(40.0)
    options.update(emit_speed="1e-8", emit_max_gap_s="999999")
    assert gui_state.safe_emit_timing_options(options)[:2] == (1.0, None)


@pytest.mark.gui
def test_save_dialog_ignores_superseded_record(app, monkeypatch, tmp_path):
    app._record = main.generate_full_output("Old", seed=0)
    destination = tmp_path / "saved.json"

    def switch_record(**kwargs):
        app._run_id += 1
        app._record = main.generate_full_output("New", seed=42)
        return str(destination)

    monkeypatch.setattr(gui.filedialog, "asksaveasfilename", switch_record)
    app._save()
    assert not destination.exists()


@pytest.mark.gui
def test_replay_dialog_cannot_start_over_another_run(app, monkeypatch):
    app._record = main.generate_full_output("Stale", seed=1)

    def start_run(*args, **kwargs):
        app._run_id += 1
        app._busy = True
        return True

    monkeypatch.setattr(gui.messagebox, "askyesno", start_run)
    monkeypatch.setattr(gui, "collect_emit_options", lambda _: pytest.fail("nested replay"))
    app._replay_record()
    assert app._busy and app._worker_thread is None


@pytest.mark.gui
def test_worker_start_failure_restores_controls(app, monkeypatch):
    def fail(_self):
        raise RuntimeError("cannot start thread")

    monkeypatch.setattr(gui.threading.Thread, "start", fail)
    app._generate()
    assert not app._busy and app._worker_thread is None
    assert "could not start" in app.status.get()
