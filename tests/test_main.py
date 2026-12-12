"""Tests for main - the command line interface.

Two things matter here beyond the happy path. The first is that failures come
back as an exit code rather than a traceback, because the tool is meant to be
scriptable. The second is that the emitters (replaying a record into Google
Docs or the desktop) stay an optional feature: the generator must run with
neither playwright nor pynput importable, and the --emit flags must be wired
through to the emitter modules only when they are requested.
"""

import io
import json
import math
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from typepyyy import main
from typepyyy.main import WATERMARK, build_parser, generate_full_output, load_text

UNICODE_TEXT = (
    "Résumé: 日本語のテキスト, привет, \U0001f642 — and a tab\there.\n"
    "Second line with «typographic» punctuation."
)


@pytest.fixture
def essay(tmp_path):
    path = tmp_path / "essay.txt"
    path.write_text(UNICODE_TEXT, encoding="utf-8")
    return path


# --- load_text ---------------------------------------------------------------


@pytest.mark.parametrize(
    "literal",
    ["hello world", "", "  spaced  ", "日本語", "a@b.com", "line\nbreak"],
)
def test_load_text_returns_a_literal_unchanged(literal):
    assert load_text(literal) == literal


def test_load_text_reads_an_at_path_as_utf8(essay):
    assert load_text(f"@{essay}") == UNICODE_TEXT


def test_load_text_raises_for_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="text file not found"):
        load_text(f"@{tmp_path / 'nope.txt'}")


def test_load_text_raises_for_a_file_that_is_not_utf8(tmp_path):
    path = tmp_path / "latin1.txt"
    path.write_bytes("café".encode("latin-1"))
    with pytest.raises(ValueError, match="not valid UTF-8"):
        load_text(f"@{path}")


def test_backslash_at_escapes_a_literal_leading_at():
    assert load_text("\\@handle mentioned this") == "@handle mentioned this"
    assert load_text("\\@") == "@"


def test_the_escape_only_applies_to_a_leading_at():
    assert load_text("mail \\@ home") == "mail \\@ home"


# --- parser ------------------------------------------------------------------


def test_text_is_required():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


@pytest.mark.parametrize("profile", ["novice", "slow", "average", "fast", "expert"])
def test_profiles_are_accepted(profile):
    assert build_parser().parse_args(["-t", "x", "-p", profile]).profile == profile


def test_an_unknown_profile_is_rejected():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["-t", "x", "-p", "turbo"])


def test_an_unknown_emit_target_is_rejected():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["-t", "x", "--emit", "notepad"])


def test_help_lists_the_emit_options():
    help_text = build_parser().format_help()
    for flag in ("--emit", "--doc-id", "--emit-speed", "--emit-max-gap-s",
                 "--headless", "--browser-profile"):
        assert flag in help_text


def test_defaults_match_the_library_defaults():
    from typepyyy import timing_engine as te
    from typepyyy import macro_scripter as ms

    args = build_parser().parse_args(["-t", "x"])
    assert args.profile == "average"
    assert args.seed is None
    assert args.typo_rate == ms.TYPO_RATE
    assert args.r_burst_probability == ms.R_BURST_PROBABILITY
    assert args.structural_revision_rate == ms.STRUCTURAL_REVISION_RATE
    assert args.fatigue_rate == te.FATIGUE_RATE
    assert args.warmup_strength == te.WARMUP_STRENGTH
    assert args.familiarity_boost == te.FAMILIARITY_BOOST
    assert args.session_chars is None
    assert args.target_autocorrelation is None
    assert args.force is False
    assert args.verbose is False
    assert args.emit is None
    assert args.doc_id is None
    assert args.emit_speed == 1.0
    assert args.emit_max_gap_s is None
    assert args.headless is False
    assert args.browser_profile is None


# --- model flags ---------------------------------------------------------------


def test_help_lists_the_model_flags():
    help_text = build_parser().format_help()
    for flag in (
        "--structural-revision-rate", "--fatigue-rate",
        "--warmup-strength", "--familiarity-boost",
    ):
        assert flag in help_text


def test_the_model_flags_are_accepted(capsys):
    assert main.main([
        "--text", "Model flags. They parse.",
        "--seed", "1", "--structural-revision-rate", "0.4",
        "--fatigue-rate", "0.05", "--warmup-strength", "0.2",
        "--familiarity-boost", "0.1",
    ]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["target_text"] == "Model flags. They parse."


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--structural-revision-rate", "2"),
        ("--fatigue-rate", "-1"),
        ("--warmup-strength", "1"),
        ("--familiarity-boost", "1"),
    ],
)
def test_an_out_of_range_model_flag_is_rejected(flag, value, capsys):
    with pytest.raises(SystemExit) as excinfo:
        main.main(["--text", "Hello.", flag, value])
    assert excinfo.value.code == 2
    assert "error" in capsys.readouterr().err


# --- optional emitters -------------------------------------------------------
#
# Replaying a record into a live editor (Google Docs or the desktop) is an
# intentional optional feature, backed by playwright and pynput respectively.
# The generator itself needs only numpy, so these tests block those imports -
# sys.modules[name] = None makes "import name" fail - and fake emitter modules
# check that the CLI wires the --emit flags through correctly when asked.


def _block_emitter_dependencies(monkeypatch):
    """Simulate an environment where the optional deps were never installed."""
    for name in ("playwright", "pynput"):
        monkeypatch.setitem(sys.modules, name, None)


def test_the_core_modules_import():
    import importlib
    import importlib.util

    modules = [
        "typepyyy.main",
        "typepyyy.pipeline",
        "typepyyy.macro_scripter",
        "typepyyy.timing_engine",
        "typepyyy.error_models",
        "typepyyy.replay",
        "typepyyy.diagnostics",
        "typepyyy.gui_state",
        "typepyyy.launcher",
        "typepyyy.presets",
        "typepyyy.benchmark",
    ]
    if importlib.util.find_spec("_tkinter") is not None:
        modules.append("typepyyy.gui")
    for name in modules:
        importlib.import_module(name)


def test_generation_works_without_the_emitter_dependencies(monkeypatch, capsys):
    _block_emitter_dependencies(monkeypatch)
    assert main.main(["--text", "Hello there.", "--seed", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["target_text"] == "Hello there."


def test_help_works_without_the_emitter_dependencies(monkeypatch, capsys):
    _block_emitter_dependencies(monkeypatch)
    with pytest.raises(SystemExit) as excinfo:
        build_parser().parse_args(["--help"])
    assert excinfo.value.code == 0
    assert "--emit" in capsys.readouterr().out


def test_emitters_are_not_imported_on_a_plain_run(monkeypatch):
    for name in ("typepyyy.docs_emitter", "typepyyy.desktop_emitter"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    assert main.main(["--text", "Hello.", "--seed", "1"]) == 0
    for name in ("typepyyy.docs_emitter", "typepyyy.desktop_emitter"):
        assert name not in sys.modules


def test_emit_docs_requires_a_doc_id(capsys):
    assert main.main(["--text", "Hello.", "--emit", "docs"]) == 1
    assert "--doc-id" in capsys.readouterr().err


def test_emit_docs_passes_the_cli_arguments_through(monkeypatch):
    seen = {}

    def emit_to_google_docs(record, **kwargs):
        seen["target_text"] = record["target_text"]
        seen.update(kwargs)
        return {"dispatched": 0, "aborted": False, "duration_s": 0.0}

    monkeypatch.setitem(
        sys.modules,
        "typepyyy.docs_emitter",
        types.SimpleNamespace(
            emit_to_google_docs=emit_to_google_docs,
            normalize_doc_id=lambda v: v,
        ),
    )
    assert main.main([
        "--text", "Hi.", "--seed", "1", "--emit", "docs",
        "--doc-id", "abc123", "--emit-speed", "2.0",
        "--emit-max-gap-s", "0.5", "--headless",
        "--browser-profile", "some-profile",
    ]) == 0
    assert seen == {
        "target_text": "Hi.",
        "doc_id": "abc123",
        "speed": 2.0,
        "max_gap_s": 0.5,
        "headless": True,
        "profile_dir": "some-profile",
        "browser_channel": "chromium",
        "editor_timeout_s": 300.0,
    }


def test_emit_desktop_passes_the_cli_arguments_through(monkeypatch):
    seen = {}

    def emit_to_desktop(record, **kwargs):
        seen["target_text"] = record["target_text"]
        seen.update(kwargs)
        return {"dispatched": 0, "aborted": False, "duration_s": 0.0}

    monkeypatch.setitem(
        sys.modules,
        "typepyyy.desktop_emitter",
        types.SimpleNamespace(emit_to_desktop=emit_to_desktop),
    )
    assert main.main([
        "--text", "Hi.", "--seed", "1", "--emit", "desktop",
        "--emit-speed", "2.0", "--emit-max-gap-s", "0.5",
    ]) == 0
    assert seen == {"target_text": "Hi.", "speed": 2.0, "max_gap_s": 0.5}


# --- generate_full_output ----------------------------------------------------


def test_generate_full_output_carries_the_watermark():
    record = generate_full_output("Hello there.", seed=1)
    for key, value in WATERMARK.items():
        assert record[key] == value


def test_generate_full_output_keeps_the_pipeline_record():
    record = generate_full_output("Hello there.", seed=1)
    for key in ("metadata", "statistics", "macro_script", "keystrokes",
                "intervals", "target_text"):
        assert key in record


def test_the_watermark_never_overwrites_record_data():
    # WATERMARK is merged in front of the record, so a future watermark key
    # that collided with a record key would silently win. It must not.
    record = generate_full_output("Hello there.", seed=1)
    assert set(WATERMARK) & set(record["metadata"]) == set()


# --- main() ------------------------------------------------------------------


def test_main_returns_zero_and_writes_json_to_stdout(capsys):
    assert main.main(["--text", "Hello there.", "--seed", "1"]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["target_text"] == "Hello there."
    assert record["generated_by"] == WATERMARK["generated_by"]


def test_main_returns_one_for_a_missing_input_file(tmp_path, capsys):
    assert main.main(["--text", f"@{tmp_path / 'nope.txt'}"]) == 1
    assert "text file not found" in capsys.readouterr().err


def test_main_returns_one_for_empty_input(capsys):
    assert main.main(["--text", ""]) == 1
    assert "empty" in capsys.readouterr().err


def test_main_returns_one_when_the_output_exists_without_force(tmp_path, capsys):
    out = tmp_path / "record.json"
    out.write_text("keep me", encoding="utf-8")

    assert main.main(["--text", "Hello.", "--output", str(out)]) == 1
    assert "--force" in capsys.readouterr().err
    # The existing file is untouched, which is the point of refusing.
    assert out.read_text(encoding="utf-8") == "keep me"


def test_force_overwrites_an_existing_output(tmp_path):
    out = tmp_path / "record.json"
    out.write_text("stale", encoding="utf-8")

    assert main.main(
        ["--text", "Hello.", "--output", str(out), "--force", "--seed", "1"]
    ) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["target_text"] == "Hello."


def test_main_creates_missing_output_directories(tmp_path):
    out = tmp_path / "nested" / "deeper" / "record.json"
    assert main.main(["--text", "Hello.", "--output", str(out), "--seed", "1"]) == 0
    assert out.exists()


def test_main_rejects_invalid_parameter_at_parse_time(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main.main(["--text", "Hello.", "--typo-rate", "5"])
    assert excinfo.value.code == 2
    assert "--typo-rate" in capsys.readouterr().err


def test_main_rejects_unreachable_autocorrelation_at_parse_time(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main.main(["--text", "Hello.", "--target-autocorrelation", "0.95"])
    assert excinfo.value.code == 2
    assert "--target-autocorrelation" in capsys.readouterr().err


def test_main_returns_one_on_runtime_value_error(monkeypatch, capsys):
    monkeypatch.setattr(
        main,
        "generate_full_output",
        lambda **_k: (_ for _ in ()).throw(ValueError("synthetic runtime error")),
    )
    assert main.main(["--text", "Hello."]) == 1
    assert "error: synthetic runtime error" in capsys.readouterr().err


def test_main_returns_130_on_interrupt(monkeypatch):
    def interrupt(**_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(main, "generate_full_output", interrupt)
    assert main.main(["--text", "Hello."]) == 130


def test_verbose_writes_a_summary_to_stderr_and_json_to_stdout(capsys):
    assert main.main(["--text", "Hello there.", "--seed", "1", "-v"]) == 0
    captured = capsys.readouterr()
    json.loads(captured.out)
    assert "keystrokes" in captured.err
    assert "WPM active" in captured.err


# --- round trip --------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Plain ASCII text.",
        UNICODE_TEXT,
        "日本語だけのテキストです。",
        "Emoji \U0001f642\U0001f389 and a family \U0001f469‍\U0001f467.",
        "Tabs\tand\r\nCRLF line endings.",
        "   leading and trailing whitespace   ",
    ],
)
def test_output_file_round_trips_the_target_text(tmp_path, text):
    out = tmp_path / "record.json"
    assert main.main(
        ["--text", text, "--output", str(out), "--seed", "3"]
    ) == 0

    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["target_text"] == text
    for key, value in WATERMARK.items():
        assert record[key] == value


def test_output_file_round_trips_a_file_input(tmp_path, essay):
    out = tmp_path / "record.json"
    assert main.main(
        ["--text", f"@{essay}", "--output", str(out), "--seed", "3"]
    ) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["target_text"] == UNICODE_TEXT


def test_the_same_seed_produces_the_same_file(tmp_path):
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    for path in (first, second):
        assert main.main(
            ["--text", UNICODE_TEXT, "--output", str(path), "--seed", "11"]
        ) == 0
    assert first.read_bytes() == second.read_bytes()


def test_a_different_seed_produces_a_different_file(tmp_path):
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    for path, seed in ((first, "11"), (second, "12")):
        assert main.main(
            ["--text", UNICODE_TEXT, "--output", str(path), "--seed", seed]
        ) == 0
    assert first.read_bytes() != second.read_bytes()


def test_output_is_written_as_utf8_not_escapes(tmp_path):
    out = tmp_path / "record.json"
    main.main(["--text", "日本語", "--output", str(out), "--seed", "1"])
    assert "日本語" in out.read_text(encoding="utf-8")


# --- stdout encoding in a real process ---------------------------------------
#
# The record reaches stdout verbatim (json is dumped with ensure_ascii=False),
# so a console whose locale cannot encode it used to kill the run mid-write
# and lose the whole record - including as a zero-byte redirect target, the
# README quickstart. main() now pins stdout to UTF-8. These tests run the CLI
# as a real subprocess with the parent stream encoding forced to cp1252, the
# case a Western-European Windows console hits.

MAIN_PY = Path(__file__).resolve().parent.parent / "main.py"


def _run_cli(*args):
    env = dict(os.environ, PYTHONIOENCODING="cp1252", PYTHONUTF8="0")
    return subprocess.run(
        [sys.executable, str(MAIN_PY), *args],
        capture_output=True,
        env=env,
    )


def test_stdout_json_is_utf8_even_when_the_console_is_not():
    text = "Café ☕ 中文测试 \U0001f600 done."
    result = _run_cli("--text", text, "--seed", "5")
    assert result.returncode == 0
    # Strict on purpose: cp1252-encoded output must fail the test, not be
    # silently mangled.
    record = json.loads(result.stdout.decode("utf-8"))
    assert record["target_text"] == text
    for piece in ("☕", "中文测试", "\U0001f600"):
        assert piece in record["target_text"]
    assert result.stderr == b""


def test_stderr_only_failures_carry_no_traceback():
    for args, expected_rc in (
        (("--text", "@no-such-file-café-测试.txt"), 1),
        (("--text", "Hello.", "--typo-rate", "5"), 2),
    ):
        result = _run_cli(*args)
        assert result.returncode == expected_rc
        assert result.stdout == b""
        assert b"error:" in result.stderr
        assert b"Traceback" not in result.stderr


# --- emission flag validation ------------------------------------------------


@pytest.mark.parametrize("value", ["0", "0.0", "-1", "-2.5", "nan", "inf", "-inf"])
def test_emit_speed_must_be_positive(value):
    """--emit-speed divides the record's clock.

    Zero reached iter_timeline as a division by zero, and only after the
    desktop emitter's five-second countdown had already run - by which point
    the user has focused the target window and is waiting to be typed into.
    """
    with pytest.raises(SystemExit) as excinfo:
        build_parser().parse_args(
            ["--text", "Hi.", "--emit-speed", value]
        )
    assert excinfo.value.code == 2


@pytest.mark.parametrize("value", ["-1", "-0.5", "nan", "inf", "-inf"])
def test_emit_max_gap_must_not_be_negative(value):
    with pytest.raises(SystemExit) as excinfo:
        build_parser().parse_args(
            ["--text", "Hi.", "--emit-max-gap-s", value]
        )
    assert excinfo.value.code == 2


@pytest.mark.parametrize("value", ["0.5", "1", "2.5", "100"])
def test_valid_emit_speeds_are_accepted(value):
    args = build_parser().parse_args(["--text", "Hi.", "--emit-speed", value])
    assert args.emit_speed == float(value)


def test_zero_is_a_valid_max_gap():
    args = build_parser().parse_args(["--text", "Hi.", "--emit-max-gap-s", "0"])
    assert args.emit_max_gap_s == 0.0


def test_utf8_bom_is_not_part_of_the_target_text(tmp_path):
    path = tmp_path / "bom.txt"
    path.write_bytes("Hello café.".encode("utf-8-sig"))
    assert load_text(f"@{path}") == "Hello café."


def test_existing_output_is_rejected_before_generation(tmp_path, monkeypatch):
    path = tmp_path / "record.json"
    path.write_text("original", encoding="utf-8")
    def unexpected(**kwargs):
        pytest.fail("generation should not start with an unusable output path")
    monkeypatch.setattr(main, "generate_full_output", unexpected)
    assert main.main(["-t", "hello", "-o", str(path)]) == 1


def test_failed_replacement_keeps_original_output(tmp_path, monkeypatch):
    path = tmp_path / "record.json"
    path.write_text("original", encoding="utf-8")
    def fail_replace(*args):
        raise OSError("disk error")
    monkeypatch.setattr(main.os, "replace", fail_replace)
    with pytest.raises(OSError, match="disk error"):
        main.write_output(path, "replacement", overwrite=True)
    assert path.read_text(encoding="utf-8") == "original"
    assert list(tmp_path.iterdir()) == [path]


def test_output_created_during_write_is_not_overwritten(tmp_path, monkeypatch):
    path = tmp_path / "record.json"
    publish_name = "rename" if main.os.name == "nt" else "link"
    original_publish = getattr(main.os, publish_name)
    def race(source, target):
        path.write_text("another writer", encoding="utf-8")
        return original_publish(source, target)
    monkeypatch.setattr(main.os, publish_name, race)
    with pytest.raises(FileExistsError):
        main.write_output(path, "replacement")
    assert path.read_text(encoding="utf-8") == "another writer"
    assert list(tmp_path.iterdir()) == [path]


def test_emitter_runtime_errors_are_concise(monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise RuntimeError("editor did not open")
    monkeypatch.setattr(main, "emit_record", fail)
    assert main.main(["-t", "hello", "--emit", "desktop"]) == 1
    output = capsys.readouterr()
    assert "error: editor did not open" in output.err
    assert json.loads(output.out)["target_text"] == "hello"


def test_aborted_replay_returns_interrupt_exit_code(monkeypatch):
    monkeypatch.setattr(main, "emit_record", lambda *args: {"aborted": True})
    assert main.main(["-t", "hello", "--emit", "desktop"]) == 130


def test_unknown_emit_target_does_not_fall_back_to_desktop(monkeypatch):
    monkeypatch.setitem(sys.modules, "typepyyy.desktop_emitter", None)
    args = build_parser().parse_args(["-t", "hello"])
    args.emit = "invalid"
    with pytest.raises(ValueError, match="unknown emission target"):
        main.emit_record({}, args)


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_editor_timeout_must_be_finite_and_positive(value):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["-t", "x", "--editor-timeout-s", value])


def test_browser_options_and_callbacks_reach_the_emitter(monkeypatch):
    captured = {}
    def emit(record, **kwargs):
        captured.update(kwargs)
        return {}
    monkeypatch.setitem(
        sys.modules,
        "typepyyy.docs_emitter",
        types.SimpleNamespace(emit_to_google_docs=emit, normalize_doc_id=lambda v: v),
    )
    args = build_parser().parse_args([
        "-t", "x", "--emit", "docs", "--doc-id", "abc", "--browser-channel", "msedge",
        "--editor-timeout-s", "45",
    ])
    def abort():
        return False

    def status(message):
        pass
    main.emit_record({}, args, should_abort=abort, on_status=status)
    assert captured["browser_channel"] == "msedge"
    assert captured["editor_timeout_s"] == 45
    assert captured["should_abort"] is abort
    assert captured["on_status"] is status


# --- 5 profiles, --stats, --preset, --list-presets ---------------------------


@pytest.mark.parametrize("profile", ["novice", "slow", "average", "fast", "expert"])
def test_main_generates_for_all_five_profiles(profile, capsys):
    assert main.main(["--text", "Hello world.", "--profile", profile, "--seed", "3"]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["metadata"]["profile"] == profile
    assert record["target_text"] == "Hello world."


def test_stats_flag_writes_realism_report_to_stderr_only(capsys):
    assert main.main(["--text", "Hello realism stats.", "--seed", "7", "--stats"]) == 0
    captured = capsys.readouterr()
    record = json.loads(captured.out)
    assert record["target_text"] == "Hello realism stats."
    assert "Profile:" in captured.err
    assert "Timing (ms):" in captured.err
    assert "Replay est.:" in captured.err
    assert "Seed: 7" in captured.err


def test_list_presets_exits_zero_without_text(capsys):
    from typepyyy import presets

    assert main.main(["--list-presets"]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    for preset in presets.list_presets():
        assert preset.slug in captured.out
        assert preset.name in captured.out
        assert preset.to_gui_parameters()["profile"] in captured.out
        assert preset.description in captured.out


def test_preset_applies_generator_defaults_and_cli_flags_override(capsys):
    # Preset sets profile=novice, typo_model=rich, typo_rate=0.05, fatigue_rate=0.05.
    assert main.main(["--text", "Testing preset.", "--preset", "novice-draft", "--seed", "9"]) == 0
    rec = json.loads(capsys.readouterr().out)
    assert rec["metadata"]["profile"] == "novice"
    assert rec["metadata"]["typo_model"] == "rich"
    assert rec["metadata"]["typo_rate"] == pytest.approx(0.05)
    assert rec["metadata"]["fatigue_rate"] == pytest.approx(0.05)
    assert rec["metadata"]["seed"] == 9

    # Explicitly passing library defaults still overrides preset values!
    assert main.main([
        "--text", "Override defaults.",
        "--preset", "novice-draft",
        "--profile", "average",
        "--typo-model", "neighbor",
        "--typo-rate", "0.03",
        "--seed", "9",
    ]) == 0
    overridden = json.loads(capsys.readouterr().out)
    assert overridden["metadata"]["profile"] == "average"
    assert overridden["metadata"]["typo_model"] == "neighbor"
    assert overridden["metadata"]["typo_rate"] == pytest.approx(0.03)
    # Non-overridden preset parameters remain active.
    assert overridden["metadata"]["fatigue_rate"] == pytest.approx(0.05)


def test_preset_confirmed_does_not_auto_enable_live_emission(monkeypatch, capsys):
    for name in ("typepyyy.docs_emitter", "typepyyy.desktop_emitter"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    assert main.main(["--text", "Safe preset.", "--preset", "confirmed"]) == 0
    rec = json.loads(capsys.readouterr().out)
    assert rec["metadata"]["seed"] == 23
    assert rec["metadata"]["typo_rate"] == pytest.approx(0.06)
    assert "typepyyy.desktop_emitter" not in sys.modules
    assert "typepyyy.docs_emitter" not in sys.modules


def test_unknown_preset_returns_exit_code_one(capsys):
    assert main.main(["--text", "Hello.", "--preset", "no-such-preset"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "error:" in captured.err
    assert "no-such-preset" in captured.err


@pytest.mark.parametrize("empty_preset", ["", "   "])
def test_empty_preset_flag_returns_exit_code_one(empty_preset, capsys):
    assert main.main(["--text", "Hello.", "--preset", empty_preset]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "error:" in captured.err
    assert "available presets" in captured.err


def test_load_text_normalizes_crlf_and_cr_files_for_live_validation(tmp_path):
    from typepyyy import emit_common

    crlf_path = tmp_path / "windows.txt"
    crlf_path.write_bytes(
        b"\xef\xbb\xbfFirst line.\r\nSecond line.\r\nThird line.\rFourth line."
    )
    loaded = load_text(f"@{crlf_path}")
    assert "\r" not in loaded
    assert loaded == "First line.\nSecond line.\nThird line.\nFourth line."

    record = generate_full_output(loaded, seed=42)
    emit_common.validate_live_text(record)
    assert record["target_text"] == loaded


# --- load_text & exclusive-write hardening -----------------------------------


def test_load_text_rejects_directory_nul_and_oversized_files(tmp_path):
    with pytest.raises(ValueError, match="directory"):
        load_text(f"@{tmp_path}")

    with pytest.raises(ValueError, match="NUL"):
        load_text("@bad\x00path.txt")

    big = tmp_path / "big.txt"
    big.write_bytes(b"a" * 100)
    with pytest.raises(ValueError, match="exceeding"):
        load_text(f"@{big}", max_bytes=50)


def test_load_text_bounded_read_catches_growing_file_past_fstat(tmp_path, monkeypatch):
    growing = tmp_path / "growing.txt"
    growing.write_bytes(b"x" * 128)
    real_fstat = os.fstat

    class _ZeroSizeStat:
        def __init__(self, wrapped):
            self.st_mode = wrapped.st_mode
            self.st_size = 0

    monkeypatch.setattr(main.os, "fstat", lambda fd: _ZeroSizeStat(real_fstat(fd)))
    with pytest.raises(ValueError, match="exceeds"):
        load_text(f"@{growing}", max_bytes=32)


@pytest.mark.skipif(os.name != "posix", reason="POSIX FIFO/device semantics")
def test_load_text_rejects_fifo_and_char_device_without_blocking(tmp_path):
    fifo = tmp_path / "pipe.fifo"
    os.mkfifo(fifo)
    with pytest.raises(ValueError, match="not a regular file"):
        load_text(f"@{fifo}", max_bytes=1024)

    dev_zero = Path("/dev/zero")
    if dev_zero.exists():
        with pytest.raises(ValueError, match="not a regular file"):
            load_text(f"@{dev_zero}", max_bytes=1024)


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
def test_write_exclusive_posix_uses_owner_only_mode(tmp_path):
    target = tmp_path / "private.json"
    main._write_exclusive_posix(target, "{}\n")
    mode = target.stat().st_mode & 0o777
    assert mode == 0o600


@pytest.mark.skipif(os.name != "posix", reason="POSIX fdopen leak guard")
def test_write_exclusive_posix_closes_fd_if_fdopen_fails(tmp_path, monkeypatch):
    target = tmp_path / "leak_check.json"
    closed_fds: list[int] = []
    real_close = os.close

    def spy_close(fd: int) -> None:
        closed_fds.append(fd)
        real_close(fd)

    monkeypatch.setattr(main.os, "close", spy_close)
    monkeypatch.setattr(
        main.os,
        "fdopen",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("fdopen failed")),
    )
    with pytest.raises(RuntimeError, match="fdopen failed"):
        main._write_exclusive_posix(target, "{}\n")
    assert len(closed_fds) == 1
    assert not target.exists()


def test_python_m_typepyyy_runs_cli():
    src_root = str(Path(__file__).resolve().parent.parent / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = (
        f"{src_root}{os.pathsep}{env['PYTHONPATH']}"
        if env.get("PYTHONPATH")
        else src_root
    )
    result = subprocess.run(
        [sys.executable, "-m", "typepyyy", "--text", "Module run.", "--seed", "3"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    record = json.loads(result.stdout)
    assert record["target_text"] == "Module run."


def test_tty_stdout_uses_ensure_ascii_json(monkeypatch):
    buf = io.StringIO()
    buf.isatty = lambda: True  # type: ignore[method-assign]
    monkeypatch.setattr(sys, "stdout", buf)

    assert main.main(["--text", "Café 日本語 \u202e", "--seed", "1"]) == 0
    raw = buf.getvalue()
    assert raw.isascii()
    assert json.loads(raw)["target_text"] == "Café 日本語 \u202e"


def test_negative_seed_is_rejected_at_parse_time():
    with pytest.raises(SystemExit) as excinfo:
        build_parser().parse_args(["--text", "Hello.", "--seed", "-1"])
    assert excinfo.value.code == 2


def test_output_directory_returns_exit_code_one(tmp_path, capsys):
    assert main.main(["--text", "Hello.", "--output", str(tmp_path)]) == 1
    assert "directory" in capsys.readouterr().err.lower()


@pytest.mark.parametrize("bad_profile", ["", "   "])
def test_empty_browser_profile_with_emit_docs_returns_exit_code_one(
    bad_profile, monkeypatch, capsys
):
    monkeypatch.setitem(
        sys.modules,
        "typepyyy.docs_emitter",
        types.SimpleNamespace(
            emit_to_google_docs=lambda *_a, **_k: {},
            normalize_doc_id=lambda v: v,
        ),
    )
    rc = main.main([
        "--text", "Hello.",
        "--emit", "docs",
        "--doc-id", "abc123",
        "--browser-profile", bad_profile,
    ])
    assert rc == 1
    assert "--browser-profile" in capsys.readouterr().err


def test_stdout_none_fails_cleanly_without_output_flag_and_succeeds_with_output(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(sys, "stdout", None)

    assert main.main(["--list-presets"]) == 1
    assert "stdout" in capsys.readouterr().err

    assert main.main(["--text", "Hello.", "--seed", "1"]) == 1
    assert "--output" in capsys.readouterr().err

    out = tmp_path / "windowed.json"
    assert main.main(["--text", "Hello.", "--seed", "1", "--output", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["target_text"] == "Hello."


def test_stderr_handles_cp1252_and_unicode_encode_errors_without_traceback(monkeypatch):
    # Subprocess with cp1252 stderr encoding and Unicode filename error.
    result = _run_cli("--text", "@missing-日本語-😀.txt")
    assert result.returncode == 1
    assert b"error:" in result.stderr
    assert b"Traceback" not in result.stderr

    # Strict ASCII stderr stream without reconfigure() raising UnicodeEncodeError.
    written: list[str] = []

    class _StrictAsciiStream:
        encoding = "ascii"

        def write(self, text: str) -> int:
            text.encode("ascii")
            written.append(text)
            return len(text)

        def flush(self) -> None:
            pass

    monkeypatch.setattr(sys, "stderr", _StrictAsciiStream())
    assert main.main(["--text", "@missing-日本語-😀.txt"]) == 1
    joined = "".join(written)
    assert "error:" in joined
    assert joined.isascii()


def test_preset_applies_emit_speed_and_max_gap_and_explicit_cli_flags_override(
    monkeypatch, capsys
):
    seen: list[dict] = []

    def fake_desktop(record, **kwargs):
        seen.append(dict(kwargs))
        return {"dispatched": 0, "aborted": False, "duration_s": 0.0}

    monkeypatch.setitem(
        sys.modules,
        "typepyyy.desktop_emitter",
        types.SimpleNamespace(emit_to_desktop=fake_desktop),
    )

    # 1. `confirmed` sets emit_speed=2.5, emit_max_gap_s=None.
    assert main.main(["--text", "Hi.", "--preset", "confirmed", "--emit", "desktop"]) == 0
    assert seen[-1] == {"speed": 2.5, "max_gap_s": None}

    # 2. `breaks` sets emit_speed=1.25, emit_max_gap_s=25.0.
    assert main.main(["--text", "Hi.", "--preset", "breaks", "--emit", "desktop"]) == 0
    assert seen[-1] == {"speed": 1.25, "max_gap_s": 25.0}

    # 3. Explicit CLI flags override preset values (including library defaults like 1.0!).
    assert main.main([
        "--text", "Hi.",
        "--preset", "breaks",
        "--emit", "desktop",
        "--emit-speed", "1.0",
        "--emit-max-gap-s", "5.0",
    ]) == 0
    assert seen[-1] == {"speed": 1.0, "max_gap_s": 5.0}

    # 4. --stats reflects preset emit_speed even without --emit.
    capsys.readouterr()
    assert main.main(["--text", "Hi there.", "--preset", "confirmed", "--stats"]) == 0
    assert "2.5x" in capsys.readouterr().err


@pytest.mark.parametrize(
    "flag, bad_value",
    [
        ("--typo-rate", "nan"),
        ("--typo-rate", "inf"),
        ("--typo-rate", "-0.1"),
        ("--typo-rate", "1.1"),
        ("--r-burst-probability", "nan"),
        ("--r-burst-probability", "-0.5"),
        ("--r-burst-probability", "1.5"),
        ("--structural-revision-rate", "inf"),
        ("--structural-revision-rate", "-1"),
        ("--session-chars", "0"),
        ("--session-chars", "-10"),
        ("--target-autocorrelation", "nan"),
        ("--target-autocorrelation", "-0.1"),
        ("--target-autocorrelation", "0.9"),
        ("--fatigue-rate", "inf"),
        ("--fatigue-rate", "100"),
        ("--warmup-strength", "nan"),
        ("--warmup-strength", "1.0"),
        ("--familiarity-boost", "-inf"),
        ("--familiarity-boost", "1.0"),
        ("--emit-speed", "1e-310"),
        ("--emit-speed", "1e306"),
        ("--emit-max-gap-s", "1e306"),
        ("--editor-timeout-s", "0.5"),
        ("--editor-timeout-s", "1e-310"),
        ("--editor-timeout-s", "1e306"),
    ],
)
def test_numeric_cli_options_reject_non_finite_and_out_of_bounds_at_parse_time(
    flag, bad_value
):
    with pytest.raises(SystemExit) as excinfo:
        build_parser().parse_args(["--text", "Hi.", flag, bad_value])
    assert excinfo.value.code == 2


def test_negative_zero_is_normalized_to_positive_zero_at_parse_time():
    args = build_parser().parse_args([
        "--text", "Hi.",
        "--typo-rate", "-0.0",
        "--r-burst-probability", "-0.0",
        "--structural-revision-rate", "-0.0",
        "--target-autocorrelation", "-0.0",
        "--fatigue-rate", "-0.0",
        "--warmup-strength", "-0.0",
        "--familiarity-boost", "-0.0",
        "--emit-max-gap-s", "-0.0",
    ])
    for attr in (
        "typo_rate",
        "r_burst_probability",
        "structural_revision_rate",
        "target_autocorrelation",
        "fatigue_rate",
        "warmup_strength",
        "familiarity_boost",
        "emit_max_gap_s",
    ):
        val = getattr(args, attr)
        assert val == 0.0
        assert math.copysign(1.0, val) > 0.0


def test_typo_model_help_describes_all_sixteen_rich_error_kinds():
    help_text = " ".join(build_parser().format_help().split())
    for term in (
        "neighbor",
        "omission",
        "insertion",
        "exchange",
        "stutter",
        "hand_mirror",
        "anticipation",
        "perseveration",
        "shift_miss",
        "shift_sticky",
        "lexical_slip",
        "space_swap",
        "space_omit",
        "punct_neighbor",
        "digit_neighbor",
        "doubling_shift",
        "spillover",
        "false starts",
        "word-boundary revisions",
    ):
        assert term in help_text


@pytest.mark.parametrize("hz", ["nan", "0.5", "-1", "100001"])
def test_invalid_polling_frequency(hz):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["-t", "Hi", "--polling-hz", hz])


def test_polling_clock_reaches_watermarked_output_with_preset(tmp_path):
    path = tmp_path / "scan.json"
    text = "Hello, clock!"
    opts = ["--preset", "natural-essay", "--seed", "42", "-t", text, "-o", str(path)]
    assert main.main([*opts, "--polling-hz", "125"]) == 0
    sampled = json.loads(path.read_text(encoding="utf8"))
    assert sampled["metadata"]["polling_hz"] == 125
    assert sampled["synthetic_research_data"] is True
    assert main.main([*opts, "--force"]) == 0
    default = json.loads(path.read_text(encoding="utf8"))
    assert "polling_hz" not in default["metadata"]
    assert sampled["macro_script"] == default["macro_script"]
    assert sampled["keystrokes"] != default["keystrokes"]


def test_preset_listing_handles_a_closed_pipe(monkeypatch):
    out = io.StringIO()
    out.close()
    monkeypatch.setattr(sys, "stdout", out)
    assert main.main(["--list-presets"]) == 1
