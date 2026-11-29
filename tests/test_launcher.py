"""Tests for typepyyy.launcher: SafeStream, CLI parsing, crash logging, and self-test."""

import json
import sys
import threading

import pytest

from typepyyy import launcher


def test_safe_stream_implements_text_io_contract_and_writes(tmp_path):
    log_path = tmp_path / "logs" / "out.log"
    stream = launcher.SafeStream(log_path, name="stdout")
    try:
        assert stream.writable() is True
        assert stream.isatty() is False
        assert stream.name == "stdout"
        assert stream.encoding == "utf-8"
        assert stream.errors == "replace"
        assert stream.write("hello world\n") == 12
        stream.flush()
    finally:
        stream.close()

    assert stream.writable() is False
    # Writes/flushes after close must not raise ValueError or AttributeError.
    assert stream.write("after close\n") == 0
    stream.flush()
    assert log_path.read_text(encoding="utf-8") == "hello world\n"


def test_safe_stream_is_thread_safe_and_handles_null_path():
    stream = launcher.SafeStream(None, name="null")
    errors = []

    def worker(i: int) -> None:
        try:
            for _ in range(50):
                stream.write(f"msg-{i}\n")
                stream.flush()
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    stream.close()
    assert errors == []


def test_safe_stream_rotates_oversized_log(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "MAX_LOG_BYTES", 32)
    log_path = tmp_path / "app.log"
    log_path.write_text("x" * 64, encoding="utf-8")

    stream = launcher.SafeStream(log_path, name="stderr")
    stream.write("fresh\n")
    stream.close()

    backup = tmp_path / "app.log.1"
    assert backup.exists()
    assert backup.read_text(encoding="utf-8") == "x" * 64
    assert log_path.read_text(encoding="utf-8") == "fresh\n"


def test_sanitize_frozen_environment_survives_readonly_data_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(
        launcher.presets,
        "get_app_data_dir",
        lambda **kwargs: (_ for _ in ()).throw(PermissionError("read-only")),
    )
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    monkeypatch.setattr(sys, "stdin", None)

    log_dir = launcher.sanitize_frozen_environment()
    assert sys.stdout is not None and sys.stdout.writable()
    assert sys.stderr is not None and sys.stderr.writable()
    assert sys.stdin is not None
    assert log_dir is None or log_dir.exists()


def test_launcher_parser_handles_self_test_and_rejects_unknown_flags():
    parser = launcher.build_launcher_parser()
    args = parser.parse_args(["--self-test", "report.json"])
    assert args.self_test == "report.json"

    args_default = parser.parse_args(["--self-test"])
    assert args_default.self_test == ""

    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(["--self-test", "-o", "report.json"])
    assert excinfo.value.code == 2


def test_write_crash_log_includes_timestamp_and_version(tmp_path):
    try:
        raise RuntimeError("synthetic boom")
    except RuntimeError:
        crash_log = launcher._write_crash_log(tmp_path)

    assert crash_log is not None and crash_log.exists()
    content = crash_log.read_text(encoding="utf-8")
    assert "Typepyyy" in content
    assert "synthetic boom" in content
    assert "T" in content  # ISO-8601 UTC timestamp


@pytest.mark.gui
def test_run_self_test_succeeds_without_optional_emitters(tmp_path):
    # Run in an isolated subprocess so macOS/Windows Tk never shares a process
    # with test_gui's Tk interpreter, and verify the real CLI entrypoint.
    import subprocess

    report_path = tmp_path / "report.json"
    proc = subprocess.run(
        [sys.executable, "-m", "typepyyy.launcher", "--self-test", str(report_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    evidence = json.loads(report_path.read_text(encoding="utf-8"))
    assert evidence["success"] is True
    assert evidence["imports"]["wcwidth"]["available"] is True
    assert evidence["imports"]["numpy"]["available"] is True
    assert evidence["generation"]["reconstructed_text_matches"] is True
    assert evidence["tkinter"]["initialized"] is True
    assert evidence["tkinter"]["destroyed"] is True
    assert len(evidence["setups"]) == 5


def test_launcher_main_logs_crash_and_shows_dialog_when_windowed(monkeypatch, tmp_path):
    monkeypatch.setenv("TYPEPYYY_DATA_DIR", str(tmp_path))
    shown = []
    monkeypatch.setattr(launcher, "_show_fatal_error_dialog", shown.append)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)

    import typepyyy.gui as gui_mod

    monkeypatch.setattr(
        gui_mod, "main", lambda: (_ for _ in ()).throw(RuntimeError("tk init boom"))
    )

    assert launcher.main([]) == 1
    assert shown and "tk init boom" in shown[0]
    crash_log = tmp_path / "Typepyyy" / "logs" / "crash.log"
    assert crash_log.exists()
    assert "tk init boom" in crash_log.read_text(encoding="utf-8")
