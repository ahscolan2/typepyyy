"""Tests for typepyyy.benchmark CLI and measurement helpers."""

import pytest

from typepyyy import benchmark


def test_benchmark_rejects_non_positive_repeat():
    with pytest.raises(SystemExit) as excinfo:
        benchmark.main(["--seeds", "1", "--repeat", "0", "--skip-tracking"])
    assert excinfo.value.code == 2


def test_benchmark_help_has_non_empty_description(capsys):
    with pytest.raises(SystemExit) as excinfo:
        benchmark.main(["--help"])
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    assert "Project Typepyyy" in out


def test_keystroke_wpm_handles_empty_text_cleanly():
    assert benchmark.keystroke_wpm("", "average", 1) == 0.0


def test_benchmark_smoke_run_succeeds(capsys):
    rc = benchmark.main(["--seeds", "2", "--repeat", "1", "--skip-tracking"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Typepyyy benchmark" in out
    assert "average profile, keystroke clock" in out
