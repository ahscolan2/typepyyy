"""Tests for typepyyy.launcher: SafeStream, CLI parsing, crash logging, and self-test."""

import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import threading
import types

import pytest

import typepyyy
from typepyyy import gui_state, launcher, presets, timing_engine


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
    pytest.importorskip("tkinter")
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
    profiles_evidence = evidence["generation"]["profiles"]
    assert set(profiles_evidence) == set(timing_engine.PROFILE_NAMES)
    for profile_name in timing_engine.PROFILE_NAMES:
        assert profiles_evidence[profile_name]["reconstructed_text_matches"] is True
        assert profiles_evidence[profile_name]["keystroke_count"] > 0
    assert evidence["tkinter"]["initialized"] is True
    assert evidence["tkinter"]["destroyed"] is True
    assert len(evidence["setups"]) == len(presets.list_presets())
    assert {"preview", "confirmed", "slower", "breaks", "quick-verify"}.issubset(
        set(evidence["setups"])
    )


def test_launcher_main_logs_crash_and_shows_dialog_when_windowed(monkeypatch, tmp_path):
    monkeypatch.setenv("TYPEPYYY_DATA_DIR", str(tmp_path))
    shown = []
    monkeypatch.setattr(launcher, "_show_fatal_error_dialog", shown.append)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)

    fake_gui = types.ModuleType("typepyyy.gui")
    fake_gui.main = lambda: (_ for _ in ()).throw(RuntimeError("tk init boom"))
    monkeypatch.setitem(sys.modules, "typepyyy.gui", fake_gui)
    monkeypatch.setattr(typepyyy, "gui", fake_gui, raising=False)

    assert launcher.main([]) == 1
    assert shown and "tk init boom" in shown[0]
    crash_log = tmp_path / "Typepyyy" / "logs" / "crash.log"
    assert crash_log.exists()
    assert "tk init boom" in crash_log.read_text(encoding="utf-8")


def _stub_gui_and_tk(monkeypatch):
    """Stub tkinter and typepyyy.gui so run_self_test can run without _tkinter."""
    class _DummyRoot:
        def withdraw(self):
            pass

        def update_idletasks(self):
            pass

        def destroy(self):
            pass

    class _DummyVar:
        def __init__(self):
            self.value = ""

        def set(self, value):
            self.value = value

        def get(self):
            return self.value

    class _DummyApp:
        def __init__(self, _root):
            self.setup = _DummyVar()
            self._params = presets.default_parameter_strings()
            self._emit = presets.list_presets()[0].to_gui_emit_options()

        def _apply_setup(self):
            preset = presets.get_preset(self.setup.get())
            self._params = preset.to_gui_parameters()
            self._emit = preset.to_gui_emit_options()

        def _raw_parameters(self):
            return dict(self._params)

        def _raw_emit_options(self):
            return dict(self._emit)

    fake_tk = types.ModuleType("tkinter")
    fake_tk.Tk = _DummyRoot
    fake_gui = types.ModuleType("typepyyy.gui")
    fake_gui.Application = _DummyApp
    fake_gui.collect_parameters = gui_state.collect_parameters
    fake_gui.collect_emit_options = gui_state.collect_emit_options

    monkeypatch.setitem(sys.modules, "tkinter", fake_tk)
    monkeypatch.setitem(sys.modules, "typepyyy.gui", fake_gui)
    monkeypatch.setattr(typepyyy, "gui", fake_gui, raising=False)


def test_run_self_test_verifies_all_five_profiles(monkeypatch, tmp_path):
    _stub_gui_and_tk(monkeypatch)
    report_path = tmp_path / "self-test.json"

    rc = launcher.run_self_test(report_path)
    assert rc == 0

    evidence = json.loads(report_path.read_text(encoding="utf-8"))
    assert evidence["success"] is True
    assert evidence["generation"]["reconstructed_text_matches"] is True
    assert evidence["generation"]["keystroke_count"] > 0
    profiles_evidence = evidence["generation"]["profiles"]
    assert tuple(profiles_evidence.keys()) == timing_engine.PROFILE_NAMES
    assert set(profiles_evidence) == {"novice", "slow", "average", "fast", "expert"}
    for profile_name in timing_engine.PROFILE_NAMES:
        entry = profiles_evidence[profile_name]
        assert entry["reconstructed_text_matches"] is True
        assert entry["keystroke_count"] > 0
        assert isinstance(entry["wpm_active"], (int, float))
    assert len(evidence["setups"]) == len(presets.list_presets())
    assert {"preview", "confirmed", "slower", "breaks", "quick-verify"}.issubset(
        set(evidence["setups"])
    )


def test_run_self_test_reports_single_profile_reconstruction_failure(
    monkeypatch, tmp_path
):
    from typepyyy import main as main_mod

    _stub_gui_and_tk(monkeypatch)
    real_generate = main_mod.generate_full_output

    def broken_expert(text, profile="average", **kwargs):
        record = real_generate(text, profile=profile, **kwargs)
        if profile == "expert":
            record = dict(record)
            record["keystrokes"] = [{"kind": "key", "char": "X"}]
        return record

    monkeypatch.setattr(main_mod, "generate_full_output", broken_expert)
    report_path = tmp_path / "self-test-fail.json"

    rc = launcher.run_self_test(report_path)
    assert rc == 1

    evidence = json.loads(report_path.read_text(encoding="utf-8"))
    assert evidence["success"] is False
    assert evidence["generation"]["reconstructed_text_matches"] is False
    profiles_evidence = evidence["generation"]["profiles"]
    assert profiles_evidence["expert"]["reconstructed_text_matches"] is False
    for profile_name in ("novice", "slow", "average", "fast"):
        assert profiles_evidence[profile_name]["reconstructed_text_matches"] is True


def test_safe_stream_rotates_in_session_when_exceeding_max_log_bytes(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(launcher, "MAX_LOG_BYTES", 32)
    log_path = tmp_path / "session.log"
    backup = tmp_path / "session.log.1"

    stream = launcher.SafeStream(log_path, name="stdout")
    try:
        assert stream.write("a" * 16) == 16
        assert not backup.exists()
        assert stream._bytes_written == 16

        # Crossing MAX_LOG_BYTES rotates cleanly under lock and resets counter.
        assert stream.write("b" * 20) == 20
        assert backup.exists()
        assert backup.read_text(encoding="utf-8") == ("a" * 16) + ("b" * 20)
        assert stream._bytes_written == 0
        assert log_path.read_text(encoding="utf-8") == ""

        # Subsequent writes go into the freshly opened log file.
        assert stream.write("fresh-after-rotate\n") == 19
        assert stream._bytes_written == 19
        assert log_path.read_text(encoding="utf-8") == "fresh-after-rotate\n"

        # Crossing the limit a second time rotates again, bounding disk usage.
        assert stream.write("c" * 20) == 20
        assert backup.read_text(encoding="utf-8") == "fresh-after-rotate\n" + ("c" * 20)
        assert stream._bytes_written == 0
        assert stream.write("tail\n") == 5
        assert log_path.read_text(encoding="utf-8") == "tail\n"
    finally:
        stream.close()


def test_safe_stream_in_session_rotation_counts_utf8_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "MAX_LOG_BYTES", 10)
    log_path = tmp_path / "utf8.log"
    backup = tmp_path / "utf8.log.1"

    stream = launcher.SafeStream(log_path, name="stdout")
    try:
        # 3 emoji = 3 chars but 12 UTF-8 bytes (>= 10), triggering rotation.
        payload = "\U0001f600\U0001f600\U0001f600"
        assert stream.write(payload) == 3
        assert backup.exists()
        assert backup.read_text(encoding="utf-8") == payload
        assert stream._bytes_written == 0
    finally:
        stream.close()


@pytest.mark.skipif(os.name != "posix", reason="POSIX symlink and permission semantics")
def test_open_private_append_rejects_symlinks_and_uses_nofollow(tmp_path, monkeypatch):
    target = tmp_path / "victim.txt"
    target.write_text("precious", encoding="utf-8")

    # 1. Existing symlink log_path is rejected without modifying target.
    symlink_log = tmp_path / "app.log"
    symlink_log.symlink_to(target)
    with pytest.raises(OSError):
        launcher._open_private_append(symlink_log)
    assert target.read_text(encoding="utf-8") == "precious"

    # 2. Dangling symlink log_path is rejected without creating target.
    dangling_target = tmp_path / "never-created.txt"
    dangling_log = tmp_path / "dangling.log"
    dangling_log.symlink_to(dangling_target)
    with pytest.raises(OSError):
        launcher._open_private_append(dangling_log)
    assert not dangling_target.exists()

    # 3. Symlinked parent directory is rejected.
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    symlink_dir = tmp_path / "link_dir"
    symlink_dir.symlink_to(real_dir)
    with pytest.raises(OSError):
        launcher._open_private_append(symlink_dir / "nested.log")

    # 4. Symlink at rotation backup `<name>.1` is rejected during rotation.
    monkeypatch.setattr(launcher, "MAX_LOG_BYTES", 16)
    oversized = tmp_path / "rotate.log"
    oversized.write_text("z" * 32, encoding="utf-8")
    backup_link = tmp_path / "rotate.log.1"
    backup_link.symlink_to(target)
    with pytest.raises(OSError):
        launcher._open_private_append(oversized)
    assert target.read_text(encoding="utf-8") == "precious"
    assert oversized.read_text(encoding="utf-8") == "z" * 32

    # 5. Normal open passes O_NOFOLLOW and enforces 0o600 permissions.
    observed_flags = []
    real_open = os.open

    def spy_open(path, flags, mode=0o777, *args, **kwargs):
        observed_flags.append(flags)
        return real_open(path, flags, mode, *args, **kwargs)

    monkeypatch.setattr(os, "open", spy_open)
    normal_log = tmp_path / "ok.log"
    with launcher._open_private_append(normal_log) as handle:
        handle.write("safe\n")
    assert observed_flags
    if hasattr(os, "O_NOFOLLOW"):
        assert observed_flags[-1] & os.O_NOFOLLOW
    assert (os.lstat(normal_log).st_mode & 0o777) == 0o600


@pytest.mark.skipif(os.name != "posix", reason="POSIX symlink semantics")
def test_safe_stream_in_session_rotation_refuses_symlink_backup(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "MAX_LOG_BYTES", 16)
    target = tmp_path / "victim.txt"
    target.write_text("untouched", encoding="utf-8")
    log_path = tmp_path / "live.log"
    backup = tmp_path / "live.log.1"

    stream = launcher.SafeStream(log_path, name="stderr")
    try:
        # Attacker plants a symlink at backup after stream startup.
        backup.symlink_to(target)
        # Write exceeding MAX_LOG_BYTES must not overwrite symlink target or crash.
        assert stream.write("x" * 24) == 24
        assert target.read_text(encoding="utf-8") == "untouched"
        assert stream._file is None
    finally:
        stream.close()


@pytest.mark.skipif(os.name != "posix", reason="POSIX per-UID /tmp fallback semantics")
def test_resolve_log_dir_uses_per_uid_private_temp_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(
        launcher.presets,
        "get_app_data_dir",
        lambda **kwargs: (_ for _ in ()).throw(PermissionError("read-only")),
    )
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("TMPDIR", str(tmp_path))

    # Pre-create user dir with overly permissive mode to verify 0o700 enforcement.
    uid = os.getuid()
    user_dir = tmp_path / f"typepyyy-{uid}"
    user_dir.mkdir(mode=0o755)

    resolved = launcher._resolve_log_dir()
    expected = user_dir / "logs"
    assert resolved == expected
    assert not (tmp_path / "Typepyyy").exists()
    assert (os.lstat(user_dir).st_mode & 0o777) == 0o700
    assert (os.lstat(expected).st_mode & 0o777) == 0o700


@pytest.mark.skipif(os.name != "posix", reason="POSIX per-UID /tmp fallback semantics")
def test_resolve_log_dir_falls_back_to_mkdtemp_on_symlink_or_foreign_owner(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        launcher.presets,
        "get_app_data_dir",
        lambda **kwargs: (_ for _ in ()).throw(PermissionError("read-only")),
    )
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("TMPDIR", str(tmp_path))

    uid = os.getuid()
    user_dir = tmp_path / f"typepyyy-{uid}"
    decoy = tmp_path / "decoy"
    decoy.mkdir()

    # Case 1: user_dir itself is a symlink -> must fall back to mkdtemp.
    user_dir.symlink_to(decoy)
    resolved = launcher._resolve_log_dir()
    assert resolved is not None
    assert resolved != decoy / "logs"
    assert resolved.parent == tmp_path
    assert resolved.name.startswith("typepyyy-logs-")
    assert (os.lstat(resolved).st_mode & 0o777) == 0o700
    user_dir.unlink()

    # Case 2: logs subdir inside user_dir is a symlink -> must fall back to mkdtemp.
    user_dir.mkdir(mode=0o700)
    (user_dir / "logs").symlink_to(decoy)
    resolved_sub = launcher._resolve_log_dir()
    assert resolved_sub is not None
    assert resolved_sub != decoy
    assert resolved_sub.parent == tmp_path
    assert resolved_sub.name.startswith("typepyyy-logs-")
    assert (os.lstat(resolved_sub).st_mode & 0o777) == 0o700
    (user_dir / "logs").unlink()

    # Case 3: user_dir appears owned by another user -> must fall back to mkdtemp.
    real_lstat = os.lstat

    def fake_lstat(path, *args, **kwargs):
        st = real_lstat(path, *args, **kwargs)
        if Path(path) == user_dir:
            return types.SimpleNamespace(
                st_mode=stat.S_IFDIR | 0o700,
                st_uid=uid + 1,
            )
        return st

    monkeypatch.setattr(os, "lstat", fake_lstat)
    resolved_foreign = launcher._resolve_log_dir()
    assert resolved_foreign is not None
    assert resolved_foreign != user_dir / "logs"
    assert resolved_foreign.parent == tmp_path
    assert resolved_foreign.name.startswith("typepyyy-logs-")
    assert (real_lstat(resolved_foreign).st_mode & 0o777) == 0o700


def test_show_fatal_error_dialog_sets_win32_messagebox_signature(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    calls = []

    class _FakeMessageBoxW:
        def __init__(self):
            self.argtypes = None
            self.restype = None

        def __call__(self, hwnd, text, caption, flags):
            calls.append((hwnd, text, caption, flags))
            return 1

    fake_msgbox = _FakeMessageBoxW()
    created_dlls = []

    class _FakeWinDLL:
        def __init__(self, name, use_last_error=False, winmode=None):
            created_dlls.append((name, use_last_error, winmode))
            self.MessageBoxW = fake_msgbox

    monkeypatch.setattr(ctypes, "WinDLL", _FakeWinDLL, raising=False)

    launcher._show_fatal_error_dialog("startup failed")

    assert created_dlls == [("user32", True, 0x00000800)]
    assert fake_msgbox.argtypes == (
        wintypes.HWND,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.UINT,
    )
    assert fake_msgbox.restype is ctypes.c_int
    assert calls == [(None, "startup failed", "Typepyyy failed to start", 0x10)]


@pytest.mark.skipif(os.name != "posix", reason="POSIX symlink and permission semantics")
def test_resolve_log_dir_symlinked_app_dir_never_mutates_target_permissions(
    tmp_path, monkeypatch
):
    fallback_tmp = tmp_path / "tmp"
    fallback_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(fallback_tmp))
    monkeypatch.setenv("TMPDIR", str(fallback_tmp))

    # Case 1: Symlinked Typepyyy dir must not have its target chmodded.
    base1 = tmp_path / "data1"
    base1.mkdir()
    victim1 = tmp_path / "victim1"
    victim1.mkdir()
    os.chmod(victim1, 0o755)  # noqa: S103 - intentional non-0o700 target mode
    (base1 / "Typepyyy").symlink_to(victim1)

    monkeypatch.setenv("TYPEPYYY_DATA_DIR", str(base1))
    resolved1 = launcher._resolve_log_dir()
    assert resolved1 is not None
    assert not str(resolved1).startswith(str(victim1))
    assert not (victim1 / "logs").exists()
    assert (os.lstat(victim1).st_mode & 0o777) == 0o755

    # Case 2: Symlinked Typepyyy/logs dir must not have its target chmodded.
    base2 = tmp_path / "data2"
    base2.mkdir()
    app_dir2 = base2 / "Typepyyy"
    app_dir2.mkdir()
    victim2 = tmp_path / "victim2"
    victim2.mkdir()
    os.chmod(victim2, 0o755)  # noqa: S103 - intentional non-0o700 target mode
    (app_dir2 / "logs").symlink_to(victim2)

    monkeypatch.setenv("TYPEPYYY_DATA_DIR", str(base2))
    resolved2 = launcher._resolve_log_dir()
    assert resolved2 is not None
    assert resolved2 != victim2
    assert (os.lstat(victim2).st_mode & 0o777) == 0o755


@pytest.mark.skipif(os.name != "posix", reason="POSIX symlink and permission semantics")
def test_open_private_append_rejects_symlinked_ancestor_dirs(tmp_path):
    victim = tmp_path / "victim"
    victim.mkdir()
    os.chmod(victim, 0o755)  # noqa: S103 - intentional non-0o700 target mode
    link_dir = tmp_path / "link_dir"
    link_dir.symlink_to(victim)

    # Missing child under symlinked ancestor must be refused without mkdir/chmod.
    with pytest.raises(OSError, match="symlink"):
        launcher._open_private_append(link_dir / "nested" / "app.log")
    assert not (victim / "nested").exists()
    assert (os.lstat(victim).st_mode & 0o777) == 0o755

    # Existing child inside symlinked ancestor must also be refused.
    existing_sub = victim / "existing_sub"
    existing_sub.mkdir()
    os.chmod(existing_sub, 0o755)  # noqa: S103 - intentional non-0o700 target mode
    with pytest.raises(OSError, match="symlink"):
        launcher._open_private_append(link_dir / "existing_sub" / "app.log")
    assert not (existing_sub / "app.log").exists()
    assert (os.lstat(existing_sub).st_mode & 0o777) == 0o755


def test_self_test_without_log_dir_uses_private_mkdtemp_directory(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(launcher, "sanitize_frozen_environment", lambda: None)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("TMPDIR", str(tmp_path))

    seen_paths: list[Path] = []

    def fake_self_test(output_path: Path) -> int:
        seen_paths.append(output_path)
        return 0

    monkeypatch.setattr(launcher, "run_self_test", fake_self_test)

    assert launcher.main(["--self-test"]) == 0
    assert len(seen_paths) == 1
    out = seen_paths[0]
    assert out.name == "self-test-result.json"
    assert out.parent != tmp_path
    assert out.parent.parent == tmp_path
    assert out.parent.name.startswith("typepyyy-selftest-")
    if os.name == "posix":
        assert (os.lstat(out.parent).st_mode & 0o777) == 0o700


def test_self_test_without_log_dir_prints_fallback_report_path(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(launcher, "sanitize_frozen_environment", lambda: None)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(launcher, "run_self_test", lambda _path: 0)

    assert launcher.main(["--self-test"]) == 0
    captured = capsys.readouterr()
    assert "self-test-result.json" in captured.out
    assert "typepyyy-selftest-" in captured.out


def test_run_self_test_exercises_rich_model_replay_diagnostics_and_timeline(
    monkeypatch, tmp_path
):
    _stub_gui_and_tk(monkeypatch)
    report_path = tmp_path / "self-test-full.json"

    assert launcher.run_self_test(report_path) == 0
    evidence = json.loads(report_path.read_text(encoding="utf-8"))
    assert evidence["success"] is True

    rich = evidence["generation"]["rich_model"]
    assert rich["reconstructed_text_matches"] is True
    assert rich["keystroke_count"] > 0

    subsystems = evidence["subsystems"]
    assert subsystems["replay"]["ok"] is True
    assert subsystems["replay"]["length"] > 0
    assert subsystems["diagnostics"]["ok"] is True
    assert subsystems["diagnostics"]["length"] > 0
    assert subsystems["execution_timeline"]["ok"] is True
    assert subsystems["execution_timeline"]["event_count"] > 0


def test_safe_stream_concurrent_rotation_permission_error_reopens_append(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(launcher, "MAX_LOG_BYTES", 16)
    log_path = tmp_path / "shared.log"

    stream = launcher.SafeStream(log_path, name="stdout")
    try:
        # Simulate Windows sharing violation when another process holds the log open.
        monkeypatch.setattr(
            launcher.os,
            "replace",
            lambda _src, _dst: (_ for _ in ()).throw(
                PermissionError("file in use by another process")
            ),
        )
        assert stream.write("a" * 20) == 20
        assert stream._file is not None
        assert stream._bytes_written == 0
        # Subsequent writes continue appending to log_path instead of dropping logs.
        assert stream.write("still-logged\n") == 13
    finally:
        stream.close()

    content = log_path.read_text(encoding="utf-8")
    assert "a" * 20 in content
    assert "still-logged\n" in content


def test_safe_stream_concurrent_rotation_file_not_found_opens_fresh_log(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(launcher, "MAX_LOG_BYTES", 16)
    log_path = tmp_path / "raced.log"

    stream = launcher.SafeStream(log_path, name="stdout")
    try:
        # Simulate another concurrent process rotating log_path away right before os.replace.
        def fake_replace(src, _dst):
            Path(src).unlink(missing_ok=True)
            raise FileNotFoundError(str(src))

        monkeypatch.setattr(launcher.os, "replace", fake_replace)
        assert stream.write("b" * 20) == 20
        assert stream._file is not None
        assert stream.write("after-race\n") == 11
    finally:
        stream.close()

    assert log_path.read_text(encoding="utf-8") == "after-race\n"


def test_resolve_log_dir_catches_invalid_typepyyy_data_dir_value_error(
    tmp_path, monkeypatch
):
    fallback_tmp = tmp_path / "tmp"
    fallback_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(fallback_tmp))
    monkeypatch.setenv("TMPDIR", str(fallback_tmp))

    for bad_dir in ("relative/data/dir", "/tmp/bad\x00dir"):
        monkeypatch.setattr(
            presets.os, "environ", {**os.environ, "TYPEPYYY_DATA_DIR": bad_dir}
        )
        resolved = launcher._resolve_log_dir()
        assert resolved is not None
        assert resolved.is_dir()


def test_log_fallback_precedes_creation_under_linked_ancestor(tmp_path, monkeypatch):
    linked = tmp_path / "linked"
    linked.mkdir()
    base = linked / "missing"
    monkeypatch.setenv("TYPEPYYY_DATA_DIR", str(base))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    real = presets._is_link_or_junction
    monkeypatch.setattr(presets, "_is_link_or_junction", lambda p: p == linked or real(p))
    resolved = launcher._resolve_log_dir()
    assert resolved is not None and resolved.is_dir() and linked not in resolved.parents
    assert not base.exists()


def test_resolve_log_dir_windows_temp_fallback_uses_mkdtemp(tmp_path, monkeypatch):
    class _NtOsProxy:
        name = "nt"

        def __getattr__(self, attr):
            return getattr(os, attr)

    monkeypatch.setattr(launcher, "os", _NtOsProxy())
    monkeypatch.setattr(
        launcher.presets,
        "get_app_data_dir",
        lambda **kwargs: (_ for _ in ()).throw(PermissionError("read-only")),
    )
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("TMPDIR", str(tmp_path))

    resolved = launcher._resolve_log_dir()
    assert resolved is not None
    assert resolved.parent == tmp_path
    assert resolved.name.startswith("typepyyy-logs-")
    assert not (tmp_path / "Typepyyy").exists()


def test_launcher_rejects_windows_reparse_point_junctions(tmp_path, monkeypatch):
    junction_dir = tmp_path / "junction_logs"
    junction_dir.mkdir()
    real_lstat = os.lstat

    def fake_lstat(path, *args, **kwargs):
        st = real_lstat(path, *args, **kwargs)
        if Path(path) == junction_dir:
            return types.SimpleNamespace(
                st_mode=stat.S_IFDIR | 0o700,
                st_file_attributes=presets._FILE_ATTRIBUTE_REPARSE_POINT,
                st_reparse_tag=0,
            )
        return st

    monkeypatch.setattr(presets.os, "lstat", fake_lstat)
    with pytest.raises(OSError, match="junction|symlink"):
        launcher._ensure_private_parent_dir(junction_dir)
    with pytest.raises(OSError, match="junction|symlink"):
        launcher._open_private_append(junction_dir / "app.log")


@pytest.mark.skipif(os.name != "posix", reason="POSIX UID ownership semantics")
def test_posix_ownership_enforced_on_existing_parent_dir_and_log_file(
    tmp_path, monkeypatch
):
    uid = os.getuid()
    existing_dir = tmp_path / "owned_check"
    existing_dir.mkdir()
    log_file = existing_dir / "app.log"
    log_file.write_text("hi\n", encoding="utf-8")
    dir_ino = existing_dir.stat().st_ino
    file_ino = log_file.stat().st_ino

    # 1. Existing parent directory owned by another UID is rejected.
    real_fstat = os.fstat

    def fake_fstat_dir(fd):
        st = real_fstat(fd)
        if st.st_ino == dir_ino:
            return types.SimpleNamespace(
                st_mode=st.st_mode, st_uid=uid + 1, st_size=st.st_size
            )
        return st

    monkeypatch.setattr(launcher.os, "fstat", fake_fstat_dir)
    with pytest.raises(OSError, match="not owned by current user"):
        launcher._ensure_private_parent_dir(existing_dir)

    # 2. Existing log file owned by another UID is rejected.
    def fake_fstat_file(fd):
        st = real_fstat(fd)
        if st.st_ino == file_ino:
            return types.SimpleNamespace(
                st_mode=st.st_mode, st_uid=uid + 1, st_size=st.st_size
            )
        return st

    monkeypatch.setattr(launcher.os, "fstat", fake_fstat_file)
    with pytest.raises(OSError, match="not owned by current user"):
        launcher._open_private_append(log_file)


def test_thread_excepthook_skips_system_exit(tmp_path, monkeypatch):
    monkeypatch.setenv("TYPEPYYY_DATA_DIR", str(tmp_path))
    prev_hook = threading.excepthook
    try:
        log_dir = launcher.sanitize_frozen_environment()
        assert log_dir is not None
        crash_log = log_dir / "crash.log"
        assert not crash_log.exists()

        args = types.SimpleNamespace(
            exc_type=SystemExit,
            exc_value=SystemExit(0),
            exc_traceback=None,
            thread=threading.current_thread(),
        )
        threading.excepthook(args)
        assert not crash_log.exists()

        err_args = types.SimpleNamespace(
            exc_type=RuntimeError,
            exc_value=RuntimeError("worker failure"),
            exc_traceback=None,
            thread=threading.current_thread(),
        )
        threading.excepthook(err_args)
        assert crash_log.exists()
        assert "worker failure" in crash_log.read_text(encoding="utf-8")
    finally:
        threading.excepthook = prev_hook
