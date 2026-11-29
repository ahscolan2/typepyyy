"""Tests for build_exe.py packaging checks, provenance, and metadata."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import types

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_build_exe():
    spec = importlib.util.spec_from_file_location("build_exe", REPO_ROOT / "build_exe.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build_exe = _load_build_exe()


def test_compute_sha256_matches_known_digest(tmp_path):
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"typepyyy")
    digest = build_exe.compute_sha256(sample)
    assert len(digest) == 64
    assert digest == build_exe.hashlib.sha256(b"typepyyy").hexdigest()


def test_check_prerequisites_rejects_non_windows(monkeypatch, capsys):
    monkeypatch.setattr(build_exe.sys, "platform", "linux")
    assert build_exe.check_prerequisites() is False
    assert "requires Windows" in capsys.readouterr().err


def test_check_prerequisites_checks_native_tkinter(monkeypatch, capsys):
    monkeypatch.setattr(build_exe.sys, "platform", "win32")
    monkeypatch.setattr(build_exe.importlib.util, "find_spec", lambda _name: object())

    def fail_tk(name):
        if name == "_tkinter":
            raise ImportError("no tcl/tk dll")
        return object()

    monkeypatch.setattr(build_exe.importlib, "import_module", fail_tk)
    assert build_exe.check_prerequisites() is False
    assert "_tkinter" in capsys.readouterr().err


def test_resolve_safe_git_rejects_cwd_hijack(monkeypatch, tmp_path):
    rogue_git = tmp_path / "git.exe"
    rogue_git.write_text("fake", encoding="utf-8")
    monkeypatch.setattr(build_exe.shutil, "which", lambda _name: str(rogue_git))
    assert build_exe._resolve_safe_git(tmp_path) is None


def test_git_provenance_detects_untracked_files(monkeypatch, tmp_path):
    monkeypatch.setattr(build_exe, "_resolve_safe_git", lambda _root: "/usr/bin/git")

    def fake_run(cmd, **kwargs):
        if cmd[1] == "rev-parse":
            return types.SimpleNamespace(stdout="abc123\n", returncode=0)
        if cmd[1] == "status":
            return types.SimpleNamespace(stdout="?? untracked.py\n", returncode=0)
        raise AssertionError(cmd)

    monkeypatch.setattr(build_exe.subprocess, "run", fake_run)
    revision, dirty = build_exe._git_provenance(tmp_path)
    assert revision == "abc123"
    assert dirty is True


def test_build_executable_writes_checksum_licenses_and_build_info(monkeypatch, tmp_path):
    spec_file = tmp_path / "Typepyyy.spec"
    spec_file.write_text("# spec\n", encoding="utf-8")
    dist_dir = tmp_path / "dist"
    work_dir = tmp_path / "build"

    def fake_run(cmd, check=False, env=None):
        assert cmd[:3] == [sys.executable, "-m", "PyInstaller"]
        assert env["TYPEPYYY_CONSOLE"] == "1"
        assert env["TYPEPYYY_ONEDIR"] == "0"
        dist_dir.mkdir(parents=True, exist_ok=True)
        (dist_dir / "Typepyyy.exe").write_bytes(b"MZ-fake-exe")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(build_exe.subprocess, "run", fake_run)
    monkeypatch.setattr(build_exe, "_git_provenance", lambda _root: ("deadbeef", False))

    rc = build_exe.build_executable(
        spec_path=spec_file,
        dist_dir=dist_dir,
        work_dir=work_dir,
        clean=True,
        debug_console=True,
        onedir=False,
    )
    assert rc == 0
    assert (dist_dir / "Typepyyy.exe.sha256").exists()
    assert (dist_dir / "THIRD_PARTY_LICENSES.txt").exists()
    info = json.loads((dist_dir / "build-info.json").read_text(encoding="utf-8"))
    assert info["name"] == "Typepyyy"
    assert info["source_commit"] == "deadbeef"
    assert info["source_modified"] is False
    assert info["debug_console"] is True
    assert info["onedir"] is False
    assert "wcwidth" in info["dependencies"]


def test_spec_and_manifest_exist_and_bundle_licenses():
    spec_text = (REPO_ROOT / "Typepyyy.spec").read_text(encoding="utf-8")
    assert "THIRD_PARTY_LICENSES.txt" in spec_text
    assert '"wcwidth"' in spec_text
    assert '"pynput.keyboard._win32"' in spec_text
    assert '"pynput.mouse._win32"' in spec_text
    assert "Typepyyy.manifest" in spec_text
    assert (REPO_ROOT / "Typepyyy.manifest").exists()
    assert (REPO_ROOT / "THIRD_PARTY_LICENSES.txt").exists()
