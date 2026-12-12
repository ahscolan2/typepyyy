"""Tests for build_exe.py packaging checks, provenance, and metadata."""

import importlib.machinery
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import types

import pytest

from typepyyy import __version__ as PACKAGE_VERSION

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
    observed = {}

    def fake_run(cmd, check=False, env=None, cwd=None):
        observed["cwd"] = cwd
        assert cmd[:3] == [sys.executable, "-m", "PyInstaller"]
        assert env["TYPEPYYY_CONSOLE"] == "1"
        assert env["TYPEPYYY_ONEDIR"] == "0"
        assert cwd == REPO_ROOT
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
    assert observed["cwd"] == REPO_ROOT

    checksum_path = dist_dir / "Typepyyy.exe.sha256"
    build_info_path = dist_dir / "build-info.json"
    assert checksum_path.exists()
    assert (dist_dir / "LICENSE").read_bytes() == (REPO_ROOT / "LICENSE").read_bytes()
    assert (dist_dir / "THIRD_PARTY_LICENSES.txt").exists()

    # Both metadata files must use explicit LF newlines.
    checksum_raw = checksum_path.read_bytes()
    build_info_raw = build_info_path.read_bytes()
    assert checksum_raw.endswith(b"\n") and b"\r\n" not in checksum_raw
    assert build_info_raw.endswith(b"\n") and b"\r\n" not in build_info_raw

    info = json.loads(build_info_raw.decode("utf-8"))
    assert info["name"] == "Typepyyy"
    assert info["source_commit"] == "deadbeef"
    assert info["source_modified"] is False
    assert info["debug_console"] is True
    assert info["onedir"] is False
    assert "wcwidth" in info["dependencies"]


def test_build_executable_rejects_missing_or_directory_spec(
    monkeypatch, tmp_path, capsys
):
    called = []
    monkeypatch.setattr(
        build_exe.subprocess,
        "run",
        lambda *args, **kwargs: called.append(args),
    )

    # Non-existent spec file.
    rc_missing = build_exe.build_executable(
        spec_path=tmp_path / "missing.spec",
        dist_dir=tmp_path / "dist",
        work_dir=tmp_path / "build",
    )
    assert rc_missing == 1
    assert "not found" in capsys.readouterr().err
    assert called == []

    # Directory passed as spec_path must be rejected cleanly.
    spec_dir = tmp_path / "not_a_file.spec"
    spec_dir.mkdir()
    rc_dir = build_exe.build_executable(
        spec_path=spec_dir,
        dist_dir=tmp_path / "dist",
        work_dir=tmp_path / "build",
    )
    assert rc_dir == 1
    assert "regular file" in capsys.readouterr().err
    assert called == []


def test_build_executable_enforces_strict_json_allow_nan_false(monkeypatch, tmp_path):
    spec_file = tmp_path / "Typepyyy.spec"
    spec_file.write_text("# spec\n", encoding="utf-8")
    dist_dir = tmp_path / "dist"
    work_dir = tmp_path / "build"

    def fake_run(cmd, check=False, env=None, cwd=None):
        assert cwd == REPO_ROOT
        dist_dir.mkdir(parents=True, exist_ok=True)
        (dist_dir / "Typepyyy.exe").write_bytes(b"MZ-fake-exe")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(build_exe.subprocess, "run", fake_run)
    monkeypatch.setattr(build_exe, "_git_provenance", lambda _root: ("deadbeef", False))
    monkeypatch.setattr(build_exe, "_package_version", lambda _name: float("nan"))

    with pytest.raises(ValueError, match="not JSON compliant"):
        build_exe.build_executable(
            spec_path=spec_file,
            dist_dir=dist_dir,
            work_dir=work_dir,
        )


def test_spec_and_manifest_exist_and_bundle_licenses():
    spec_text = (REPO_ROOT / "Typepyyy.spec").read_text(encoding="utf-8")
    assert "THIRD_PARTY_LICENSES.txt" in spec_text
    assert '"wcwidth"' in spec_text
    assert '"pynput.keyboard._win32"' in spec_text
    assert '"pynput.mouse._win32"' in spec_text
    assert "Typepyyy.manifest" in spec_text
    assert (REPO_ROOT / "Typepyyy.manifest").exists()
    assert (REPO_ROOT / "THIRD_PARTY_LICENSES.txt").exists()


def _read_pyproject_version() -> str:
    pyproject_path = REPO_ROOT / "pyproject.toml"
    raw = pyproject_path.read_text(encoding="utf-8")
    try:
        import tomllib
    except ModuleNotFoundError:
        match = re.search(
            r'^version\s*=\s*"([^"]+)"', raw, flags=re.MULTILINE
        )
        assert match is not None
        return match.group(1)
    return tomllib.loads(raw)["project"]["version"]


def _load_spec_module_for_win32(
    monkeypatch,
    *,
    spec_root: Path = REPO_ROOT,
    copy_metadata_fn=None,
    observed: dict | None = None,
):
    """Load Typepyyy.spec with stubbed PyInstaller objects as if building on win32."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    pyinstaller_pkg = types.ModuleType("PyInstaller")
    utils_pkg = types.ModuleType("PyInstaller.utils")
    hooks_mod = types.ModuleType("PyInstaller.utils.hooks")
    hooks_mod.collect_data_files = lambda *_args, **_kwargs: []

    def fake_collect_submodules(name):
        if observed is not None and name == "typepyyy":
            observed["sys_path_0_on_typepyyy"] = sys.path[0]
        return [name]

    def default_copy_metadata(dist_name):
        if observed is not None:
            observed.setdefault("copy_metadata_calls", []).append(dist_name)
        return [(f"/fake/{dist_name}.dist-info", f"{dist_name}.dist-info")]

    hooks_mod.collect_submodules = fake_collect_submodules
    hooks_mod.copy_metadata = copy_metadata_fn or default_copy_metadata

    win32_pkg = types.ModuleType("PyInstaller.utils.win32")
    versioninfo_mod = types.ModuleType("PyInstaller.utils.win32.versioninfo")
    versioninfo_mod.FixedFileInfo = lambda **kwargs: types.SimpleNamespace(**kwargs)
    versioninfo_mod.StringFileInfo = lambda kids: types.SimpleNamespace(kids=kids)
    versioninfo_mod.StringTable = lambda lang, entries: types.SimpleNamespace(
        lang=lang, entries=entries
    )
    versioninfo_mod.StringStruct = lambda key, val: (key, val)
    versioninfo_mod.VarFileInfo = lambda kids: types.SimpleNamespace(kids=kids)
    versioninfo_mod.VarStruct = lambda key, val: (key, val)
    versioninfo_mod.VSVersionInfo = lambda **kwargs: types.SimpleNamespace(**kwargs)

    monkeypatch.setitem(sys.modules, "PyInstaller", pyinstaller_pkg)
    monkeypatch.setitem(sys.modules, "PyInstaller.utils", utils_pkg)
    monkeypatch.setitem(sys.modules, "PyInstaller.utils.hooks", hooks_mod)
    monkeypatch.setitem(sys.modules, "PyInstaller.utils.win32", win32_pkg)
    monkeypatch.setitem(
        sys.modules, "PyInstaller.utils.win32.versioninfo", versioninfo_mod
    )
    monkeypatch.setattr(sys, "platform", "win32")

    loader = importlib.machinery.SourceFileLoader(
        "typepyyy_spec_under_test", str(REPO_ROOT / "Typepyyy.spec")
    )
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    module.SPECPATH = str(spec_root)

    def fake_analysis(*args, **kwargs):
        if observed is not None:
            observed["analysis_datas"] = list(kwargs.get("datas", []))
        return types.SimpleNamespace(pure=[], scripts=[], binaries=[], datas=[])

    module.Analysis = fake_analysis
    module.PYZ = lambda *args, **kwargs: types.SimpleNamespace()
    module.EXE = lambda *args, **kwargs: types.SimpleNamespace(**kwargs)
    module.COLLECT = lambda *args, **kwargs: types.SimpleNamespace(**kwargs)
    loader.exec_module(module)
    return module


def test_four_way_version_parity_and_dynamic_spec_derivation(monkeypatch, tmp_path):
    pyproject_version = _read_pyproject_version()
    assert pyproject_version == PACKAGE_VERSION

    # 1. Verify Typepyyy.manifest matches `<version>.0`.
    manifest_text = (REPO_ROOT / "Typepyyy.manifest").read_text(encoding="utf-8")
    manifest_match = re.search(
        r'<assemblyIdentity\b[^>]*\bversion="([^"]+)"', manifest_text
    )
    assert manifest_match is not None
    manifest_version = manifest_match.group(1)

    # 2. Verify Typepyyy.spec has no hardcoded version tuple/string and derives
    #    VSVersionInfo dynamically from src/typepyyy/__init__.py.
    spec_text = (REPO_ROOT / "Typepyyy.spec").read_text(encoding="utf-8")
    assert f'"{manifest_version}"' not in spec_text
    assert "filevers=(" not in spec_text
    assert "prodvers=(" not in spec_text

    spec_mod = _load_spec_module_for_win32(monkeypatch)
    expected_tuple, expected_dotted = spec_mod._version_to_win32(PACKAGE_VERSION)

    assert manifest_version == expected_dotted
    assert spec_mod.package_version == PACKAGE_VERSION
    assert spec_mod.version_info is not None
    assert spec_mod.version_info.ffi.filevers == expected_tuple
    assert spec_mod.version_info.ffi.prodvers == expected_tuple

    string_entries = dict(spec_mod.version_info.kids[0].kids[0].entries)
    assert string_entries["FileVersion"] == expected_dotted
    assert string_entries["ProductVersion"] == expected_dotted
    assert spec_mod.exe.upx is False

    # 3. Verify dynamic derivation tracks changes to __init__.py rather than constants.
    fake_init = tmp_path / "__init__.py"
    fake_init.write_text('__version__ = "9.8.7"\n', encoding="utf-8")
    parsed = spec_mod._parse_package_version(str(fake_init))
    assert parsed == "9.8.7"
    assert spec_mod._version_to_win32(parsed) == ((9, 8, 7, 0), "9.8.7.0")
    assert spec_mod._version_to_win32("3.4.5rc1") == ((3, 4, 5, 0), "3.4.5.0")


def test_build_executable_resolves_spec_path_before_invoking_pyinstaller(
    monkeypatch, tmp_path
):
    spec_file = tmp_path / "Typepyyy.spec"
    spec_file.write_text("# spec\n", encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()
    unnormalized = sub / ".." / "Typepyyy.spec"
    dist_dir = tmp_path / "dist"
    work_dir = tmp_path / "build"
    seen_cmd: list[str] = []

    def fake_run(cmd, check=False, env=None, cwd=None):
        seen_cmd.extend(cmd)
        dist_dir.mkdir(parents=True, exist_ok=True)
        (dist_dir / "Typepyyy.exe").write_bytes(b"MZ-fake-exe")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(build_exe.subprocess, "run", fake_run)
    monkeypatch.setattr(build_exe, "_git_provenance", lambda _root: ("deadbeef", False))

    rc = build_exe.build_executable(
        spec_path=unnormalized,
        dist_dir=dist_dir,
        work_dir=work_dir,
    )
    assert rc == 0
    assert seen_cmd[3] == str(spec_file.resolve())


def test_github_workflows_harden_runner_os_retention_and_checksum_before_attest():
    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "${{ runner.os }}" not in ci_text
    assert '"$RUNNER_OS"' in ci_text

    release_text = (
        REPO_ROOT / ".github" / "workflows" / "release-exe.yml"
    ).read_text(encoding="utf-8")
    assert "retention-days: 14" in release_text
    assert "dist\\Typepyyy.exe.sha256" in release_text
    assert "Get-FileHash" in release_text
    checksum_pos = release_text.index("Get-FileHash")
    attest_pos = release_text.index("attest-build-provenance")
    assert checksum_pos < attest_pos

    # Neither workflow may use Start-Process -ArgumentList "--self-test", $report
    # (which space-splits paths containing whitespace).
    for workflow in (ci_text, release_text):
        assert 'Start-Process -FilePath $exe -ArgumentList "--self-test", $report' not in workflow
        assert "ProcessStartInfo" in workflow

    # CI checks sdist install (verifying import resolves under target dir), Linux xvfb-run,
    # and installed benchmark module.
    assert "dist/*.tar.gz" in ci_text
    assert "is_relative_to" in ci_text
    assert "xvfb-run" in ci_text
    assert "python -m typepyyy.benchmark" in ci_text
    assert "python benchmark.py" not in ci_text

    # Release workflow splits build-and-test (read-only) from release (write/attest),
    # and passes GH_REPO so `gh release` works without actions/checkout.
    assert "build-and-test:" in release_text
    assert "needs: build-and-test" in release_text
    assert "ruff check" in release_text
    assert "python -m pytest" in release_text
    assert "actions/download-artifact@" in release_text
    assert "Typepyyy.manifest" in release_text
    assert "GH_REPO: ${{ github.repository }}" in release_text


def test_spec_prepends_src_root_bundles_pynput_metadata_and_checks_manifest(
    monkeypatch, tmp_path
):
    observed: dict = {}
    spec_mod = _load_spec_module_for_win32(monkeypatch, observed=observed)
    expected_src = str((REPO_ROOT / "src").resolve())
    assert observed["sys_path_0_on_typepyyy"] == expected_src
    assert observed["copy_metadata_calls"] == ["pynput"]
    assert any("pynput.dist-info" in dest for _src, dest in observed["analysis_datas"])
    assert spec_mod.package_version == PACKAGE_VERSION

    # A Windows build must include the bundled license metadata.
    def missing_pynput(name):
        raise importlib.metadata.PackageNotFoundError(name)

    with pytest.raises(importlib.metadata.PackageNotFoundError):
        _load_spec_module_for_win32(monkeypatch, copy_metadata_fn=missing_pynput)

    # Mismatched Typepyyy.manifest version must fail spec evaluation loudly.
    fake_repo = tmp_path / "repo"
    (fake_repo / "src" / "typepyyy").mkdir(parents=True)
    (fake_repo / "src" / "typepyyy" / "__init__.py").write_text(
        '__version__ = "2.3.0"\n', encoding="utf-8"
    )
    (fake_repo / "Typepyyy.manifest").write_text(
        '<assembly><assemblyIdentity version="1.0.0.0" name="Typepyyy"/></assembly>',
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Typepyyy.manifest"):
        _load_spec_module_for_win32(monkeypatch, spec_root=fake_repo)


def test_check_prerequisites_verifies_typepyyy_and_manifest_version_sync(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr(build_exe.sys, "platform", "win32")
    monkeypatch.setattr(build_exe.importlib.util, "find_spec", lambda _name: object())

    fake_repo = tmp_path / "repo"
    (fake_repo / "src" / "typepyyy").mkdir(parents=True)
    (fake_repo / "src" / "typepyyy" / "__init__.py").write_text(
        '__version__ = "2.3.0"\n', encoding="utf-8"
    )
    (fake_repo / "Typepyyy.manifest").write_text(
        '<assembly><assemblyIdentity version="2.3.0.0" name="Typepyyy"/></assembly>',
        encoding="utf-8",
    )

    def import_matching(name):
        if name == "typepyyy":
            return types.SimpleNamespace(__version__="2.3.0")
        return object()

    monkeypatch.setattr(build_exe.importlib, "import_module", import_matching)
    monkeypatch.setattr(build_exe, "_package_version", lambda _: "2.2.1")
    assert build_exe.check_prerequisites(repo_root=fake_repo) is False
    assert "metadata version" in capsys.readouterr().err
    monkeypatch.setattr(build_exe, "_package_version", lambda _: "2.3.0")
    assert build_exe.check_prerequisites(repo_root=fake_repo) is True

    # Stale installed typepyyy version must fail check_prerequisites.
    def import_stale(name):
        if name == "typepyyy":
            return types.SimpleNamespace(__version__="2.2.0")
        return object()

    monkeypatch.setattr(build_exe.importlib, "import_module", import_stale)
    assert build_exe.check_prerequisites(repo_root=fake_repo) is False
    assert "2.2.0" in capsys.readouterr().err

    # Mismatched Typepyyy.manifest version must fail check_prerequisites.
    monkeypatch.setattr(build_exe.importlib, "import_module", import_matching)
    (fake_repo / "Typepyyy.manifest").write_text(
        '<assembly><assemblyIdentity version="2.2.0.0" name="Typepyyy"/></assembly>',
        encoding="utf-8",
    )
    assert build_exe.check_prerequisites(repo_root=fake_repo) is False
    assert "Typepyyy.manifest" in capsys.readouterr().err


def test_build_exe_resolves_relative_paths_against_cwd_and_supports_custom_spec(
    monkeypatch, tmp_path, capsys
):
    work = tmp_path / "caller_cwd"
    work.mkdir()
    custom_spec = work / "custom.spec"
    custom_spec.write_text('exe = EXE(pyz, name="Typepyyy")\n', encoding="utf-8")

    monkeypatch.chdir(work)
    monkeypatch.setattr(build_exe, "check_prerequisites", lambda: True)
    monkeypatch.setattr(build_exe, "_git_provenance", lambda _root: ("abc123", False))

    seen = {}

    def fake_run(cmd, check=False, env=None, cwd=None):
        seen["cmd"] = cmd
        dist_out = Path(cmd[cmd.index("--distpath") + 1])
        dist_out.mkdir(parents=True, exist_ok=True)
        (dist_out / "Typepyyy.exe").write_bytes(b"MZ-custom")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(build_exe.subprocess, "run", fake_run)

    rc = build_exe.main(
        ["--spec", "custom.spec", "--dist-dir", "out_dist", "--work-dir", "out_work"]
    )
    assert rc == 0
    assert seen["cmd"][3] == str(custom_spec.resolve())
    assert seen["cmd"][seen["cmd"].index("--distpath") + 1] == str((work / "out_dist").resolve())
    assert seen["cmd"][seen["cmd"].index("--workpath") + 1] == str((work / "out_work").resolve())
    assert (work / "out_dist" / "Typepyyy.exe.sha256").exists()

    stdout = capsys.readouterr().out
    assert "typepyyy.launcher.main()" in stdout
    assert "typepyyy.gui.main()" not in stdout


def test_dependency_specs_aligned_across_pyproject_requirements_and_ci():
    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    req_text = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
    req_dev_text = (REPO_ROOT / "requirements-dev.txt").read_text(encoding="utf-8")
    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

    for text in (pyproject_text, req_dev_text, ci_text):
        assert "ruff>=0.6,<1" in text
    assert "playwright>=1.62,<2" in pyproject_text
    assert "playwright>=1.40" not in pyproject_text
    assert "playwright>=1.62,<2" in req_text
    assert "playwright>=1.40" not in req_text


def test_build_check_only_validates_spec(monkeypatch, tmp_path):
    monkeypatch.setattr(build_exe, "check_prerequisites", lambda: True)
    assert build_exe.main(["--check-only", "--spec", str(tmp_path)]) == 1
    assert build_exe.main(["--check-only"]) == 0
