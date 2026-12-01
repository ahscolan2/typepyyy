"""Behavior checks for the GUI writing setups."""

from itertools import pairwise
import os

import pytest

from typepyyy import gui
from typepyyy import main
from typepyyy import presets
from typepyyy.emit_common import iter_timeline


@pytest.mark.parametrize("preset", presets.list_presets(), ids=lambda p: p.slug)
def test_setup_generates_its_sample_and_valid_emission_options(preset):
    record = main.generate_full_output(preset.sample_text, **gui.collect_parameters(preset.to_gui_parameters()))
    text = []
    for key in record["keystrokes"]:
        if key["kind"] == "backspace":
            text.pop()
        else:
            text.append(key["char"])
    assert "".join(text) == preset.sample_text
    options = gui.collect_emit_options(preset.to_gui_emit_options())
    assert (options is not None) == preset.emit_enabled
    if options:
        assert options.emit == "desktop"
        assert len(list(iter_timeline(record, speed=options.emit_speed, max_gap_s=options.emit_max_gap_s))) == 2 * len(record["keystrokes"])


def test_confirmed_paragraph_uses_the_successful_live_record_settings():
    preset = presets.get_preset("confirmed")
    record = main.generate_full_output(preset.sample_text, **gui.collect_parameters(preset.to_gui_parameters()))
    assert len(record["keystrokes"]) == 1023
    assert sum(k["kind"] == "backspace" for k in record["keystrokes"]) == 134
    assert record["target_text"] == "\n\n" + presets.PARAGRAPH
    assert preset.emit_speed == 2.5
    assert preset.emit_max_gap_s is None


def test_slow_profile_preserves_timing_but_takes_twice_as_long():
    quick = presets.get_preset("confirmed")
    slow = presets.get_preset("slower")
    record = main.generate_full_output(presets.PARAGRAPH, **gui.collect_parameters(quick.to_gui_parameters()))
    fast_events = list(iter_timeline(record, speed=quick.emit_speed))
    slow_events = list(iter_timeline(record, speed=slow.emit_speed))
    assert slow_events[-1][0] == pytest.approx(2 * fast_events[-1][0])


def test_breaks_setup_adds_real_gaps_without_changing_text():
    preset = presets.get_preset("breaks")
    record = main.generate_full_output(preset.sample_text, **gui.collect_parameters(preset.to_gui_parameters()))
    assert record["statistics"]["session_gaps"] >= 2
    events = list(iter_timeline(record, speed=preset.emit_speed, max_gap_s=preset.emit_max_gap_s))
    assert any(b[0] - a[0] >= 19.9 for a, b in pairwise(events))


def test_storage_paths_follow_user_data_directory(monkeypatch, tmp_path):
    monkeypatch.delenv("TYPEPYYY_DATA_DIR", raising=False)
    monkeypatch.setattr(presets.sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    # Pure path lookups must not mutate the filesystem until create=True.
    assert presets.get_default_browser_profile_dir() == tmp_path / "Typepyyy" / "browser_profile"
    assert not (tmp_path / "Typepyyy").exists()
    out_dir = presets.get_default_output_dir(create=True)
    assert out_dir == tmp_path / "Typepyyy" / "output"
    assert out_dir.is_dir()

    # On Linux, honor XDG_DATA_HOME rather than Windows LOCALAPPDATA.
    linux_base = tmp_path / "xdg"
    monkeypatch.setattr(presets.sys, "platform", "linux")
    monkeypatch.setenv("XDG_DATA_HOME", str(linux_base))
    assert presets.get_app_data_dir() == linux_base / "Typepyyy"

    # Explicit TYPEPYYY_DATA_DIR override works on all platforms.
    override = tmp_path / "override"
    monkeypatch.setenv("TYPEPYYY_DATA_DIR", str(override))
    assert presets.get_app_data_dir() == override / "Typepyyy"
    assert not override.exists()


def test_typepyyy_data_dir_rejects_nul_bytes(monkeypatch):
    monkeypatch.setattr(
        presets.os, "environ", {"TYPEPYYY_DATA_DIR": "/tmp/bad\x00dir"}
    )
    with pytest.raises(ValueError, match="NUL"):
        presets.get_app_data_dir()


def test_all_nine_presets_present_and_legacy_five_unchanged():
    all_presets = presets.list_presets()
    slugs = [p.slug for p in all_presets]
    assert slugs == [
        "preview",
        "confirmed",
        "slower",
        "breaks",
        "quick-verify",
        "novice-draft",
        "natural-essay",
        "fast-composer",
        "expert-sprint",
    ]
    assert len(set(slugs)) == 9

    # Legacy 5 presets retain their exact settings.
    assert presets.get_preset("preview").emit_enabled is False
    assert presets.get_preset("preview").parameters == {}
    assert presets.get_preset("confirmed").parameters == {"seed": 23, "typo_rate": 0.06}
    assert presets.get_preset("slower").emit_speed == 1.25
    assert presets.get_preset("breaks").emit_max_gap_s == 25.0
    assert presets.get_preset("quick-verify").sample_text == presets.CHECK_TEXT


def test_new_skill_paired_presets_have_expected_parameters():
    expected = {
        "novice-draft": {
            "name": "Novice careful draft",
            "profile": "novice",
            "typo_rate": 0.05,
            "typo_model": "rich",
            "r_burst_probability": 0.30,
            "structural_revision_rate": 0.10,
            "fatigue_rate": 0.05,
        },
        "natural-essay": {
            "name": "Natural essay (average, rich)",
            "profile": "average",
            "typo_rate": 0.035,
            "typo_model": "rich",
            "r_burst_probability": 0.22,
            "structural_revision_rate": 0.08,
        },
        "fast-composer": {
            "name": "Fast touch typist",
            "profile": "fast",
            "typo_rate": 0.03,
            "typo_model": "rich",
            "r_burst_probability": 0.18,
            "structural_revision_rate": 0.06,
            "familiarity_boost": 0.10,
        },
        "expert-sprint": {
            "name": "Expert speed typist",
            "profile": "expert",
            "typo_rate": 0.025,
            "typo_model": "rich",
            "r_burst_probability": 0.12,
            "structural_revision_rate": 0.04,
            "warmup_strength": 0.06,
            "familiarity_boost": 0.12,
        },
    }
    for slug, spec in expected.items():
        preset = presets.get_preset(slug)
        assert preset.name == spec["name"]
        assert preset.emit_enabled is False
        assert preset.to_gui_emit_options()["target"] == "desktop"
        parsed = gui.collect_parameters(preset.to_gui_parameters())
        for key, value in spec.items():
            if key == "name":
                continue
            assert parsed[key] == pytest.approx(value) if isinstance(value, float) else parsed[key] == value


def test_preset_rejects_unknown_parameter_key_and_unknown_profile():
    with pytest.raises(ValueError, match="typo_raet"):
        presets.Preset(
            "bad-key",
            "Bad key",
            "Should fail validation.",
            parameters={"typo_raet": 0.05},
        )
    with pytest.raises(ValueError, match="unknown profile"):
        presets.Preset(
            "bad-profile",
            "Bad profile",
            "Should fail validation.",
            parameters={"profile": "turbo"},
        )


def test_default_emit_options_single_source_of_truth():
    from typepyyy import gui_state

    base = presets.default_emit_options()
    assert gui_state.default_emit_options() == base
    assert gui.default_emit_options() == base
    assert presets.get_preset("preview").to_gui_emit_options() == base


@pytest.mark.skipif(os.name != "posix", reason="POSIX symlink and permission semantics")
def test_ensure_private_dir_refuses_symlinks_without_mutating_target_mode(
    tmp_path, monkeypatch
):
    # Case 1: Typepyyy app data directory itself is a symlink to a 0o755 victim.
    base1 = tmp_path / "base1"
    base1.mkdir()
    victim1 = tmp_path / "victim1"
    victim1.mkdir()
    os.chmod(victim1, 0o755)  # noqa: S103 - intentional non-0o700 target mode
    (base1 / "Typepyyy").symlink_to(victim1)

    monkeypatch.setenv("TYPEPYYY_DATA_DIR", str(base1))
    for fn in (
        presets.get_app_data_dir,
        presets.get_default_browser_profile_dir,
        presets.get_default_output_dir,
    ):
        with pytest.raises(OSError, match="symlink"):
            fn(create=True)
    assert (os.lstat(victim1).st_mode & 0o777) == 0o755

    # Case 2: Typepyyy is a real directory, but browser_profile and output are symlinks.
    base2 = tmp_path / "base2"
    base2.mkdir()
    monkeypatch.setenv("TYPEPYYY_DATA_DIR", str(base2))
    app_dir = presets.get_app_data_dir(create=True)
    assert (os.lstat(app_dir).st_mode & 0o777) == 0o700

    victim_profile = tmp_path / "victim_profile"
    victim_profile.mkdir()
    os.chmod(victim_profile, 0o755)  # noqa: S103 - intentional non-0o700 target mode
    (app_dir / "browser_profile").symlink_to(victim_profile)

    victim_output = tmp_path / "victim_output"
    victim_output.mkdir()
    os.chmod(victim_output, 0o755)  # noqa: S103 - intentional non-0o700 target mode
    (app_dir / "output").symlink_to(victim_output)

    with pytest.raises(OSError, match="symlink"):
        presets.get_default_browser_profile_dir(create=True)
    with pytest.raises(OSError, match="symlink"):
        presets.get_default_output_dir(create=True)
    assert (os.lstat(victim_profile).st_mode & 0o777) == 0o755
    assert (os.lstat(victim_output).st_mode & 0o777) == 0o755

    # Case 3: Dangling symlink is rejected without creating its target.
    base3 = tmp_path / "base3"
    base3.mkdir()
    dangling_target = tmp_path / "never-created"
    (base3 / "Typepyyy").symlink_to(dangling_target)
    monkeypatch.setenv("TYPEPYYY_DATA_DIR", str(base3))
    with pytest.raises(OSError, match="symlink"):
        presets.get_app_data_dir(create=True)
    assert not dangling_target.exists()
