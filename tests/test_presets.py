"""Behavior checks for the GUI writing setups."""

from itertools import pairwise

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
