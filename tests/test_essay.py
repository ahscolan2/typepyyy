"""Essay review cadence, exact replay and cross-interface controls."""

import json
from itertools import pairwise

import pytest

from typepyyy import diagnostics, gui_state, main, pipeline, presets, replay
from typepyyy import macro_scripter as ms
from typepyyy.emit_common import validate_live_text
from typepyyy.essay import MAX_TAIL


def _essay(text, *, rate=1, seed=42, **kwargs):
    return ms.MacroScripter(
        seed=seed, composition="essay", structural_revision_rate=rate,
        typo_rate=0, r_burst_probability=0, **kwargs,
    ).generate_script(text)


def test_review_lands_on_groups_not_abbreviations_or_quotes():
    sentence = 'Dr. Kim asked, "Why?" '
    text = sentence * 32 + "A final thought"
    lengths = set()
    for seed in range(12):
        events = _essay(text, rate=0, seed=seed)
        assert ms.replay(events) == text
        assert not any(event.op == ms.OP_DELETE for event in events)
        at = [0]
        for i, event in enumerate(events):
            if event.role != ms.ROLE_REVIEW:
                continue
            assert event.op == ms.OP_PAUSE and 2000 <= event.duration_ms <= 15000
            assert events[i - 1].char == '"' and events[i + 1].char == " "
            at.append(ms.replay(events[:i]).count("?"))
        lengths.update(b - a for a, b in pairwise(at))
        assert 32 - at[-1] < 4
    assert lengths == {2, 3, 4}


@pytest.mark.parametrize("gap", ["\n\n", "\r\n\r\n", "\n  \n", "\u2029"])
def test_paragraph_review_replaces_nearby_pauses(gap):
    text = "We met. The results were clear." + gap + "She left."
    for seed in range(6):
        events = _essay(text, seed=seed)
        assert ms.replay(events) == text
        (i,) = [i for i, e in enumerate(events) if e.role == ms.ROLE_REVIEW]
        draft = ms.replay(events[:i])
        assert draft != text.split(gap)[0]
        assert events[i + 1].op == ms.OP_DELETE
        assert 1 <= events[i + 1].count <= MAX_TAIL
        assert events[i + 2].role == ms.ROLE_REVISION_RETYPE
        assert not any(e.tag in ("boundary_sentence", "boundary_paragraph") for e in events[i:])


def test_review_can_change_a_phrase_and_leave_earlier_sentences_intact():
    text = "We waited. It is raining."
    events = _essay(text)
    index = next(i for i, e in enumerate(events) if e.role == ms.ROLE_REVIEW)
    assert ms.replay(events[:index]) == "We waited. It seems to be raining."
    assert ms.replay(events[:index + 2]) == "We waited. It "
    assert ms.replay(events) == text
    assert events[-1].op == ms.OP_TYPE


@pytest.mark.parametrize("model", ms.TYPO_MODELS)
@pytest.mark.parametrize("profile", ("novice", "slow", "average", "fast", "expert"))
def test_essay_reconstructs_with_typo_spillover_unicode_sessions_and_polling(model, profile):
    text = ("We met. The cafe\u0301 was quiet. The old café opened today.\n\n"
            "Try again! A team of 👨‍👩‍👧 met. The new plan helps students.")
    rec = main.generate_full_output(
        text, seed=7, composition="essay", profile=profile, typo_model=model,
        typo_rate=0.19, r_burst_probability=0.4, structural_revision_rate=1,
        session_chars=32, polling_hz=125,
    )
    assert rec["synthetic_research_data"] is True
    assert rec["metadata"]["composition"] == "essay"
    assert rec["statistics"]["session_gaps"] > 0
    validate_live_text(rec, target="docs")
    output = ""
    floor = 0
    for event in rec["macro_script"]:
        if event["op"] == ms.OP_SESSION_GAP:
            floor = len(output)
        elif event["op"] == ms.OP_TYPE:
            output += event["char"]
        elif event["op"] == ms.OP_DELETE:
            assert len(output) - event["count"] >= floor
            output = output[:-event["count"]]
    assert output == text
    assert rec["statistics"]["pauses"] == sum(
        rec["statistics"][key] for key in ("thinking_pauses", "typo_pauses", "revision_pauses")
    )


@pytest.mark.parametrize("text", ["", "One sentence.", "A heading\n\nA paragraph", "x. y.  "])
def test_no_trailing_review_or_unsupported_edit(text):
    events = _essay(text, rate=0)
    assert ms.replay(events) == text
    assert all(e.role != ms.ROLE_REVIEW for e in events)


def test_cli_and_gui_share_the_new_preset_and_honor_overrides(capsys):
    preset = presets.get_preset("essay")
    assert not preset.emit_enabled
    raw = dict(preset.to_gui_parameters(), seed="42")
    text = preset.sample_text
    kwargs = gui_state.collect_parameters(raw)
    rec = main.generate_full_output(text, **kwargs)
    opts = ["--preset", "essay", "-t", text, "--seed", "42"]
    assert main.main(opts) == 0
    assert json.loads(capsys.readouterr().out) == rec
    assert "(review)" in replay.render(rec)
    assert gui_state.record_matches_inputs(rec, text, raw)
    assert not gui_state.record_matches_inputs(rec, text, dict(raw, composition="standard"))
    assert main.main([*opts, "--composition", "standard"]) == 0
    standard = json.loads(capsys.readouterr().out)
    assert "composition" not in standard["metadata"]
    assert not any(i["role"] == "review" for i in standard["intervals"])
    assert main.main([*opts, "--typo-rate", "0", "--r-burst-probability", "0",
                      "--structural-revision-rate", "0"]) == 0
    clean = json.loads(capsys.readouterr().out)
    assert clean["statistics"]["backspaces"] == 0
    assert any(i["role"] == "review" for i in clean["intervals"])


def test_bad_composition_rejected_by_every_entry_point():
    with pytest.raises(ValueError, match="composition"):
        pipeline.generate("abc", composition="bad")
    with pytest.raises(ValueError, match="Composition"):
        gui_state.collect_parameters({"profile": "average", "composition": "bad"})
    with pytest.raises(ValueError, match="composition"):
        presets.Preset("bad", "Bad", "Bad", parameters={"composition": "bad"})
    with pytest.raises(SystemExit):
        main.build_parser().parse_args(["-t", "abc", "--composition", "bad"])


def test_speed_estimate_and_summary_reflect_review_cost_and_countdown():
    preset = presets.get_preset("essay")
    raw = dict(preset.to_gui_parameters(), seed="42")
    text = preset.sample_text
    emit = preset.to_gui_emit_options()
    guess, exact = gui_state.estimate_duration_for_gui(text, raw, emit)
    assert not exact
    rec = pipeline.generate(text, **gui_state.collect_parameters(raw))
    scheduled, exact = gui_state.estimate_duration_for_gui(text, raw, emit, record=rec)
    assert exact and abs(guess - scheduled) < 0.35 * scheduled
    summary = diagnostics.summarize_realism(rec, emit_target="desktop")
    assert summary["reviews"] == sum(i["role"] == "review" for i in rec["intervals"]) > 0
    report = diagnostics.format_realism_report(summary, emit_speed=2)
    assert "Essay drafting" in report
    assert f"{len(text) * 12 * 2 / scheduled:.1f} WPM excluding countdown" in report
    assert "requires original record" in diagnostics.format_realism_report(summary, emit_max_gap_s=1)
