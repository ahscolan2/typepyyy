"""Tests for emit_common - the shared timeline that both emitters replay.

iter_timeline turns a record's keystroke clock (absolute milliseconds) into a
sequence of (offset_s, "down"|"up", keystroke) events in time order, optionally
speed-scaled and with long silences capped. run_timeline walks those events
against the wall clock, dispatching each one, and supports early abort.

emit_common is an optional companion module; the whole module skips when it is
not on disk.
"""

import pytest

emit_common = pytest.importorskip("typepyyy.emit_common")


@pytest.mark.parametrize("speed,gap", [(0, None), (True, 1), (1, -1), (1e308, 0)])
def test_empty_duration_and_dispatch_reject_the_same_invalid_options(speed, gap):
    empty = {"keystrokes": []}
    with pytest.raises(ValueError):
        emit_common.execution_duration_s(empty, speed=speed, max_gap_s=gap)
    with pytest.raises(ValueError):
        list(emit_common.iter_execution_timeline(empty, speed=speed, max_gap_s=gap))


def _keystroke(index, keydown_ms, keyup_ms, kind="key", char="a"):
    """A keystroke dict in the v2 record schema."""
    return {
        "index": index,
        "kind": kind,
        "char": char,
        "keydown_ms": keydown_ms,
        "keyup_ms": keyup_ms,
        "dwell_ms": keyup_ms - keydown_ms,
        "iki_ms": 0,
        "motor_iki_ms": 0,
        "flight_ms": 0,
        "role": "text",
    }


def _record(*keystrokes):
    return {"keystrokes": list(keystrokes), "target_text": ""}


def _offsets_events(events):
    return [(offset, event) for offset, event, _ in events]


def _assert_timeline(events, offsets, names):
    """Same event sequence, and offsets numerically equal (float dust aside)."""
    assert [event for _, event, _ in events] == names
    assert [offset for offset, _, _ in events] == pytest.approx(offsets)


# --- iter_timeline -----------------------------------------------------------


def test_events_merge_downs_and_ups_in_time_order():
    record = _record(
        _keystroke(0, 1000, 1050, char="a"),
        _keystroke(1, 1200, 1260, char="b"),
    )
    timeline = list(emit_common.iter_timeline(record))
    _assert_timeline(timeline, [0.0, 0.05, 0.2, 0.26], ["down", "up", "down", "up"])
    assert [ks["char"] for _, _, ks in timeline] == ["a", "a", "b", "b"]


def test_the_first_event_is_at_zero():
    record = _record(_keystroke(0, 5000, 5100, char="a"))
    first_offset, first_event, _ = next(iter(emit_common.iter_timeline(record)))
    assert first_offset == 0.0
    assert first_event == "down"


def test_speed_two_halves_the_offsets():
    record = _record(
        _keystroke(0, 0, 50, char="a"),
        _keystroke(1, 200, 260, char="b"),
    )
    plain = list(emit_common.iter_timeline(record))
    doubled = list(emit_common.iter_timeline(record, speed=2.0))
    assert [event for _, event, _ in plain] == [event for _, event, _ in doubled]
    assert [offset for offset, _, _ in doubled] == pytest.approx(
        [offset / 2.0 for offset, _, _ in plain]
    )


def test_max_gap_s_caps_long_silences():
    record = _record(
        _keystroke(0, 0, 50, char="a"),
        # A ten-second silence between this keyup and the next keydown.
        _keystroke(1, 10_000, 10_050, char="b"),
    )
    _assert_timeline(
        list(emit_common.iter_timeline(record, max_gap_s=1.0)),
        # keyup at 0.05 s, then the silence is shortened to exactly 1.0 s.
        [0.0, 0.05, 1.05, 1.10],
        ["down", "up", "down", "up"],
    )


def test_max_gap_s_leaves_short_gaps_alone():
    record = _record(
        _keystroke(0, 0, 50, char="a"),
        _keystroke(1, 150, 200, char="b"),
    )
    _assert_timeline(
        list(emit_common.iter_timeline(record, max_gap_s=1.0)),
        [0.0, 0.05, 0.15, 0.2],
        ["down", "up", "down", "up"],
    )


def test_backspace_keystrokes_pass_through():
    record = _record(
        _keystroke(0, 0, 40, char="a"),
        _keystroke(1, 100, 140, kind="backspace", char=None),
    )
    timeline = list(emit_common.iter_timeline(record))
    backspace_events = [
        (event, ks) for _, event, ks in timeline if ks["kind"] == "backspace"
    ]
    assert [event for event, _ in backspace_events] == ["down", "up"]
    assert all(ks["char"] is None for _, ks in backspace_events)


@pytest.mark.parametrize("first,second,kind", [
    ("a", "a", "key"), ("a", "A", "key"), ("!", "1", "key"),
    (None, None, "backspace"),
])
def test_overlapping_physical_repeats_release_before_the_next_press(first, second, kind):
    record = _record(
        _keystroke(0, 0, 200, kind=kind, char=first),
        _keystroke(1, 50, 100, char="b"),
        _keystroke(2, 80, 150, kind=kind, char=second),
    )
    events = list(emit_common.iter_timeline(record))
    assert [(event, ks["index"]) for _, event, ks in events] == [
        ("down", 0), ("down", 1), ("up", 0), ("down", 2), ("up", 1), ("up", 2),
    ]
    assert [offset for offset, _, _ in events] == pytest.approx([0, .05, .08, .08, .1, .15])
    assert record["keystrokes"][0]["keyup_ms"] == 200


def test_repeat_normalization_happens_before_silence_capping():
    record = _record(
        _keystroke(0, 0, 2000, char="a"),
        _keystroke(1, 100, 200, char="A"),
        _keystroke(2, 1000, 1100, char="b"),
    )
    events = list(emit_common.iter_timeline(record, max_gap_s=.1))
    assert [offset for offset, _, _ in events] == pytest.approx([0, .1, .1, .2, .3, .4])


def test_zero_dwell_repeated_keys_each_press_and_release_in_record_order():
    record = _record(*[_keystroke(i, 0, 0) for i in range(3)])
    assert [(event, ks["index"]) for _, event, ks in emit_common.iter_timeline(record)] == [
        ("down", 0), ("up", 0), ("down", 1), ("up", 1), ("down", 2), ("up", 2),
    ]


# --- run_timeline ------------------------------------------------------------


def test_run_timeline_dispatches_every_event_in_order():
    events = list(emit_common.iter_timeline(_record(
        _keystroke(0, 0, 10, char="a"),
        _keystroke(1, 20, 30, char="b"),
    )))
    dispatched = []
    result = emit_common.run_timeline(
        events, lambda event, ks: dispatched.append((event, ks["char"]))
    )
    assert dispatched == [("down", "a"), ("up", "a"), ("down", "b"), ("up", "b")]
    assert result["dispatched"] == 4
    assert result["aborted"] is False
    assert result["duration_s"] >= 0.0


def test_run_timeline_should_abort_stops_early():
    events = list(emit_common.iter_timeline(_record(
        _keystroke(0, 0, 10, char="a"),
        _keystroke(1, 20, 30, char="b"),
        _keystroke(2, 40, 50, char="c"),
    )))
    dispatched = []

    def dispatch(event, ks):
        dispatched.append(event)

    result = emit_common.run_timeline(
        events, dispatch, should_abort=lambda: len(dispatched) >= 2
    )
    assert result["dispatched"] == 2
    assert result["aborted"] is True


def test_backend_cancellation_preserves_completed_dispatch_count():
    def dispatch(event, key):
        if event == "up":
            raise emit_common.ReplayCancelled()

    events = emit_common.iter_timeline(_record(_keystroke(0, 0, 0)))
    assert emit_common.run_timeline(events, dispatch)["dispatched"] == 1


def test_ctrl_c_during_the_initial_abort_check_returns_an_aborted_clock():
    def interrupt():
        raise KeyboardInterrupt()

    clock = emit_common.run_timeline([], lambda *_: None, should_abort=interrupt)
    assert clock["aborted"] is True
    assert clock["dispatched"] == 0


# --- iter_execution_timeline -------------------------------------------------


def _shift_events(timeline):
    return [
        (offset, ev, payload)
        for offset, ev, payload in timeline
        if payload.get("kind") == "modifier"
    ]


def test_execution_timeline_holds_shift_continuously_across_nasa_and_symbols():
    nasa = _record(
        _keystroke(0, 100, 180, char="N"),
        _keystroke(1, 220, 300, char="A"),
        _keystroke(2, 340, 420, char="S"),
        _keystroke(3, 460, 540, char="A"),
    )
    nasa["metadata"] = {"profile": "average", "seed": 7}
    events = list(emit_common.iter_execution_timeline(nasa))
    shifts = _shift_events(events)
    assert len(shifts) == 2
    assert shifts[0][1] == "down" and shifts[1][1] == "up"
    assert shifts[0][2]["modifier"] == "shift"
    assert shifts[0][2]["side"] in ("left", "right")
    # Shift goes down strictly before 'N' and releases strictly after final 'A' keyup.
    n_down = next(o for o, ev, p in events if ev == "down" and p.get("char") == "N")
    last_a_up = [o for o, ev, p in events if ev == "up" and p.get("char") == "A"][-1]
    assert shifts[0][0] == 0.0
    assert shifts[0][0] < n_down
    assert shifts[1][0] > last_a_up

    punct = _record(
        _keystroke(0, 0, 80, char="?"),
        _keystroke(1, 130, 210, char="!"),
    )
    punct["metadata"] = {"profile": "fast", "seed": 11}
    punct_shifts = _shift_events(list(emit_common.iter_execution_timeline(punct)))
    assert [(ev, p["modifier"]) for _, ev, p in punct_shifts] == [
        ("down", "shift"),
        ("up", "shift"),
    ]


@pytest.mark.parametrize(
    "middle",
    [
        _keystroke(1, 150, 220, char=" "),
        _keystroke(1, 150, 220, char="\t"),
        _keystroke(1, 150, 220, char="\n"),
        _keystroke(1, 150, 220, kind="backspace", char=None),
    ],
)
def test_execution_timeline_never_spans_shift_across_whitespace_or_backspace(middle):
    rec = _record(
        _keystroke(0, 0, 80, char="A"),
        middle,
        _keystroke(2, 300, 380, char="B"),
    )
    rec["metadata"] = {"profile": "average", "seed": 3}
    events = list(emit_common.iter_execution_timeline(rec))
    shifts = _shift_events(events)
    assert [ev for _, ev, _ in shifts] == ["down", "up", "down", "up"]
    mid_down = next(o for o, ev, p in events if ev == "down" and p.get("index") == 1)
    assert shifts[1][0] < mid_down < shifts[2][0]


def test_execution_timeline_splits_shift_across_pause_over_600ms_and_keeps_at_600ms():
    rec_keep = _record(
        _keystroke(0, 0, 100, char="A"),
        _keystroke(1, 700, 800, char="B"),  # flight == 600 ms
    )
    assert len(_shift_events(list(emit_common.iter_execution_timeline(rec_keep)))) == 2

    rec_split = _record(
        _keystroke(0, 0, 100, char="A"),
        _keystroke(1, 701, 801, char="B"),  # flight == 601 ms
    )
    assert len(_shift_events(list(emit_common.iter_execution_timeline(rec_split)))) == 4


def test_execution_timeline_rollover_releases_shift_early_with_real_dwell_and_no_bleed():
    # "Th" with rollover: 'T' held 0..130, 'h' pressed at 50 (delta = 50 ms >= 12 ms).
    rec = _record(_keystroke(0, 0, 130, char="T"), _keystroke(1, 50, 150, char="h"))
    rec["metadata"] = {"profile": "average", "seed": 5}
    events = list(emit_common.iter_execution_timeline(rec))
    t_down = next(o for o, ev, p in events if ev == "down" and p.get("char") == "T")
    h_down = next(o for o, ev, p in events if ev == "down" and p.get("char") == "h")
    t_up = next(o for o, ev, p in events if ev == "up" and p.get("char") == "T")
    shift_down, shift_up = _shift_events(events)
    assert shift_down[0] == 0.0 < t_down
    assert t_down < shift_up[0] < h_down < t_up
    # Shift dwell includes pre-shift lead + early post-keydown release (~lead + 27.5 ms).
    assert (shift_up[0] - shift_down[0]) * 1000.0 > 40.0

    # Short delta (< 12 ms) uses midpoint between 'T' down and 'h' down.
    tight = _record(_keystroke(0, 0, 130, char="T"), _keystroke(1, 8, 120, char="h"))
    tight["metadata"] = {"profile": "average", "seed": 5}
    tight_events = list(emit_common.iter_execution_timeline(tight))
    td = next(o for o, ev, p in tight_events if ev == "down" and p.get("char") == "T")
    hd = next(o for o, ev, p in tight_events if ev == "down" and p.get("char") == "h")
    _sd, su = _shift_events(tight_events)
    assert su[0] == pytest.approx((td + hd) / 2.0)


def test_execution_timeline_clamps_lead_after_prior_unshifted_and_same_key_release():
    rec = _record(_keystroke(0, 0, 200, char="a"), _keystroke(1, 50, 100, char="A"))
    rec["metadata"] = {"profile": "average", "seed": 2}
    events = list(emit_common.iter_execution_timeline(rec))
    seq = [
        (ev, p.get("modifier") if p.get("kind") == "modifier" else p.get("char"))
        for _, ev, p in events
    ]
    assert seq == [
        ("down", "a"),
        ("up", "a"),
        ("down", "shift"),
        ("down", "A"),
        ("up", "A"),
        ("up", "shift"),
    ]


def test_execution_timeline_is_deterministic_and_profile_aware_with_hand_side():
    rec = _record(
        _keystroke(0, 0, 80, char="A"),
        _keystroke(1, 300, 380, char="b"),
        _keystroke(2, 600, 680, char="P"),
    )
    rec["metadata"] = {"profile": "novice", "seed": 42}
    first = list(emit_common.iter_execution_timeline(rec))
    second = list(emit_common.iter_execution_timeline(rec))
    assert first == second

    # Unseeded record also produces deterministic output.
    unseeded = _record(_keystroke(0, 0, 80, char="A"))
    assert list(emit_common.iter_execution_timeline(unseeded)) == list(
        emit_common.iter_execution_timeline(unseeded)
    )

    # Profile scaling: novice lead > expert lead on isolated single capital.
    novice_rec = _record(_keystroke(0, 0, 80, char="N"))
    novice_rec["metadata"] = {"profile": "novice", "seed": 9}
    expert_rec = _record(_keystroke(0, 0, 80, char="N"))
    expert_rec["metadata"] = {"profile": "expert", "seed": 9}
    nov_ev = list(emit_common.iter_execution_timeline(novice_rec))
    exp_ev = list(emit_common.iter_execution_timeline(expert_rec))
    nov_lead_ms = next(o for o, ev, p in nov_ev if p.get("char") == "N") * 1000.0
    exp_lead_ms = next(o for o, ev, p in exp_ev if p.get("char") == "N") * 1000.0
    assert 85.0 <= nov_lead_ms <= 180.0
    assert 18.0 <= exp_lead_ms <= 46.0
    assert nov_lead_ms > exp_lead_ms

    # Hand awareness: expert predominantly chooses opposite-hand Shift (right for 'A', left for 'P').
    right_for_left_expert = 0
    right_for_left_novice = 0
    for s in range(40):
        r_exp = _record(_keystroke(0, 0, 80, char="A"))
        r_exp["metadata"] = {"profile": "expert", "seed": s}
        if _shift_events(list(emit_common.iter_execution_timeline(r_exp)))[0][2]["side"] == "right":
            right_for_left_expert += 1
        r_nov = _record(_keystroke(0, 0, 80, char="A"))
        r_nov["metadata"] = {"profile": "novice", "seed": s}
        if _shift_events(list(emit_common.iter_execution_timeline(r_nov)))[0][2]["side"] == "right":
            right_for_left_novice += 1
        r_right = _record(_keystroke(0, 0, 80, char="P"))
        r_right["metadata"] = {"profile": "expert", "seed": s}
        assert _shift_events(list(emit_common.iter_execution_timeline(r_right)))[0][2]["side"] == "left"
    assert right_for_left_expert > right_for_left_novice


def test_execution_timeline_realistic_shift_false_matches_iter_timeline():
    rec = _record(_keystroke(0, 0, 80, char="A"), _keystroke(1, 150, 230, char="b"))
    assert list(emit_common.iter_execution_timeline(rec, realistic_shift=False)) == list(
        emit_common.iter_timeline(rec)
    )


# --- run_timeline precision, slip protection, modifier count, timer ----------


def test_run_timeline_excludes_modifier_events_from_dispatched_count():
    rec = _record(_keystroke(0, 0, 20, char="A"), _keystroke(1, 30, 50, char="b"))
    rec["metadata"] = {"profile": "average", "seed": 1}
    events = list(emit_common.iter_execution_timeline(rec, speed=1000.0))
    seen = []
    result = emit_common.run_timeline(events, lambda ev, payload: seen.append((ev, payload)))
    assert result["aborted"] is False
    # 2 real keystrokes -> 4 dispatched events even though 2 modifier events also ran.
    assert result["dispatched"] == 4
    assert len(seen) == 6


def test_run_timeline_stall_slip_protection_prevents_catchup_burst(monkeypatch):
    clock = [100.0]

    def fake_perf_counter():
        return clock[0]

    def fake_sleep(dt):
        clock[0] += dt

    monkeypatch.setattr(emit_common.time, "perf_counter", fake_perf_counter)
    monkeypatch.setattr(emit_common.time, "sleep", fake_sleep)

    events = [
        (0.000, "down", {"kind": "key", "char": "a"}),
        (0.020, "up", {"kind": "key", "char": "a"}),
        (0.100, "down", {"kind": "key", "char": "b"}),
        (0.120, "up", {"kind": "key", "char": "b"}),
    ]
    timestamps = []

    def dispatch(ev, payload):
        timestamps.append((clock[0], ev, payload["char"]))
        # Simulate a 150 ms OS/IPC stall during the first event (> 40 ms max_slip_s).
        if ev == "down" and payload["char"] == "a":
            clock[0] += 0.150

    res = emit_common.run_timeline(events, dispatch, max_slip_s=0.04)
    assert res["aborted"] is False
    assert res["dispatched"] == 4
    # Event 1 fired immediately after stall at 100.150; Event 2 preserved its 80 ms gap
    # instead of firing at 100.150 in a robotic 0 ms burst!
    assert timestamps[1][0] == pytest.approx(100.150)
    assert timestamps[2][0] - timestamps[1][0] == pytest.approx(0.080)
    assert timestamps[3][0] - timestamps[2][0] == pytest.approx(0.020)


def test_run_timeline_sub_threshold_jitter_remains_drift_free(monkeypatch):
    clock = [50.0]

    monkeypatch.setattr(emit_common.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(emit_common.time, "sleep", lambda dt: clock.__setitem__(0, clock[0] + dt))

    events = [
        (0.000, "down", {"kind": "key", "char": "a"}),
        (0.010, "up", {"kind": "key", "char": "a"}),
        (0.100, "down", {"kind": "key", "char": "b"}),
    ]
    timestamps = []

    def dispatch(ev, payload):
        timestamps.append(clock[0])
        if ev == "down" and payload["char"] == "a":
            # 20 ms jitter (below 40 ms max_slip_s): origin should NOT slip.
            clock[0] += 0.020

    emit_common.run_timeline(events, dispatch, max_slip_s=0.04)
    assert timestamps[2] == pytest.approx(50.100)


def test_high_res_timer_calls_winmm_begin_and_end_on_win32(monkeypatch):
    calls = []
    dll_loads = []

    class FakeWinMM:
        class _Fn:
            def __init__(self, name):
                self._name = name
                self.argtypes = None
                self.restype = None

            def __call__(self, period):
                calls.append((self._name, period))
                return 0

        def __init__(self):
            self.timeBeginPeriod = self._Fn("begin")
            self.timeEndPeriod = self._Fn("end")

    def fake_windll(name, *, winmode=None):
        dll_loads.append((name, winmode))
        return FakeWinMM()

    monkeypatch.setattr(emit_common.sys, "platform", "win32")
    monkeypatch.setattr(emit_common.ctypes, "WinDLL", fake_windll, raising=False)
    with pytest.raises(RuntimeError, match="boom"):
        with emit_common._high_res_timer():
            raise RuntimeError("boom")
    assert dll_loads == [("winmm", 0x00000800)]
    assert calls == [("begin", 1), ("end", 1)]


def test_safe_stderr_print_handles_encoding_errors_and_none(monkeypatch):
    written = []

    class AsciiStream:
        encoding = "ascii"

        def write(self, text):
            if any(ord(c) > 127 for c in text):
                raise UnicodeEncodeError("ascii", text, 0, 1, "ordinal not in range")
            written.append(text)

        def flush(self):
            pass

    monkeypatch.setattr(emit_common.sys, "stderr", AsciiStream())
    emit_common.safe_stderr_print("ok \u2014 café")
    assert any("ok" in chunk for chunk in written)

    monkeypatch.setattr(emit_common.sys, "stderr", None)
    emit_common.safe_stderr_print("ignored safely")


@pytest.mark.parametrize(
    "bad_record",
    [
        None,
        "not-a-dict",
        {"keystrokes": "not-a-list"},
        {"keystrokes": ["not-a-dict"]},
        {"keystrokes": [{}]},
        {"keystrokes": [{"kind": "weird"}]},
        {"keystrokes": [{"kind": "key"}]},
        {"keystrokes": [{"kind": "key", "char": "ab"}]},
        {"keystrokes": [{"kind": "key", "char": 42}]},
    ],
)
def test_validate_live_text_raises_value_error_on_malformed_entries(bad_record):
    with pytest.raises(ValueError):
        emit_common.validate_live_text(bad_record)


def test_validate_live_text_checks_widened_64_codepoint_grapheme_tail():
    # A 20-codepoint grapheme cluster (base + 19 combining marks) exceeds the old 16-char tail.
    ks = [_keystroke(0, 0, 10, char="a")]
    for i in range(1, 20):
        ks.append(_keystroke(i, i * 20, i * 20 + 10, char="\u0301"))
    ks.append(_keystroke(20, 400, 410, kind="backspace", char=None))
    with pytest.raises(ValueError, match="replay deletes within a Unicode grapheme"):
        emit_common.validate_live_text({"keystrokes": ks})


# --- HIGH-2: IEEE-754 1-ULP timeline ordering under max_gap_s ----------------


def _assert_clean_timeline_invariants(events, expected_text, *, check_shift=False):
    held = set()
    shift_held = False
    last_offset = -1.0
    last_index = -1
    buf = []

    for offset, ev, payload in events:
        assert offset >= last_offset, f"non-monotonic offset: {offset} < {last_offset}"
        last_offset = offset

        if payload.get("kind") == "modifier":
            if ev == "down":
                assert not shift_held, f"double Shift down at {offset}"
                shift_held = True
            else:
                assert shift_held, f"unmatched Shift up at {offset}"
                shift_held = False
            continue

        ident = (
            ("backspace", "")
            if payload["kind"] == "backspace"
            else ("key", emit_common.physical_key(payload["char"]))
        )
        if ev == "down":
            assert ident not in held, (
                f"double key-down for {ident} at index {payload['index']} (offset {offset})"
            )
            held.add(ident)
            assert payload["index"] > last_index, (
                f"keydown order inversion: {payload['index']} after {last_index}"
            )
            last_index = payload["index"]
            if check_shift:
                needs_shift = emit_common._needs_shift(payload)
                assert needs_shift == shift_held, (
                    f"Shift bleed at index {payload['index']} ({payload.get('char')!r}): "
                    f"needs_shift={needs_shift}, shift_held={shift_held}"
                )
            if payload["kind"] == "backspace":
                buf.pop()
            else:
                buf.append(payload["char"])
        else:
            assert ident in held, f"key-up without active key-down for {ident}"
            held.discard(ident)

    assert not held
    assert not shift_held
    assert "".join(buf) == expected_text


def test_max_gap_s_ieee754_1ulp_exact_reproducer_has_no_double_downs_or_shift_bleed():
    from typepyyy import pipeline, presets

    rec = pipeline.generate(
        presets.PARAGRAPH,
        profile="novice",
        seed=12,
        typo_model="rich",
        typo_rate=0.06,
        session_chars=120,
    )
    _assert_clean_timeline_invariants(
        list(emit_common.iter_timeline(rec, max_gap_s=0.05)),
        presets.PARAGRAPH,
        check_shift=False,
    )
    _assert_clean_timeline_invariants(
        list(emit_common.iter_execution_timeline(rec, max_gap_s=0.05)),
        presets.PARAGRAPH,
        check_shift=True,
    )


def test_max_gap_s_20_seed_sweep_preserves_monotonic_order_and_single_key_holds():
    from typepyyy import pipeline, presets

    sample = presets.PARAGRAPH[:220]
    for seed in range(20):
        rec = pipeline.generate(
            sample,
            profile="novice" if seed % 2 == 0 else "fast",
            seed=seed,
            typo_model="rich",
            typo_rate=0.06,
            session_chars=80,
        )
        for max_gap_s in (0.0, 0.05, 0.5):
            _assert_clean_timeline_invariants(
                list(emit_common.iter_timeline(rec, max_gap_s=max_gap_s)),
                sample,
                check_shift=False,
            )
            _assert_clean_timeline_invariants(
                list(emit_common.iter_execution_timeline(rec, max_gap_s=max_gap_s)),
                sample,
                check_shift=True,
            )


def test_max_gap_s_clamps_post_subtraction_1ulp_repeat_and_simultaneous_keydowns():
    # Exact raw timestamps around the 1-ULP boundary after a large gap cap:
    # key 2 triggers gap-capping from ~1.475e6 ms down to ~87253 ms; key 3 starts
    # at key 2's exact raw keyup_ms and uses the same physical key; key 4 shares
    # key 3's raw keydown_ms (zero IKI) with a different shifted key.
    rec = _record(
        _keystroke(0, 0.0, 100.0, char="x"),
        _keystroke(1, 120.0, 87203.1590000015, char="y"),
        _keystroke(2, 1475641.858, 1475686.972, kind="backspace", char=None),
        _keystroke(3, 1475686.972, 1475729.802, kind="backspace", char=None),
        _keystroke(4, 1475686.972, 1475750.000, char="A"),
    )
    _assert_clean_timeline_invariants(
        list(emit_common.iter_timeline(rec, max_gap_s=0.05)),
        "A",
        check_shift=False,
    )
    _assert_clean_timeline_invariants(
        list(emit_common.iter_execution_timeline(rec, max_gap_s=0.05)),
        "A",
        check_shift=True,
    )


# --- Audit 2: Beta Shift timing, persona consistency, pinky chords, pump_fn --


def test_shift_lead_and_lag_follow_right_skewed_beta_and_dwell_coupling():
    leads = []
    lags = []
    for seed in range(200):
        rec = _record(_keystroke(0, 0, 115, char="N"))
        rec["metadata"] = {"profile": "average", "seed": seed}
        events = list(emit_common.iter_execution_timeline(rec))
        shift_down, shift_up = _shift_events(events)
        n_down = next(o for o, ev, p in events if ev == "down" and p.get("char") == "N")
        n_up = next(o for o, ev, p in events if ev == "up" and p.get("char") == "N")
        lead_ms = (n_down - shift_down[0]) * 1000.0
        lag_ms = (shift_up[0] - n_up) * 1000.0
        assert 35.0 <= lead_ms <= 85.0
        assert 18.0 <= lag_ms <= 52.0
        leads.append(lead_ms)
        lags.append(lag_ms)

    # Beta(2.0, 2.8) has theoretical mean fraction ~0.417 (< 0.50 midpoint).
    mean_lead = sum(leads) / len(leads)
    mean_lag = sum(lags) / len(lags)
    assert mean_lead < 60.0  # midpoint of [35, 85] is 60
    assert mean_lag < 35.0   # midpoint of [18, 52] is 35

    # Gentle dwell coupling: longer key dwell shifts lead/lag upward within [lo, hi].
    longer_count = 0
    for seed in range(40):
        short_rec = _record(_keystroke(0, 0, 55, char="N"))
        short_rec["metadata"] = {"profile": "average", "seed": seed}
        long_rec = _record(_keystroke(0, 0, 195, char="N"))
        long_rec["metadata"] = {"profile": "average", "seed": seed}
        s_ev = list(emit_common.iter_execution_timeline(short_rec))
        l_ev = list(emit_common.iter_execution_timeline(long_rec))
        s_lead = next(o for o, ev, p in s_ev if ev == "down" and p.get("char") == "N")
        l_lead = next(o for o, ev, p in l_ev if ev == "down" and p.get("char") == "N")
        assert l_lead >= s_lead - 1e-9
        if l_lead > s_lead + 1e-9:
            longer_count += 1
    assert longer_count >= 30


def test_shift_persona_is_consistent_per_record_and_scales_with_skill():
    def _build_left_caps_record(profile, seed):
        chars = list("TDSFGREWCV" * 3)
        ks = []
        t = 0
        for i, ch in enumerate(chars):
            ks.append(_keystroke(i * 2, t, t + 80, char=ch))
            ks.append(_keystroke(i * 2 + 1, t + 140, t + 200, char=" "))
            t += 300
        rec = _record(*ks)
        rec["metadata"] = {"profile": profile, "seed": seed}
        return rec

    # Each average record should commit cleanly to either left-dominant or alternating.
    saw_left_dom = False
    saw_alt = False
    for seed in range(30):
        events = list(emit_common.iter_execution_timeline(_build_left_caps_record("average", seed)))
        sides = [p["side"] for _, ev, p in _shift_events(events) if ev == "down"]
        right_ratio = sides.count("right") / len(sides)
        assert right_ratio <= 0.25 or right_ratio >= 0.75, (
            f"seed {seed} mixed Shift sides inconsistently: right_ratio={right_ratio:.2f}"
        )
        if right_ratio <= 0.25:
            saw_left_dom = True
        if right_ratio >= 0.75:
            saw_alt = True
    assert saw_left_dom and saw_alt

    # Alternating persona frequency increases across skill tiers.
    alt_counts = {}
    for profile in ("novice", "slow", "average", "fast", "expert"):
        count = 0
        for seed in range(80):
            rec = _record(_keystroke(0, 0, 80, char="A"))
            rec["metadata"] = {"profile": profile, "seed": seed}
            side = _shift_events(list(emit_common.iter_execution_timeline(rec)))[0][2]["side"]
            if side == "right":
                count += 1
        alt_counts[profile] = count
    assert alt_counts["novice"] < alt_counts["average"] < alt_counts["fast"] < alt_counts["expert"]


@pytest.mark.parametrize("pair", ["AP", "A:", "A?", "A)", "A_", "A+", "A{", "A}", 'A"', "A|"])
def test_continuous_shift_runs_with_right_pinky_keys_avoid_right_shift(pair):
    for seed in range(25):
        rec = _record(
            _keystroke(0, 0, 80, char=pair[0]),
            _keystroke(1, 120, 200, char=pair[1]),
        )
        rec["metadata"] = {"profile": "expert", "seed": seed}
        shifts = _shift_events(list(emit_common.iter_execution_timeline(rec)))
        assert len(shifts) == 2
        assert shifts[0][2]["side"] == "left"


def test_iter_execution_timeline_realistic_shift_false_normalizes_only_once(monkeypatch):
    calls = 0
    real_normalize = emit_common._normalize_keystrokes

    def counting_normalize(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_normalize(*args, **kwargs)

    monkeypatch.setattr(emit_common, "_normalize_keystrokes", counting_normalize)
    rec = _record(_keystroke(0, 0, 50, char="A"), _keystroke(1, 100, 150, char="b"))
    list(emit_common.iter_execution_timeline(rec, realistic_shift=False))
    assert calls == 1


def test_validate_live_text_target_desktop_rejects_astral_unicode():
    astral_rec = _record(_keystroke(0, 0, 50, char="🙂"))
    # Backwards-compatible default and docs target accept non-deleted astral emoji.
    emit_common.validate_live_text(astral_rec)
    emit_common.validate_live_text(astral_rec, target="docs")
    with pytest.raises(ValueError, match="astral Unicode"):
        emit_common.validate_live_text(astral_rec, target="desktop")
    with pytest.raises(ValueError, match="target must be"):
        emit_common.validate_live_text(astral_rec, target="invalid")


def test_run_timeline_invokes_pump_fn_during_idle_waits_and_stops_on_abort(monkeypatch):
    clock = [0.0]
    pumps = []
    aborted_flag = [False]

    monkeypatch.setattr(emit_common.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(emit_common.time, "sleep", lambda dt: clock.__setitem__(0, clock[0] + dt))

    def pump():
        pumps.append(clock[0])
        if len(pumps) >= 3:
            aborted_flag[0] = True

    events = [
        (0.0, "down", {"kind": "key", "char": "a"}),
        (0.5, "up", {"kind": "key", "char": "a"}),
    ]
    dispatched = []
    res = emit_common.run_timeline(
        events,
        lambda ev, ks: dispatched.append((ev, ks["char"])),
        should_abort=lambda: aborted_flag[0],
        pump_fn=pump,
    )
    assert len(pumps) >= 3
    assert res["aborted"] is True
    assert dispatched == [("down", "a")]


def test_finite_number_and_run_timeline_reject_invalid_inputs():
    for bad in (True, False, "1", None, float("nan"), float("inf"), float("-inf"), -0.1):
        with pytest.raises(ValueError):
            emit_common.finite_number(bad, "x")
    with pytest.raises(ValueError):
        emit_common.finite_number(0.0, "x", positive=True)

    with pytest.raises(ValueError, match="ordered down/up"):
        emit_common.run_timeline([(0.1, "down", {"kind": "key", "char": "a"}), (0.05, "up", {"kind": "key", "char": "a"})], lambda *_: None)
    with pytest.raises(ValueError, match="ordered down/up"):
        emit_common.run_timeline([(0.0, "press", {"kind": "key", "char": "a"})], lambda *_: None)


@pytest.mark.parametrize("speed", [1e-310, 1e308])
@pytest.mark.parametrize("schedule", [emit_common.iter_timeline, emit_common.iter_execution_timeline])
def test_extreme_speed_rejected_before_partial_dispatch(schedule, speed):
    events = schedule(_record(_keystroke(0, 0, 500, char="A")), speed=speed)
    with pytest.raises(ValueError, match="finite"):
        next(events)
