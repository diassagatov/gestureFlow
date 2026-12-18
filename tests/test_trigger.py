from gestureflow.trigger import GestureTrigger, State, TriggerConfig

FPS = 30
DT = 1 / FPS


def run(seq, cfg=None, t0=0.0):
    """seq = list of (label, confidence, n_frames). Returns list of (time, fired)."""
    trig = GestureTrigger(cfg or TriggerConfig())
    t, fired = t0, []
    for label, conf, n in seq:
        for _ in range(n):
            st = trig.update(label, conf, t)
            if st.fired:
                fired.append((round(t, 3), st.fired))
            t += DT
    return fired


def test_holding_fires_exactly_once():
    fired = run([("one", 0.95, 90)])
    assert [f for _, f in fired] == ["one"]
    assert 0.45 <= fired[0][0] <= 0.6  # ~0.5 s hold


def test_short_flash_does_not_fire():
    assert run([("one", 0.95, 10), (None, 0, 30)]) == []


def test_flicker_between_classes_does_not_fire():
    seq = [("one", 0.95, 1), ("peace", 0.95, 1)] * 40
    assert run(seq) == []


def test_low_confidence_is_ignored():
    assert run([("one", 0.6, 90)]) == []


def test_other_never_fires():
    assert run([("other", 0.99, 300)]) == []


def test_start_end_need_longer_hold():
    fired = run([("ok", 0.95, 90)])
    assert [f for _, f in fired] == ["ok"]
    assert fired[0][0] >= 0.78
    assert run([("rock", 0.95, 20), (None, 0, 30)]) == []  # 0.67 s is not enough


def test_release_required_before_repeat():
    # hold 'one' for 4 s: only one Next even though the cooldown expires
    assert len(run([("one", 0.95, 120)])) == 1


def test_repeat_after_release_and_cooldown():
    fired = run([("one", 0.95, 30), (None, 0, 30), ("one", 0.95, 30)])
    assert [f for _, f in fired] == ["one", "one"]


def test_cooldown_blocks_other_command():
    fired = run([("one", 0.95, 17), ("peace", 0.95, 10)])
    assert [f for _, f in fired] == ["one"]


def test_single_dropped_frame_is_tolerated():
    seq = [("peace", 0.95, 8), (None, 0, 1), ("peace", 0.95, 12)]
    assert [f for _, f in run(seq)] == ["peace"]


def test_states_progress():
    trig = GestureTrigger(TriggerConfig())
    assert trig.update(None, 0, 0).state == State.IDLE
    st = trig.update("one", 0.9, 0.1)
    assert st.state == State.ARMING and st.candidate == "one"
    for i in range(1, 20):
        st = trig.update("one", 0.9, 0.1 + i * DT)
        if st.fired:
            break
    assert st.fired == "one" and st.state == State.COOLDOWN
    st = trig.update("one", 0.9, 2.0)
    assert st.state == State.LOCKED


def test_config_from_dict():
    cfg = TriggerConfig.from_dict({"min_confidence": 0.5, "long_hold_gestures": ["ok"], "unknown": 1})
    assert cfg.min_confidence == 0.5 and cfg.long_hold_gestures == ("ok",)


def test_fires_on_time_at_real_webcam_fps():
    """Regression: at ~19 FPS with jitter the hold must still fire after ~0.5 s, not randomly later.

    Found in the live test: a perfectly recognised V sign needed 2-3 s to fire because the
    held time was measured only inside the hold window and could never exceed it.
    """
    import random

    rng = random.Random(0)
    for gesture, hold in (("peace", 0.5), ("one", 0.5), ("ok", 0.8), ("rock", 0.8)):
        for trial in range(20):
            trig = GestureTrigger(TriggerConfig())
            t = rng.uniform(0, 1)
            start = t
            fired_at = None
            while t - start < 3:
                if trig.update(gesture, 0.99, t).fired:
                    fired_at = t - start
                    break
                t += rng.uniform(0.040, 0.065)  # 15-25 FPS
            assert fired_at is not None and hold * 0.999 <= fired_at <= hold + 0.08, (gesture, trial, fired_at)
