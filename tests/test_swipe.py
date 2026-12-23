import numpy as np
import pytest

import synthetic as syn
from gestureflow.landmarks import HandDetection
from gestureflow.models.rules import RuleModel
from gestureflow.pipeline import GesturePipeline
from gestureflow.swipe import SwipeConfig, SwipeDetector, is_open_palm
from gestureflow.trigger import TriggerConfig

FPS = 25
DT = 1 / FPS


@pytest.mark.parametrize("pose,expected", [
    (syn.palm, True), (syn.one, False), (syn.peace, False), (syn.ok, False),
    (syn.rock, False), (syn.fist, False),
])
def test_open_palm_only_for_palm(pose, expected):
    assert is_open_palm(pose() * 100 + 300) is expected


def track(xs, ys=None, palm=True, cfg=None, t0=0.0):
    det = SwipeDetector(cfg or SwipeConfig())
    ys = ys if ys is not None else [0.5] * len(xs)
    fired = []
    for i, (x, y) in enumerate(zip(xs, ys)):
        st = det.update(np.array([x, y]) if palm else None, t0 + i * DT)
        if st.fired:
            fired.append((st.fired, st.command))
    return fired


def stroke(start, end, seconds):
    n = max(2, int(seconds * FPS))
    return list(np.linspace(start, end, n))


def test_fast_left_swipe_is_next():
    assert track(stroke(0.7, 0.4, 0.3)) == [("left", "one")]


def test_fast_right_swipe_is_previous():
    assert track(stroke(0.3, 0.6, 0.3)) == [("right", "peace")]


def test_slow_drift_does_not_fire():
    assert track(stroke(0.8, 0.3, 3.0)) == []


def test_palm_held_still_does_not_fire():
    assert track([0.5] * 100) == []


def test_mostly_vertical_movement_does_not_fire():
    xs = stroke(0.5, 0.3, 0.3)
    ys = stroke(0.3, 0.7, 0.3)
    assert track(xs, ys) == []


def test_too_short_movement_does_not_fire():
    assert track(stroke(0.5, 0.4, 0.3)) == []


def test_return_stroke_is_swallowed_by_cooldown():
    xs = stroke(0.7, 0.4, 0.3) + stroke(0.4, 0.7, 0.3)
    assert track(xs) == [("left", "one")]


def test_two_swipes_after_cooldown_both_fire():
    # swipe, bring the hand back slowly (no swipe), swipe again
    xs = stroke(0.7, 0.4, 0.3) + stroke(0.4, 0.7, 2.0) + stroke(0.7, 0.4, 0.3)
    assert track(xs) == [("left", "one"), ("left", "one")]


def test_without_open_palm_nothing_fires():
    assert track(stroke(0.7, 0.3, 0.3), palm=False) == []


def test_losing_the_palm_mid_stroke_restarts_track():
    det = SwipeDetector(SwipeConfig())
    t, fired = 0.0, []
    for x in stroke(0.7, 0.6, 0.2):
        fired += [det.update(np.array([x, 0.5]), t).fired]; t += DT
    for _ in range(10):  # 0.4 s without palm
        det.update(None, t); t += DT
    for x in stroke(0.6, 0.5, 0.2):
        fired += [det.update(np.array([x, 0.5]), t).fired]; t += DT
    assert not any(fired)  # each piece alone is only 0.1 of the frame width


def test_config_from_dict_ignores_unknown():
    c = SwipeConfig.from_dict({"min_distance": 0.3, "left": "peace", "foo": 1})
    assert c.min_distance == 0.3 and c.left == "peace"


class MovingPalmDetector:
    """Fake MediaPipe: an open palm that moves by ``dx_px`` pixels per frame."""

    def __init__(self, frames):
        self.frames, self.i = frames, 0

    def detect(self, rgb, timestamp_ms=None):
        pose, x_offset = self.frames[self.i]
        self.i += 1
        if pose is None:
            return []
        px = (pose() * 60 + np.array([x_offset, 360])).astype(np.float32)
        return [HandDetection(points01=px / np.array([1280, 720]), pixels=px, handedness="Right", score=1.0)]

    def close(self):
        pass


def run_pipeline(frames, mirrored=True, swipe=True):
    pipe = GesturePipeline(RuleModel(), TriggerConfig(), detector=MovingPalmDetector(frames),
                           swipe_cfg=SwipeConfig() if swipe else None, mirrored=mirrored)
    out = []
    frame = np.zeros((720, 1280, 3), np.uint8)
    for i in range(len(frames)):
        r = pipe.process(frame, i * DT)
        if r.status.fired:
            out.append(("gesture", r.status.fired))
        if r.swipe is not None and r.swipe.fired:
            out.append(("swipe", r.swipe.command))
    return out


def test_pipeline_swipe_left_sends_next_command():
    frames = [(None, 0)] * 5 + [(syn.palm, x) for x in np.linspace(900, 450, 8)] + [(None, 0)] * 10
    assert run_pipeline(frames) == [("swipe", "one")]


def test_pipeline_direction_flips_without_mirroring():
    frames = [(syn.palm, x) for x in np.linspace(900, 450, 8)] + [(None, 0)] * 5
    assert run_pipeline(frames, mirrored=False) == [("swipe", "peace")]


def test_pipeline_static_gestures_still_work_with_swipes_on():
    frames = [(syn.one, 640)] * 25 + [(None, 0)] * 10
    assert run_pipeline(frames) == [("gesture", "one")]


def test_pipeline_no_swipe_right_after_static_command():
    # 'one' fires at ~0.5 s, then the hand opens and moves at once: blocked by the shared cooldown
    frames = [(syn.one, 640)] * 14 + [(syn.palm, x) for x in np.linspace(900, 450, 8)]
    assert run_pipeline(frames) == [("gesture", "one")]


def test_pipeline_swipes_disabled():
    frames = [(syn.palm, x) for x in np.linspace(900, 450, 8)]
    assert run_pipeline(frames, swipe=False) == []
