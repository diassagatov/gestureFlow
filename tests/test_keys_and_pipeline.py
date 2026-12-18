import numpy as np
from pynput.keyboard import Key

import synthetic as syn
from gestureflow.config import load_config
from gestureflow.keys import Command, KeySender, parse_commands
from gestureflow.landmarks import HandDetection
from gestureflow.models.rules import RuleModel
from gestureflow.pipeline import GesturePipeline
from gestureflow.trigger import TriggerConfig


class FakeController:
    def __init__(self):
        self.events = []

    def press(self, k):
        self.events.append(("press", k))

    def release(self, k):
        self.events.append(("release", k))


def test_project_config_maps_four_commands():
    cmds = parse_commands(load_config().commands)
    assert {g: c.key for g, c in cmds.items()} == {"one": "right", "peace": "left", "ok": "f5", "rock": "esc"}


def test_key_sender_presses_and_releases():
    c = FakeController()
    KeySender(controller=c).send(Command("one", "Next", "right"))
    assert c.events == [("press", Key.right), ("release", Key.right)]


def test_key_sender_with_modifier():
    c = FakeController()
    KeySender(controller=c).send(Command("ok", "Start", "f5", ("ctrl",)))
    assert c.events == [("press", Key.ctrl), ("press", Key.f5), ("release", Key.f5), ("release", Key.ctrl)]


class FakeDetector:
    """Replays a scripted sequence of poses instead of running MediaPipe."""

    def __init__(self, script):
        self.frames = [p for pose, n in script for p in [pose] * n]
        self.i = 0

    def detect(self, rgb, timestamp_ms=None):
        pose = self.frames[self.i]
        self.i += 1
        if pose is None:
            return []
        px = pose() * 100 + 300
        return [HandDetection(points01=px / 1000, pixels=px.astype(np.float32), handedness="Right", score=1.0)]

    def close(self):
        pass


def test_pipeline_end_to_end_sequence():
    """Simulated talk: start, two Next, one Previous, end, with idle/fidgeting in between."""
    script = [(None, 20), (syn.ok, 35), (None, 20), (syn.one, 25), (syn.fist, 20), (syn.one, 25),
              (syn.palm, 30), (syn.peace, 25), (None, 15), (syn.rock, 35), (None, 10),
              (syn.one, 5), (None, 30)]  # final brief flash must not fire
    det = FakeDetector(script)
    pipe = GesturePipeline(RuleModel(), TriggerConfig(), detector=det)
    fired = []
    for i in range(len(det.frames)):
        r = pipe.process(np.zeros((10, 10, 3), np.uint8), i / 30)
        if r.status.fired:
            fired.append(r.status.fired)
    assert fired == ["ok", "one", "one", "peace", "rock"]
