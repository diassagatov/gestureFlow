"""Frame -> MediaPipe -> classifier -> trigger FSM. Shared by the app, preview and tests."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import CLASSES, PROJECT_ROOT
from .landmarks import HandDetection, HandLandmarkDetector
from .models.base import GestureModel, load_model
from .swipe import SwipeConfig, SwipeDetector, SwipeStatus, is_open_palm, palm_center
from .trigger import GestureTrigger, TriggerConfig, TriggerStatus

LANDMARKER = PROJECT_ROOT / "models" / "hand_landmarker.task"


@dataclass
class FrameResult:
    hand: HandDetection | None
    proba: np.ndarray | None
    label: str | None
    confidence: float
    status: TriggerStatus
    infer_ms: float
    swipe: SwipeStatus | None = None   # None when swipes are disabled


def load_best(folder: Path) -> tuple[GestureModel, dict]:
    """Load the app model. Prefers the portable format (works with any library version)."""
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8")) if (folder / "meta.json").exists() else {}
    if meta.get("format"):
        from .models.portable import load_portable
        return load_portable(folder)
    return load_model(folder / "model.pkl"), meta


class GesturePipeline:
    def __init__(self, model: GestureModel, trigger_cfg: TriggerConfig,
                 landmarker_path: Path = LANDMARKER, detector: HandLandmarkDetector | None = None,
                 swipe_cfg: SwipeConfig | None = None, mirrored: bool = True):
        self.model = model
        self.detector = detector or HandLandmarkDetector(landmarker_path, num_hands=1, video=True)
        self.trigger = GestureTrigger(trigger_cfg)
        self.swipe = SwipeDetector(swipe_cfg) if swipe_cfg is not None and swipe_cfg.enabled else None
        # The app mirrors the frame, so screen-left = the presenter's left. Without
        # mirroring the camera sees the movement reversed and dx is flipped.
        self.mirrored = mirrored

    def reset(self) -> None:
        self.trigger.reset()
        if self.swipe:
            self.swipe.reset()

    def process(self, rgb: np.ndarray, t: float) -> FrameResult:
        t0 = time.perf_counter()
        hands = self.detector.detect(rgb, timestamp_ms=int(t * 1000))
        hand = max(hands, key=lambda h: h.score) if hands else None
        if hand is None:
            proba, label, conf = None, None, 0.0
        else:
            proba = self.model.predict_proba(hand.features()[None])[0]
            k = int(proba.argmax())
            label, conf = CLASSES[k], float(proba[k])
        infer_ms = (time.perf_counter() - t0) * 1000
        status = self.trigger.update(label, conf, t)

        swipe = None
        if self.swipe is not None:
            if status.fired:
                self.swipe.block(t)  # a static command just fired: no swipe right after it
            center = None
            if hand is not None and is_open_palm(hand.pixels, self.swipe.cfg.palm_straight_deg):
                center = palm_center(hand.pixels, rgb.shape[1])
                if not self.mirrored:
                    center = np.array([-center[0], center[1]], dtype=np.float32)
            swipe = self.swipe.update(center, t)
            if swipe.fired:
                self.trigger.block(t)  # and no static command right after a swipe
        return FrameResult(hand, proba, label, conf, status, infer_ms, swipe)

    def close(self):
        self.detector.close()
