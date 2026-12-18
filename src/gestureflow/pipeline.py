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
                 landmarker_path: Path = LANDMARKER, detector: HandLandmarkDetector | None = None):
        self.model = model
        self.detector = detector or HandLandmarkDetector(landmarker_path, num_hands=1, video=True)
        self.trigger = GestureTrigger(trigger_cfg)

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
        return FrameResult(hand, proba, label, conf, status, infer_ms)

    def close(self):
        self.detector.close()
