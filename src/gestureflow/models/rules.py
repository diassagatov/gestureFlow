"""Hand-written geometry rules ("Geometry Logic" block of the concept).

No training: each finger is classified as extended or folded from joint
angles and distances, then a small decision table maps finger states to a
gesture. This is the zero-learning baseline the learned models must beat.
"""
from __future__ import annotations

import numpy as np

from ..config import CLASSES
from ..landmarks import FINGERS, WRIST, _angle
from .base import GestureModel, one_hot

IDX = {c: i for i, c in enumerate(CLASSES)}


def finger_states(pts: np.ndarray, straight_deg: float = 150.0) -> dict[str, np.ndarray]:
    """Boolean (N,) 'extended' flag for each finger. ``pts`` is (N, 21, 2) normalised."""
    out = {}
    for name, (mcp, pip, dip, tip) in FINGERS.items():
        if name == "thumb":
            straight = np.degrees(_angle(pts[:, pip], pts[:, dip], pts[:, tip])) > straight_deg
            away = np.linalg.norm(pts[:, tip] - pts[:, 5], axis=-1) > 0.55
            out[name] = straight & away
        else:
            pip_ang = np.degrees(_angle(pts[:, mcp], pts[:, pip], pts[:, dip]))
            far = np.linalg.norm(pts[:, tip] - pts[:, WRIST], axis=-1) > \
                np.linalg.norm(pts[:, pip] - pts[:, WRIST], axis=-1) * 1.15
            out[name] = (pip_ang > straight_deg) & far
    return out


def pointing_up(pts: np.ndarray, mcp: int, tip: int, max_deg: float = 60.0) -> np.ndarray:
    d = pts[:, tip] - pts[:, mcp]
    ang = np.degrees(np.arctan2(np.abs(d[:, 0]), -d[:, 1]))  # 0 = straight up (image y grows down)
    return ang < max_deg


class RuleModel(GestureModel):
    name = "Rules (finger geometry)"
    family = "rules"

    def __init__(self, straight_deg: float = 150.0, pinch: float = 0.35, spread: float = 0.25):
        self.straight_deg = straight_deg
        self.pinch = pinch
        self.spread = spread

    def fit(self, X, y, X_val=None, y_val=None):
        """Optional: grid-search the three thresholds on the training set."""
        from sklearn.metrics import f1_score

        best = (-1, None)
        for s in (140, 150, 160):
            for p in (0.25, 0.35, 0.45):
                for sp in (0.15, 0.25, 0.35):
                    self.straight_deg, self.pinch, self.spread = s, p, sp
                    f = f1_score(y, self.predict(X), average="macro")
                    if f > best[0]:
                        best = (f, (s, p, sp))
        self.straight_deg, self.pinch, self.spread = best[1]
        return self

    def predict_proba(self, X):
        pts = np.asarray(X, dtype=np.float32).reshape(-1, 21, 2)
        f = finger_states(pts, self.straight_deg)
        th, ix, md, rg, pk = f["thumb"], f["index"], f["middle"], f["ring"], f["pinky"]
        pinch = np.linalg.norm(pts[:, 4] - pts[:, 8], axis=-1) < self.pinch
        spread = np.linalg.norm(pts[:, 8] - pts[:, 12], axis=-1) > self.spread

        pred = np.full(len(pts), IDX["other"])
        ok = pinch & md & rg & pk
        one = ix & ~md & ~rg & ~pk & pointing_up(pts, 5, 8)
        peace = ix & md & ~rg & ~pk & spread & pointing_up(pts, 5, 8) & pointing_up(pts, 9, 12)
        rock = ix & ~md & ~rg & pk & pointing_up(pts, 5, 8)
        pred[rock] = IDX["rock"]
        pred[peace] = IDX["peace"]
        pred[one] = IDX["one"]
        pred[ok] = IDX["ok"]
        return one_hot(pred)
