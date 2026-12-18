"""Non-AI "industrial" baseline from the concept: skin-colour thresholding + contour analysis.

Pipeline on a hand crop:
  1. YCrCb skin mask (Chai & Ngan ranges) + morphological cleanup;
  2. largest contour -> convex hull -> convexity defects;
  3. deep, sharp defects = gaps between extended fingers -> finger count;
  4. an inner hole in the mask (thumb-index ring) -> ``ok``;
  5. two fingers: wide angle between them -> ``rock``, narrow -> ``peace``.

Input is an image batch (N, H, W, 3) RGB uint8, not landmarks.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..config import CLASSES
from .base import GestureModel, one_hot

IDX = {c: i for i, c in enumerate(CLASSES)}


def skin_mask(rgb: np.ndarray) -> np.ndarray:
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    mask = cv2.inRange(ycc, (0, 133, 77), (255, 173, 127))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    return mask


def analyse(rgb: np.ndarray, depth_frac: float = 0.12, max_angle_deg: float = 85.0) -> dict:
    mask = skin_mask(rgb)
    contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"label": "other", "fingers": 0, "hole": False}
    i = int(np.argmax([cv2.contourArea(c) for c in contours]))
    cnt = contours[i]
    area = cv2.contourArea(cnt)
    side = rgb.shape[0]
    if area < 0.04 * side * side:
        return {"label": "other", "fingers": 0, "hole": False}

    hole = False
    if hier is not None:
        child = hier[0][i][2]
        while child != -1:
            if cv2.contourArea(contours[child]) > 0.01 * area:
                hole = True
                break
            child = hier[0][child][0]

    hull_idx = cv2.convexHull(cnt, returnPoints=False)
    gaps = []
    if hull_idx is not None and len(hull_idx) > 3:
        try:
            defects = cv2.convexityDefects(cnt, hull_idx)
        except cv2.error:
            defects = None
        if defects is not None:
            for s, e, f, d in np.asarray(defects).reshape(-1, 4):  # (N,1,4) in OpenCV 4, (N,4) in 5
                start, end, far = cnt[s][0], cnt[e][0], cnt[f][0]
                a, b, c = (np.linalg.norm(end - start), np.linalg.norm(far - start), np.linalg.norm(end - far))
                ang = np.degrees(np.arccos(np.clip((b ** 2 + c ** 2 - a ** 2) / (2 * b * c + 1e-8), -1, 1)))
                if d / 256.0 > depth_frac * side and ang < max_angle_deg:
                    gaps.append((start, end, far, ang))
    fingers = len(gaps) + 1 if gaps else 0
    solidity = area / (cv2.contourArea(cv2.convexHull(cnt)) + 1e-8)

    if hole and fingers >= 2:
        label = "ok"
    elif fingers == 0:
        label = "one" if solidity < 0.75 else "other"
    elif fingers == 2:
        label = "rock" if gaps[0][3] > 45 else "peace"
    else:
        label = "other"
    return {"label": label, "fingers": fingers, "hole": hole, "solidity": float(solidity)}


class SkinContourModel(GestureModel):
    name = "Skin colour + contours (no AI)"
    family = "baseline-image"
    input_kind = "image"

    def predict_proba(self, X):
        labels = [analyse(np.asarray(img, dtype=np.uint8))["label"] for img in X]
        return one_hot(np.array([IDX[l] for l in labels]))
