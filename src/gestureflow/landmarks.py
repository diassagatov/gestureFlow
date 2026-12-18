"""Hand landmark extraction (MediaPipe) and normalisation.

All models in GestureFlow consume the same 42-dim vector produced by
:func:`normalize_landmarks`, whether the landmarks came from the HaGRID
annotations or from the live webcam. Keeping one function for both is what
makes offline results transferable to the live app.

Landmark indices follow MediaPipe Hands:
    0 wrist, 1-4 thumb, 5-8 index, 9-12 middle, 13-16 ring, 17-20 pinky
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

WRIST = 0
THUMB = (1, 2, 3, 4)
INDEX = (5, 6, 7, 8)
MIDDLE = (9, 10, 11, 12)
RING = (13, 14, 15, 16)
PINKY = (17, 18, 19, 20)
FINGERS = {"thumb": THUMB, "index": INDEX, "middle": MIDDLE, "ring": RING, "pinky": PINKY}
TIPS = (4, 8, 12, 16, 20)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]

N_LANDMARKS = 21
N_FEATURES = 42


def to_pixel_space(points01: np.ndarray, width: float, height: float) -> np.ndarray:
    """Convert MediaPipe-style [0, 1] image coordinates into isotropic units.

    MediaPipe normalises x by image width and y by image height, so on a
    non-square image a hand is stretched. Multiplying back by the image size
    restores the true geometry (only the ratio matters after normalisation).
    """
    pts = np.asarray(points01, dtype=np.float32).reshape(-1, N_LANDMARKS, 2).copy()
    pts[..., 0] *= width
    pts[..., 1] *= height
    return pts


def normalize_landmarks(points: np.ndarray, canonical_chirality: bool = True) -> np.ndarray:
    """Normalise 21 (x, y) landmarks into a 42-dim translation/scale-invariant vector.

    Steps:
      1. translate so the wrist is the origin (position invariance);
      2. divide by palm size = max distance from wrist to the index/middle/ring/
         pinky MCP joints (distance invariance);
      3. optionally mirror x so that every hand has the same 2-D chirality.
         HaGRID has no handedness labels and a left palm looks like a right hand
         seen from the back, so we canonicalise by the sign of the palm cross
         product instead of using handedness.

    Orientation is intentionally kept: HaGRID distinguishes e.g. ``peace`` from
    ``peace_inverted`` only by rotation.

    Accepts shape (21, 2) / (42,) or a batch (N, 21, 2) / (N, 42).
    """
    pts = np.asarray(points, dtype=np.float32)
    single = pts.ndim == 1 or (pts.ndim == 2 and pts.shape == (N_LANDMARKS, 2))
    pts = pts.reshape(-1, N_LANDMARKS, 2).copy()

    pts -= pts[:, WRIST:WRIST + 1, :]
    mcp = pts[:, [5, 9, 13, 17], :]
    scale = np.linalg.norm(mcp, axis=2).max(axis=1)
    scale = np.where(scale < 1e-6, 1.0, scale)
    pts /= scale[:, None, None]

    if canonical_chirality:
        a, b = pts[:, 5, :], pts[:, 17, :]  # index MCP, pinky MCP
        cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        flip = cross < 0
        pts[flip, :, 0] *= -1.0

    out = pts.reshape(-1, N_FEATURES)
    return out[0] if single else out


# ---------------------------------------------------------------- features
def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angle ABC in radians for batched points (N, 2)."""
    ba, bc = a - b, c - b
    cos = (ba * bc).sum(-1) / (np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1) + 1e-8)
    return np.arccos(np.clip(cos, -1.0, 1.0))


def engineered_features(x: np.ndarray) -> np.ndarray:
    """Hand-crafted geometry features computed from normalised landmarks.

    * 15 joint angles (3 per finger) - finger bending;
    * 10 pairwise fingertip distances - spread, pinch (``ok``);
    * 5 tip-to-wrist distances - extension;
    * 5 finger direction angles (sin, cos) = 10 - orientation.
    Total 40 features. Used for the "raw vs engineered" ablation.
    """
    pts = np.asarray(x, dtype=np.float32).reshape(-1, N_LANDMARKS, 2)
    feats = []
    for chain in FINGERS.values():
        j = (WRIST,) + chain
        for k in range(1, 4):
            feats.append(_angle(pts[:, j[k - 1]], pts[:, j[k]], pts[:, j[k + 1]]))
    for i in range(5):
        for k in range(i + 1, 5):
            feats.append(np.linalg.norm(pts[:, TIPS[i]] - pts[:, TIPS[k]], axis=-1))
    for t in TIPS:
        feats.append(np.linalg.norm(pts[:, t], axis=-1))
    for chain in FINGERS.values():
        d = pts[:, chain[-1]] - pts[:, chain[0]]
        ang = np.arctan2(d[:, 1], d[:, 0])
        feats.append(np.sin(ang))
        feats.append(np.cos(ang))
    return np.stack(feats, axis=1).astype(np.float32)


def full_features(x: np.ndarray) -> np.ndarray:
    """Normalised coordinates (42) + engineered features (40) = 82 dims."""
    x = np.asarray(x, dtype=np.float32).reshape(-1, N_FEATURES)
    return np.concatenate([x, engineered_features(x)], axis=1)


# ---------------------------------------------------------------- detector
@dataclass
class HandDetection:
    points01: np.ndarray        # (21, 2) MediaPipe normalised coordinates
    pixels: np.ndarray          # (21, 2) pixel coordinates
    handedness: str
    score: float

    def features(self) -> np.ndarray:
        return normalize_landmarks(self.pixels)


class HandLandmarkDetector:
    """Thin wrapper over the MediaPipe Tasks HandLandmarker."""

    def __init__(self, model_path: str | Path, num_hands: int = 1, video: bool = True,
                 min_detection_confidence: float = 0.5, min_tracking_confidence: float = 0.5):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        self.video = video
        mode = vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=mode,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts = -1

    def detect(self, rgb: np.ndarray, timestamp_ms: int | None = None) -> list[HandDetection]:
        h, w = rgb.shape[:2]
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        if self.video:
            ts = int(timestamp_ms if timestamp_ms is not None else self._last_ts + 33)
            ts = max(ts, self._last_ts + 1)
            self._last_ts = ts
            result = self._landmarker.detect_for_video(image, ts)
        else:
            result = self._landmarker.detect(image)
        hands = []
        for i, lms in enumerate(result.hand_landmarks):
            p01 = np.array([[lm.x, lm.y] for lm in lms], dtype=np.float32)
            cat = result.handedness[i][0] if result.handedness else None
            hands.append(HandDetection(
                points01=p01,
                pixels=to_pixel_space(p01, w, h)[0],
                handedness=cat.category_name if cat else "?",
                score=float(cat.score) if cat else 1.0,
            ))
        return hands

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def draw_hand(frame_bgr: np.ndarray, pixels: np.ndarray, color=(0, 255, 0)) -> None:
    import cv2

    pts = pixels.astype(int)
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame_bgr, tuple(pts[a]), tuple(pts[b]), color, 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame_bgr, tuple(p), 3, (255, 255, 255), -1, cv2.LINE_AA)
