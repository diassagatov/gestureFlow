"""Swipe gestures (add-on): move an OPEN PALM quickly left or right to change slides.

How it works (see docs/swipe_gestures.md):
  1. Open palm = index, middle, ring and pinky extended (finger_states from the rule
     model, no extra ML). The thumb is ignored.
  2. The palm centre (wrist + 4 knuckles) is tracked in frame-width units, so the
     threshold does not depend on the camera resolution.
  3. A swipe fires when, inside the last ``max_duration`` seconds of a continuous
     open-palm track, the palm moved at least ``min_distance`` horizontally and
     the vertical movement is at most ``max_vertical_ratio`` of it.
  4. After a swipe nothing fires for ``cooldown_seconds`` (this swallows the
     return stroke of the hand), and the static-gesture FSM is blocked too.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .landmarks import normalize_landmarks
from .models.rules import finger_states

PALM_POINTS = [0, 5, 9, 13, 17]  # wrist + knuckles: stable while the fingers move


@dataclass
class SwipeConfig:
    enabled: bool = True
    min_distance: float = 0.18       # share of frame width the palm must travel
    max_duration: float = 0.6        # ... within this many seconds (slow drifts never fire)
    max_vertical_ratio: float = 0.6  # |dy| <= ratio * |dx| (a raised/lowered hand is not a swipe)
    min_frames: int = 3              # samples needed inside the window
    max_gap: float = 0.15            # longer loss of the open palm restarts the track
    cooldown_seconds: float = 1.0    # covers the hand moving back
    palm_straight_deg: float = 140.0 # finger counts as extended above this joint angle
    left: str = "one"                # palm moves to the presenter's left  -> command of gesture 'one' (Next)
    right: str = "peace"             # palm moves to the presenter's right -> command of gesture 'peace' (Previous)

    @classmethod
    def from_dict(cls, d: dict | None) -> "SwipeConfig":
        d = dict(d or {})
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class SwipeStatus:
    tracking: bool = False           # an open palm is currently tracked
    dx: float = 0.0                  # current horizontal travel inside the window (frame widths)
    fired: str | None = None         # 'left' / 'right' when a swipe was recognised on this frame
    command: str | None = None       # gesture key into config.commands, e.g. 'one'


def is_open_palm(pixels: np.ndarray, straight_deg: float = 140.0) -> bool:
    """True if the four long fingers are extended. ``pixels`` = (21, 2) landmarks in pixels."""
    x = normalize_landmarks(pixels).reshape(1, 21, 2)
    f = finger_states(x, straight_deg)
    return bool(f["index"][0] and f["middle"][0] and f["ring"][0] and f["pinky"][0])


def palm_center(pixels: np.ndarray, frame_width: float) -> np.ndarray:
    """Palm centre in frame-width units (x and y use the same unit)."""
    return np.asarray(pixels, dtype=np.float32)[PALM_POINTS].mean(0) / float(frame_width)


class SwipeDetector:
    def __init__(self, cfg: SwipeConfig | None = None):
        self.cfg = cfg or SwipeConfig()
        self._hist: deque[tuple[float, float, float]] = deque()
        self._blocked_until = -1e9

    def reset(self) -> None:
        self._hist.clear()
        self._blocked_until = -1e9

    def block(self, t: float, seconds: float | None = None) -> None:
        """Called when another command fired: no swipe for a cooldown."""
        self._blocked_until = t + (self.cfg.cooldown_seconds if seconds is None else seconds)
        self._hist.clear()

    def update(self, center: np.ndarray | None, t: float) -> SwipeStatus:
        """Feed one frame. ``center`` = palm centre if an open palm is visible, else None."""
        c = self.cfg
        if t < self._blocked_until:
            self._hist.clear()
            return SwipeStatus(tracking=center is not None)
        if self._hist and t - self._hist[-1][0] > c.max_gap:
            self._hist.clear()  # the palm was lost for too long: start a new track
        if center is None:
            return SwipeStatus()
        self._hist.append((t, float(center[0]), float(center[1])))
        while self._hist and self._hist[0][0] < t - c.max_duration:
            self._hist.popleft()
        if len(self._hist) < c.min_frames:
            return SwipeStatus(tracking=True)

        x, y = float(center[0]), float(center[1])
        # compare with the right-most / left-most point of the window, not just the first one,
        # so a short hesitation at the start does not hide the stroke
        i_max = max(range(len(self._hist)), key=lambda i: self._hist[i][1])
        i_min = min(range(len(self._hist)), key=lambda i: self._hist[i][1])
        dx_left = x - self._hist[i_max][1]    # negative when the palm moved left
        dx_right = x - self._hist[i_min][1]   # positive when the palm moved right
        if -dx_left >= dx_right:
            direction, dx, dy = "left", dx_left, y - self._hist[i_max][2]
        else:
            direction, dx, dy = "right", dx_right, y - self._hist[i_min][2]

        if abs(dx) >= c.min_distance and abs(dy) <= c.max_vertical_ratio * abs(dx):
            self.block(t)
            return SwipeStatus(True, dx, direction, c.left if direction == "left" else c.right)
        return SwipeStatus(True, dx)
