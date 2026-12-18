"""Synthetic hand poses for tests (no dataset or camera needed).

Builds a right hand, palm facing the camera, in image coordinates (y down).
"""
from __future__ import annotations

import numpy as np

MCP_X = {"index": -0.6, "middle": -0.2, "ring": 0.2, "pinky": 0.55}
BASE = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}


def hand(extended: set[str], pinch: bool = False, spread: float = 0.0, up: bool = True) -> np.ndarray:
    p = np.zeros((21, 2), np.float32)
    sign = -1.0 if up else 1.0
    for f, x in MCP_X.items():
        b = BASE[f]
        p[b] = (x, sign * 1.0)
        dx = {"index": -spread, "middle": spread}.get(f, 0.0)
        if f in extended:
            for k in range(1, 4):
                p[b + k] = (x + dx * k, sign * (1.0 + 0.4 * k))
        else:  # curled back towards the palm
            p[b + 1] = (x, sign * 1.35)
            p[b + 2] = (x, sign * 1.05)
            p[b + 3] = (x, sign * 0.8)
    # thumb
    p[1], p[2] = (-0.45, sign * 0.25), (-0.8, sign * 0.45)
    if pinch:
        p[3] = (-0.85, sign * 0.95)
        p[4] = p[8] + np.array([0.03, 0.03], np.float32)
    elif "thumb" in extended:
        p[3], p[4] = (-1.1, sign * 0.6), (-1.4, sign * 0.75)
    else:
        p[3], p[4] = (-0.6, sign * 0.7), (-0.3, sign * 0.75)
    return p


def one():
    return hand({"index"})


def peace():
    return hand({"index", "middle"}, spread=0.15)


def rock():
    return hand({"index", "pinky"})


def ok():
    p = hand({"middle", "ring", "pinky", "index"}, pinch=True)
    # bend the index so its tip meets the thumb
    p[6], p[7], p[8] = (-0.75, -1.3), (-0.85, -1.15), (-0.85, -1.0)
    p[4] = p[8] + np.array([0.03, 0.02], np.float32)
    return p


def fist():
    return hand(set())


def palm():
    return hand({"thumb", "index", "middle", "ring", "pinky"})
