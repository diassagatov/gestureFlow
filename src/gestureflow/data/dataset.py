"""Turn the processed parquet into model-ready arrays."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import CLASSES
from ..landmarks import normalize_landmarks, to_pixel_space


@dataclass
class Split:
    X: np.ndarray          # (N, 42) normalised landmarks
    y: np.ndarray          # (N,) int class index into CLASSES
    groups: np.ndarray     # (N,) user ids
    hagrid_label: np.ndarray
    meta: pd.DataFrame

    def __len__(self) -> int:
        return len(self.y)


def encode(labels) -> np.ndarray:
    lut = {c: i for i, c in enumerate(CLASSES)}
    return np.array([lut[l] for l in labels], dtype=np.int64)


def features_from_frame(df: pd.DataFrame, aspect_correct: bool = True,
                        canonical_chirality: bool = True) -> np.ndarray:
    pts = np.stack(df["lm01"].to_numpy()).reshape(-1, 21, 2).astype(np.float32)
    if aspect_correct:
        pts = pts * np.stack([df.img_w.to_numpy(), df.img_h.to_numpy()], 1)[:, None, :].astype(np.float32)
    return normalize_landmarks(pts, canonical_chirality=canonical_chirality)


def load_splits(parquet: Path, aspect_correct: bool = True,
                canonical_chirality: bool = True) -> dict[str, Split]:
    df = pd.read_parquet(parquet)
    out = {}
    for split in ("train", "val", "test"):
        d = df[df.split == split].reset_index(drop=True)
        out[split] = Split(
            X=features_from_frame(d, aspect_correct, canonical_chirality),
            y=encode(d.label),
            groups=d.user_id.to_numpy(),
            hagrid_label=d.hagrid_label.to_numpy(),
            meta=d.drop(columns=["lm01"]),
        )
    return out


__all__ = ["Split", "encode", "load_splits", "features_from_frame", "to_pixel_space"]
