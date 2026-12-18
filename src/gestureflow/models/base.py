"""Common model interface."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from ..config import CLASSES


class GestureModel:
    """Every model maps normalised landmarks (N, 42) to class probabilities (N, 5)."""

    name: str = "base"
    family: str = "base"
    classes = CLASSES

    def fit(self, X: np.ndarray, y: np.ndarray, X_val=None, y_val=None) -> "GestureModel":
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(1)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    def size_bytes(self) -> int:
        return len(pickle.dumps(self, protocol=pickle.HIGHEST_PROTOCOL))


def load_model(path: Path) -> GestureModel:
    with open(path, "rb") as f:
        return pickle.load(f)


def one_hot(idx: np.ndarray, n: int = len(CLASSES)) -> np.ndarray:
    out = np.zeros((len(idx), n), dtype=np.float32)
    out[np.arange(len(idx)), idx] = 1.0
    return out
