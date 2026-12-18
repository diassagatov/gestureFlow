"""Version-independent model format for the app.

Pickles of scikit-learn / LightGBM objects break when another PC installs
different library versions. The app model is therefore stored as
  * LightGBM's own text format (``model.txt``), loadable by any LightGBM 3.x/4.x, or
  * plain NumPy arrays (``model.npz``) for the MLP.
Neither needs scikit-learn or PyTorch at run time.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..landmarks import full_features
from .base import GestureModel


class LightGBMPortable(GestureModel):
    family = "classic"

    def __init__(self, model_file: Path, features: str = "full", name: str = "LightGBM"):
        import lightgbm as lgb

        self.booster = lgb.Booster(model_file=str(model_file))
        self.features = features
        self.name = name

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32).reshape(-1, 42)
        F = full_features(X) if self.features == "full" else X
        return np.asarray(self.booster.predict(F), dtype=np.float32).reshape(len(X), -1)


class MLPPortable(GestureModel):
    family = "neural"

    def __init__(self, npz_file: Path, name: str = "MLP"):
        d = np.load(npz_file)
        self.features = str(d["features"])
        self.mean, self.std = d["mean"], d["std"]
        n = int(d["n_layers"])
        self.layers = [(d[f"W{i}"], d[f"b{i}"]) for i in range(n)]
        self.name = name

    def predict_proba(self, X):
        from .mlp import MLPModel
        return MLPModel.predict_proba(self, X)


def export_portable(model, folder: Path) -> dict:
    """Write ``model`` into ``folder`` in a portable format; returns the meta entries."""
    folder = Path(folder)
    if getattr(model, "kind", None) == "lgbm":
        model.est.booster_.save_model(str(folder / "model.txt"))
        classes = [int(c) for c in model.est.classes_]
        assert classes == list(range(5)), classes
        return {"format": "lightgbm", "file": "model.txt", "features": model.features}
    if hasattr(model, "layers") and model.layers:
        arrays = {"mean": model.mean, "std": model.std, "features": np.array(model.features),
                  "n_layers": np.array(len(model.layers))}
        for i, (W, b) in enumerate(model.layers):
            arrays[f"W{i}"], arrays[f"b{i}"] = W, b
        np.savez(folder / "model.npz", **arrays)
        return {"format": "mlp-npz", "file": "model.npz", "features": model.features}
    raise ValueError(f"no portable format for {type(model).__name__}")


def load_portable(folder: Path) -> tuple[GestureModel, dict]:
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    fmt, f, name = meta.get("format"), folder / meta.get("file", ""), meta.get("model", "model")
    if fmt == "lightgbm":
        return LightGBMPortable(f, meta.get("features", "full"), name), meta
    if fmt == "mlp-npz":
        return MLPPortable(f, name), meta
    raise ValueError(f"unknown model format {fmt!r} in {folder / 'meta.json'}")
