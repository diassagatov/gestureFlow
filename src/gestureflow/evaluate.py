"""Common evaluation protocol for every model in the study.

Every model exposes ``predict_proba(X) -> (N, 5)`` over CLASSES. This module
computes the same metrics for all of them so the comparison is fair:

* accuracy, macro-F1, per-class precision / recall / F1;
* **false-trigger rate (FTR)** - share of ``other`` samples classified as any
  command. This is what a presenter actually feels: a wrong slide change.
* **command recall** - share of command samples recognised as the right command;
* FTR / recall at a confidence threshold (the live app ignores low-confidence frames);
* single-sample CPU latency (median and p95 over many calls, batch = 1, as in the live app);
* serialized model size.
"""
from __future__ import annotations

import io
import json
import pickle
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from .config import CLASSES, OTHER

OTHER_IDX = CLASSES.index(OTHER)


@dataclass
class EvalResult:
    model: str
    family: str
    n: int
    accuracy: float
    macro_f1: float
    ftr: float
    command_recall: float
    ftr_at_thr: float
    recall_at_thr: float
    threshold: float
    latency_ms_median: float
    latency_ms_p95: float
    size_kb: float
    per_class: dict = field(default_factory=dict)
    confusion: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    def row(self) -> dict:
        d = asdict(self)
        d.pop("per_class"); d.pop("confusion"); d.pop("extra")
        return d


def trigger_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.0) -> tuple[float, float]:
    """(false-trigger rate, command recall) when predictions below ``threshold`` count as ``other``."""
    pred = proba.argmax(1)
    conf = proba.max(1)
    pred = np.where(conf >= threshold, pred, OTHER_IDX)
    neg = y_true == OTHER_IDX
    ftr = float((pred[neg] != OTHER_IDX).mean()) if neg.any() else float("nan")
    pos = ~neg
    rec = float((pred[pos] == y_true[pos]).mean()) if pos.any() else float("nan")
    return ftr, rec


def measure_latency(model, X: np.ndarray, n_calls: int = 300, warmup: int = 20) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(X), n_calls + warmup)
    times = []
    for k, i in enumerate(idx):
        x = X[i:i + 1]
        t = time.perf_counter()
        model.predict_proba(x)
        if k >= warmup:
            times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times)), float(np.percentile(times, 95))


def model_size_kb(model) -> float:
    if hasattr(model, "size_bytes"):
        return model.size_bytes() / 1024
    buf = io.BytesIO()
    try:
        pickle.dump(model, buf)
    except Exception:
        return float("nan")
    return buf.tell() / 1024


def evaluate(model, X: np.ndarray, y: np.ndarray, name: str, family: str,
             threshold: float = 0.8, latency_X: np.ndarray | None = None,
             proba: np.ndarray | None = None, latency: tuple[float, float] | None = None) -> EvalResult:
    if proba is None:
        proba = model.predict_proba(X)
    pred = proba.argmax(1)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(len(CLASSES)), average=None,
                                                 zero_division=0)
    ftr, rec = trigger_metrics(y, proba, 0.0)
    ftr_t, rec_t = trigger_metrics(y, proba, threshold)
    if latency is None:
        latency = measure_latency(model, latency_X if latency_X is not None else X)
    return EvalResult(
        model=name, family=family, n=int(len(y)),
        accuracy=float(accuracy_score(y, pred)),
        macro_f1=float(f1_score(y, pred, average="macro")),
        ftr=ftr, command_recall=rec, ftr_at_thr=ftr_t, recall_at_thr=rec_t, threshold=threshold,
        latency_ms_median=latency[0], latency_ms_p95=latency[1],
        size_kb=model_size_kb(model),
        per_class={c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                   for i, c in enumerate(CLASSES)},
        confusion=confusion_matrix(y, pred, labels=range(len(CLASSES))).tolist(),
    )


def save_result(res: EvalResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(res), indent=2))


def load_results(folder: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]
