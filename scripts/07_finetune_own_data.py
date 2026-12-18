"""Step 7 (optional) - evaluate on your own webcam recordings and fine-tune.

Record with:  run.bat collect --session <name>   (2-3 sessions, different light/distance)
The last session (alphabetically) is held out as the test set.

Compares the selected model trained on HaGRID only vs HaGRID + own data, on the
held-out own session. If fine-tuning helps, the fine-tuned model replaces models/best.
"""
from __future__ import annotations

import copy
import json
import re

import numpy as np

from _common import DATA, MODELS, PROCESSED, REPORTS
from gestureflow.collect import load_own
from gestureflow.data.dataset import encode, load_splits
from gestureflow.evaluate import evaluate, save_result
from gestureflow.landmarks import normalize_landmarks
from gestureflow.models.base import load_model


def main():
    own = load_own(DATA / "own")
    if own.empty or own.session.nunique() < 2:
        raise SystemExit("Need at least 2 recorded sessions in <data_dir>/own (run.bat collect).")
    sessions = sorted(own.session.unique())
    test_s = sessions[-1]
    tr, te = own[own.session != test_s], own[own.session == test_s]
    Xtr, ytr = normalize_landmarks(np.stack(tr.pixels.to_numpy())), encode(tr.label)
    Xte, yte = normalize_landmarks(np.stack(te.pixels.to_numpy())), encode(te.label)
    print(f"own train {len(ytr)} ({len(sessions) - 1} sessions), own test {len(yte)} ({test_s})")

    meta = json.loads((MODELS / "best" / "meta.json").read_text(encoding="utf-8"))
    src = MODELS / "landmark" / f"{re.sub(r'[^a-z0-9]+', '_', meta['model'].lower()).strip('_')}.pkl"
    if not src.exists():
        raise SystemExit(f"{src} not found: run the research pipeline first (run.bat research).")
    base = load_model(src)
    out = REPORTS / "results" / "own"
    r0 = evaluate(base, Xte, yte, f"{base.name} | HaGRID only", base.family)
    save_result(r0, out / "hagrid_only.json")

    S = load_splits(PROCESSED / "hands.parquet")
    # own samples are repeated so they are not drowned out by 42k HaGRID hands
    rep = max(1, len(S["train"].y) // (5 * max(len(ytr), 1)))
    X = np.concatenate([S["train"].X, np.repeat(Xtr, rep, 0)])
    y = np.concatenate([S["train"].y, np.repeat(ytr, rep, 0)])
    tuned = copy.deepcopy(base)
    tuned.fit(X, y, S["val"].X, S["val"].y)
    r1 = evaluate(tuned, Xte, yte, f"{base.name} | HaGRID + own", base.family)
    save_result(r1, out / "hagrid_plus_own.json")
    for r in (r0, r1):
        print(f"{r.model:<50} F1={r.macro_f1:.4f} FTR={r.ftr:.4f}")
    if r1.macro_f1 - r1.ftr > r0.macro_f1 - r0.ftr:
        from gestureflow.models.portable import export_portable
        for old in ("model.txt", "model.npz"):
            (MODELS / "best" / old).unlink(missing_ok=True)
        meta.update(export_portable(tuned, MODELS / "best"))
        meta["fine_tuned_on_own_data"] = True
        (MODELS / "best" / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print("fine-tuned model installed in models/best")


if __name__ == "__main__":
    main()
