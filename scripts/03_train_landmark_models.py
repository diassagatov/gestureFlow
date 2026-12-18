"""Step 3 - train and compare all landmark-based models + ablations.

Every model is tuned on the HaGRID *val* split (subject-disjoint) and scored
once on the *test* split with gestureflow.evaluate. Results go to
reports/results/landmark/*.json, test probabilities to <data>/probas/.
"""
from __future__ import annotations

import argparse
import json
import re
import time

import numpy as np
from sklearn.metrics import f1_score

from _common import DATA, MODELS, PROCESSED, REPORTS
from gestureflow.data.dataset import load_splits
from gestureflow.evaluate import evaluate, save_result
from gestureflow.models.classic import SklearnModel
from gestureflow.models.mlp import MLPModel
from gestureflow.models.rules import RuleModel

OUT = REPORTS / "results" / "landmark"
ABL = REPORTS / "results" / "ablation"
PROBAS = DATA / "probas"
for d in (OUT, ABL, PROBAS, MODELS / "landmark"):
    d.mkdir(parents=True, exist_ok=True)


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def subsample(X, y, n, seed=0):
    if n is None or n >= len(y):
        return X, y
    idx = np.random.default_rng(seed).permutation(len(y))[:n]
    return X[idx], y[idx]


def tune(make, grid, tr, va, max_train=None):
    """Pick the grid point with the best val macro-F1."""
    Xtr, ytr = subsample(tr.X, tr.y, max_train)
    best = (-1, None, None)
    log = []
    for params in grid:
        m = make(**params)
        t = time.time()
        m.fit(Xtr, ytr, va.X, va.y)
        f = f1_score(va.y, m.predict(va.X), average="macro")
        log.append({**params, "val_f1": round(f, 4), "fit_s": round(time.time() - t, 1)})
        print(f"    {params} val F1={f:.4f} ({time.time() - t:.0f}s)")
        if f > best[0]:
            best = (f, params, m)
    return best[2], best[1], log


def run(model, tr, va, te, tag="", folder=OUT, extra=None, fit=True, max_train=None):
    t = time.time()
    if fit:
        Xtr, ytr = subsample(tr.X, tr.y, max_train)
        model.fit(Xtr, ytr, va.X, va.y)
    fit_s = time.time() - t
    res = evaluate(model, te.X, te.y, model.name + tag, model.family)
    res.extra.update({"fit_seconds": round(fit_s, 1), **(extra or {})})
    save_result(res, folder / f"{slug(res.model)}.json")
    print(f"  {res.model:<45} F1={res.macro_f1:.4f} acc={res.accuracy:.4f} "
          f"FTR={res.ftr:.4f} lat={res.latency_ms_median:.3f}ms size={res.size_kb:.0f}KB")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="all", help="all | main | ablation")
    args = ap.parse_args()
    S = load_splits(PROCESSED / "hands.parquet")
    tr, va, te = S["train"], S["val"], S["test"]
    print({k: len(v) for k, v in S.items()})
    tuning = {}

    if args.only in ("all", "main"):
        print("== rules")
        rules = RuleModel()
        r = run(rules, tr, va, te, extra={"params": vars(rules)})
        np.save(PROBAS / "rules.npy", rules.predict_proba(te.X))

        grids = {
            "knn": [{"n_neighbors": k} for k in (3, 7, 15)],
            "logreg": [{"C": c} for c in (0.1, 1.0, 10.0)],
            "svm": [{"C": c} for c in (3.0, 10.0, 30.0)],
            "rf": [{"n_estimators": 300, "max_depth": d} for d in (12, 24, None)],
            "lgbm": [{"num_leaves": l} for l in (15, 31, 63)],
        }
        max_train = {"svm": 15000}
        for feats in ("raw", "full"):
            for kind, grid in grids.items():
                print(f"== {kind} [{feats}]")
                best, params, log = tune(lambda **p: SklearnModel(kind, feats, **p), grid, tr, va,
                                         max_train.get(kind))
                tuning[f"{kind}_{feats}"] = log
                # refit the selected configuration on the full train split
                m = SklearnModel(kind, feats, **params)
                res = run(m, tr, va, te, extra={"params": params, "train_size": min(len(tr), max_train.get(kind, 10**9))},
                          max_train=max_train.get(kind))
                np.save(PROBAS / f"{slug(res.model)}.npy", m.predict_proba(te.X))
                m.save(MODELS / "landmark" / f"{slug(res.model)}.pkl")

        for feats in ("raw", "full"):
            print(f"== mlp [{feats}]")
            best, params, log = tune(lambda **p: MLPModel(features=feats, **p),
                                     [{"hidden": (128, 64)}, {"hidden": (256, 128)}, {"hidden": (256, 256, 128)}],
                                     tr, va)
            tuning[f"mlp_{feats}"] = log
            res = run(best, tr, va, te, fit=False, extra={"params": {k: list(v) if isinstance(v, tuple) else v for k, v in params.items()},
                                                          "history": best.history})
            np.save(PROBAS / f"{slug(res.model)}.npy", best.predict_proba(te.X))
            best.save(MODELS / "landmark" / f"{slug(res.model)}.pkl")
        (REPORTS / "results" / "tuning.json").write_text(json.dumps(tuning, indent=2, default=str))

    if args.only in ("all", "ablation"):
        print("== ablation: aspect-ratio correction / chirality canonicalisation")
        for aspect, chir, tag in ((False, True, "no aspect fix"), (True, False, "no chirality canon"),
                                  (False, False, "no aspect fix, no chirality")):
            S2 = load_splits(PROCESSED / "hands.parquet", aspect_correct=aspect, canonical_chirality=chir)
            for m in (SklearnModel("lgbm", "full", num_leaves=63), MLPModel(hidden=(256, 128))):
                run(m, S2["train"], S2["val"], S2["test"], tag=f" | {tag}", folder=ABL,
                    extra={"aspect_correct": aspect, "canonical_chirality": chir})
        print("== ablation: augmentation")
        run(MLPModel(hidden=(256, 128), augment=False), tr, va, te, folder=ABL)
        print("== ablation: learning curve")
        for frac in (0.01, 0.03, 0.1, 0.3, 1.0):
            n = int(len(tr) * frac)
            for m in (SklearnModel("lgbm", "full", num_leaves=63), MLPModel(hidden=(256, 128)),
                      SklearnModel("knn", "full", n_neighbors=7)):
                run(m, tr, va, te, tag=f" | n={n}", folder=ABL / "learning_curve",
                    extra={"train_size": n, "frac": frac}, max_train=n)


if __name__ == "__main__":
    main()
