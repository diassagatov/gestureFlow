"""Step 6 - choose the model for the app from the landmark results.

Selection rule (decided before looking at test numbers):
  1. real-time budget: p95 latency <= 5 ms and size <= 10 MB
     (MediaPipe already takes ~15-30 ms per frame; the classifier must be negligible);
  2. among those: maximise macro-F1 minus false-trigger rate
     (a wrong slide change is the error a presenter notices).
"""
from __future__ import annotations

import json

from _common import MODELS, REPORTS
from gestureflow.evaluate import load_results


def slug(name: str) -> str:
    import re
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def main():
    res = [r for r in load_results(REPORTS / "results" / "landmark") if r["family"] != "rules"]
    ok = [r for r in res if r["latency_ms_p95"] <= 5 and r["size_kb"] <= 10 * 1024]
    best = max(ok, key=lambda r: r["macro_f1"] - r["ftr"])
    src = MODELS / "landmark" / f"{slug(best['model'])}.pkl"
    dst = MODELS / "best"
    dst.mkdir(parents=True, exist_ok=True)
    # portable format: the app on another PC must not depend on matching sklearn/LightGBM versions
    from gestureflow.models.base import load_model
    from gestureflow.models.portable import export_portable
    for old in ("model.pkl", "model.txt", "model.npz"):
        (dst / old).unlink(missing_ok=True)
    portable = export_portable(load_model(src), dst)
    meta = {k: best[k] for k in ("model", "family", "macro_f1", "accuracy", "ftr", "latency_ms_median",
                                 "latency_ms_p95", "size_kb")}
    meta.update(portable)
    meta["selection_rule"] = "p95 latency <= 5 ms, size <= 10 MB, max(macro_F1 - FTR)"
    meta["candidates"] = sorted(((r["model"], round(r["macro_f1"] - r["ftr"], 4)) for r in ok),
                                key=lambda t: -t[1])
    (dst / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k != "candidates"}, indent=2))


if __name__ == "__main__":
    main()
