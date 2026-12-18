"""Step 5 - pixel-based models vs landmark models on the same images.

On the image subset (train 2000 / val 500 / test 1500 hands, subject-disjoint):
  * Skin colour + contours (concept's non-AI baseline) on hand crops;
  * CNNs fine-tuned on hand crops: MobileNetV3-Small, ResNet-18, EfficientNet-B0;
  * landmark models trained on (a) the same 2000 hands (equal data) and
    (b) the full 42k landmark train split, scored on the same 1500 test hands;
  * end-to-end: our own MediaPipe run on the full 720p frame; a missed
    detection is scored as "other" (a command that never fires).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from PIL import Image

from _common import DATA, MODELS, PROCESSED, REPORTS
from gestureflow.config import CLASSES
from gestureflow.data.dataset import encode, features_from_frame
from gestureflow.evaluate import evaluate, measure_latency, save_result
from gestureflow.models.base import load_model, one_hot
from gestureflow.models.classic import SklearnModel
from gestureflow.models.cnn import CNNModel
from gestureflow.models.mlp import MLPModel
from gestureflow.models.skin import SkinContourModel

OUT = REPORTS / "results" / "image"
OUT.mkdir(parents=True, exist_ok=True)
PROBAS = DATA / "probas" / "image"
PROBAS.mkdir(parents=True, exist_ok=True)
OTHER = CLASSES.index("other")


def load_crops(paths):
    return np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths])


def save(res, slug):
    save_result(res, OUT / f"{slug}.json")
    print(f"  {res.model:<55} F1={res.macro_f1:.4f} acc={res.accuracy:.4f} FTR={res.ftr:.4f} "
          f"lat={res.latency_ms_median:.2f}ms size={res.size_kb:.0f}KB")


def main():
    img = pd.read_parquet(PROCESSED / "images.parquet")
    hands = pd.read_parquet(PROCESSED / "hands.parquet")[["image_id", "hand_idx", "split", "lm01", "img_w", "img_h"]]
    img = img.drop(columns=["img_w", "img_h"]).merge(hands, on=["image_id", "hand_idx", "split"], how="left")
    S = {s: img[img.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
    y = {s: encode(d.label) for s, d in S.items()}
    X_img = {s: load_crops(d.crop) for s, d in S.items()}
    X_lm = {s: features_from_frame(d) for s, d in S.items()}
    print({s: len(v) for s, v in y.items()})

    # --- non-AI baseline
    skin = SkinContourModel()
    save(evaluate(skin, X_img["test"], y["test"], skin.name, skin.family), "skin_contour")

    # --- CNNs
    for arch, epochs in (("mobilenet_v3_small", 10), ("resnet18", 8), ("efficientnet_b0", 8)):
        print(f"== {arch}")
        m = CNNModel(arch, size=128, epochs=epochs)
        t = time.time()
        m.fit(X_img["train"], y["train"], X_img["val"], y["val"])
        fit_s = time.time() - t
        proba = m.predict_proba(X_img["test"])
        np.save(PROBAS / f"{arch}.npy", proba)
        res = evaluate(m, X_img["test"], y["test"], m.name, m.family, proba=proba,
                       latency=measure_latency(m, X_img["test"], n_calls=100, warmup=10))
        res.extra.update({"fit_seconds": round(fit_s, 1), "history": m.history, "train_size": len(y["train"])})
        save(res, arch)
        m.save(MODELS / "image" / f"{arch}.pkl")

    # --- landmark models on the same test hands
    lm_files = [MODELS / "landmark" / f"{s}.pkl" for s in
                ("lightgbm_full", "svm_rbf_full", "logistic_regression_full", "k_nn_full")]
    lm_files += sorted((MODELS / "landmark").glob("mlp_*_full_aug.pkl"))
    for p in lm_files:
        if not p.exists():
            print("missing", p); continue
        slug = p.stem
        m = load_model(p)
        nice = m.name
        if hasattr(m, "single_thread"):
            m.single_thread()
        # (b) full train, annotated landmarks (= perfect hand detection)
        res = evaluate(m, X_lm["test"], y["test"], f"{nice} | 42k train", m.family)
        res.extra["setting"] = "annotated landmarks"
        save(res, f"{slug}_full_train")
        # end-to-end with our MediaPipe on the full frame
        t = S["test"]
        det = t.e2e_detected.to_numpy()
        Xe = np.stack(t.e2e_x.to_numpy()).astype(np.float32)
        proba = np.where(det[:, None], m.predict_proba(Xe), one_hot(np.full(len(t), OTHER)))
        np.save(PROBAS / f"{slug}_e2e.npy", proba)
        res = evaluate(m, Xe, y["test"], f"{nice} | end-to-end MediaPipe", m.family, proba=proba)
        res.extra.update({"setting": "end-to-end", "detection_rate": float(det.mean())})
        save(res, f"{slug}_e2e")

    # (a) equal data: same 2000 training hands as the CNNs
    for m in (SklearnModel("lgbm", "full", num_leaves=31), SklearnModel("svm", "full", C=10.0),
              MLPModel(hidden=(256, 128), epochs=150, patience=25)):
        m.fit(X_lm["train"], y["train"], X_lm["val"], y["val"])
        res = evaluate(m, X_lm["test"], y["test"], f"{m.name} | 2k train (equal data)", m.family)
        res.extra["setting"] = "equal data"
        save(res, f"{m.kind if hasattr(m, 'kind') else 'mlp'}_equal_data")

    # MediaPipe cost, so landmark latency can be reported end-to-end
    from gestureflow.landmarks import HandLandmarkDetector
    det = HandLandmarkDetector(MODELS / "hand_landmarker.task", num_hands=1, video=True)
    frame = np.zeros((720, 1280, 3), np.uint8)
    sample = Image.open(S["test"].crop.iloc[0]).convert("RGB").resize((400, 400))
    frame[160:560, 440:840] = np.asarray(sample)
    times = []
    for i in range(120):
        t0 = time.perf_counter(); det.detect(frame, timestamp_ms=i * 33); times.append((time.perf_counter() - t0) * 1000)
    det.close()
    pd.Series({"mediapipe_ms_median": float(np.median(times[20:])), "mediapipe_ms_p95": float(np.percentile(times[20:], 95))}) \
        .to_json(REPORTS / "results" / "mediapipe_latency.json")
    print("MediaPipe 720p latency ms:", np.median(times[20:]))


if __name__ == "__main__":
    main()
