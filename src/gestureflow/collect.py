"""Record your own landmark samples from the webcam.

    python -m gestureflow.collect --session office_daylight

Keys:  1 one(Next)  2 peace(Previous)  3 ok(Start)  4 rock(End)  5 other
       SPACE start/stop recording the selected class,  Q quit and save.
For "other" just talk, wave, scratch your head, show random poses.
Samples are saved to <data_dir>/own/<session>.csv (pixel landmarks, one row per frame).
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime

import cv2
import numpy as np
import pandas as pd

from .config import CLASSES, load_config
from .landmarks import HandLandmarkDetector, draw_hand
from .pipeline import LANDMARKER


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default=datetime.now().strftime("session_%Y%m%d_%H%M"))
    ap.add_argument("--every", type=int, default=2, help="keep every N-th frame (less redundancy)")
    args = ap.parse_args(argv)
    cfg = load_config()
    out = cfg.data_dir / "own" / f"{args.session}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(cfg.camera.get("index", 0), cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.camera.get("width", 1280))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.camera.get("height", 720))
    det = HandLandmarkDetector(LANDMARKER, num_hands=1, video=True)
    cls, rec, rows, frame_i = 0, False, [], 0
    t0 = time.perf_counter()
    counts = {c: 0 for c in CLASSES}
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        hands = det.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), int((time.perf_counter() - t0) * 1000))
        frame_i += 1
        if hands:
            draw_hand(frame, hands[0].pixels, (0, 0, 255) if rec else (0, 255, 0))
            if rec and frame_i % args.every == 0:
                rows.append({"session": args.session, "t": time.time(), "label": CLASSES[cls],
                             "img_w": w, "img_h": h, **{f"p{i}": v for i, v in enumerate(hands[0].pixels.reshape(-1))}})
                counts[CLASSES[cls]] += 1
        cv2.rectangle(frame, (0, 0), (w, 60), (30, 30, 30), -1)
        cv2.putText(frame, f"[{cls + 1}] {CLASSES[cls]}  {'REC' if rec else 'paused'}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255) if rec else (255, 255, 255), 2)
        cv2.putText(frame, "  ".join(f"{c}:{n}" for c, n in counts.items()), (430, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.imshow("GestureFlow - collect", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord(" "):
            rec = not rec
        if ord("1") <= k <= ord("5"):
            cls, rec = k - ord("1"), False
    cap.release(); cv2.destroyAllWindows(); det.close()
    if rows:
        df = pd.DataFrame(rows)
        if out.exists():
            df = pd.concat([pd.read_csv(out), df], ignore_index=True)
        df.to_csv(out, index=False)
        print(f"saved {len(rows)} samples -> {out}\n{df.label.value_counts().to_string()}")


def load_own(folder) -> pd.DataFrame:
    """All recorded sessions as one frame with a 'pixels' (N, 21, 2) column."""
    files = sorted(folder.glob("*.csv"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["pixels"] = list(df[[f"p{i}" for i in range(42)]].to_numpy(np.float32).reshape(-1, 21, 2))
    return df


if __name__ == "__main__":
    main()
