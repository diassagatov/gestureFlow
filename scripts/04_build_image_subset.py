"""Step 4 - download a small image subset for the pixel-based experiments.

Only individual JPEGs are fetched from the 40 GB class archives (HTTP range
requests). For every sampled hand we store:
  * a square hand crop (bbox x1.4, 160 px) -> CNN and skin-colour baseline;
  * for test images: MediaPipe run by us on the full frame (resized to 720p)
    -> end-to-end benchmark where detection failures count as errors.
"""
from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from _common import DATA, MODELS, PROCESSED
from gestureflow.config import CLASSES, COMMAND_CLASSES
from gestureflow.data.hagrid import RemoteImageArchive
from gestureflow.landmarks import HandLandmarkDetector, normalize_landmarks

CROPS = DATA / "crops"
PER_CLASS = {"train": 400, "val": 100, "test": 300}
CROP_PX = 160


def pick(df: pd.DataFrame, seed: int = 1) -> pd.DataFrame:
    parts = []
    for split, n in PER_CLASS.items():
        s = df[(df.split == split) & (~df.two_handed)]
        for c in CLASSES:
            g = s[s.label == c]
            if c in COMMAND_CLASSES:
                parts.append(g.sample(n, random_state=seed))
            else:  # spread 'other' evenly over HaGRID gestures
                per = int(np.ceil(n / g.hagrid_label.nunique()))
                parts.append(g.groupby("hagrid_label", group_keys=False)
                             .apply(lambda x: x.sample(min(per, len(x)), random_state=seed))
                             .sample(n, random_state=seed))
    return pd.concat(parts, ignore_index=True)


def square_crop(im: Image.Image, bbox, scale: float = 1.4, out: int = CROP_PX) -> Image.Image:
    W, H = im.size
    x, y, w, h = bbox[0] * W, bbox[1] * H, bbox[2] * W, bbox[3] * H
    cx, cy, side = x + w / 2, y + h / 2, max(w, h) * scale
    box = (int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2))
    return im.crop(box).resize((out, out), Image.BILINEAR)


def main():
    df = pd.read_parquet(PROCESSED / "hands.parquet")
    sel = pick(df)
    print(sel.groupby(["split", "label"]).size().unstack(0))
    arch = RemoteImageArchive()
    for g in tqdm(sorted(sel.gesture_file.unique()), desc="zip index"):
        arch.index(g)
    det = HandLandmarkDetector(MODELS / "hand_landmarker.task", num_hands=2, video=False)

    rows = []
    with ThreadPoolExecutor(16) as ex:
        futs = {ex.submit(arch.fetch, r.gesture_file, r.image_id): r for r in sel.itertuples()}
        for fut in tqdm(futs, desc="images"):
            r = futs[fut]
            data = fut.result()
            if data is None:
                continue
            im = Image.open(io.BytesIO(data)).convert("RGB")
            out_dir = CROPS / r.split
            out_dir.mkdir(parents=True, exist_ok=True)
            crop_path = out_dir / f"{r.image_id}_{r.hand_idx}.jpg"
            square_crop(im, r.bbox).save(crop_path, quality=92)
            row = {"image_id": r.image_id, "hand_idx": r.hand_idx, "split": r.split, "label": r.label,
                   "hagrid_label": r.hagrid_label, "user_id": r.user_id, "crop": str(crop_path),
                   "img_w": im.size[0], "img_h": im.size[1]}
            if r.split == "test":
                # end-to-end: our MediaPipe on a 720p version of the full frame
                s = 1280 / max(im.size)
                small = im.resize((int(im.size[0] * s), int(im.size[1] * s)), Image.BILINEAR) if s < 1 else im
                hands = det.detect(np.asarray(small))
                bx, by, bw, bh = r.bbox
                center = np.array([bx + bw / 2, by + bh / 2])
                best = None
                for h in hands:  # match detection to the annotated hand by bbox centre
                    c = h.points01.mean(0)
                    inside = (bx - 0.25 * bw <= c[0] <= bx + 1.25 * bw) and (by - 0.25 * bh <= c[1] <= by + 1.25 * bh)
                    d = np.linalg.norm(c - center)
                    if inside and (best is None or d < best[0]):
                        best = (d, h)
                row["e2e_detected"] = best is not None
                row["e2e_x"] = normalize_landmarks(best[1].pixels) if best else np.zeros(42, np.float32)
            rows.append(row)
    det.close()
    out = pd.DataFrame(rows)
    out.to_parquet(PROCESSED / "images.parquet")
    print(out.groupby(["split", "label"]).size().unstack(0))
    t = out[out.split == "test"]
    print("MediaPipe detection rate on test frames:", t.e2e_detected.mean())


if __name__ == "__main__":
    main()
