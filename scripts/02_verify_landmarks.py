"""Step 2 - verify the coordinate convention of HaGRID landmarks.

Runs our own MediaPipe HandLandmarker on a random sample of original HaGRID
images and compares its output to the annotated landmarks, for two image
decodings (raw pixels vs EXIF-rotated). Confirms that annotations are in
MediaPipe's [0,1]-by-width/height convention and tells us which image size
to use for aspect correction.
"""
from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from _common import MODELS, PROCESSED, REPORTS
from gestureflow.data.hagrid import RemoteImageArchive
from gestureflow.landmarks import HandLandmarkDetector


def main(n: int = 60, seed: int = 0):
    df = pd.read_parquet(PROCESSED / "hands.parquet")
    print("EXIF orientation counts:", df.exif_orient.value_counts().to_dict())
    # oversample rotated EXIF images so both cases are tested
    rot = df[df.exif_orient.isin([5, 6, 7, 8])]
    pick = pd.concat([df.sample(n, random_state=seed),
                      rot.sample(min(len(rot), n // 3), random_state=seed)])
    arch = RemoteImageArchive()
    det = HandLandmarkDetector(MODELS / "hand_landmarker.task", num_hands=2, video=False)
    rows = []
    for r in pick.itertuples():
        data = arch.fetch(r.gesture_file, r.image_id)
        if data is None:
            continue
        raw = Image.open(io.BytesIO(data)).convert("RGB")
        for mode, im in (("raw", raw), ("exif", ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB"))):
            hands = det.detect(np.asarray(im))
            ann = np.asarray(r.lm01).reshape(21, 2)
            if not hands:
                rows.append({"mode": mode, "exif": r.exif_orient, "err": np.nan}); continue
            err = min(np.abs(h.points01 - ann).mean() for h in hands)
            rows.append({"mode": mode, "exif": r.exif_orient, "err": err})
    res = pd.DataFrame(rows)
    res["rotated_exif"] = res.exif.isin([5, 6, 7, 8])
    summ = res.groupby(["rotated_exif", "mode"]).err.agg(
        median="median", match_rate=lambda e: float((e < 0.02).mean()), n="size")
    print(summ)
    out = {f"{k[0]}|{k[1]}": v for k, v in summ.to_dict("index").items()}
    (REPORTS / "landmark_verification.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
