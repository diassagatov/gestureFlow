"""Step 1 - build the landmark dataset from HaGRIDv2 annotations.

Outputs (in <data_dir>/processed):
  hands_all_stats.csv   counts of every hand with landmarks per split/gesture
  hands.parquet         sampled hands + true image size, ready for training
"""
from __future__ import annotations

import argparse
import json
import subprocess

import numpy as np
import pandas as pd

from _common import DATA, PROCESSED, REPORTS
from gestureflow.data.hagrid import (ANNOTATIONS_URL, SamplingPlan, fetch_image_sizes,
                                     parse_hands, sample_hands)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    zip_path = DATA / "annotations.zip"
    if not zip_path.exists():
        print(f"Downloading HaGRIDv2 annotations (~690 MB) to {zip_path}")
        subprocess.run(["curl.exe", "-L", "-C", "-", "--retry", "5", "-o", str(zip_path),
                        ANNOTATIONS_URL], check=True)

    all_path = PROCESSED / "hands_all.parquet"
    if all_path.exists():
        df = pd.read_parquet(all_path)
        df["lm01"] = df["lm01"].apply(np.asarray)
        df["bbox"] = df["bbox"].apply(np.asarray)
    else:
        df = parse_hands(zip_path)
        df.to_parquet(all_path)
    print(f"hands with landmarks: {len(df):,}   images: {df.image_id.nunique():,}   "
          f"users: {df.user_id.nunique():,}")

    stats = df.groupby(["split", "hagrid_label"]).size().unstack(0).fillna(0).astype(int)
    stats.to_csv(REPORTS / "hagrid_hand_counts.csv")

    # HaGRID splits are meant to be subject-disjoint; verify instead of trusting it.
    users = {s: set(df.loc[df.split == s, "user_id"]) for s in ("train", "val", "test")}
    overlap = {f"{a}&{b}": len(users[a] & users[b])
               for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    print("user overlap between splits:", overlap)

    sampled = sample_hands(df, SamplingPlan.default())
    print("sampled hands:", len(sampled))

    sizes = fetch_image_sizes(sampled, workers=args.workers)
    sampled = sampled.merge(sizes, on=["gesture_file", "image_id"], how="left")
    ok = sampled.img_w.notna()
    print(f"image size resolved for {ok.mean():.1%} of sampled hands")
    sampled = sampled[ok].reset_index(drop=True)
    sampled.to_parquet(PROCESSED / "hands.parquet")

    summary = {
        "hands_with_landmarks": int(len(df)),
        "images": int(df.image_id.nunique()),
        "users": int(df.user_id.nunique()),
        "hagrid_gestures": int(df.hagrid_label.nunique()),
        "user_overlap": overlap,
        "sampled_hands": int(len(sampled)),
        "image_size_resolved": float(ok.mean()),
        "sampled_by_split_class": sampled.groupby(["split", "label"]).size().unstack(0).to_dict(),
    }
    (REPORTS / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
