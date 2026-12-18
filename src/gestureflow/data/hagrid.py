"""HaGRIDv2 annotation parsing, class mapping, sampling and remote image access."""
from __future__ import annotations

import io
import json
import struct
import threading
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

from ..config import COMMAND_CLASSES, OTHER
from .remote_zip import HttpRangeFile

ANNOTATIONS_URL = ("https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/"
                   "hagrid_v2/annotations_with_landmarks/annotations.zip")
V1_URL = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid/hagrid_dataset_new_554800/hagrid_dataset/"
V2_URL = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/hagrid_v2_zip/"
V1_GESTURES = {"call", "dislike", "fist", "four", "like", "mute", "ok", "palm", "peace_inverted",
               "peace", "stop_inverted", "stop", "three", "three2", "two_up_inverted", "two_up"}

SPLITS = ("train", "val", "test")


def image_zip_url(gesture_file: str) -> str:
    return (V1_URL if gesture_file in V1_GESTURES else V2_URL) + f"{gesture_file}.zip"


def map_label(hagrid_label: str) -> str:
    """HaGRID gesture -> GestureFlow class. Everything that is not a command is ``other``."""
    return hagrid_label if hagrid_label in COMMAND_CLASSES else OTHER


# ------------------------------------------------------------------ parsing
def iter_annotation_files(zip_path: Path):
    """Yield (split, gesture_file, records) for every class JSON in the archive."""
    with zipfile.ZipFile(zip_path) as z:
        for name in sorted(z.namelist()):
            parts = name.split("/")
            if (len(parts) != 3 or parts[1] not in SPLITS or not parts[2].endswith(".json")
                    or "checkpoint" in name):
                continue
            yield parts[1], parts[2][:-5], json.loads(z.read(name))


def parse_hands(zip_path: Path) -> pd.DataFrame:
    """Flatten the annotations into one row per hand that has 21 landmarks."""
    rows = []
    for split, gfile, records in tqdm(list(iter_annotation_files(zip_path)), desc="parse"):
        for image_id, r in records.items():
            lms = r.get("hand_landmarks") or []
            for i, label in enumerate(r["labels"]):
                if i >= len(lms) or len(lms[i]) != 21:
                    continue
                pts = np.asarray(lms[i], dtype=np.float32)
                if pts.shape != (21, 2) or not np.isfinite(pts).all():
                    continue
                rows.append({
                    "image_id": image_id,
                    "hand_idx": i,
                    "split": split,
                    "gesture_file": gfile,
                    "hagrid_label": label,
                    "label": map_label(label),
                    "user_id": r["user_id"],
                    "bbox": np.asarray(r["bboxes"][i], dtype=np.float32),
                    "lm01": pts.reshape(-1),
                    "two_handed": r.get("united_label") is not None,
                })
    return pd.DataFrame(rows)


@dataclass
class SamplingPlan:
    """Per split: max hands per command class and per individual 'other' gesture."""
    command_cap: dict
    other_cap: dict
    seed: int = 42

    @classmethod
    def default(cls) -> "SamplingPlan":
        return cls(command_cap={"train": 7000, "val": 1000, "test": 2500},
                   other_cap={"train": 450, "val": 70, "test": 170})


def sample_hands(df: pd.DataFrame, plan: SamplingPlan) -> pd.DataFrame:
    """Down-sample to a balanced, CPU-friendly subset.

    ``other`` is built from *every* non-command HaGRID gesture (plus
    ``no_gesture`` hands) with an equal cap per gesture, so the negative class
    covers the whole space of hand poses a speaker might make.
    """
    rng = np.random.default_rng(plan.seed)
    parts = []
    for split in SPLITS:
        s = df[df.split == split]
        for g, grp in s.groupby("hagrid_label"):
            cap = plan.command_cap[split] if g in COMMAND_CLASSES else plan.other_cap[split]
            if g == "no_gesture":
                cap *= 3  # natural "hand in view, no gesture" is the most common negative
            idx = rng.permutation(len(grp))[:cap]
            parts.append(grp.iloc[idx])
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------ remote images
class RemoteImageArchive:
    """Fetch single JPEGs (or just their headers) from the HaGRID class zips."""

    def __init__(self):
        self._lock = threading.Lock()
        self._index: dict[str, dict[str, zipfile.ZipInfo]] = {}
        self._local = threading.local()

    def _session(self) -> requests.Session:
        if not hasattr(self._local, "s"):
            s = requests.Session()
            s.mount("https://", requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=4))
            self._local.s = s
        return self._local.s

    def index(self, gesture_file: str) -> dict[str, zipfile.ZipInfo]:
        with self._lock:
            if gesture_file not in self._index:
                f = HttpRangeFile(image_zip_url(gesture_file))
                z = zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 20))
                self._index[gesture_file] = {
                    Path(i.filename).stem: i for i in z.infolist() if i.filename.endswith(".jpg")}
            return self._index[gesture_file]

    def fetch(self, gesture_file: str, image_id: str, max_bytes: int | None = None) -> bytes | None:
        info = self.index(gesture_file).get(image_id)
        if info is None:
            return None
        url = image_zip_url(gesture_file)
        # local header = 30 bytes + name + extra; read a little extra and parse it.
        want = (max_bytes or info.compress_size) + 30 + 512
        start = info.header_offset
        end = start + want - 1
        for attempt in range(4):
            try:
                r = self._session().get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=60)
                r.raise_for_status()
                buf = r.content
                break
            except requests.RequestException:
                if attempt == 3:
                    return None
        sig, *_rest = struct.unpack("<4s26s", buf[:30])
        if sig != b"PK\x03\x04":
            return None
        name_len, extra_len = struct.unpack("<HH", buf[26:30])
        data = buf[30 + name_len + extra_len:]
        if info.compress_type == zipfile.ZIP_STORED:
            return data[: (max_bytes or info.compress_size)]
        d = zlib.decompressobj(-15)
        return d.decompress(data, max_bytes or 0)


def jpeg_size(header: bytes) -> tuple[int, int, int] | None:
    """Return (width, height, exif_orientation) from the start of a JPEG file, or None."""
    from PIL import Image

    try:
        im = Image.open(io.BytesIO(header))
        try:
            orient = int(im.getexif().get(274, 1))
        except Exception:
            orient = 1
        return im.size[0], im.size[1], orient
    except Exception:
        return None


def fetch_image_sizes(df: pd.DataFrame, workers: int = 32) -> pd.DataFrame:
    """Read only the JPEG header of every unique image to learn its pixel size."""
    archive = RemoteImageArchive()
    keys = df[["gesture_file", "image_id"]].drop_duplicates().itertuples(index=False)
    keys = list(keys)
    for g in tqdm(sorted({k.gesture_file for k in keys}), desc="zip index"):
        archive.index(g)

    def job(k):
        size = None
        for nbytes in (65536, 262144):  # big EXIF blocks need the larger read
            head = archive.fetch(k.gesture_file, k.image_id, max_bytes=nbytes)
            if head is None:
                break
            size = jpeg_size(head)
            if size:
                break
        return k.gesture_file, k.image_id, size

    out = []
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(job, k) for k in keys]
        for f in tqdm(as_completed(futs), total=len(futs), desc="jpeg headers"):
            g, i, size = f.result()
            out.append({"gesture_file": g, "image_id": i,
                        "img_w": size[0] if size else np.nan, "img_h": size[1] if size else np.nan,
                        "exif_orient": size[2] if size else np.nan})
    return pd.DataFrame(out)
