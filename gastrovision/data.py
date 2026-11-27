"""Dataset download, auditing (counts, duplicates), leakage-safe splitting and caching."""
from __future__ import annotations

import hashlib
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from .config import (
    CACHE_DIR,
    CLASS_TO_IDX,
    CLASSES,
    DATASET_DIR,
    IMAGE_SIZE,
    RAW_DIR,
    SEED,
    SPLIT_DIR,
    SPLIT_RATIOS,
)
from .preprocessing import load_rgb, prepare

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


# --------------------------------------------------------------------------- #
# Extraction
# --------------------------------------------------------------------------- #
def extract_dataset(zip_path: Path = RAW_DIR / "kvasir-dataset-v2.zip", dest: Path = RAW_DIR) -> Path:
    """Extract the official zip once (originals are never modified afterwards)."""
    if DATASET_DIR.exists() and any(DATASET_DIR.iterdir()):
        return DATASET_DIR
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            target = (dest / member).resolve()
            if not str(target).startswith(str(dest.resolve())):
                raise ValueError(f"Unsafe path in archive: {member}")
        zf.extractall(dest)
    return DATASET_DIR


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #
def _center_crop(img: Image.Image, frac: float = 0.6) -> Image.Image:
    w, h = img.size
    cw, ch = int(w * frac), int(h * frac)
    left, top = (w - cw) // 2, (h - ch) // 2
    return img.crop((left, top, left + cw, top + ch))


def _describe(path: Path) -> dict:
    raw = path.read_bytes()
    img = load_rgb(path)
    return {
        "width": img.width,
        "height": img.height,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        # 64-bit perceptual hashes: whole frame and central 60 % (ignores the
        # black border / scope-position overlay common to many Kvasir frames).
        "phash_full": str(imagehash.phash(img)),
        "phash_center": str(imagehash.phash(_center_crop(img))),
    }


def build_manifest(dataset_dir: Path = DATASET_DIR, workers: int = 8) -> pd.DataFrame:
    rows = []
    for cls in CLASSES:
        folder = dataset_dir / cls
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing class folder: {folder}")
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in IMAGE_EXTS:
                rows.append({"relpath": str(p.relative_to(dataset_dir)), "label": cls, "label_idx": CLASS_TO_IDX[cls]})
    df = pd.DataFrame(rows)
    paths = [dataset_dir / r for r in df["relpath"]]
    with ThreadPoolExecutor(workers) as ex:
        info = list(ex.map(_describe, paths))
    df = pd.concat([df, pd.DataFrame(info)], axis=1)
    df.insert(0, "image_id", np.arange(len(df)))
    return df


# --------------------------------------------------------------------------- #
# Duplicate detection
# --------------------------------------------------------------------------- #
def _hex_to_uint64(hexes: pd.Series) -> np.ndarray:
    return np.array([int(h, 16) for h in hexes], dtype=np.uint64)


def hamming_matrix(hexes: pd.Series) -> np.ndarray:
    """Full pairwise Hamming distance matrix (uint8) between 64-bit hashes."""
    h = _hex_to_uint64(hexes)
    out = np.empty((len(h), len(h)), dtype=np.uint8)
    for start in range(0, len(h), 1000):
        out[start:start + 1000] = np.bitwise_count(h[start:start + 1000, None] ^ h[None, :])
    return out


DUP_RULE = {"joint_max": 10, "frame_max": 6, "center_max": 16}


def find_near_duplicates(df: pd.DataFrame, joint_max: int = 10, frame_max: int = 6,
                         center_max: int = 16) -> pd.DataFrame:
    """Candidate duplicate pairs (deliberately conservative: over-grouping cannot leak).

    A pair is linked when
      (a) the files are byte-identical (SHA-256), or
      (b) whole-frame AND central-crop pHash are both <= joint_max bits apart, or
      (c) whole-frame pHash <= frame_max and central-crop pHash <= center_max
          (catches consecutive video frames with slight camera motion).
    """
    d_full = hamming_matrix(df["phash_full"])
    d_center = hamming_matrix(df["phash_center"])
    mask = ((d_full <= joint_max) & (d_center <= joint_max)) | ((d_full <= frame_max) & (d_center <= center_max))
    sha = df["sha256"].to_numpy()
    for members in df.groupby("sha256").indices.values():  # byte-identical files
        for a in members:
            mask[a, members] = True
    i, j = np.nonzero(np.triu(mask, k=1))
    pairs = pd.DataFrame({
        "id_a": df["image_id"].to_numpy()[i],
        "id_b": df["image_id"].to_numpy()[j],
        "label_a": df["label"].to_numpy()[i],
        "label_b": df["label"].to_numpy()[j],
        "dist_full": d_full[i, j],
        "dist_center": d_center[i, j],
        "exact": sha[i] == sha[j],
    })
    pairs["cross_class"] = pairs["label_a"] != pairs["label_b"]
    return pairs


def assign_groups(n: int, pairs: pd.DataFrame) -> np.ndarray:
    """Union-find: connected components of the duplicate graph -> group id per image."""
    parent = np.arange(n)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(pairs["id_a"], pairs["id_b"]):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(n)])


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def grouped_stratified_split(df: pd.DataFrame, seed: int = SEED, ratios=SPLIT_RATIOS) -> pd.Series:
    """Stratified train/val/test split at the level of duplicate groups, so that
    near-identical images can never end up on both sides of a split."""
    groups = df.groupby("dup_group")["label"].agg(lambda s: s.mode().iloc[0]).reset_index()
    _, r_val, r_test = ratios
    g_rest, g_test = train_test_split(groups, test_size=r_test, stratify=groups["label"], random_state=seed)
    g_train, g_val = train_test_split(
        g_rest, test_size=r_val / (1 - r_test), stratify=g_rest["label"], random_state=seed
    )
    lookup = {**{g: "train" for g in g_train["dup_group"]},
              **{g: "val" for g in g_val["dup_group"]},
              **{g: "test" for g in g_test["dup_group"]}}
    return df["dup_group"].map(lookup)


def save_split_files(df: pd.DataFrame, out_dir: Path = SPLIT_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        df.loc[df["split"] == split, ["image_id", "relpath", "label", "label_idx"]].to_csv(
            out_dir / f"{split}.csv", index=False
        )


# --------------------------------------------------------------------------- #
# Cache of resized images (identical preprocessing to the web app)
# --------------------------------------------------------------------------- #
def build_image_cache(df: pd.DataFrame, dataset_dir: Path = DATASET_DIR, size: int = IMAGE_SIZE,
                      workers: int = 8) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"images_{size}.npy"
    if path.exists():
        arr = np.load(path, mmap_mode="r")
        if arr.shape == (len(df), size, size, 3):
            return path
    arr = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(len(df), size, size, 3))

    def work(i_rel):
        i, rel = i_rel
        arr[i] = prepare(dataset_dir / rel, size)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, enumerate(df["relpath"])))
    arr.flush()
    del arr
    return path


def load_image_cache(size: int = IMAGE_SIZE) -> np.ndarray:
    return np.load(CACHE_DIR / f"images_{size}.npy", mmap_mode="r")
