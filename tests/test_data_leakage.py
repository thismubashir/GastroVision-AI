"""Dataset manifest and leakage-safe split."""
import numpy as np
import pandas as pd

from gastrovision import data
from gastrovision.config import CLASSES, SPLIT_DIR, SPLIT_RATIOS


def test_full_dataset_in_manifest(manifest):
    assert len(manifest) == 8000
    assert manifest["image_id"].is_unique and manifest["relpath"].is_unique
    counts = manifest["label"].value_counts()
    assert sorted(counts.index) == sorted(CLASSES)
    assert (counts == 1000).all()


def test_every_image_has_exactly_one_split(manifest):
    assert set(manifest["split"]) == {"train", "val", "test"}
    sizes = manifest["split"].value_counts()
    assert sizes.sum() == 8000


def test_no_duplicate_group_crosses_splits(manifest):
    assert (manifest.groupby("dup_group")["split"].nunique() == 1).all()


def test_no_identical_file_crosses_splits(manifest):
    assert (manifest.groupby("sha256")["split"].nunique() == 1).all()


def test_no_perceptual_near_duplicate_crosses_splits(manifest):
    pairs = data.find_near_duplicates(manifest, **data.DUP_RULE)
    split = manifest.set_index("image_id")["split"]
    assert (split.loc[pairs["id_a"]].to_numpy() == split.loc[pairs["id_b"]].to_numpy()).all()


def test_duplicate_groups_reproducible_from_hashes(manifest):
    pairs = data.find_near_duplicates(manifest, **data.DUP_RULE)
    groups = data.assign_groups(len(manifest), pairs)
    # same partition (group ids are canonical: smallest member index)
    assert (groups == manifest["dup_group"].to_numpy()).all()


def test_split_is_reproducible(manifest):
    again = data.grouped_stratified_split(manifest)
    assert (again.to_numpy() == manifest["split"].to_numpy()).all()


def test_split_is_stratified(manifest):
    share = pd.crosstab(manifest["label"], manifest["split"], normalize="index")
    for split, ratio in zip(("train", "val", "test"), SPLIT_RATIOS):
        assert np.allclose(share[split], ratio, atol=0.02), split


def test_split_files_match_manifest(manifest):
    ids = {}
    for split in ("train", "val", "test"):
        f = pd.read_csv(SPLIT_DIR / f"{split}.csv")
        expected = manifest.loc[manifest["split"] == split, "image_id"]
        assert sorted(f["image_id"]) == sorted(expected)
        ids[split] = set(f["image_id"])
    assert not (ids["train"] & ids["val"] or ids["train"] & ids["test"] or ids["val"] & ids["test"])


def test_label_conflicts_flagged_and_kept(manifest):
    conflicts = manifest[manifest["label_conflict"]]
    assert len(conflicts) == 2
    assert conflicts["sha256"].nunique() == 1 and conflicts["label"].nunique() == 2
    assert conflicts["split"].nunique() == 1
