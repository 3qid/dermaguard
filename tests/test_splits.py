from pathlib import Path

import pandas as pd
import pytest
import yaml

from dermaguard.config import resolve_path
from dermaguard.splitting import create_splits, validate_labels

ROOT = Path(__file__).resolve().parents[1]
DATASET_PRESENT = (ROOT / "data" / "raw" / "HAM10000_metadata.csv").is_file()
requires_dataset = pytest.mark.skipif(not DATASET_PRESENT, reason="dataset not present")


def load_metadata(config):
    return pd.read_csv(resolve_path(config, "raw_metadata"), dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def assigned(config):
    return create_splits(load_metadata(config), config)


def test_split_manifests_cover_all_images(config):
    splits_dir = resolve_path(config, "splits")
    parts = [
        pd.read_csv(splits_dir / f"{name}.csv", dtype={"image_id": str, "lesion_id": str})
        for name in ("train", "validation", "test")
    ]
    combined = pd.concat(parts, ignore_index=True)
    assert len(combined) == config["inspection"]["expected_images"]
    assert combined["image_id"].is_unique
    assert set(combined["split"]) == {"train", "validation", "test"}
    all_splits = pd.read_csv(splits_dir / "all_splits.csv", dtype={"image_id": str})
    assert set(all_splits["image_id"]) == set(combined["image_id"])


def test_no_lesion_appears_in_multiple_splits(config):
    splits_dir = resolve_path(config, "splits")
    parts = [
        pd.read_csv(splits_dir / f"{name}.csv", dtype={"image_id": str, "lesion_id": str})
        for name in ("train", "validation", "test")
    ]
    assignments = pd.concat(parts, ignore_index=True).groupby("lesion_id")["split"].nunique()
    assert (assignments == 1).all()


@requires_dataset
def test_split_proportions_are_near_target(config, assigned):
    counts = assigned["split"].value_counts(normalize=True)
    assert abs(counts["train"] - config["split"]["train_ratio"]) <= 0.03
    assert abs(counts["validation"] - config["split"]["validation_ratio"]) <= 0.03
    assert abs(counts["test"] - config["split"]["test_ratio"]) <= 0.03


@requires_dataset
def test_every_class_is_present_in_every_split(config, assigned):
    table = pd.crosstab(assigned["label"], assigned["split"])
    for split_name in ("train", "validation", "test"):
        assert set(table.index[table[split_name] > 0]) == set(config["project"]["class_order"])


@requires_dataset
def test_split_is_reproducible_with_same_seed(config, assigned):
    metadata = load_metadata(config)
    first = create_splits(metadata, config)
    second = create_splits(metadata, config)
    assert first[["image_id", "split"]].equals(second[["image_id", "split"]])
    assert first[["image_id", "split"]].equals(assigned[["image_id", "split"]])


@requires_dataset
def test_different_seed_changes_assignments(config):
    metadata = load_metadata(config)
    base = create_splits(metadata, config)
    changed = create_splits(metadata, config, seed=int(config["project"]["seed"]) + 1)
    assert not base[["image_id", "split"]].equals(changed[["image_id", "split"]])


def test_saved_seed_and_config_match(config):
    splits_dir = resolve_path(config, "splits")
    saved_seed = (splits_dir / "seed.txt").read_text(encoding="utf-8").strip()
    assert saved_seed == str(config["project"]["seed"])
    with (splits_dir / "split_config.yaml").open("r", encoding="utf-8") as handle:
        saved = yaml.safe_load(handle)
    assert saved["seed"] == config["project"]["seed"]
    assert saved["grouping_column"] == "lesion_id"
    assert saved["inner_folds"] == config["split"]["inner_folds"]
    assert saved["augmentation_applied"] is False


@pytest.mark.parametrize(
    "case, message",
    [
        ("duplicate_image_id", "Duplicate image_id"),
        ("missing_lesion_id", "Missing lesion_id"),
        ("unmapped_dx", "Unmapped dx values"),
        ("conflicting_labels", "conflicting labels"),
    ],
)
def test_validate_labels_rejects_invalid_metadata(config, case, message):
    frame = pd.DataFrame({
        "image_id": ["A", "B"],
        "lesion_id": ["L1", "L2"],
        "dx": ["mel", "nv"],
    })
    if case == "duplicate_image_id":
        frame.loc[1, "image_id"] = "A"
    elif case == "missing_lesion_id":
        frame.loc[1, "lesion_id"] = ""
    elif case == "unmapped_dx":
        frame.loc[1, "dx"] = "unknown"
    elif case == "conflicting_labels":
        frame.loc[1, "lesion_id"] = "L1"

    with pytest.raises(ValueError, match=message):
        validate_labels(frame, config)
