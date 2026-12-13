import hashlib
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from dermaguard.config import resolve_path

ROOT = Path(__file__).resolve().parents[1]
DATASET_PRESENT = all(
    [
        (ROOT / "data" / "raw" / "HAM10000_metadata.csv").is_file(),
        (ROOT / "data" / "raw" / "image_manifest.csv").is_file(),
        (ROOT / "data" / "raw" / "images").is_dir(),
    ]
)
pytestmark = pytest.mark.skipif(not DATASET_PRESENT, reason="dataset not present")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_metadata(config):
    return pd.read_csv(
        resolve_path(config, "raw_metadata"), dtype=str, keep_default_na=False
    )


def load_manifest(config):
    return pd.read_csv(
        resolve_path(config, "raw_images").parent / "image_manifest.csv",
        dtype={"image_id": str, "sha256": str},
    )


def test_metadata_row_count_and_unique_ids(config):
    metadata = load_metadata(config)
    assert len(metadata) == config["inspection"]["expected_images"]
    assert metadata["image_id"].is_unique
    assert metadata["lesion_id"].notna().all()


def test_label_mapping_is_complete(config):
    metadata = load_metadata(config)
    mapping = config["project"]["label_map"]
    labels = metadata["dx"].map(mapping)
    assert labels.notna().all(), sorted(metadata.loc[labels.isna(), "dx"].unique())
    assert set(labels) == set(mapping.values())
    lesion_labels = metadata.assign(label=labels).groupby("lesion_id")["label"].nunique()
    assert (lesion_labels == 1).all()


def test_manifest_matches_metadata(config):
    metadata = load_metadata(config)
    manifest = load_manifest(config)
    assert set(manifest["image_id"]) == set(metadata["image_id"])
    assert len(manifest) == config["inspection"]["expected_images"]
    assert manifest["filename"].is_unique
    assert set(manifest["label"]) == set(config["project"]["label_map"].values())
    duplicates = manifest[manifest["sha256"].duplicated(keep=False)]
    for _, group in duplicates.groupby("sha256"):
        assert group["lesion_id"].nunique() == 1
        assert group["label"].nunique() == 1


def test_extracted_images_are_readable_and_match_hashes(config):
    manifest = load_manifest(config)
    image_dir = resolve_path(config, "raw_images")
    expected_size = tuple(config["inspection"]["expected_size"])
    on_disk = {path.name for path in image_dir.glob("*.jpg")}
    assert on_disk == set(manifest["filename"])
    for row in manifest.itertuples(index=False):
        path = image_dir / row.filename
        assert path.exists(), path
        assert sha256_file(path) == row.sha256, path
        with Image.open(path) as image:
            assert image.size == expected_size, path
            image.verify()
