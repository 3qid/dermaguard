import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def validate_labels(frame, config):
    mapping = config["project"]["label_map"]
    expected = set(mapping.values())
    if frame["image_id"].duplicated().any():
        raise ValueError("Duplicate image_id values in metadata")
    if frame["lesion_id"].isna().any() or (frame["lesion_id"] == "").any():
        raise ValueError("Missing lesion_id values in metadata")
    frame = frame.copy()
    frame["label"] = frame["dx"].map(mapping)
    if frame["label"].isna().any():
        bad = sorted(frame.loc[frame["label"].isna(), "dx"].unique())
        raise ValueError(f"Unmapped dx values: {bad}")
    if not set(frame["label"]).issubset(expected):
        raise ValueError("Unexpected label values after mapping")
    conflicts = frame.groupby("lesion_id")["label"].nunique()
    if (conflicts > 1).any():
        raise ValueError(f"Lesion IDs with conflicting labels: {conflicts[conflicts > 1].index.tolist()}")
    return frame


def create_splits(metadata, config, seed=None):
    frame = validate_labels(metadata, config)
    split_config = config["split"]
    seed = config["project"]["seed"] if seed is None else seed
    groups = frame[["lesion_id", "label"]].drop_duplicates().sort_values("lesion_id").reset_index(drop=True)
    features = np.zeros((len(groups), 1))

    outer = StratifiedGroupKFold(
        n_splits=int(split_config["outer_folds"]), shuffle=True, random_state=seed
    )
    outer_fold = np.empty(len(groups), dtype=int)
    for fold, (_, held_out) in enumerate(outer.split(features, groups["label"], groups["lesion_id"])):
        outer_fold[held_out] = fold
    test_lesions = set(groups.loc[outer_fold == int(split_config["test_split_index"]), "lesion_id"])

    remainder = groups.loc[outer_fold != int(split_config["test_split_index"])].reset_index(drop=True)
    inner_features = np.zeros((len(remainder), 1))
    inner = StratifiedGroupKFold(
        n_splits=int(split_config["inner_folds"]), shuffle=True, random_state=seed
    )
    inner_fold = np.empty(len(remainder), dtype=int)
    for fold, (_, held_out) in enumerate(inner.split(inner_features, remainder["label"], remainder["lesion_id"])):
        inner_fold[held_out] = fold
    validation_lesions = set(
        remainder.loc[inner_fold == int(split_config["validation_split_index"]), "lesion_id"]
    )

    frame["split"] = np.select(
        [frame["lesion_id"].isin(test_lesions), frame["lesion_id"].isin(validation_lesions)],
        ["test", "validation"],
        default="train",
    )
    check_split_integrity(frame)
    return frame


def check_split_integrity(frame):
    assignments = frame.groupby("lesion_id")["split"].nunique()
    if (assignments > 1).any():
        bad = assignments[assignments > 1].index.tolist()
        raise ValueError(f"Lesion IDs present in more than one split: {bad[:10]}")
    missing = frame["split"].isna().any()
    if missing:
        raise ValueError("Some images were not assigned to a split")
    allowed = {"train", "validation", "test"}
    if not set(frame["split"]).issubset(allowed):
        raise ValueError(f"Unexpected split names: {set(frame['split']) - allowed}")
    return True
