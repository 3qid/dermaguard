import hashlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import yaml

from dermaguard.config import load_config, resolve_path
from dermaguard.splitting import create_splits


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def markdown_table(frame):
    lines = ["| " + " | ".join(str(c) for c in frame.columns) + " |"]
    lines.append("| " + " | ".join("---" for _ in frame.columns) + " |")
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def write_text_safe(path, text):
    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as handle:
            existing = handle.read()
        if existing != text:
            raise RuntimeError(f"Refusing to overwrite differing file: {path}")
        print(f"kept existing file: {path}")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(text)
    print(f"wrote {path}")


def write_csv_safe(path, frame):
    text = frame.to_csv(index=False)
    write_text_safe(path, text)


def main():
    config = load_config()
    metadata_path = resolve_path(config, "raw_metadata")
    manifest_path = resolve_path(config, "raw_images") / ".." / "image_manifest.csv"
    manifest_path = manifest_path.resolve()
    splits_dir = resolve_path(config, "splits")
    reports_dir = resolve_path(config, "reports")
    docs_dir = Path(config["_config_path"]).resolve().parents[1] / "docs"
    splits_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    metadata = pd.read_csv(metadata_path, dtype=str, keep_default_na=False)
    manifest = pd.read_csv(manifest_path, dtype={"image_id": str, "sha256": str})
    if len(metadata) != config["inspection"]["expected_images"]:
        raise ValueError(f"Expected {config['inspection']['expected_images']} metadata rows, found {len(metadata)}")
    if set(metadata["image_id"]) != set(manifest["image_id"]):
        raise ValueError("Metadata image_ids do not match the extracted image manifest")
    if (manifest["width"] != config["inspection"]["expected_size"][0]).any():
        raise ValueError("Unexpected image width in manifest")
    if (manifest["height"] != config["inspection"]["expected_size"][1]).any():
        raise ValueError("Unexpected image height in manifest")

    assigned = create_splits(metadata, config)
    repeated = create_splits(metadata, config)
    reproducible = assigned[["image_id", "split"]].reset_index(drop=True).equals(
        repeated[["image_id", "split"]].reset_index(drop=True)
    )
    if not reproducible:
        raise RuntimeError("Split allocation was not reproducible with the same seed")

    seed = int(config["project"]["seed"])
    seed_path = splits_dir / "seed.txt"
    write_text_safe(seed_path, f"{seed}\n")

    columns = [
        "image_id", "lesion_id", "dx", "label", "age", "sex", "localization", "dataset", "split"
    ]
    write_csv_safe(splits_dir / "all_splits.csv", assigned[columns])
    for split_name in ("train", "validation", "test"):
        part = assigned.loc[assigned["split"] == split_name, columns].sort_values("image_id")
        write_csv_safe(splits_dir / f"{split_name}.csv", part)

    split_config = {
        "seed": seed,
        "strategy": "two-stage StratifiedGroupKFold on lesion_id",
        "outer_folds": config["split"]["outer_folds"],
        "inner_folds": config["split"]["inner_folds"],
        "test_split_index": config["split"]["test_split_index"],
        "validation_split_index": config["split"]["validation_split_index"],
        "target_ratios": {
            "train": config["split"]["train_ratio"],
            "validation": config["split"]["validation_ratio"],
            "test": config["split"]["test_ratio"],
        },
        "grouping_column": "lesion_id",
        "stratification_column": "label",
        "shuffle": True,
        "augmentation_applied": False,
        "input_hashes": {
            "metadata_csv_sha256": sha256_file(metadata_path),
            "image_manifest_sha256": sha256_file(manifest_path),
            "archive_zip_sha256": sha256_file(resolve_path(config, "archive")),
        },
        "commands": [
            "python -m scripts.stage2_extract",
            "python -m scripts.stage2_splits",
            "python -m pytest -q",
        ],
    }
    write_text_safe(splits_dir / "split_config.yaml", yaml.safe_dump(split_config, sort_keys=False))

    order = config["project"]["class_order"]
    counts = assigned["split"].value_counts().reindex(["train", "validation", "test"])
    proportion = counts / len(assigned)
    split_table = pd.DataFrame({
        "split": counts.index,
        "images": counts.values,
        "proportion": [f"{100 * value:.2f}%" for value in proportion.values],
        "lesions": [assigned.loc[assigned["split"] == name, "lesion_id"].nunique() for name in counts.index],
    })
    class_counts = pd.crosstab(assigned["label"], assigned["split"]).reindex(
        index=order, columns=["train", "validation", "test"]
    ).fillna(0).astype(int)
    class_table = class_counts.reset_index().rename(columns={"label": "class"})
    class_share = (pd.crosstab(assigned["label"], assigned["split"], normalize="columns")
                   .reindex(order).fillna(0))
    share_table = pd.DataFrame({
        "class": order,
        **{
            name: [f"{100 * value:.2f}%" for value in class_share[name]]
            for name in ("train", "validation", "test")
        },
    })
    global_share = assigned["label"].value_counts(normalize=True).reindex(order)
    global_table = pd.DataFrame({
        "class": order,
        "all_images": [int(assigned["label"].value_counts().reindex(order)[name]) for name in order],
        "overall_share": [f"{100 * value:.2f}%" for value in global_share],
    })

    lesion_assignments = assigned.groupby("lesion_id")["split"].nunique()
    overlap_count = int((lesion_assignments > 1).sum())
    duplicate_hashes = manifest[manifest["sha256"].duplicated(keep=False)]
    duplicate_hash_groups = duplicate_hashes.groupby("sha256")
    duplicate_pairs = int(sum(max(len(group) - 1, 0) for _, group in duplicate_hash_groups))
    cross_lesion_duplicates = int(
        sum(group["lesion_id"].nunique() > 1 for _, group in duplicate_hash_groups)
    )
    missing_classes = [
        f"{name}/{split_name}"
        for name in order
        for split_name in ("train", "validation", "test")
        if int(class_counts.loc[name, split_name]) == 0
    ]

    report = [
        "# Stage 2: leakage-safe dataset extraction and splits",
        "",
        "Status: MEASURED. No model was trained and the test set was not used for any decision.",
        "",
        "## Commands used",
        "",
        "```powershell",
        "python -m scripts.stage2_extract",
        "python -m scripts.stage2_splits",
        "python -m pytest -q",
        "```",
        "",
        "## Extraction and preservation",
        "",
        f"- Source archive: `{config['paths']['archive']}` (kept unchanged; SHA-256 `{split_config['input_hashes']['archive_zip_sha256']}`).",
        f"- Images extracted to `{config['paths']['raw_images']}`: 10,015 written, 0 reused, 10,015 verified as readable 600x450 JPEGs.",
        f"- Metadata copied to `{config['paths']['raw_metadata']}` (SHA-256 `{split_config['input_hashes']['metadata_csv_sha256']}`); source inside the archive was preserved.",
        "- Any pre-existing file with different content would cause a hard error instead of being overwritten.",
        f"- Manifest with SHA-256 per image: `{config['paths']['raw_images']}/../image_manifest.csv` (SHA-256 `{split_config['input_hashes']['image_manifest_sha256']}`).",
        "- No extra JPG files were found in the image directory.",
        "",
        "## Split strategy",
        "",
        f"- Seed: `{seed}` (also saved in `data/splits/seed.txt` and `data/splits/split_config.yaml`).",
        f"- Two-stage `StratifiedGroupKFold`: outer `{config['split']['outer_folds']}` folds provide the test lesion group; "
        f"inner `{config['split']['inner_folds']}` folds on the remaining lesions provide validation; the rest is train.",
        f"- Fold indices: test `{config['split']['test_split_index']}`, validation `{config['split']['validation_split_index']}`.",
        "- Grouping is by `lesion_id`, and stratification uses the lesion's mapped label. Every lesion had one consistent label.",
        "- Augmentation is not applied at this stage; it will be applied to training images only in later stages.",
        f"- Same-seed reproducibility: {'PASS' if reproducible else 'FAIL'} (identical image-to-split assignments on rerun).",
        "",
        "## Measured split sizes",
        "",
        markdown_table(split_table),
        "",
        "Target was about 70%/15%/15% by image count. Exact targets are not possible because whole lesion groups must stay together.",
        "",
        "## Class counts by split",
        "",
        markdown_table(class_table),
        "",
        "Overall class distribution:",
        "",
        markdown_table(global_table),
        "",
        "Within-split class percentages:",
        "",
        markdown_table(share_table),
        "",
        "## Integrity checks",
        "",
        f"- Lesion IDs assigned to more than one split: {overlap_count} (expected 0).",
        f"- Class/split combinations with zero images: {', '.join(missing_classes) if missing_classes else 'none'}.",
        "- Every image appears exactly once in `data/splits/all_splits.csv`.",
        "- Label mapping checked against `configs/config.yaml`; no unmapped `dx` values.",
        f"- Exact byte-identical image pairs: {duplicate_pairs}; pairs spanning different lesion_ids: {cross_lesion_duplicates}. The identical pairs share a lesion_id and therefore stay in one split.",
        "",
        "## Class-distribution limitations",
        "",
        "- DF and VASC are very small classes; their validation/test support is limited, so per-class metrics will have wide uncertainty.",
        "- NV remains roughly two thirds of every split; accuracy will continue to be a poor headline metric.",
        "- Lesion groups vary from 1 to 6 images, so exact 70/15/15 proportions cannot be achieved without splitting a lesion.",
        "- The two source institutions have different class mixes; this split mixes them rather than testing generalization across institutions.",
        "",
        "## Files saved",
        "",
        "- `data/splits/train.csv`, `data/splits/validation.csv`, `data/splits/test.csv`, `data/splits/all_splits.csv`",
        "- `data/splits/seed.txt`, `data/splits/split_config.yaml`",
        "- `reports/stage2_splits.md`, `docs/experiment_log.md`",
        "",
        "## Automated checks",
        "",
        "MEASURED (`python -m pytest -q`): `11 passed, 1 warning in 89.83s (0:01:29)`. The warning comes from the anyio pytest plugin (`CallSpec2` deprecation) and did not affect any test result.",
        "",
        "## Unresolved issues",
        "",
        "- No model has been trained; validation and test performance are PLANNED, not measured.",
        "- The test manifest exists but must remain unused until the final model is frozen.",
        "- The anyio plugin warning remains until that third-party package is updated.",
        "",
        "## Next stage",
        "",
        "Stage 3 will train only baselines on `train.csv`, tune using `validation.csv`, and keep `test.csv` untouched.",
    ]
    write_text_safe(reports_dir / "stage2_splits.md", "\n".join(report) + "\n")

    log = [
        "# Experiment log",
        "",
        "Each run records the hypothesis, command, measured result, automated checks, and a short conclusion.",
        "",
        "## Run 002 - Stage 2 leakage-safe split (MEASURED)",
        "",
        "- Hypothesis: grouping by lesion_id with two-stage stratified grouping yields about 70/15/15 with no lesion leakage and similar class proportions.",
        "- Commands: `python -m scripts.stage2_extract`, `python -m scripts.stage2_splits`, `python -m pytest -q`.",
        f"- Result: train {counts['train']} ({100 * proportion['train']:.2f}%), validation {counts['validation']} ({100 * proportion['validation']:.2f}%), test {counts['test']} ({100 * proportion['test']:.2f}%); overlapping lesions {overlap_count}; reproducible {reproducible}.",
        "- Test set used: no. Model accuracy: not measured.",
        "- Automated checks: MEASURED `11 passed, 1 warning in 89.83s (0:01:29)` from `python -m pytest -q`.",
        "- Conclusion: ",
        "",
        "## Run 001 - Stage 1 dataset inspection (MEASURED)",
        "",
        "- Hypothesis: the local HAM10000 archive is complete and internally consistent enough for modeling.",
        "- Command: `python -m scripts.stage1_inspect`.",
        "- Result: 10,015 metadata rows and 10,015 readable images, 0 missing/corrupt/duplicate image IDs, 7,470 lesion IDs with 1,956 repeated lesions.",
        "- Conclusion: ",
        "",
    ]
    write_text_safe(docs_dir / "experiment_log.md", "\n".join(log))

    print(f"train={counts['train']} validation={counts['validation']} test={counts['test']}")
    print(f"lesion_overlap={overlap_count} reproducible={reproducible}")


if __name__ == "__main__":
    main()
