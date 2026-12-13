import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from dermaguard.archive import HAMArchive, audit_metadata
from dermaguard.config import load_config, resolve_path


def markdown_table(frame):
    rows = ["| " + " | ".join(str(c) for c in frame.columns) + " |"]
    rows.append("| " + " | ".join("---" for _ in frame.columns) + " |")
    for _, row in frame.iterrows():
        rows.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(rows)


def save_figure(fig, figures, name):
    target = figures / name
    fig.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return target.relative_to(figures.parent.parent).as_posix()


def make_plots(config, audit, sizes, figures):
    frame = audit["frame"]
    order = config["project"]["class_order"]
    outputs = {}

    counts = frame["label"].value_counts().reindex(order).fillna(0).astype(int)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(counts.index, counts.values, color="#2f6f8f")
    ax.set_title("HAM10000 images by diagnosis (MEASURED)")
    ax.set_ylabel("Images")
    for x, value in enumerate(counts.values):
        ax.text(x, value + 60, str(value), ha="center", fontsize=9)
    ax.set_ylim(0, max(counts.values) * 1.15)
    fig.tight_layout()
    outputs["classes"] = save_figure(fig, figures, "class_distribution.png")

    size_counts = sizes.value_counts().head(12).sort_values()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh([f"{w}x{h}" for w, h in size_counts.index], size_counts.values, color="#6b8e4e")
    ax.set_title("Most common image dimensions (MEASURED)")
    ax.set_xlabel("Images")
    fig.tight_layout()
    outputs["sizes"] = save_figure(fig, figures, "image_dimensions.png")

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes[0, 0].hist(frame["age"].dropna(), bins=30, color="#4c72b0")
    axes[0, 0].set_title("Age (MEASURED)")
    axes[0, 1].bar(frame["sex"].replace("", "(missing)").value_counts().index,
                   frame["sex"].replace("", "(missing)").value_counts().values, color="#55a868")
    axes[0, 1].set_title("Sex (MEASURED)")
    top_local = frame["localization"].replace("", "(missing)").value_counts().head(10)
    axes[1, 0].barh(top_local.index[::-1], top_local.values[::-1], color="#c44e52")
    axes[1, 0].set_title("Top 10 localizations (MEASURED)")
    src = frame["dataset"].replace("", "(missing)").value_counts()
    axes[1, 1].bar(src.index, src.values, color="#8172b3")
    axes[1, 1].set_title("Source subset (MEASURED)")
    fig.tight_layout()
    outputs["metadata"] = save_figure(fig, figures, "metadata_summary.png")

    lesion_hist = audit["lesion_counts"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(lesion_hist.index.astype(str), lesion_hist.values, color="#dd8452")
    ax.set_title("Images per lesion_id (MEASURED)")
    ax.set_xlabel("Images belonging to one lesion_id")
    ax.set_ylabel("Number of lesion_ids")
    fig.tight_layout()
    outputs["lesions"] = save_figure(fig, figures, "lesion_repetition.png")

    cross = pd.crosstab(frame["label"], frame["dataset"]).reindex(order)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    bottom = None
    for source in cross.columns:
        ax.bar(cross.index, cross[source], bottom=bottom, label=source)
        bottom = cross[source] if bottom is None else bottom + cross[source]
    ax.legend(fontsize=8)
    ax.set_title("Diagnosis by source subset (MEASURED)")
    ax.set_ylabel("Images")
    fig.tight_layout()
    outputs["source"] = save_figure(fig, figures, "class_by_source.png")
    return outputs


def make_montage(archive, frame, figures, per_class):
    classes = frame["label"].dropna().unique().tolist()
    fig, axes = plt.subplots(len(classes), per_class, figsize=(2.6 * per_class, 2.6 * len(classes)))
    for row, label in enumerate(classes):
        examples = frame[frame["label"] == label].head(per_class)
        for column in range(per_class):
            ax = axes[row, column]
            if column < len(examples):
                image_id = examples.iloc[column]["image_id"]
                try:
                    import io
                    from PIL import Image
                    with Image.open(io.BytesIO(archive.read_image(image_id))) as image:
                        ax.imshow(image.convert("RGB"))
                    ax.set_title(f"{label}: {image_id}", fontsize=8)
                except Exception as exc:
                    ax.set_title(f"failed: {exc}", fontsize=7)
            ax.axis("off")
    fig.suptitle("First images per class from the archive (MEASURED)", fontsize=11)
    fig.tight_layout()
    return save_figure(fig, figures, "class_montage.png")


def main():
    config = load_config()
    figures = resolve_path(config, "figures")
    reports = resolve_path(config, "reports")
    figures.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    with HAMArchive(config) as archive:
        audit = audit_metadata(config, archive)
        frame = audit["frame"]
        progress = config["inspection"]["progress_every"]
        records = []
        errors = []
        total = len(frame)
        for index, image_id in enumerate(frame["image_id"], start=1):
            width, height, error = archive.inspect_image(image_id)
            records.append({"image_id": image_id, "width": width, "height": height, "error": error})
            if error:
                errors.append({"image_id": image_id, "error": error})
            if index % progress == 0 or index == total:
                print(f"checked {index}/{total} images", flush=True)
        size_frame = pd.DataFrame(records)
        sizes = size_frame[["width", "height"]].dropna().astype(int).apply(tuple, axis=1)
        plots = make_plots(config, audit, sizes, figures)
        montage = make_montage(
            archive, frame, figures, int(config["inspection"]["montage_per_class"])
        )
        duplicate_files = sorted(name for name, entries in archive.image_index.items() if len(entries) > 1)

    counts = frame["label"].value_counts().reindex(config["project"]["class_order"]).fillna(0).astype(int)
    counts_table = pd.DataFrame({
        "class": counts.index,
        "images": counts.values,
        "percent": [round(100 * value / len(frame), 2) for value in counts.values],
    })
    source_table = pd.crosstab(frame["label"], frame["dataset"]).reindex(
        config["project"]["class_order"]
    ).fillna(0).astype(int).reset_index()
    dx_type_table = frame["dx_type"].replace("", "(missing)").value_counts().rename_axis("dx_type").reset_index(name="images")
    sex_table = frame["sex"].replace("", "(missing)").value_counts().rename_axis("sex").reset_index(name="images")
    localization_table = frame["localization"].replace("", "(missing)").value_counts().rename_axis("localization").reset_index(name="images")
    lesion_dist = audit["lesion_counts"].value_counts().sort_index().rename_axis("images_per_lesion").reset_index(name="lesion_ids")
    age = frame["age"].dropna()
    size_counts = sizes.value_counts().sort_values(ascending=False)
    age_by_class = frame.groupby("label")["age"].agg(["count", "median", "mean"]).round(2).reindex(
        config["project"]["class_order"]
    ).reset_index()

    lines = [
        "# HAM10000 dataset analysis",
        "",
        "Status: MEASURED. Every number below was computed from the local archive; no metric is estimated or copied from a paper.",
        "",
        "## Scope and inputs",
        "",
        f"- Archive: `{config['paths']['archive']}` (`{config['paths']['metadata_member']}`, "
        f"`{config['paths']['image_part_1_member']}`, `{config['paths']['image_part_2_member']}`).",
        "- The archive also contains ISIC2018 files; they are not used in this project.",
        "- No dataset was downloaded. Images were read from the local ZIPs inside a temporary directory; nothing in the workspace was overwritten.",
        f"- Configured seed: `{config['project']['seed']}` (no randomness was used in this inspection).",
        "",
        "## Integrity checks",
        "",
        markdown_table(pd.DataFrame([
            {"check": "Metadata rows", "value": audit["metadata_rows"], "expected": audit["expected_images"]},
            {"check": "Images inside HAM10000 ZIP parts", "value": audit["archive_images"], "expected": audit["expected_images"]},
            {"check": "Metadata image_ids missing from ZIPs", "value": len(audit["missing_images"]), "expected": 0},
            {"check": "ZIP images not listed in metadata", "value": len(audit["extra_images"]), "expected": 0},
            {"check": "Duplicate image_id rows in metadata", "value": len(audit["duplicate_image_ids"]), "expected": 0},
            {"check": "Duplicate filenames across image ZIP parts", "value": len(duplicate_files), "expected": 0},
            {"check": "Rows with missing or unmapped label", "value": len(audit["missing_labels"]), "expected": 0},
            {"check": "Unmapped dx values", "value": ", ".join(audit["unknown_dx_values"]) or "none", "expected": "none"},
            {"check": "Images failing JPEG verification", "value": len(errors), "expected": 0},
            {"check": "Images with readable dimensions", "value": len(sizes), "expected": audit["expected_images"]},
        ])),
        "",
        "## Class counts",
        "",
        markdown_table(counts_table),
        "",
        f"The majority class NV is {100 * counts['NV'] / len(frame):.2f}% of the metadata. Accuracy alone can therefore look high even if MEL is missed; macro-F1, balanced accuracy and melanoma recall are the headline metrics.",
        "",
        "## Lesion-level structure",
        "",
        f"- Unique `lesion_id` values: {frame['lesion_id'].nunique()}.",
        f"- Lesion_ids with more than one image: {int((audit['lesion_counts'] > 1).sum())}.",
        f"- Images belonging to repeated lesion_ids: {int(audit['lesion_counts'][audit['lesion_counts'] > 1].sum())}.",
        f"- Maximum images for one lesion_id: {int(audit['lesion_counts'].max())}.",
        f"- Lesion_ids with conflicting mapped labels: {len(audit['lesion_label_conflicts'])}.",
        "",
        markdown_table(lesion_dist),
        "",
        "Repeated lesion_ids are why Stage 2 will split by lesion_id instead of by image_id.",
        "",
        "## Image dimensions",
        "",
        f"- Minimum: {min(sizes)[0]}x{min(sizes)[1]}; maximum: {max(sizes)[0]}x{max(sizes)[1]}.",
        f"- Median width x height: {int(size_frame['width'].median())}x{int(size_frame['height'].median())}.",
        f"- Distinct dimensions: {len(size_counts)}.",
        "",
        markdown_table(size_counts.head(10).rename_axis("width_x_height").reset_index(name="images").assign(
            width_x_height=lambda d: [f"{w}x{h}" for w, h in d["width_x_height"]]
        )),
        "",
        "## Metadata summaries",
        "",
        f"- Age: {len(age)} non-missing, {len(frame) - len(age)} missing "
        f"({100 * (len(frame) - len(age)) / len(frame):.2f}%); mean {age.mean():.2f}, median {age.median():.2f}, "
        f"range {age.min():.1f}-{age.max():.1f}.",
        "",
        markdown_table(age_by_class),
        "",
        "Sex:",
        "",
        markdown_table(sex_table),
        "",
        "dx_type:",
        "",
        markdown_table(dx_type_table),
        "",
        "Localization:",
        "",
        markdown_table(localization_table),
        "",
        "Diagnosis by source subset:",
        "",
        markdown_table(source_table),
        "",
        "## Figures (MEASURED)",
        "",
        f"![Class distribution]({plots['classes']})",
        "",
        f"![Image dimensions]({plots['sizes']})",
        "",
        f"![Metadata summary]({plots['metadata']})",
        "",
        f"![Images per lesion]({plots['lesions']})",
        "",
        f"![Diagnosis by source]({plots['source']})",
        "",
        f"![Class montage]({montage})",
        "",
        "## Methodological note on LesionNet",
        "",
        "Reference: Alzakari et al. (2024), *LesionNet: an automated approach for skin lesion classification using SIFT features with customized convolutional neural network*, Frontiers in Medicine 11, doi:10.3389/fmed.2024.1487270.",
        "",
        "Checked against the full article: it reports augmentation of HAM10000 images with SIFT features and a custom CNN, and claims k-fold cross-validation, but it does not state the train/validation/test ratio, the fold procedure, a random seed, or any grouping by `lesion_id`/patient. No lesion-level leakage handling is reported. Its 99.28% accuracy is therefore not comparable to our leakage-safe pipeline and is not used as a target.",
        "",
        "## Reproduction",
        "",
        "```powershell",
        "python -m scripts.stage1_inspect",
        "```",
        "",
        "This report was generated from the local archive with no model training and no test-set evaluation.",
    ]

    if errors:
        lines.extend(["", "## Corrupt or unreadable images", "", markdown_table(pd.DataFrame(errors[:50]))])
    if audit["missing_images"]:
        lines.extend(["", "## Missing images", "", markdown_table(pd.DataFrame({"image_id": audit["missing_images"][:50]}))])
    if audit["extra_images"]:
        lines.extend(["", "## Extra images", "", markdown_table(pd.DataFrame({"image_id": audit["extra_images"][:50]}))])
    if not audit["duplicate_image_ids"].empty:
        lines.extend(["", "## Duplicate image_id rows", "", markdown_table(audit["duplicate_image_ids"][:50])])

    target = reports / "dataset_analysis.md"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
