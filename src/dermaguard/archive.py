import io
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image

from .config import resolve_path


class HAMArchive:
    def __init__(self, config):
        self.config = config
        self.outer_path = resolve_path(config, "archive")
        self.outer = zipfile.ZipFile(self.outer_path)
        self.temp_dir = tempfile.TemporaryDirectory(prefix="dermaguard_")
        self.temp_path = Path(self.temp_dir.name)
        self.parts = []
        self.image_index = {}
        self._metadata = None

    def __enter__(self):
        members = [
            self.config["paths"]["image_part_1_member"],
            self.config["paths"]["image_part_2_member"],
        ]
        for member in members:
            target = self.temp_path / Path(member).name
            self.outer.extract(member, path=self.temp_path)
            part = zipfile.ZipFile(target)
            self.parts.append(part)
            for info in part.infolist():
                if info.is_dir():
                    continue
                self.image_index.setdefault(info.filename, []).append((len(self.parts) - 1, info))
        return self

    def __exit__(self, exc_type, exc, tb):
        for part in self.parts:
            part.close()
        self.outer.close()
        self.temp_dir.cleanup()

    @property
    def metadata(self):
        if self._metadata is None:
            raw = self.outer.read(self.config["paths"]["metadata_member"])
            frame = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
            frame.columns = [column.strip() for column in frame.columns]
            for column in ("lesion_id", "image_id", "dx", "dx_type", "sex", "localization", "dataset"):
                frame[column] = frame[column].astype(str).str.strip()
            frame["age"] = pd.to_numeric(frame["age"].str.strip(), errors="coerce")
            mapping = self.config["project"]["label_map"]
            frame["label"] = frame["dx"].map(mapping)
            self._metadata = frame
        return self._metadata

    @property
    def image_names(self):
        return set(self.image_index)

    def read_image(self, image_id):
        filename = image_id if image_id.endswith(".jpg") else image_id + ".jpg"
        entries = self.image_index.get(filename, [])
        if not entries:
            raise KeyError(filename)
        part_index, info = entries[0]
        return self.parts[part_index].read(info)

    def inspect_image(self, image_id):
        try:
            data = self.read_image(image_id)
        except KeyError as exc:
            return None, None, f"missing: {exc}"
        try:
            with Image.open(io.BytesIO(data)) as image:
                size = image.size
                image.verify()
            return size[0], size[1], None
        except Exception as exc:
            return None, None, f"{type(exc).__name__}: {exc}"


def audit_metadata(config, archive):
    frame = archive.metadata
    image_names = archive.image_names
    expected_ids = frame["image_id"].tolist()
    archive_ids = sorted(name.removesuffix(".jpg") for name in image_names)
    duplicate_image_ids = frame[frame["image_id"].duplicated(keep=False)].copy()
    missing_labels = frame[frame["label"].isna() | (frame["dx"] == "")].copy()
    missing_images = sorted(set(expected_ids) - set(archive_ids))
    extra_images = sorted(set(archive_ids) - set(expected_ids))
    lesion_counts = frame.groupby("lesion_id").size()
    lesion_label_conflicts = (
        frame.groupby("lesion_id")["label"].nunique().loc[lambda s: s > 1].index.tolist()
    )
    return {
        "frame": frame,
        "metadata_rows": len(frame),
        "expected_images": config["inspection"]["expected_images"],
        "archive_images": len(image_names),
        "missing_images": missing_images,
        "extra_images": extra_images,
        "duplicate_image_ids": duplicate_image_ids,
        "missing_labels": missing_labels,
        "lesion_counts": lesion_counts,
        "lesion_label_conflicts": lesion_label_conflicts,
        "unknown_dx_values": sorted(set(frame.loc[frame["label"].isna(), "dx"].unique())),
        "archive_ids": archive_ids,
    }
