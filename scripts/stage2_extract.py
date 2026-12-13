import hashlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PIL import Image

from dermaguard.archive import HAMArchive
from dermaguard.config import load_config, resolve_path


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def main():
    config = load_config()
    image_dir = resolve_path(config, "raw_images")
    metadata_path = resolve_path(config, "raw_metadata")
    image_dir.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    with HAMArchive(config) as archive:
        raw_metadata = archive.outer.read(config["paths"]["metadata_member"])
        if metadata_path.exists():
            if metadata_path.read_bytes() != raw_metadata:
                raise RuntimeError(f"Refusing to overwrite differing file: {metadata_path}")
            print(f"kept existing metadata: {metadata_path}")
        else:
            metadata_path.write_bytes(raw_metadata)
            print(f"wrote metadata: {metadata_path}")

        frame = archive.metadata
        progress = config["inspection"]["progress_every"]
        expected_size = tuple(config["inspection"]["expected_size"])
        records = []
        reused = 0
        written = 0
        for index, row in enumerate(frame.itertuples(index=False), start=1):
            filename = row.image_id + ".jpg"
            target = image_dir / filename
            data = archive.read_image(row.image_id)
            digest = sha256_bytes(data)
            if target.exists():
                if sha256_bytes(target.read_bytes()) != digest:
                    raise RuntimeError(f"Refusing to overwrite differing file: {target}")
                reused += 1
            else:
                target.write_bytes(data)
                written += 1
            with Image.open(io.BytesIO(data)) as image:
                size = image.size
                image.verify()
            if size != expected_size:
                raise RuntimeError(f"Unexpected size for {filename}: {size}, expected {expected_size}")
            records.append({
                "image_id": row.image_id,
                "filename": filename,
                "lesion_id": row.lesion_id,
                "dx": row.dx,
                "label": row.label,
                "width": size[0],
                "height": size[1],
                "size_bytes": len(data),
                "sha256": digest,
            })
            if index % progress == 0 or index == len(frame):
                print(f"processed {index}/{len(frame)} images", flush=True)

    manifest = image_dir.parent / "image_manifest.csv"
    import pandas as pd
    pd.DataFrame(records).to_csv(manifest, index=False)
    listed = {record["filename"] for record in records}
    on_disk = {path.name for path in image_dir.glob("*.jpg")}
    extra = sorted(on_disk - listed)
    if extra:
        raise RuntimeError(f"Unexpected JPG files in image directory: {extra[:10]}")
    print(f"wrote {written}, reused {reused}, verified {len(records)} images")
    print(f"wrote manifest: {manifest}")


if __name__ == "__main__":
    main()
