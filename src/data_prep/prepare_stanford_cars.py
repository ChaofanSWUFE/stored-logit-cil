"""Convert the HuggingFace Stanford Cars parquet mirror into an ImageFolder layout."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

REPO = "tanganke/stanford_cars"
SHARDS = {
    "train": ["data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet"],
    "test": ["data/test-00000-of-00002.parquet", "data/test-00001-of-00002.parquet"],
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export Stanford Cars (official 8,144/8,041 split) to <out>/{train,test}/."
    )
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()

    for split, files in SHARDS.items():
        count = 0
        labels: set[int] = set()
        for shard in files:
            table = pq.read_table(hf_hub_download(REPO, shard, repo_type="dataset"))
            for row in table.to_pylist():
                label = int(row["label"])
                image = row["image"]
                raw_bytes = image["bytes"] if isinstance(image, dict) else image
                target = args.output_dir / split / f"{label:03d}" / f"{count:05d}.jpg"
                target.parent.mkdir(parents=True, exist_ok=True)
                Image.open(io.BytesIO(raw_bytes)).convert("RGB").save(target, quality=95)
                labels.add(label)
                count += 1
        print(f"[prep] {split}: {count} images across {len(labels)} classes")


if __name__ == "__main__":
    main()
