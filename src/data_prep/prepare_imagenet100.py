"""Extract the 100-class ImageNet-100 subset from ILSVRC2012 tar archives."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tarfile
import tempfile
from pathlib import Path

import scipy.io

from src.datasets import IMAGENET100_CLASS_IDS

_VAL_RE = re.compile(r"ILSVRC2012_val_(\d{8})\.JPEG$")


def _parse_devkit(devkit_tar_gz: Path) -> tuple[dict[int, str], list[str]]:
    with tempfile.TemporaryDirectory(prefix="imagenet_devkit_") as tmp:
        tmp_dir = Path(tmp)
        with tarfile.open(devkit_tar_gz, mode="r:gz") as tf:
            tf.extractall(path=tmp_dir)

        devkit_root = tmp_dir / "ILSVRC2012_devkit_t12"
        meta_mat = devkit_root / "data" / "meta.mat"
        gt_txt = devkit_root / "data" / "ILSVRC2012_validation_ground_truth.txt"
        if not meta_mat.is_file() or not gt_txt.is_file():
            raise FileNotFoundError(
                f"Devkit archive is missing meta.mat or validation ground truth under {devkit_root}"
            )

        synsets = scipy.io.loadmat(meta_mat, squeeze_me=True)["synsets"]
        nums_children = list(zip(*synsets))[4]
        leaves = [synsets[idx] for idx, n_child in enumerate(nums_children) if n_child == 0]
        idcs, wnids = list(zip(*leaves))[:2]
        idx_to_wnid = {int(idx): str(wnid) for idx, wnid in zip(idcs, wnids)}

        val_idcs = [int(line.strip()) for line in gt_txt.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(val_idcs) != 50000:
            raise ValueError(f"Expected 50000 validation labels, found {len(val_idcs)}.")
        return idx_to_wnid, [idx_to_wnid[idx] for idx in val_idcs]


def _copy_member(dest: Path, src_file, *, overwrite: bool) -> None:
    if dest.exists() and not overwrite:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as out_f:
        shutil.copyfileobj(src_file, out_f)


def _extract_train(train_tar: Path, out_train_dir: Path, selected_wnids: set[str], *, overwrite: bool) -> None:
    with tarfile.open(train_tar, mode="r:") as outer:
        for member in outer:
            if not member.isfile():
                continue
            name = Path(member.name).name
            if not name.endswith(".tar"):
                continue
            wnid = name[:-4]
            if wnid not in selected_wnids:
                continue
            out_dir = out_train_dir / wnid
            out_dir.mkdir(parents=True, exist_ok=True)
            inner_f = outer.extractfile(member)
            if inner_f is None:
                continue
            with tarfile.open(fileobj=inner_f, mode="r|*") as inner:
                for img_member in inner:
                    if not img_member.isfile():
                        continue
                    img_name = Path(img_member.name).name
                    if not img_name:
                        continue
                    img_f = inner.extractfile(img_member)
                    if img_f is not None:
                        _copy_member(out_dir / img_name, img_f, overwrite=overwrite)


def _extract_val(val_tar: Path, out_val_dir: Path, selected_wnids: set[str], val_wnids: list[str], *, overwrite: bool) -> None:
    with tarfile.open(val_tar, mode="r:") as tf:
        for member in tf:
            if not member.isfile():
                continue
            base = Path(member.name).name
            match = _VAL_RE.match(base)
            if match is None:
                continue
            img_idx = int(match.group(1))
            wnid = val_wnids[img_idx - 1]
            if wnid not in selected_wnids:
                continue
            img_f = tf.extractfile(member)
            if img_f is not None:
                _copy_member(out_val_dir / wnid / base, img_f, overwrite=overwrite)


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.data_prep.prepare_imagenet100",
        description="Build ImageNet-100 ImageFolder layout from ILSVRC2012 tar archives.",
    )
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    train_tar = args.source_root / "ILSVRC2012_img_train.tar"
    val_tar = args.source_root / "ILSVRC2012_img_val.tar"
    devkit_tar = args.source_root / "ILSVRC2012_devkit_t12.tar.gz"
    for path in (train_tar, val_tar, devkit_tar):
        if not path.is_file():
            raise FileNotFoundError(f"Missing required archive: {path}")

    imagenet_root = args.output_root / "imagenet"
    out_train_dir = imagenet_root / "train"
    out_val_dir = imagenet_root / "val"
    out_train_dir.mkdir(parents=True, exist_ok=True)
    out_val_dir.mkdir(parents=True, exist_ok=True)

    idx_to_wnid, val_wnids = _parse_devkit(devkit_tar)
    selected_wnids = {idx_to_wnid[int(gid) + 1]: int(gid) for gid in IMAGENET100_CLASS_IDS}
    map_path = imagenet_root / "imagenet100_wnid_to_global_idx.json"
    map_path.write_text(json.dumps(selected_wnids, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    wnid_set = set(selected_wnids.keys())
    print(f"[prep] Extracting {len(wnid_set)} ImageNet-100 classes into {imagenet_root}")
    _extract_train(train_tar, out_train_dir, wnid_set, overwrite=args.overwrite)
    _extract_val(val_tar, out_val_dir, wnid_set, val_wnids, overwrite=args.overwrite)

    present = {p.name for p in out_train_dir.iterdir() if p.is_dir()} & {
        p.name for p in out_val_dir.iterdir() if p.is_dir()
    }
    if len(present) != 100:
        raise RuntimeError(f"Expected 100 WNID folders in train/val, found {len(present)}.")
    print("[done] ImageNet-100 extraction complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
