#!/usr/bin/env python3
"""
Download the pretrained en_PP-OCRv4 recognition weights for fine-tuning.

Fine-tuning MUST start from these weights — training SVTR from scratch on a
few hundred crops produces a model worse than the stock one.

Usage
-----
python scripts/download_ocr_pretrained.py
# → weights/ocr_pretrained/en_PP-OCRv4_rec_train/best_accuracy.pdparams

Then finetune_ocr.py picks the weights up automatically (no --pretrained needed).
"""

import sys
import tarfile
import urllib.request
from pathlib import Path

URL = "https://paddleocr.bj.bcebos.com/PP-OCRv4/english/en_PP-OCRv4_rec_train.tar"
DEST_DIR = Path("weights/ocr_pretrained")


def _progress(block_num: int, block_size: int, total_size: int) -> None:
    if total_size <= 0:
        return
    done = min(block_num * block_size, total_size)
    pct = done * 100 // total_size
    mb = done / (1024 * 1024)
    total_mb = total_size / (1024 * 1024)
    sys.stdout.write(f"\r  Downloading: {pct:3d}%  ({mb:.1f} / {total_mb:.1f} MB)")
    sys.stdout.flush()


def main() -> None:
    marker = DEST_DIR / "en_PP-OCRv4_rec_train" / "best_accuracy.pdparams"
    if marker.exists():
        print(f"Already downloaded: {marker}")
        print(f"Pretrained prefix : {marker.with_suffix('')}")
        return

    DEST_DIR.mkdir(parents=True, exist_ok=True)
    tar_path = DEST_DIR / "en_PP-OCRv4_rec_train.tar"

    print(f"Fetching {URL}")
    urllib.request.urlretrieve(URL, tar_path, reporthook=_progress)
    print("\n  Extracting...")

    with tarfile.open(tar_path) as tar:
        # filter="data" blocks path-traversal entries (Python 3.12+ default)
        try:
            tar.extractall(DEST_DIR, filter="data")
        except TypeError:  # Python < 3.12 has no filter kwarg
            tar.extractall(DEST_DIR)
    tar_path.unlink()

    if not marker.exists():
        print("Extraction finished but best_accuracy.pdparams not found — "
              f"inspect {DEST_DIR} manually.", file=sys.stderr)
        sys.exit(1)

    print(f"Done. Pretrained prefix: {marker.with_suffix('')}")
    print("Next: python scripts/finetune_ocr.py  (weights are picked up automatically)")


if __name__ == "__main__":
    main()
