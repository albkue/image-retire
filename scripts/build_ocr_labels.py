#!/usr/bin/env python3
"""
Convert corrected OCR guesses JSON into PaddleOCR training label files.

After you review/correct data/ocr_dataset/ocr_guesses.json, run this script
to produce the train.txt / val.txt files that finetune_ocr.py needs.

Usage
-----
python scripts/build_ocr_labels.py \
    --meta data/ocr_dataset/ocr_guesses.json \
    --out  data/ocr_dataset \
    --val-split 0.1
"""

import argparse
import json
import random
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--meta",      type=Path, required=True, help="ocr_guesses.json path")
    parser.add_argument("--out",       type=Path, required=True, help="Output directory (same as dataset root)")
    parser.add_argument("--val-split", type=float, default=0.1,  help="Fraction for validation (default 0.1)")
    parser.add_argument("--seed",      type=int,  default=42)
    args = parser.parse_args()

    rows = json.loads(args.meta.read_text(encoding="utf-8"))
    # Keep only rows where ocr_text is non-empty (reviewed entries)
    rows = [r for r in rows if r.get("ocr_text", "").strip()]
    if not rows:
        print("No labeled rows found. Review ocr_guesses.json and ensure 'ocr_text' is filled.", file=sys.stderr)
        sys.exit(1)

    random.seed(args.seed)
    random.shuffle(rows)
    n_val = max(1, int(len(rows) * args.val_split))
    val_rows, train_rows = rows[:n_val], rows[n_val:]

    def _write(path: Path, subset: list):
        lines = [f"crops/{r['crop']}\t{r['ocr_text'].strip()}" for r in subset]
        path.write_text("\n".join(lines), encoding="utf-8")
        print(f"  Wrote {len(lines):4d} lines → {path}")

    args.out.mkdir(parents=True, exist_ok=True)
    _write(args.out / "train.txt", train_rows)
    _write(args.out / "val.txt",   val_rows)

    print(f"\nDataset ready: {len(train_rows)} train / {len(val_rows)} val")
    print(f"Next: python scripts/finetune_ocr.py --data {args.out}")


if __name__ == "__main__":
    main()
