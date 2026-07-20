#!/usr/bin/env python3
"""
Prepare OCR fine-tuning dataset from car part images.

Steps
-----
1. Run PaddleOCR text *detection* on every image in the source folder.
2. Crop each detected text region and save it to output_dir/crops/.
3. Write output_dir/label_template.txt — one line per crop, text column empty.
4. You fill in the text column (part numbers, brand names, etc.).
5. Then run finetune_ocr.py to train the recognition model.

Usage
-----
python scripts/prepare_ocr_dataset.py \
    --images ml_datasets/combined_car_parts/images/train \
    --out data/ocr_dataset \
    --max 500
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _load_images(folder: Path, max_images: int) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    paths = [p for p in sorted(folder.rglob("*")) if p.suffix.lower() in exts]
    return paths[:max_images]


def _crop_region(img_np: np.ndarray, box: list) -> np.ndarray:
    """Crop a quadrilateral text region to a tight rectangle."""
    xs = [float(p[0]) for p in box]
    ys = [float(p[1]) for p in box]
    x1 = max(0, int(min(xs)) - 4)
    y1 = max(0, int(min(ys)) - 4)
    x2 = min(img_np.shape[1], int(max(xs)) + 4)
    y2 = min(img_np.shape[0], int(max(ys)) + 4)
    return img_np[y1:y2, x1:x2]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=Path, default=Path("ml_datasets/combined_car_parts/images/train"))
    parser.add_argument("--out",    type=Path, default=Path("data/ocr_dataset"))
    parser.add_argument("--max",    type=int,  default=500,  help="Max images to process")
    parser.add_argument("--min-conf", type=float, default=0.5, help="Min detection confidence to keep a crop")
    args = parser.parse_args()

    try:
        from paddleocr import PaddleOCR
        from PIL import Image
    except ImportError:
        print("paddleocr and pillow are required: pip install paddleocr pillow", file=sys.stderr)
        sys.exit(1)

    crops_dir = args.out / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading images from {args.images} (max {args.max})…")
    image_paths = _load_images(args.images, args.max)
    if not image_paths:
        print(f"No images found in {args.images}", file=sys.stderr)
        sys.exit(1)
    print(f"Found {len(image_paths)} images\n")

    print("Loading PaddleOCR (detection only)…")
    ocr = PaddleOCR(use_angle_cls=True, lang="en", use_gpu=False, show_log=False)

    label_rows: list[str] = []   # "crops/img.jpg\t"  (text left blank for you to fill)
    meta_rows:  list[dict] = []
    crop_idx = 0

    for i, img_path in enumerate(image_paths):
        try:
            pil = Image.open(img_path).convert("RGB")
            img_np = np.array(pil)

            # Cap at 1280px for speed
            h, w = img_np.shape[:2]
            if max(h, w) > 1280:
                scale = 1280 / max(h, w)
                pil = pil.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
                img_np = np.array(pil)

            result = ocr.ocr(img_np, cls=True)
            if not result or not result[0]:
                continue

            for line in result[0]:
                box, (text, conf) = line[0], line[1]
                if conf < args.min_conf:
                    continue

                crop = _crop_region(img_np, box)
                if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
                    continue

                crop_name = f"crop_{crop_idx:06d}.jpg"
                Image.fromarray(crop).save(crops_dir / crop_name)

                label_rows.append(f"crops/{crop_name}\t")   # text column intentionally empty
                meta_rows.append({
                    "crop": crop_name,
                    "source_image": img_path.name,
                    "ocr_text": text,        # PaddleOCR's best guess — use as a starting point
                    "ocr_conf": round(conf, 3),
                })
                crop_idx += 1

        except Exception as e:
            print(f"  [skip] {img_path.name}: {e}")
            continue

        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(image_paths)} images processed — {crop_idx} crops so far")

    # Write label template (you fill in the right column)
    label_path = args.out / "label_template.txt"
    label_path.write_text("\n".join(label_rows), encoding="utf-8")

    # Write metadata (PaddleOCR's pre-filled guesses — review + correct these)
    meta_path = args.out / "ocr_guesses.json"
    meta_path.write_text(json.dumps(meta_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'='*60}")
    print(f"  Done — {crop_idx} text crops saved")
    print(f"  Crops      : {crops_dir}/")
    print(f"  Label file : {label_path}   <-- fill in the right column")
    print(f"  OCR guesses: {meta_path}    <-- use as starting point")
    print(f"\nNext steps:")
    print(f"  1. Open {meta_path} and review/correct the 'ocr_text' values")
    print(f"  2. Run:  python scripts/build_ocr_labels.py --meta {meta_path} --out {args.out}")
    print(f"  3. Run:  python scripts/finetune_ocr.py --data {args.out}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
