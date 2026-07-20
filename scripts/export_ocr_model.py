#!/usr/bin/env python3
"""
Export the fine-tuned OCR recognition checkpoint to an inference model.

PaddleOCR serves *inference* models (inference.pdmodel/.pdiparams), not raw
training checkpoints, so this step is required before the service can use
the fine-tuned weights.

Usage
-----
python scripts/export_ocr_model.py
# → models/ocr_carparts_rec_infer/

Then point the service at it in .env:
    OCR_REC_MODEL_DIR=models/ocr_carparts_rec_infer
"""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="Checkpoint prefix (default: auto-detect best_accuracy "
                             "in PaddleOCR/output/ocr_carparts_rec/)")
    parser.add_argument("--config", type=Path,
                        default=Path("scripts/ocr_finetune/rec_config.yml"))
    parser.add_argument("--out", type=Path, default=Path("models/ocr_carparts_rec_infer"))
    parser.add_argument("--paddle-ocr-dir", type=Path, default=Path("PaddleOCR"))
    args = parser.parse_args()

    paddle_ocr_dir = args.paddle_ocr_dir.resolve()
    export_script = paddle_ocr_dir / "tools" / "export_model.py"
    if not export_script.exists():
        print(f"Not found: {export_script} — pass --paddle-ocr-dir", file=sys.stderr)
        sys.exit(1)

    # Training ran with cwd=PaddleOCR, so save_model_dir ./output/... lives inside it
    checkpoint = args.checkpoint
    if checkpoint is None:
        for candidate in [
            paddle_ocr_dir / "output" / "ocr_carparts_rec" / "best_accuracy",
            Path("output/ocr_carparts_rec/best_accuracy"),
        ]:
            if candidate.with_suffix(".pdparams").exists():
                checkpoint = candidate
                break
    if checkpoint is None:
        print("No best_accuracy checkpoint found — run finetune_ocr.py first.", file=sys.stderr)
        sys.exit(1)
    checkpoint = checkpoint.resolve()

    config_path = args.config.resolve()
    char_dict = Path("scripts/ocr_finetune/car_parts_dict.txt").resolve()
    out_dir = args.out.resolve()
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    def fwd(p: Path) -> str:
        return str(p).replace("\\", "/")

    cmd = [
        sys.executable, str(export_script),
        "-c", str(config_path),
        "-o",
        f"Global.pretrained_model={fwd(checkpoint)}",
        f"Global.save_inference_dir={fwd(out_dir)}",
        f"Global.character_dict_path={fwd(char_dict)}",
    ]

    print(f"Exporting {checkpoint} → {out_dir}")
    result = subprocess.run(cmd, cwd=str(paddle_ocr_dir))
    if result.returncode != 0:
        sys.exit(result.returncode)

    exported = list(out_dir.glob("inference.*"))
    if not exported:
        print(f"Export reported success but no inference.* files in {out_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"\nExported: {[p.name for p in exported]}")
    print("\nEnable in the service — add to .env:")
    print("    OCR_REC_MODEL_DIR=models/ocr_carparts_rec_infer")
    print("\nNext: python scripts/eval_ocr.py   # measure baseline vs fine-tuned")


if __name__ == "__main__":
    main()
