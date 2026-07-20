#!/usr/bin/env python3
"""
Evaluate OCR recognition: stock PaddleOCR baseline vs fine-tuned model.

Runs recognition-only (no text detection) on the labeled validation crops
and reports, for each model:
  - exact match accuracy       (predicted text == label, case/space-insensitive)
  - mean character similarity  (SequenceMatcher ratio, 0..1)

Results are printed as a table, saved to JSON, and logged to MLflow when
available. These are the "before → after" numbers for the report.

Usage
-----
python scripts/eval_ocr.py                                   # both models
python scripts/eval_ocr.py --baseline-only                   # stock model only
python scripts/eval_ocr.py --finetuned models/ocr_carparts_rec_infer
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

import os
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

MLFLOW_EXPERIMENT = "ocr-carparts-rec"


def _norm(text: str) -> str:
    return "".join(text.split()).upper()


def load_val_set(data_dir: Path) -> list:
    """Parse val.txt lines of the form 'crops/xxx.jpg<TAB>LABEL'."""
    val_file = data_dir / "val.txt"
    if not val_file.exists():
        print(f"Missing {val_file} — run build_ocr_labels.py first", file=sys.stderr)
        sys.exit(1)
    samples = []
    for line in val_file.read_text(encoding="utf-8").splitlines():
        if "\t" not in line:
            continue
        rel_path, label = line.split("\t", 1)
        img_path = data_dir / rel_path
        if img_path.exists() and label.strip():
            samples.append((img_path, label.strip()))
    if not samples:
        print("val.txt contained no usable samples", file=sys.stderr)
        sys.exit(1)
    return samples


def build_ocr(rec_model_dir=None, char_dict=None, use_gpu=False):
    from paddleocr import PaddleOCR
    kwargs = dict(use_angle_cls=False, lang="en", use_gpu=use_gpu, show_log=False)
    if rec_model_dir:
        kwargs["rec_model_dir"] = str(rec_model_dir)
        kwargs["rec_char_dict_path"] = str(char_dict)
    return PaddleOCR(**kwargs)


def evaluate(ocr, samples: list, name: str) -> dict:
    import cv2
    exact = 0
    similarities = []
    failures = []
    for i, (img_path, label) in enumerate(samples, 1):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        # Recognition only — the crops are already text regions
        result = ocr.ocr(img, det=False, cls=False)
        pred = ""
        if result and result[0]:
            # rec-only output: [[(text, confidence)]]
            first = result[0][0]
            pred = first[0] if isinstance(first, (tuple, list)) else str(first)
        sim = SequenceMatcher(None, _norm(pred), _norm(label)).ratio()
        similarities.append(sim)
        if _norm(pred) == _norm(label):
            exact += 1
        elif len(failures) < 20:
            failures.append({"image": img_path.name, "label": label, "predicted": pred})
        if i % 25 == 0:
            print(f"  [{name}] {i}/{len(samples)}")

    n = len(similarities)
    metrics = {
        "samples": n,
        "exact_match_acc": round(exact / n, 4) if n else 0.0,
        "mean_char_similarity": round(sum(similarities) / n, 4) if n else 0.0,
    }
    return {"metrics": metrics, "sample_failures": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/ocr_dataset"))
    parser.add_argument("--finetuned", type=Path, default=Path("models/ocr_carparts_rec_infer"))
    parser.add_argument("--char-dict", type=Path, default=Path("scripts/ocr_finetune/car_parts_dict.txt"))
    parser.add_argument("--out", type=Path, default=Path("perf_results/ocr_eval.json"))
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    samples = load_val_set(args.data)
    print(f"Evaluating on {len(samples)} labeled validation crops\n")

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "val_samples": len(samples),
        "models": {},
    }

    print("Loading stock PaddleOCR (baseline)...")
    baseline_ocr = build_ocr(use_gpu=args.gpu)
    report["models"]["baseline"] = evaluate(baseline_ocr, samples, "baseline")
    del baseline_ocr

    if not args.baseline_only:
        if not (args.finetuned / "inference.pdiparams").exists() and \
           not (args.finetuned / "inference.pdmodel").exists():
            print(f"\nFine-tuned model not found at {args.finetuned} — "
                  "run export_ocr_model.py first, or use --baseline-only.", file=sys.stderr)
            sys.exit(1)
        print("\nLoading fine-tuned model...")
        ft_ocr = build_ocr(args.finetuned, args.char_dict, use_gpu=args.gpu)
        report["models"]["finetuned"] = evaluate(ft_ocr, samples, "finetuned")

    # ---- print comparison table ----
    print("\n" + "=" * 62)
    print(f"  {'Model':<12} {'Samples':>8} {'Exact match':>13} {'Char similarity':>17}")
    print("-" * 62)
    for name, res in report["models"].items():
        m = res["metrics"]
        print(f"  {name:<12} {m['samples']:>8} {m['exact_match_acc']:>12.1%} "
              f"{m['mean_char_similarity']:>16.1%}")
    print("=" * 62)

    if "finetuned" in report["models"]:
        delta = (report["models"]["finetuned"]["metrics"]["exact_match_acc"]
                 - report["models"]["baseline"]["metrics"]["exact_match_acc"])
        print(f"\n  Exact-match improvement: {delta:+.1%}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {args.out}")

    # ---- MLflow ----
    if not args.no_mlflow:
        try:
            import mlflow
            mlflow.set_experiment(MLFLOW_EXPERIMENT)
            with mlflow.start_run(run_name="eval-baseline-vs-finetuned"):
                mlflow.log_param("val_samples", len(samples))
                for name, res in report["models"].items():
                    for k, v in res["metrics"].items():
                        if k != "samples":
                            mlflow.log_metric(f"{name}_{k}", v)
                mlflow.log_artifact(str(args.out))
            print("Logged to MLflow (mlflow ui → http://localhost:5000)")
        except ImportError:
            print("mlflow not installed — skipped experiment logging.")


if __name__ == "__main__":
    main()
