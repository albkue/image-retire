#!/usr/bin/env python3
"""
Fine-tune PaddleOCR recognition model on car-part text dataset,
with MLflow experiment tracking.

Prerequisites
-------------
1. Clone PaddleOCR repo (already done if PaddleOCR/ exists):
       git clone --depth 1 https://github.com/PaddlePaddle/PaddleOCR.git

2. Install dependencies in your env:
       pip install paddlepaddle paddleocr mlflow

3. Download pretrained recognition weights (strongly recommended):
       python scripts/download_ocr_pretrained.py

4. Prepare dataset (if not done yet):
       python scripts/prepare_ocr_dataset.py --max 500
       # review data/ocr_dataset/ocr_guesses.json — CORRECT THE LABELS BY HAND,
       # they are pseudo-labels from the stock model and contain its mistakes
       python scripts/build_ocr_labels.py --meta data/ocr_dataset/ocr_guesses.json --out data/ocr_dataset

Usage
-----
python scripts/finetune_ocr.py                      # CPU, auto-detects pretrained weights
python scripts/finetune_ocr.py --gpu 0 --epochs 100 # GPU
python scripts/finetune_ocr.py --no-mlflow          # disable tracking

View experiments:  mlflow ui   →  http://localhost:5000
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

# Default location created by scripts/download_ocr_pretrained.py
DEFAULT_PRETRAINED = Path("weights/ocr_pretrained/en_PP-OCRv4_rec_train/best_accuracy")

MLFLOW_EXPERIMENT = "ocr-carparts-rec"

# PaddleOCR log lines are "key: value" pairs, e.g.
#   ... epoch: [3/100], global_step: 120, lr: 0.000950, acc: 0.421875, norm_edit_dis: 0.83, loss: 4.2, ...
_KV_RE = re.compile(r"(\w+): ([\d.eE+-]+)")
_EPOCH_RE = re.compile(r"epoch: \[(\d+)/(\d+)\]")

_TRAIN_KEYS = {"acc", "norm_edit_dis", "loss", "lr"}
_EVAL_KEYS = {"acc", "norm_edit_dis"}


def _parse_metrics(line: str) -> dict:
    return {k: float(v) for k, v in _KV_RE.findall(line)}


def _count_lines(path: Path) -> int:
    try:
        return sum(1 for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip())
    except OSError:
        return 0


def _setup_mlflow(args, data_dir: Path, config_path: Path, char_dict: Path, pretrained):
    """Start an MLflow run; returns the mlflow module or None if unavailable."""
    if args.no_mlflow:
        return None
    try:
        import mlflow
    except ImportError:
        print("NOTE: mlflow not installed (pip install mlflow) — training runs untracked.")
        return None

    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    mlflow.start_run(run_name=f"svtr-lcnet-{args.epochs}ep")
    mlflow.log_params({
        "algorithm": "SVTR_LCNet",
        "epochs": args.epochs,
        "gpu": args.gpu or "cpu",
        "pretrained": str(pretrained) if pretrained else "from-scratch",
        "train_samples": _count_lines(data_dir / "train.txt"),
        "val_samples": _count_lines(data_dir / "val.txt"),
        "char_dict_size": _count_lines(char_dict),
    })
    mlflow.log_artifact(str(config_path))
    mlflow.log_artifact(str(char_dict))
    return mlflow


def _run_and_track(cmd: list, cwd: str, mlflow) -> int:
    """Stream training output, mirroring it to the console and MLflow."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    proc = subprocess.Popen(
        cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", env=env,
    )
    step = 0
    best_acc = 0.0
    for line in proc.stdout:
        print(line, end="")
        if mlflow is None:
            continue
        try:
            if "epoch:" in line and "global_step:" in line:
                metrics = _parse_metrics(line)
                step = int(metrics.get("global_step", step))
                mlflow.log_metrics(
                    {f"train_{k}": v for k, v in metrics.items() if k in _TRAIN_KEYS},
                    step=step,
                )
            elif "cur metric" in line:
                metrics = _parse_metrics(line)
                mlflow.log_metrics(
                    {f"eval_{k}": v for k, v in metrics.items() if k in _EVAL_KEYS},
                    step=step,
                )
            elif "best metric" in line:
                metrics = _parse_metrics(line)
                if "acc" in metrics:
                    best_acc = max(best_acc, metrics["acc"])
                    mlflow.log_metric("best_acc", best_acc, step=step)
        except Exception:
            pass  # a malformed log line must never kill training
    proc.wait()
    return proc.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data",           type=Path, default=Path("data/ocr_dataset"))
    parser.add_argument("--pretrained",     type=Path, default=None,
                        help="Path prefix of pretrained rec weights (default: auto-detect "
                             "weights/ocr_pretrained/en_PP-OCRv4_rec_train/best_accuracy)")
    parser.add_argument("--from-scratch",   action="store_true",
                        help="Explicitly train without pretrained weights (not recommended)")
    parser.add_argument("--config",         type=Path,
                        default=Path("scripts/ocr_finetune/rec_config.yml"))
    parser.add_argument("--paddle-ocr-dir", type=Path, default=None,
                        help="Path to cloned PaddleOCR repo (needed for tools/train.py)")
    parser.add_argument("--gpu",            type=str,  default=None,
                        help="GPU id(s) e.g. '0' or '0,1'. Omit for CPU.")
    parser.add_argument("--epochs",         type=int,  default=100)
    parser.add_argument("--resume",         action="store_true",
                        help="Resume from latest checkpoint in save_model_dir")
    parser.add_argument("--no-mlflow",      action="store_true",
                        help="Disable MLflow tracking")
    args = parser.parse_args()

    # Resolve all paths to absolute so they work when cwd=PaddleOCR
    data_dir    = args.data.resolve()
    config_path = args.config.resolve()
    char_dict   = (Path("scripts/ocr_finetune/car_parts_dict.txt")).resolve()

    # Validate dataset
    for required in ["train.txt", "val.txt", "crops"]:
        if not (data_dir / required).exists():
            print(f"Missing {data_dir / required} — run prepare_ocr_dataset.py first", file=sys.stderr)
            sys.exit(1)

    if not config_path.exists():
        print(f"Config not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    if not char_dict.exists():
        print(f"Character dict not found: {char_dict}", file=sys.stderr)
        sys.exit(1)

    # Resolve pretrained weights: explicit flag > auto-detect > none
    pretrained = None
    if not args.from_scratch:
        if args.pretrained:
            pretrained = args.pretrained.resolve()
        elif DEFAULT_PRETRAINED.with_suffix(".pdparams").exists():
            pretrained = DEFAULT_PRETRAINED.resolve()
        else:
            print("WARNING: no pretrained weights found — fine-tuning from scratch on a")
            print("         small dataset will underperform the stock model. Run:")
            print("             python scripts/download_ocr_pretrained.py")
            print("         or pass --from-scratch to silence this warning.\n")

    # Find PaddleOCR tools/train.py
    paddle_ocr_dir = args.paddle_ocr_dir
    if paddle_ocr_dir is None:
        for candidate in [Path("PaddleOCR"), Path.home() / "PaddleOCR", Path("/opt/PaddleOCR")]:
            if (candidate / "tools" / "train.py").exists():
                paddle_ocr_dir = candidate
                break
    if paddle_ocr_dir is None or not (paddle_ocr_dir / "tools" / "train.py").exists():
        print("Cannot find PaddleOCR/tools/train.py.", file=sys.stderr)
        print("Clone it:  git clone --depth 1 https://github.com/PaddlePaddle/PaddleOCR.git", file=sys.stderr)
        print("Then pass: --paddle-ocr-dir ./PaddleOCR", file=sys.stderr)
        sys.exit(1)

    paddle_ocr_dir = paddle_ocr_dir.resolve()
    train_script   = paddle_ocr_dir / "tools" / "train.py"

    # Label list paths (PaddleOCR expects a Python-list string for list overrides)
    train_labels = str(data_dir / "train.txt").replace("\\", "/")
    val_labels   = str(data_dir / "val.txt").replace("\\", "/")
    data_dir_str = str(data_dir).replace("\\", "/")
    char_dict_str = str(char_dict).replace("\\", "/")

    # Build command — run tools/train.py from PaddleOCR dir so ppocr imports work
    cmd = [sys.executable]
    if args.gpu:
        cmd = [sys.executable, "-m", "paddle.distributed.launch", "--gpus", args.gpu]

    # PaddleOCR uses nargs="+" for -o, so ALL overrides must follow a SINGLE -o flag.
    # Multiple separate -o flags would mean only the last one is applied.
    overrides = [
        f"Global.epoch_num={args.epochs}",
        f"Global.use_gpu={'true' if args.gpu else 'false'}",
        f"Global.character_dict_path={char_dict_str}",
        f"Train.dataset.data_dir={data_dir_str}",
        f"Train.dataset.label_file_list=['{train_labels}']",
        f"Eval.dataset.data_dir={data_dir_str}",
        f"Eval.dataset.label_file_list=['{val_labels}']",
        "Train.loader.num_workers=0",
        "Eval.loader.num_workers=0",
    ]
    if pretrained:
        overrides.append(f"Global.pretrained_model={str(pretrained).replace(chr(92), '/')}")
    if args.resume:
        overrides.append("Global.checkpoints=./output/ocr_carparts_rec/latest")

    cmd += [str(train_script), "-c", str(config_path), "-o"] + overrides

    print("=" * 60)
    print("  OCR Recognition Fine-tuning")
    print("=" * 60)
    print(f"  Dataset   : {data_dir}")
    print(f"  Char dict : {char_dict}")
    print(f"  Config    : {config_path}")
    print(f"  Pretrained: {pretrained or 'none (training from scratch)'}")
    print(f"  Resume    : {'yes (from latest checkpoint)' if args.resume else 'no'}")
    print(f"  GPU       : {args.gpu or 'CPU'}")
    print(f"  Epochs    : {args.epochs}")
    print(f"\n  Command   : {' '.join(cmd)}\n")

    mlflow = _setup_mlflow(args, data_dir, config_path, char_dict, pretrained)
    try:
        returncode = _run_and_track(cmd, str(paddle_ocr_dir), mlflow)
        if mlflow is not None:
            mlflow.log_param("exit_code", returncode)
    finally:
        if mlflow is not None:
            mlflow.end_run()

    if returncode == 0:
        print("\nTraining finished. Next steps:")
        print("  1. python scripts/export_ocr_model.py            # export inference model")
        print("  2. python scripts/eval_ocr.py                    # baseline vs fine-tuned")
    sys.exit(returncode)


if __name__ == "__main__":
    main()
