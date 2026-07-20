# OCR Fine-tuning Runbook

Every step is scripted — run these in order when you have time.
Total hands-on time: ~1 evening (most of it is step 3, label review).

## 0. One-time setup

```bash
pip install -r requirements-dev.txt        # adds mlflow
pip install paddlepaddle                   # CPU training
# GPU (recommended, much faster): pip install paddlepaddle-gpu
```

`PaddleOCR/` repo must exist (it already does). It is now git-ignored —
it's a build tool, not part of your codebase.

## 1. Download pretrained recognition weights (REQUIRED)

```bash
python scripts/download_ocr_pretrained.py
```

Fine-tuning starts from `en_PP-OCRv4_rec` weights. Training from scratch on a
few hundred crops produces a model **worse** than stock — don't skip this.
`finetune_ocr.py` picks the weights up automatically once downloaded.

## 2. Prepare the dataset (if not done yet)

```bash
python scripts/prepare_ocr_dataset.py --max 500
```

## 3. Review and correct labels — THE step that decides quality

Open `data/ocr_dataset/ocr_guesses.json` and fix the `ocr_text` field for each
crop. These are pseudo-labels from the stock model: training on them
uncorrected just teaches the model to repeat its own mistakes. Delete the
`ocr_text` value for unreadable crops (empty entries are skipped).

Then build the label files:

```bash
python scripts/build_ocr_labels.py --meta data/ocr_dataset/ocr_guesses.json --out data/ocr_dataset
```

## 4. Train (tracked in MLflow automatically)

```bash
# GPU
python scripts/finetune_ocr.py --gpu 0 --epochs 100

# CPU (slow — consider --epochs 30 for a first run)
python scripts/finetune_ocr.py --epochs 30
```

Watch progress live in another terminal: `mlflow ui` → http://localhost:5000
(experiment: `ocr-carparts-rec`). Interrupted? Add `--resume`.

## 5. Export the inference model

```bash
python scripts/export_ocr_model.py
# → models/ocr_carparts_rec_infer/
```

## 6. Evaluate — baseline vs fine-tuned (your report numbers)

```bash
python scripts/eval_ocr.py
```

Prints exact-match accuracy and character similarity for both models,
saves `perf_results/ocr_eval.json`, and logs the comparison to MLflow.

## 7. Enable in the service

Add to `.env`:

```
OCR_REC_MODEL_DIR=models/ocr_carparts_rec_infer
```

Leave it unset (or empty) to keep using the stock model. The char dict
defaults to `scripts/ocr_finetune/car_parts_dict.txt` (config:
`OCR_REC_CHAR_DICT`).

Verify nothing broke:

```bash
pytest
uvicorn app.main:app --reload --port 8001   # then hit /api/v1/search-by-image
```

## Troubleshooting

- **`inference.pdmodel not found`** in step 6 → step 5 didn't run or failed;
  check `PaddleOCR/output/ocr_carparts_rec/` for `best_accuracy.pdparams`.
- **Garbled recognition output** after enabling → char-dict mismatch; make
  sure `OCR_REC_CHAR_DICT` points at the same dict used for training.
- **Eval shows fine-tuned worse than baseline** → labels in step 3 weren't
  corrected, or too few samples. More corrected labels beats more epochs.
- **CPU training too slow** → reduce `--epochs`, or shrink the dataset for a
  pilot run; results with pretrained weights converge quickly (acc plateaus
  well before epoch 100 on small data).
