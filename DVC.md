# Data & Artifact Versioning (DVC)

This is layer 2 of the MLOps blueprint (see `MLOPS.md`):
versioning datasets, trained models, and FAISS indices alongside Git, without
committing large binaries into the repo.

## What's tracked

| Artifact | Path | Tracked by DVC? | Notes |
|---|---|---|---|
| Raw + merged training datasets | `ml_datasets.tar.gz` | Yes (`ml_datasets.tar.gz.dvc`) | 2.65GB. Tracked as a single archive, not the raw directory — see "Why a tar archive" below. |
| Trained car-parts model weights | `models/` | Not yet | Empty until a model is trained (see `models/README.md`). `dvc add models` once weights exist. |
| FAISS index | `data/faiss_index/` | Not yet | Empty placeholder until `scripts/build_product_index.py` produces a real index. `dvc add data/faiss_index` once built. |
| Base/pretrained YOLO checkpoints (`yolo*.pt` at repo root) | repo root | No | Stock Ultralytics releases, freely re-downloadable — not project artifacts, intentionally excluded from versioning. |

### Why a tar archive, not the raw directory

`ml_datasets/` contains 128,793 individual files. DVC's Google Drive remote
makes one Drive API call per file, and Drive's free-tier API quota cannot
sustain that — pushing the raw directory failed outright with quota errors
after only ~20k files. Archiving into one `ml_datasets.tar.gz` turns the
push into a single upload, which works reliably on Drive's quota.

Trade-off: after `dvc pull`, you must extract the archive before the
dataset/training scripts can use it:

```bash
dvc pull
tar -xzf ml_datasets.tar.gz
```

If `models/` or `data/faiss_index/` ever grow to a large number of small
files, apply the same archive pattern to them before `dvc add`.

The runtime service does not read local model weights — it pulls
`YOLO_MODEL` from Hugging Face (`app/config.py`) at startup. DVC-tracked
weights in `models/` are for training/experiment artifacts, not the serving
path, until that config is changed to point at a local versioned model.

## Remote storage

Remote: Google Drive (`gdrive`), configured in `.dvc/config`.

First-time push from a new machine triggers an OAuth browser flow tied to
the Google account that owns the Drive folder — this must be done
interactively by a developer, it cannot be scripted/automated in CI.

```bash
dvc remote add -d gdrive_storage gdrive://<FOLDER_ID>
git add .dvc/config
git commit -m "Configure DVC Google Drive remote"
```

## Version naming convention

DVC itself content-addresses every `dvc add` by MD5 hash (see the `.dvc`
files), so the actual versioning mechanism is **Git tags on commits that
change a `.dvc` file**. Use this tag format:

```
<artifact>-v<major>.<minor>
```

| Artifact | Tag prefix | Example |
|---|---|---|
| Dataset snapshot | `dataset-v` | `dataset-v1.0` |
| Trained model | `model-v` | `model-v1.0` |
| FAISS index build | `index-v` | `index-v1.0` |

Bump **major** on a new data source, retraining run, or rebuild that changes
embedding dimensionality or model version. Bump **minor** for incremental
additions (e.g. a few new product images) that don't change the
pipeline/model itself.

Tag right after committing the updated `.dvc` file:

```bash
git add ml_datasets.tar.gz.dvc
git commit -m "Add brake-pad-vpcfl images to dataset"
git tag dataset-v1.1
git push && git push --tags
```

## Day-to-day workflow

```bash
# Pull the dataset/model/index referenced by the current git commit
dvc pull
tar -xzf ml_datasets.tar.gz     # only needed for the dataset archive

# After changing the dataset: edit ml_datasets/, then re-archive
tar -czf ml_datasets.tar.gz ml_datasets
dvc add ml_datasets.tar.gz      # or: models / data/faiss_index (no archiving needed for those)
git add ml_datasets.tar.gz.dvc
git commit -m "..."
git tag dataset-v1.1            # see naming convention above
dvc push
git push && git push --tags
```

`dvc status` shows whether the working copy is ahead of what's tracked.
`dvc add` is idempotent — running it again with no changes is a no-op.

## Setup for a new clone

```bash
pip install -r requirements-dev.txt   # includes dvc[gdrive]
dvc pull                              # downloads ml_datasets.tar.gz etc. from Google Drive
tar -xzf ml_datasets.tar.gz           # extract to get ml_datasets/
```
