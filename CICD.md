# ML Service — CI/CD Workflow

## Overview

Three GitHub Actions workflows handle the full pipeline:

| Workflow | File | Trigger | Purpose |
|---|---|---|---|
| CI | `ci.yml` | Push / PR to `main` | Lint, test, validate Docker build |
| Docker Publish | `docker-publish.yml` | Git tag push | Build and push image to Docker Hub |
| Model Eval Gate | `model-eval.yml` | Manual / PR touching baselines | Block model quality regressions (see `MLOPS.md`) |

```
Developer
  │
  ├─ push / PR to main ──► CI workflow
  │                          ├─ Lint (Ruff)
  │                          ├─ Unit tests (pytest)
  │                          └─ Docker build check (no push)
  │
  └─ git tag dev-v* ────► Docker Publish workflow
     git tag stg-v*           ├─ Build image
     git tag prod-v*          └─ Push to Docker Hub (reaksa7236/image-search)
```

---

## Workflow 1 — CI (`ci.yml`)

### When it runs
- Every push to `main`
- Every pull request targeting `main`
- If two runs are triggered at the same time for the same branch, the older one is cancelled automatically (`concurrency` setting)

### Jobs

#### `lint-and-test`
```

Checkout → Setup Python 3.11 → pip install -r requirements-dev.txt → Ruff → pytest
```

- **Ruff** checks all `.py` files for style and import errors
- **pytest** runs only unit tests — integration tests are excluded via `-m "not integration"`
- ML models (YOLO, CLIP, PaddleOCR, FAISS) are mocked in `tests/conftest.py` so no GPU or internet access is needed

#### `docker-build` (runs after `lint-and-test` passes)
```
Checkout → Setup Buildx → Build image (no push)
```

- Builds the Docker image with `SKIP_MODEL_DOWNLOAD=true` to avoid downloading HuggingFace models in CI
- Uses GitHub Actions layer cache (`type=gha`) to speed up repeated builds
- **Does not push** — this is validation only

---

## Workflow 2 — Docker Publish (`docker-publish.yml`)

### When it runs
Only when you push a Git tag matching one of these patterns:

| Tag pattern | Environment | Docker Hub tags produced |
|---|---|---|
| `dev-v1.2.3` | Development | `reaksa7236/image-search:dev-1.2.3` + `:master` |
| `stg-v1.2.3` | Staging | `reaksa7236/image-search:stg-1.2.3` + `:testing` |
| `prod-v1.2.3` | Production | `reaksa7236/image-search:prod-1.2.3` + `:production` |

### How to trigger a release

```bash
# Deploy to dev
git tag dev-v1.0.0
git push origin dev-v1.0.0

# Deploy to staging
git tag stg-v1.0.0
git push origin stg-v1.0.0

# Deploy to production
git tag prod-v1.0.0
git push origin prod-v1.0.0
```

### Steps inside the workflow
1. Checkout code
2. Setup Docker Buildx
3. Login to Docker Hub using `DOCKER_USERNAME` / `DOCKER_PASSWORD` secrets
4. Parse the tag to extract environment and version number
5. Build the image and push both a versioned tag and a rolling alias (`master` / `testing` / `production`)

---

## Required GitHub Secrets

Go to your repository → **Settings → Secrets and variables → Actions → New repository secret**

| Secret name | Value |
|---|---|
| `DOCKER_USERNAME` | Your Docker Hub username (`reaksa7236`) |
| `DOCKER_PASSWORD` | Your Docker Hub password or access token |

> Use a Docker Hub **Access Token** (not your password) — create one at hub.docker.com → Account Settings → Security.

---

## Running Tests Locally

```bash
# Install dev dependencies
pip install -r requirements-dev.txt

# Run unit tests only (same as CI)
pytest -m "not integration" -v

# Run all tests including integration (requires real models loaded)
pytest -v

# Lint check (same as CI)
ruff check .

# Auto-fix lint issues
ruff check . --fix
```

---

## How Tests Work Without Real Models

`tests/conftest.py` automatically mocks all heavy dependencies before each test:

| Library | Mocked with |
|---|---|
| `ultralytics.YOLO` | `MagicMock` |
| `transformers.CLIPModel` | `MagicMock` returning fake 512-dim embeddings |
| `sentence_transformers.SentenceTransformer` | `MagicMock` |
| `paddleocr.PaddleOCR` | `MagicMock` |
| `faiss` | Custom `MockFAISSIndex` with real search behaviour |

Tests marked `@pytest.mark.integration` are skipped in CI and run only locally when real models are available.

---

## Docker Image Tags Reference

| Tag | Meaning | Use on |
|---|---|---|
| `:master` | Latest dev build | Dev server |
| `:dev-x.y.z` | Specific dev version | Dev server rollback |
| `:testing` | Latest staging build | Staging server |
| `:stg-x.y.z` | Specific staging version | Staging rollback |
| `:production` | Latest production build | Production server |
| `:prod-x.y.z` | Specific production version | Production rollback |

Pull the image on your server:

```bash
# Pull latest production
docker pull reaksa7236/image-search:production

# Run it
docker run -d \
  --name ml-service \
  -p 8001:8001 \
  --env-file .env \
  -v ml_data:/app/data \
  reaksa7236/image-search:production
```

---

## Typical Release Flow

```
1. Develop on feature branch
2. Open PR to main  →  CI runs (lint + test + docker build check)
3. Merge PR to main →  CI runs again on main
4. git tag dev-v1.x.x && git push origin dev-v1.x.x
                     →  Docker Publish pushes :dev-1.x.x + :master
5. Test on dev server
6. git tag stg-v1.x.x && git push origin stg-v1.x.x
                     →  Docker Publish pushes :stg-1.x.x + :testing
7. QA on staging
8. git tag prod-v1.x.x && git push origin prod-v1.x.x
                     →  Docker Publish pushes :prod-1.x.x + :production
9. Pull :production on server and restart container
```

## Model Release Flow (when the release changes model weights)

Before tagging a release that ships a new/retrained model, run the evaluation
gate locally — it blocks quality regressions against the committed baseline:

```bash
# 1. Benchmark the candidate model
python scripts/benchmark_detector.py \
    --model runs/detect/car_parts_v2/weights/best.pt \
    --out benchmark_results/candidate.json

# 2. Gate it (exits non-zero on regression)
python scripts/eval_gate.py --candidate benchmark_results/candidate.json

# 3. On pass, promote the candidate as the new baseline and commit it
python scripts/eval_gate.py --candidate benchmark_results/candidate.json --promote
git add eval_baselines/detector_baseline.json
```

Gate rules and thresholds: `scripts/eval_gate.py`. Full model release
procedure (DVC tracking, MLflow, tagging): `MLOPS.md`.
