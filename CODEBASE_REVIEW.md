# ML Service — Codebase Review

> Generated: 2026-05-06

---

## Overview

This is a **machine learning-powered image search service for automotive parts**. Users upload a photo of a car part and receive ranked product matches from a catalog. The service combines four AI models with a dual FAISS vector index and a catalog metadata API.

**Core technique**: Hybrid multi-modal search using vision (image embeddings + object detection), text (OCR extraction + semantic embeddings), and catalog metadata — merged with dynamic confidence-based weighting.

---

## Directory Structure

```
ml_service/
├── app/                        # FastAPI application
│   ├── main.py                 # Entry point, lifespan, CORS
│   ├── config.py               # Environment settings (pydantic-settings)
│   └── api/
│       ├── endpoints.py        # All REST routes (~720 lines)
│       └── schemas.py          # Pydantic request/response models
│
├── pipeline/                   # ML inference components
│   ├── yolo_detector.py        # YOLOv8 object detection
│   ├── embedding.py            # CLIP image embeddings (768-dim)
│   ├── text_embedding.py       # BGE-M3 text embeddings (1024-dim)
│   ├── ocr_extractor.py        # PaddleOCR brand/part-number extraction
│   ├── preprocessor.py         # Image validation (magic bytes, EXIF, quality)
│   ├── adaptive_preprocessor.py# Adaptive brightness/contrast/noise correction
│   └── brand_matcher.py        # Fuzzy brand matching (50+ known brands)
│
├── search/                     # Search and indexing
│   ├── faiss_index.py          # Dual HNSW indices (image + text)
│   ├── catalog_client.py       # Async HTTP client for main catalog API
│   └── merger.py               # Dynamic α/β/γ weighted result merging
│
├── tests/                      # Unit test suite
│   ├── conftest.py             # Autouse fixtures — mocks all ML models
│   ├── test_validate_image.py
│   ├── test_brand_matcher.py
│   ├── test_pipeline.py
│   └── test_merger_dynamic_weights.py
│
├── scripts/                    # Utility and training scripts
│   ├── train_model.py          # YOLOv8 training
│   ├── build_product_index.py  # Build dual FAISS indices from catalog
│   ├── download_datasets.py    # Pull datasets from Roboflow
│   ├── merge_datasets.py       # Combine multiple YOLO datasets
│   ├── generate_ap50_chart.py  # Training metrics visualization
│   └── test_service.py         # Manual service smoke-test
│
├── ml_datasets/                # YOLO training datasets (6 datasets)
├── models/                     # Trained model weights (placeholder)
├── data/                       # Runtime FAISS indices and metadata
├── runs/                       # Training runs output
├── Dockerfile
├── docker-compose.yaml
├── requirements.txt
├── .env.example
├── pytest.ini
└── .github/workflows/
    ├── ci.yml                  # Lint + unit tests + docker build
    └── docker-publish.yml      # Tag-based publish to Docker Hub
```

---

## ML Models

| Model | Library | Purpose | Output |
|---|---|---|---|
| **YOLOv8** | Ultralytics | Detect auto part category and bounding box | Part type, confidence, bbox |
| **CLIP ViT-L/14** | Transformers | Image semantic embedding | 768-dim L2-normalized vector |
| **BGE-M3** | sentence-transformers | Text semantic embedding from OCR | 1024-dim inner-product vector |
| **PaddleOCR** | paddleocr | Extract brand names and part numbers from image | Text lines with confidence scores |

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/v1/search-by-image` | Main search — upload image, get ranked results |
| `POST` | `/api/v1/index-product` | Add a single product to the FAISS index |
| `POST` | `/api/v1/rebuild-index` | Rebuild both indices from catalog (background task) |
| `GET` | `/api/v1/index/stats` | FAISS index statistics |
| `GET` | `/api/v1/health/catalog` | Catalog API connectivity check |
| `GET` | `/api/v1/brands` | List all recognized brands |
| `GET` | `/api/v1/categories` | List all detectable part categories |
| `GET` | `/` | Service info |
| `GET` | `/health` | Health check |

### Search Pipeline (step-by-step)

```
1. Validate image   (magic bytes, size limit, decompression bomb, EXIF strip)
2. Adaptive preprocess (brightness / contrast / noise correction)
3. Parallel:
   ├─ YOLO @ 640×640  → part_type, confidence, bbox
   └─ PaddleOCR @ 1280×1280 sharpened → text lines, brand, part number
4. CLIP embed cropped bbox (15% padding) or 70% center crop fallback
5. Dual FAISS search
   ├─ Image index  (k = top_k × 2)
   └─ Text index   (k = top_k × 2, only if OCR text found)
6. Catalog metadata search (category + brand + part number)
7. Merge with dynamic weights:
   ├─ High-confidence OCR (≥ 0.5): α=0.40  β=0.40  γ=0.20
   └─ Low-confidence OCR  (< 0.5): α=0.75  β=0.00  γ=0.25
8. Re-rank top_k, fetch names, return results
```

---

## Key Dependencies

```
fastapi==0.121.1          # Web framework
uvicorn==0.38.0           # ASGI server
torch==2.2.0              # Deep learning backend
ultralytics==8.3.0        # YOLOv8
transformers==4.40.0      # CLIP
sentence-transformers==3.0.1 # BGE-M3
paddleocr==2.8.0          # OCR
faiss-cpu==1.8.0          # Vector index (swap to faiss-gpu for NVIDIA)
httpx==0.28.1             # Async HTTP client
thefuzz>=0.19.0           # Fuzzy brand matching
pydantic-settings==2.12.0 # Config management
ruff>=0.14.0              # Linter
pytest==9.0.1             # Test framework
pytest-xdist==3.6.1       # Parallel tests
```

---

## Testing

- **Framework**: pytest with autouse mock fixtures (all ML models mocked — no GPU needed in CI)
- **Markers**: `integration` (excluded from CI), `slow`
- **Test files**: 4 test modules, ~200 test cases

```bash
pytest                        # all tests
pytest -m "not integration"   # unit tests only (CI)
pytest -xvs                   # stop on first fail, verbose
```

---

## Docker / Deployment

**Dockerfile**
- Base: `python:3.11-slim-bookworm`
- Port: `8001`
- Health check: `GET /health` every 30 s
- Build arg `SKIP_MODEL_DOWNLOAD` skips model pre-download (used in CI)

**Docker Compose**
- Mounts `./models` and `./data` as volumes
- Loads `.env` for configuration
- GPU support present but commented out

**CI/CD** (`.github/workflows/`)
- `ci.yml`: lint (Ruff) → unit tests → docker build on every push/PR
- `docker-publish.yml`: tag-based push to Docker Hub (`reaksa7236/image-search`) with `dev-*`, `stg-*`, `prod-*` tags

---

## Issues Found

### High Priority

| # | File | Issue |
|---|---|---|
| 1 | `.env` | `YOLO_MODEL` set to an **absolute Windows path** — will break in Docker/Linux |
| 2 | `.env` | `ROBOFLOW_API_KEY` is a real secret — confirm `.env` is not committed (it is git-ignored, but `.env.example` should have a placeholder) |

### Medium Priority

| # | File | Issue |
|---|---|---|
| 3 | `docker-compose.yaml` vs `.env` | `FAISS_INDEX_PATH` is a relative path in `.env` (`./data/...`) but absolute in compose (`/app/data/...`) — inconsistency can cause index load/save failures |
| 4 | `app/api/endpoints.py` | Catalog API failures are silently caught and return empty results — graceful degradation but not documented; callers get no warning |
| 5 | `pipeline/embedding.py` | `EMBEDDING_DIMENSION=768` is hardcoded. If `CLIP_MODEL` is changed to a different variant, FAISS index creation will fail with no clear error |
| 6 | `app/api/endpoints.py` | `text_results` is empty when OCR fails — no fallback or warning surfaced to the caller |

### Low Priority

| # | File | Issue |
|---|---|---|
| 7 | `app/main.py`, `pipeline/ocr_extractor.py` | Windows-specific env vars (`KMP_DUPLICATE_LIB_OK`, `FLAGS_use_mkldnn`) — investigate root cause before production deployment on Linux |
| 8 | `app/api/endpoints.py` | All OCR lines joined with spaces — sentence context lost; could hurt brand/part-number extraction accuracy |
| 9 | `app/api/endpoints.py` | No rate limiting or authentication on any endpoint |
| 10 | `pipeline/brand_matcher.py` | If `thefuzz` is not installed, fuzzy matching is silently disabled with only a log warning |

---

## Statistics

| Metric | Value |
|---|---|
| Python modules | 35+ |
| Lines of code (approx.) | 4,000+ |
| API endpoints | 9 |
| Test cases (approx.) | 200 |
| ML models | 4 |
| Auto part categories | 50+ |
| Known brands | 50+ |
| Training datasets | 6 |
