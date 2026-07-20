# Git Push Guide

## Push to GitHub ✓

### Modified files (already tracked)
| File | Why |
|------|-----|
| `Dockerfile` | Fixed CPU torch, removed duplicate installs |
| `docker-compose.yaml` | Updated with HF model URL, removed unused build arg |
| `app/config.py` | Added API_KEY setting |
| `app/main.py` | Added API key middleware |
| `requirements.txt` | Removed dev tools (pytest, ruff) |
| `.env.example` | Updated YOLO_MODEL to HF Hub URL |
| `scripts/train_model.py` | Training script |
| `tests/test_merger_dynamic_weights.py` | Tests |

### New files (untracked — need to add)
| File | Why |
|------|-----|
| `.dockerignore` | Required for Docker builds |
| `requirements-dev.txt` | Teammates need this for local dev setup |
| `DEPLOYMENT.md` | Deployment instructions for your senior |
| `scripts/generate_ap50_chart.py` | Chart generation script |

### Git command
```bash
git add Dockerfile docker-compose.yaml app/config.py app/main.py requirements.txt .env.example scripts/train_model.py tests/test_merger_dynamic_weights.py
git add .dockerignore requirements-dev.txt DEPLOYMENT.md scripts/generate_ap50_chart.py
git commit -m "Add API key auth, fix Dockerfile, wire HF model URL"
git push origin main
```

---

## Keep to Yourself — Do NOT Push ✗

| File | Why |
|------|-----|
| `.env` | Contains real secrets — API_KEY, ROBOFLOW_API_KEY |
| `CODEBASE_REVIEW.md` | AI-generated review doc, not source code |
| `scripts/ap50_per_class.png` | Generated image file, not source code |
| `scripts/demo_talking_points.txt` | Personal presentation notes |

---

## Already Handled by .gitignore (Auto-excluded)

| Path | Why |
|------|-----|
| `.env` | Real secrets |
| `*.pt` / `*.pth` / `*.onnx` | Model weights (hosted on HF Hub instead) |
| `ml_datasets/` | Large training images |
| `runs/` | Training output |
| `data/` | FAISS index |
| `__pycache__/` | Python cache |
| `.venv/` / `venv/` | Virtual environments |

---

## Quick Rule

> If it contains secrets, is auto-generated, or is personal notes — keep it local.
> Everything else that helps someone else run or understand the project — push it.
