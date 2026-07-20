# MLOps Blueprint — Automotive Image Search

The MLOps layers for this service, what implements each one, and the release
flow that ties them together. Referenced by `DVC.md` (layer 2).

## Layers

| # | Layer | Implementation | Doc |
|---|---|---|---|
| 1 | CI/CD | GitHub Actions: lint + mocked tests + docker build (`ci.yml`); tag-driven publish dev/stg/prod (`docker-publish.yml`) | `CICD.md` |
| 2 | Data & artifact versioning | DVC + Google Drive remote; dataset tracked as `ml_datasets.tar.gz`; `models/` and FAISS index tracked once they exist | `DVC.md` |
| 3 | Experiment tracking | MLflow — OCR fine-tuning (`scripts/finetune_ocr.py`, experiment `ocr-carparts-rec`) and YOLO training (`scripts/train_model.py`, experiment `car-parts-detection`) | `OCR_FINETUNE_RUNBOOK.md` |
| 4 | Evaluation gate | `scripts/eval_gate.py` vs committed baseline in `eval_baselines/`; CI workflow `model-eval.yml` | this file, `CICD.md` |
| 5 | Serving observability | Prometheus `/metrics` (request metrics via instrumentator + model-quality metrics from `SearchPipeline`), structured JSON logs, request IDs, `/health` + `/ready` probes | — |
| 6 | Data feedback loop | Low-confidence searches logged to `data/unknown_parts/` (image + metadata JSON) for labeling and dataset growth | — |

## Model-quality metrics (drift signals)

Exported from `app/services/search_pipeline.py` on `/metrics`:

| Metric | Type | Watch for |
|---|---|---|
| `ml_search_detection_method_total{method}` | counter | Rising `clip_only` share → YOLO failing on live traffic |
| `ml_search_query_confidence` | histogram | Distribution shifting left → detector/OCR degrading |
| `ml_search_top_result_score` | histogram | Falling top scores → index staleness or embedding drift |
| `ml_search_no_match_total` | counter | Rising rate → catalog gaps or out-of-distribution queries |

Example alert heuristics (Prometheus):

```promql
# clip_only share above 40% over 1h — detector is missing most parts
sum(rate(ml_search_detection_method_total{method="clip_only"}[1h]))
  / sum(rate(ml_search_detection_method_total[1h])) > 0.4

# no-match rate above 20% over 1h
rate(ml_search_no_match_total[1h])
  / sum(rate(ml_search_detection_method_total[1h])) > 0.2
```

## Model release flow

```
1. Train:      python scripts/train_model.py --dataset custom --name car_parts_v2
               → MLflow run logged (params, mAP50, best.pt artifact)

2. Benchmark:  python scripts/benchmark_detector.py \
                 --model runs/detect/car_parts_v2/weights/best.pt \
                 --out benchmark_results/candidate.json

3. Gate:       python scripts/eval_gate.py --candidate benchmark_results/candidate.json
               → FAIL: stop, investigate (gate rules in scripts/eval_gate.py)
               → PASS: continue

4. Promote:    python scripts/eval_gate.py --candidate benchmark_results/candidate.json --promote
               git add eval_baselines/detector_baseline.json

5. Version:    cp runs/detect/car_parts_v2/weights/best.pt models/car_parts_v2.pt
               dvc add models && git add models.dvc
               git commit -m "Release car_parts_v2 model"
               git tag model-v2.0 && dvc push

6. Ship:       git tag prod-vX.Y.Z && git push --tags
               → docker-publish workflow builds and pushes the image
```

The eval gate (step 3) is enforced by convention locally and by the
`model-eval.yml` workflow in CI. Hosted CI runners cannot produce candidate
benchmarks themselves (no dataset/model access — the DVC Drive remote needs an
interactive OAuth); they validate committed baselines and gate any candidate
JSON that is committed or produced by a self-hosted runner.

## Known gaps (future layers)

- **Pinned serving model**: the service pulls `YOLO_MODEL` from HuggingFace at
  startup; switch to the DVC-tracked `models/` artifact so a release maps to an
  exact model version (prerequisite for true rollbacks).
- **Index rebuild automation**: `POST /rebuild-index` is manual and in-process;
  see `docs/adr/ADR-001-externalize-vector-index.md`.
- **Active-learning loop closure**: nothing consumes `data/unknown_parts/` yet —
  needs a labeling pass → dataset merge → `dataset-v1.x` retrain cadence.
- **Dashboards/alerts**: metrics exist; Grafana dashboard and alert rules do not.
