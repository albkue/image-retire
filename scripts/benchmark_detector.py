#!/usr/bin/env python3
"""
Benchmark the YOLO detector — run before and after swapping models.

Usage
-----
# 1. Baseline — current YOLOv8 model (real images preferred, synthetic fallback)
python scripts/benchmark_detector.py \
    --model "hf://albkue/car-parts-yolov8/best.pt" \
    --images test_images/ \
    --out benchmark_results/yolov8_baseline.json

# 2. YOLO-World medium (after swap)
python scripts/benchmark_detector.py \
    --model yolov8m-worldv2.pt \
    --images test_images/ \
    --out benchmark_results/yoloworld_medium.json

# 3. Compare the two runs side-by-side
python scripts/benchmark_detector.py \
    --compare benchmark_results/yolov8_baseline.json \
              benchmark_results/yoloworld_medium.json

Place real car-part images in test_images/ for meaningful results.
Synthetic noise images are used as a fallback (latency only, no real detections expected).
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# Force UTF-8 output on Windows so box-drawing characters render correctly
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Allow running from any working directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def _load_images(folder: Path) -> list[tuple[str, np.ndarray]]:
    """Load all JPEG/PNG/WebP images from a folder."""
    from PIL import Image
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    images = []
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() not in exts:
            continue
        try:
            img = Image.open(p).convert("RGB")
            images.append((p.name, np.array(img)))
        except Exception as e:
            print(f"  [skip] {p.name}: {e}")
    return images


def _synthetic_images(n: int = 30) -> list[tuple[str, np.ndarray]]:
    """Return synthetic noise images when no real images are available."""
    rng = np.random.default_rng(42)
    return [
        (f"synthetic_{i:03d}.jpg", rng.integers(30, 220, (640, 640, 3), dtype=np.uint8))
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Stats helpers
# ---------------------------------------------------------------------------

def _pct(values: list[float], p: float) -> float:
    return float(np.percentile(values, p)) if values else 0.0


def _stats(values: list[float]) -> dict:
    if not values:
        return {"mean": 0, "min": 0, "max": 0, "p50": 0, "p90": 0, "p95": 0, "p99": 0}
    return {
        "mean": round(float(np.mean(values)), 3),
        "min":  round(float(np.min(values)),  3),
        "max":  round(float(np.max(values)),  3),
        "p50":  round(_pct(values, 50), 3),
        "p90":  round(_pct(values, 90), 3),
        "p95":  round(_pct(values, 95), 3),
        "p99":  round(_pct(values, 99), 3),
    }


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------

def _resolve_model_path(model_path: str) -> str:
    """Download hf:// models to a local path so Windows paths work correctly."""
    if not model_path.startswith("hf://"):
        return model_path
    # hf://owner/repo/filename  →  hf_hub_download(repo_id, filename)
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("huggingface_hub not installed — run: pip install huggingface_hub", file=sys.stderr)
        sys.exit(1)
    parts = model_path[5:].split("/")          # strip "hf://"
    if len(parts) < 3:
        print(f"Invalid hf:// path: {model_path}", file=sys.stderr)
        sys.exit(1)
    repo_id  = "/".join(parts[:2])             # owner/repo
    filename = "/".join(parts[2:])             # filename (may have subdirs)
    print(f"Downloading {filename} from {repo_id}…")
    local = hf_hub_download(repo_id=repo_id, filename=filename)
    print(f"  Cached at: {local}\n")
    return local


def run_benchmark(
    model_path: str,
    images_dir: Path | None,
    conf_threshold: float,
    min_area_pct: float,
    out_path: Path,
    world_classes: list[str] | None = None,
) -> dict:
    try:
        from pipeline.yolo_detector import YOLOPartDetector
    except ImportError as e:
        print(f"Error: {e}\nRun inside the Docker container or install: pip install ultralytics", file=sys.stderr)
        sys.exit(1)

    model_path = _resolve_model_path(model_path)
    _sep()
    print(f"  Detector Benchmark")
    print(f"  Model    : {model_path}")
    print(f"  Mode     : {'YOLO-World  classes=' + str(world_classes) if world_classes else 'Standard YOLOv8'}")
    print(f"  Images   : {images_dir or 'synthetic (30 noise images)'}")
    print(f"  Conf thr : {conf_threshold}   Min area: {min_area_pct}%")
    print(f"  Output   : {out_path}")
    _sep()

    detector = YOLOPartDetector(
        model_path=model_path,
        confidence_threshold=conf_threshold,
        min_area_pct=min_area_pct,
        world_classes=world_classes or None,
    )

    # Warm-up: trigger lazy model load, exclude from latency stats
    print("\nLoading model (warm-up)…")
    t0 = time.perf_counter()
    detector.detect(np.zeros((64, 64, 3), dtype=np.uint8))
    warmup_ms = round((time.perf_counter() - t0) * 1000, 1)
    print(f"  Done — {warmup_ms} ms\n")

    # Load images
    images: list[tuple[str, np.ndarray]]
    if images_dir and images_dir.exists():
        images = _load_images(images_dir)
        if not images:
            print(f"  [warn] No images found in {images_dir}/ — falling back to synthetic.")
            images = _synthetic_images()
        source = str(images_dir)
    else:
        if images_dir:
            print(f"  [warn] Folder '{images_dir}' not found — using synthetic images.")
        images = _synthetic_images()
        source = "synthetic"

    n = len(images)
    print(f"Running on {n} images…\n")

    per_image: list[dict] = []
    latencies: list[float] = []
    conf_scores: list[float] = []
    category_counts: dict[str, int] = {}

    for i, (filename, arr) in enumerate(images):
        t_start = time.perf_counter()
        result = detector.detect(arr)
        latency_ms = round((time.perf_counter() - t_start) * 1000, 2)
        latencies.append(latency_ms)

        if result:
            conf_scores.append(result.confidence)
            category_counts[result.part_type] = category_counts.get(result.part_type, 0) + 1
            per_image.append({
                "filename":   filename,
                "detected":   True,
                "part_type":  result.part_type,
                "class_name": result.class_name,
                "confidence": round(result.confidence, 4),
                "bbox":       result.bbox,
                "latency_ms": latency_ms,
            })
            tag = f"✓  {result.part_type:<18}  conf={result.confidence:.2f}"
        else:
            per_image.append({
                "filename":   filename,
                "detected":   False,
                "part_type":  None,
                "class_name": None,
                "confidence": 0.0,
                "bbox":       None,
                "latency_ms": latency_ms,
            })
            tag = "✗  (no detection)"

        print(f"  [{i+1:3d}/{n}]  {filename:<35}  {tag}  {latency_ms:.0f} ms")

    # Aggregate
    n_detected = sum(1 for r in per_image if r["detected"])

    result_doc = {
        "metadata": {
            "model":              model_path,
            "timestamp":          datetime.now(timezone.utc).isoformat(),
            "images_source":      source,
            "total_images":       n,
            "conf_threshold":     conf_threshold,
            "min_area_pct":       min_area_pct,
        },
        "summary": {
            "detected":           n_detected,
            "not_detected":       n - n_detected,
            "detection_rate":     round(n_detected / n, 4) if n else 0,
            "null_rate":          round((n - n_detected) / n, 4) if n else 1,
            "confidence":         _stats(conf_scores),
            "latency_ms":         _stats(latencies),
            "model_warmup_ms":    warmup_ms,
        },
        "category_distribution": dict(
            sorted(category_counts.items(), key=lambda x: -x[1])
        ),
        "per_image": per_image,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result_doc, indent=2), encoding="utf-8")

    # Print summary
    s = result_doc["summary"]
    print(f"\n{'─'*60}")
    print(f"  SUMMARY")
    print(f"{'─'*60}")
    print(f"  Total images   : {n}")
    print(f"  Detected       : {n_detected}  ({s['detection_rate']*100:.1f}%)")
    print(f"  Not detected   : {n - n_detected}  ({s['null_rate']*100:.1f}%)")
    if conf_scores:
        c = s["confidence"]
        print(f"  Confidence     : avg={c['mean']}  min={c['min']}  max={c['max']}")
    lat = s["latency_ms"]
    print(f"  Latency (ms)   : p50={lat['p50']}  p90={lat['p90']}  p99={lat['p99']}")
    print(f"  Model warmup   : {warmup_ms} ms")

    if category_counts:
        print(f"\n  Category distribution:")
        max_count = max(category_counts.values())
        for cat, count in sorted(category_counts.items(), key=lambda x: -x[1]):
            bar = "█" * int(count / max_count * 30)
            print(f"    {cat:<20}  {count:4d}  {bar}")

    print(f"\n  Saved → {out_path}\n")
    return result_doc


# ---------------------------------------------------------------------------
# Compare two benchmark runs
# ---------------------------------------------------------------------------

def compare_benchmarks(path_a: Path, path_b: Path) -> None:
    a = json.loads(path_a.read_text(encoding="utf-8"))
    b = json.loads(path_b.read_text(encoding="utf-8"))

    ma = a["metadata"]["model"]
    mb = b["metadata"]["model"]
    sa = a["summary"]
    sb = b["summary"]

    def _row(label: str, key_path: list[str], fmt: str = ".3f", pct: bool = False) -> str:
        va = _nested(sa, key_path)
        vb = _nested(sb, key_path)
        if va is None or vb is None:
            return f"  {label:<22}  n/a"
        delta = vb - va
        sign  = "+" if delta >= 0 else ""
        arrow = "↑" if delta > 0.0001 else ("↓" if delta < -0.0001 else "→")
        if pct:
            return (f"  {label:<22}  {va*100:6.1f}%  →  {vb*100:6.1f}%"
                    f"   ({sign}{delta*100:.1f}%) {arrow}")
        return (f"  {label:<22}  {va:{fmt}}  →  {vb:{fmt}}"
                f"   ({sign}{delta:{fmt}}) {arrow}")

    _sep()
    print(f"  COMPARISON")
    _sep()
    print(f"  A : {ma}")
    print(f"  B : {mb}")
    print(f"{'─'*70}")
    print(_row("Detection rate",    ["detection_rate"],        pct=True))
    print(_row("Null rate",         ["null_rate"],             pct=True))
    print(_row("Confidence avg",    ["confidence", "mean"]))
    print(_row("Confidence p50",    ["confidence", "p50"]))
    print(_row("Latency p50 ms",    ["latency_ms", "p50"],     fmt=".1f"))
    print(_row("Latency p90 ms",    ["latency_ms", "p90"],     fmt=".1f"))
    print(_row("Latency p99 ms",    ["latency_ms", "p99"],     fmt=".1f"))

    # Category diff
    cats_a = a.get("category_distribution", {})
    cats_b = b.get("category_distribution", {})
    all_cats = sorted(set(cats_a) | set(cats_b))
    if all_cats:
        print(f"\n  Category distribution  (A → B):")
        for cat in all_cats:
            va = cats_a.get(cat, 0)
            vb = cats_b.get(cat, 0)
            delta = vb - va
            sign  = "+" if delta >= 0 else ""
            arrow = "↑" if delta > 0 else ("↓" if delta < 0 else "→")
            print(f"    {cat:<20}  {va:4d} → {vb:4d}   ({sign}{delta}) {arrow}")

    print()


def _nested(d: dict, keys: list[str]):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _sep():
    print(f"\n{'='*70}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Benchmark YOLO detector. Run with --compare to diff two result files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--model", default="hf://albkue/car-parts-yolov8/best.pt",
        help="Model path or HuggingFace URL  (default: current YOLOv8 model)"
    )
    parser.add_argument(
        "--images", type=Path, default=None,
        help="Folder of test images. Omit to use 30 synthetic noise images."
    )
    parser.add_argument(
        "--out", type=Path, default=Path("benchmark_results/baseline.json"),
        help="Output JSON path  (default: benchmark_results/baseline.json)"
    )
    parser.add_argument(
        "--conf", type=float, default=0.5,
        help="YOLO confidence threshold  (default: 0.5)"
    )
    parser.add_argument(
        "--min-area", type=float, default=2.0,
        help="Min detection area as %% of image  (default: 2.0)"
    )
    parser.add_argument(
        "--world-classes", nargs="+", metavar="CLASS",
        default=None,
        help="Enable YOLO-World mode with these text-prompt classes (e.g. --world-classes bumper door glass engine)"
    )
    parser.add_argument(
        "--compare", nargs=2, type=Path, metavar=("A", "B"),
        help="Compare two benchmark JSON files instead of running a benchmark"
    )

    args = parser.parse_args()

    if args.compare:
        a_path, b_path = args.compare
        for p in (a_path, b_path):
            if not p.exists():
                print(f"Error: file not found: {p}", file=sys.stderr)
                sys.exit(1)
        compare_benchmarks(a_path, b_path)
    else:
        run_benchmark(
            model_path=args.model,
            images_dir=args.images,
            conf_threshold=args.conf,
            min_area_pct=args.min_area,
            out_path=args.out,
            world_classes=args.world_classes,
        )


if __name__ == "__main__":
    main()
