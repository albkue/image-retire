#!/usr/bin/env python
"""Model evaluation gate — fail the release when quality regresses.

Compares a candidate benchmark (produced by scripts/benchmark_detector.py)
against the committed baseline in eval_baselines/. Exits non-zero when any
gate rule fails, so it can be used in CI or as a pre-release check.

Usage:
    # Benchmark the candidate model first
    python scripts/benchmark_detector.py --model runs/detect/car_parts_v2/weights/best.pt \
        --out benchmark_results/candidate.json

    # Run the gate (uses the committed baseline by default)
    python scripts/eval_gate.py --candidate benchmark_results/candidate.json

    # Candidate passed and is being released → promote it as the new baseline
    python scripts/eval_gate.py --candidate benchmark_results/candidate.json --promote
    git add eval_baselines/detector_baseline.json && git commit -m "Promote model baseline"

Gate rules (tunable via CLI flags):
    - detection_rate must not drop more than --max-detection-drop (absolute)
    - mean confidence must not drop more than --max-confidence-drop (absolute)
    - p95 latency must not grow more than --max-latency-increase (relative)
"""
import argparse
import json
import sys
from pathlib import Path

DEFAULT_BASELINE = Path("eval_baselines/detector_baseline.json")


def load_summary(path: Path) -> dict:
    """Load a benchmark document and return its summary block."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    if "summary" not in doc:
        raise ValueError(f"{path} has no 'summary' block — not a benchmark_detector.py output?")
    return doc["summary"]


def evaluate_gate(
    baseline: dict,
    candidate: dict,
    max_detection_drop: float = 0.02,
    max_confidence_drop: float = 0.05,
    max_latency_increase: float = 0.25,
) -> list:
    """Compare candidate summary against baseline summary.

    Returns a list of (rule, baseline_value, candidate_value, passed) tuples.
    """
    results = []

    # Detection rate: absolute drop
    base_dr = baseline["detection_rate"]
    cand_dr = candidate["detection_rate"]
    results.append((
        f"detection_rate drop <= {max_detection_drop:.3f}",
        base_dr, cand_dr,
        (base_dr - cand_dr) <= max_detection_drop,
    ))

    # Mean confidence: absolute drop
    base_conf = baseline["confidence"]["mean"]
    cand_conf = candidate["confidence"]["mean"]
    results.append((
        f"mean confidence drop <= {max_confidence_drop:.3f}",
        base_conf, cand_conf,
        (base_conf - cand_conf) <= max_confidence_drop,
    ))

    # P95 latency: relative increase
    base_lat = baseline["latency_ms"]["p95"]
    cand_lat = candidate["latency_ms"]["p95"]
    allowed = base_lat * (1 + max_latency_increase)
    results.append((
        f"p95 latency <= {allowed:.1f} ms (baseline {base_lat:.1f} +{max_latency_increase:.0%})",
        base_lat, cand_lat,
        cand_lat <= allowed,
    ))

    return results


def promote(candidate_path: Path, baseline_path: Path) -> None:
    """Write the candidate's metadata+summary as the new committed baseline."""
    doc = json.loads(candidate_path.read_text(encoding="utf-8"))
    baseline = {
        "_comment": (
            "Committed detector quality baseline for scripts/eval_gate.py. "
            "Update via: python scripts/eval_gate.py --candidate <new_benchmark.json> --promote"
        ),
        "metadata": doc.get("metadata", {}),
        "summary": doc["summary"],
    }
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_path.write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    print(f"Promoted {candidate_path} → {baseline_path}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--candidate", type=Path, required=True,
                        help="Candidate benchmark JSON (benchmark_detector.py output)")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE,
                        help=f"Baseline JSON (default: {DEFAULT_BASELINE})")
    parser.add_argument("--max-detection-drop", type=float, default=0.02,
                        help="Max allowed absolute drop in detection_rate (default: 0.02)")
    parser.add_argument("--max-confidence-drop", type=float, default=0.05,
                        help="Max allowed absolute drop in mean confidence (default: 0.05)")
    parser.add_argument("--max-latency-increase", type=float, default=0.25,
                        help="Max allowed relative increase in p95 latency (default: 0.25)")
    parser.add_argument("--promote", action="store_true",
                        help="If the gate passes, write the candidate as the new baseline")
    args = parser.parse_args()

    baseline = load_summary(args.baseline)
    candidate = load_summary(args.candidate)

    results = evaluate_gate(
        baseline, candidate,
        max_detection_drop=args.max_detection_drop,
        max_confidence_drop=args.max_confidence_drop,
        max_latency_increase=args.max_latency_increase,
    )

    print("=" * 72)
    print(f"  EVAL GATE   baseline={args.baseline}   candidate={args.candidate}")
    print("-" * 72)
    all_passed = True
    for rule, base_val, cand_val, passed in results:
        status = "PASS" if passed else "FAIL"
        all_passed &= passed
        # ASCII arrow — Windows consoles often use cp1252 and choke on Unicode
        print(f"  [{status}]  {rule:<55}  {base_val:.3f} -> {cand_val:.3f}")
    print("=" * 72)

    if not all_passed:
        print("\nGate FAILED — candidate model regresses against the baseline.")
        return 1

    print("\nGate PASSED.")
    if args.promote:
        promote(args.candidate, args.baseline)
    return 0


if __name__ == "__main__":
    sys.exit(main())
