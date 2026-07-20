"""Unit tests for the model evaluation gate (scripts/eval_gate.py)."""
import json
from pathlib import Path

import pytest

from scripts.eval_gate import evaluate_gate, load_summary, promote


def _summary(detection_rate=0.87, mean_conf=0.95, p95_latency=127.0):
    return {
        "detection_rate": detection_rate,
        "confidence": {"mean": mean_conf},
        "latency_ms": {"p95": p95_latency},
    }


class TestEvaluateGate:
    def test_identical_summaries_pass(self):
        base = _summary()
        results = evaluate_gate(base, dict(base))
        assert all(passed for *_, passed in results)

    def test_improvement_passes(self):
        results = evaluate_gate(
            _summary(detection_rate=0.85, mean_conf=0.90, p95_latency=130.0),
            _summary(detection_rate=0.92, mean_conf=0.96, p95_latency=100.0),
        )
        assert all(passed for *_, passed in results)

    def test_detection_rate_regression_fails(self):
        results = evaluate_gate(
            _summary(detection_rate=0.90),
            _summary(detection_rate=0.85),  # -0.05 > default 0.02 allowance
        )
        detection_rule = results[0]
        assert detection_rule[-1] is False

    def test_small_detection_drop_within_tolerance_passes(self):
        results = evaluate_gate(
            _summary(detection_rate=0.90),
            _summary(detection_rate=0.89),  # -0.01 <= 0.02 allowance
        )
        assert results[0][-1] is True

    def test_confidence_regression_fails(self):
        results = evaluate_gate(
            _summary(mean_conf=0.95),
            _summary(mean_conf=0.80),  # -0.15 > default 0.05 allowance
        )
        confidence_rule = results[1]
        assert confidence_rule[-1] is False

    def test_latency_regression_fails(self):
        results = evaluate_gate(
            _summary(p95_latency=100.0),
            _summary(p95_latency=140.0),  # +40% > default +25% allowance
        )
        latency_rule = results[2]
        assert latency_rule[-1] is False

    def test_custom_thresholds_respected(self):
        results = evaluate_gate(
            _summary(detection_rate=0.90),
            _summary(detection_rate=0.85),
            max_detection_drop=0.10,  # loosened → passes
        )
        assert results[0][-1] is True


class TestLoadAndPromote:
    def test_load_summary_rejects_non_benchmark_json(self, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps({"foo": 1}), encoding="utf-8")
        with pytest.raises(ValueError):
            load_summary(bad)

    def test_promote_writes_trimmed_baseline(self, tmp_path):
        candidate = tmp_path / "candidate.json"
        candidate.write_text(json.dumps({
            "metadata": {"model": "best.pt"},
            "summary": _summary(),
            "per_image": [{"filename": "a.jpg"}],  # must be stripped
        }), encoding="utf-8")
        baseline_path = tmp_path / "baselines" / "detector_baseline.json"

        promote(candidate, baseline_path)

        written = json.loads(baseline_path.read_text(encoding="utf-8"))
        assert written["summary"]["detection_rate"] == 0.87
        assert written["metadata"]["model"] == "best.pt"
        assert "per_image" not in written

    def test_committed_baseline_is_valid(self):
        """The baseline checked into the repo must always parse and gate against itself."""
        baseline_path = Path(__file__).resolve().parents[1] / "eval_baselines" / "detector_baseline.json"
        summary = load_summary(baseline_path)
        results = evaluate_gate(summary, summary)
        assert all(passed for *_, passed in results)
