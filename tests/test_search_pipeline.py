"""Unit tests for SearchPipeline with injected fake components.

These exercise the domain orchestration extracted from the HTTP endpoint:
weight selection, query-parameter building, warning logic, and the full
search() flow — all without loading any real ML models.
"""
import asyncio
import io
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pytest
from PIL import Image

from app.config import settings
from app.services.search_pipeline import (
    ImageValidationError,
    SearchPipeline,
)
from search.merger import ResultMerger, SearchResult


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

@dataclass
class FakeDetection:
    part_type: Optional[str] = "brake_pad"
    confidence: float = 0.9
    bbox: Optional[Tuple[int, int, int, int]] = None


@dataclass
class FakeOCRResult:
    text: str
    confidence: float
    is_brand: bool = False


class FakeAdaptivePreprocessor:
    def preprocess(self, image):
        return np.array(image.convert("RGB").resize((64, 64)))

    def get_last_analysis(self):
        return {}


class FakeDetector:
    def __init__(self, result):
        self.result = result

    def detect(self, processed):
        return self.result


class FakeOCR:
    def __init__(self, results=None):
        self.results = results or []

    def extract_all(self, image):
        return self.results


class FakeEmbedder:
    def encode_image(self, image):
        v = np.ones(8, dtype="float32")
        return v / np.linalg.norm(v)


class FakeFAISS:
    def __init__(self, results=None):
        self.results = results or []
        self.last_k = None

    def search(self, embedding, k):
        self.last_k = k
        return list(self.results)


class FakeCatalogClient:
    def __init__(self, results=None, categories=None):
        self.results = results or []
        self.categories = categories or {}
        self.search_calls = []

    async def _load_categories(self):
        pass

    def get_category_id(self, name):
        return self.categories.get(name)

    async def search_by_params(self, **params):
        self.search_calls.append(params)
        return list(self.results)


class FakeBrandMatcher:
    def __init__(self, brand=None, confidence=0.0):
        self.brand = brand
        self.confidence = confidence

    def match_with_confidence(self, text):
        return self.brand, self.confidence


class FakeComponents:
    def __init__(
        self,
        detection=None,
        ocr_results=None,
        image_results=None,
        catalog_results=None,
        categories=None,
        brand=None,
    ):
        self.adaptive_preprocessor = FakeAdaptivePreprocessor()
        self.detector = FakeDetector(detection)
        self.ocr = FakeOCR(ocr_results)
        self.embedder = FakeEmbedder()
        self.text_embedder = None  # text search disabled in these tests
        self.faiss_index = FakeFAISS(image_results)
        self.text_faiss_index = FakeFAISS([])
        self.catalog_client = FakeCatalogClient(catalog_results, categories)
        self.brand_matcher = FakeBrandMatcher(brand)
        self.merger = ResultMerger()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _image_bytes(size=(480, 480)) -> bytes:
    """Random-noise JPEG that passes validation (not blank, not blurry)."""
    rng = np.random.default_rng(42)
    arr = rng.integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def image_only_settings(monkeypatch, tmp_path):
    """Disable OCR/text-search so tests exercise the image-only flow."""
    monkeypatch.setattr(settings, "ENABLE_OCR", False)
    monkeypatch.setattr(settings, "ENABLE_TEXT_SEARCH", False)
    monkeypatch.setattr(settings, "UNKNOWN_PARTS_LOG_DIR", str(tmp_path / "unknown"))
    return settings


# ---------------------------------------------------------------------------
# Weight selection
# ---------------------------------------------------------------------------

class TestSelectWeights:
    def test_low_ocr_confidence_uses_image_only_weights(self):
        ocr_conf = settings.OCR_CONFIDENCE_GATE - 0.01
        assert SearchPipeline._select_weights(ocr_conf) == (0.75, 0.0, 0.25)

    def test_high_ocr_confidence_uses_balanced_weights(self):
        ocr_conf = settings.OCR_CONFIDENCE_GATE
        assert SearchPipeline._select_weights(ocr_conf) == (0.4, 0.4, 0.2)


# ---------------------------------------------------------------------------
# Query parameter building
# ---------------------------------------------------------------------------

class TestBuildQueryParams:
    def test_yolo_part_type_kept_when_present(self):
        pipeline = SearchPipeline(FakeComponents())
        detection = FakeDetection(part_type="oil_filter", confidence=0.9)

        part_type, brand, part_number, confidence, ocr_text, ocr_conf = \
            pipeline._build_query_params(detection, [])

        assert part_type == "oil_filter"
        assert confidence == 0.9
        assert brand is None and part_number is None
        assert ocr_text is None and ocr_conf == 0.0

    def test_ocr_fallback_part_type_when_no_detection(self):
        pipeline = SearchPipeline(FakeComponents())
        ocr = [FakeOCRResult("Premium brake pad set", 0.8)]

        part_type, _, _, confidence, ocr_text, ocr_conf = \
            pipeline._build_query_params(None, ocr)

        assert part_type == "brake_pad"
        assert confidence == 0.8
        assert ocr_conf == 0.8
        assert "brake pad" in ocr_text

    def test_part_number_extracted_from_ocr_text(self):
        pipeline = SearchPipeline(FakeComponents())
        ocr = [FakeOCRResult("GENUINE PART BP1234", 0.7)]

        _, _, part_number, _, _, _ = pipeline._build_query_params(None, ocr)

        assert part_number == "BP1234"

    def test_brand_taken_from_ocr_is_brand_flag(self):
        pipeline = SearchPipeline(FakeComponents())
        ocr = [FakeOCRResult("BOSCH", 0.95, is_brand=True)]

        _, brand, _, confidence, _, _ = pipeline._build_query_params(None, ocr)

        assert brand == "BOSCH"
        assert confidence == 0.95

    def test_brand_matcher_fallback_when_no_brand_flag(self):
        pipeline = SearchPipeline(FakeComponents(brand="Castrol"))
        pipeline.components.brand_matcher.confidence = 0.7
        ocr = [FakeOCRResult("castrol gtx something", 0.6)]

        _, brand, _, confidence, _, _ = pipeline._build_query_params(None, ocr)

        assert brand == "Castrol"
        assert confidence == 0.7  # brand confidence beats ocr confidence


# ---------------------------------------------------------------------------
# Warning logic
# ---------------------------------------------------------------------------

class TestBuildWarning:
    @staticmethod
    def _result(score):
        return SearchResult(product_id=1, score=score, match_type="image", confidence=0.9)

    def test_validation_warning_takes_priority(self):
        warning = SearchPipeline._build_warning("slightly blurry", [self._result(0.9)])
        assert warning == "Image quality warning: slightly blurry"

    def test_empty_results_warns(self):
        warning = SearchPipeline._build_warning(None, [])
        assert "No matching products" in warning

    def test_score_below_no_match_threshold_warns(self):
        warning = SearchPipeline._build_warning(
            None, [self._result(settings.NO_MATCH_THRESHOLD - 0.01)]
        )
        assert "No confident match" in warning

    def test_score_below_point_six_warns_low_confidence(self):
        warning = SearchPipeline._build_warning(None, [self._result(0.5)])
        assert "Low confidence" in warning

    def test_confident_score_no_warning(self):
        warning = SearchPipeline._build_warning(None, [self._result(0.8)])
        assert warning is None


# ---------------------------------------------------------------------------
# Full search flow
# ---------------------------------------------------------------------------

class TestSearchFlow:
    def test_yolo_path(self, image_only_settings):
        comps = FakeComponents(
            detection=FakeDetection(part_type="brake_pad", confidence=0.9),
            image_results=[(1, 0.9), (2, 0.5)],
        )
        pipeline = SearchPipeline(comps)

        outcome = asyncio.run(pipeline.search(_image_bytes(), top_k=5))

        assert outcome.detection_method == "yolo"
        assert outcome.part_type == "brake_pad"
        assert [r.product_id for r in outcome.results] == [1, 2]
        # alpha=0.75 (no OCR) → top score 0.75 * 0.9 = 0.675 → confident
        assert abs(outcome.results[0].score - 0.675) < 0.001
        assert outcome.warning is None
        # FAISS is over-fetched at 2x top_k for merge headroom
        assert comps.faiss_index.last_k == 10

    def test_clip_only_path_logs_unknown_part(self, image_only_settings, tmp_path):
        comps = FakeComponents(detection=None, image_results=[(3, 0.7)])
        pipeline = SearchPipeline(comps)

        outcome = asyncio.run(pipeline.search(_image_bytes(), top_k=5))

        assert outcome.detection_method == "clip_only"
        assert outcome.part_type is None
        # Low-confidence image was persisted for later labeling
        log_dir = tmp_path / "unknown"
        assert len(list(log_dir.glob("*.jpg"))) == 1
        assert len(list(log_dir.glob("*.json"))) == 1

    def test_low_similarity_results_filtered(self, image_only_settings):
        comps = FakeComponents(
            detection=FakeDetection(confidence=0.9),
            image_results=[(1, 0.9), (2, settings.NO_MATCH_THRESHOLD - 0.05)],
        )
        pipeline = SearchPipeline(comps)

        outcome = asyncio.run(pipeline.search(_image_bytes(), top_k=5))

        assert [r.product_id for r in outcome.results] == [1]

    def test_catalog_skipped_without_query_params(self, image_only_settings):
        """No resolvable category, brand, or part number → no catalog call."""
        comps = FakeComponents(
            detection=FakeDetection(part_type="brake_pad", confidence=0.9),
            image_results=[(1, 0.9)],
            categories={},  # part_type does not resolve to a category ID
        )
        pipeline = SearchPipeline(comps)

        asyncio.run(pipeline.search(_image_bytes(), top_k=5))

        assert comps.catalog_client.search_calls == []

    def test_catalog_searched_when_category_resolves(self, image_only_settings):
        comps = FakeComponents(
            detection=FakeDetection(part_type="brake_pad", confidence=0.9),
            image_results=[(1, 0.9)],
            catalog_results=[{"product_id": 7, "score": 1.0}],
            categories={"brake_pad": 42},
        )
        pipeline = SearchPipeline(comps)

        outcome = asyncio.run(pipeline.search(_image_bytes(), top_k=5))

        assert comps.catalog_client.search_calls == [{"limit": 10, "category_id": 42}]
        product_ids = {r.product_id for r in outcome.results}
        assert {1, 7} <= product_ids

    def test_yolo_below_gate_drops_part_type(self, image_only_settings):
        comps = FakeComponents(
            detection=FakeDetection(
                part_type="brake_pad",
                confidence=settings.YOLO_CONFIDENCE_GATE - 0.05,
            ),
            image_results=[(1, 0.9)],
        )
        pipeline = SearchPipeline(comps)

        outcome = asyncio.run(pipeline.search(_image_bytes(), top_k=5))

        # Below the gate the part_type is dropped from the query; the method is
        # reported as "ocr" because a (weak) part_type was still present.
        assert outcome.detection_method == "ocr"
        assert outcome.part_type is None

    def test_invalid_image_raises_validation_error(self, image_only_settings):
        pipeline = SearchPipeline(FakeComponents())

        with pytest.raises(ImageValidationError) as exc_info:
            asyncio.run(pipeline.search(b"definitely not an image", top_k=5))

        assert exc_info.value.http_status >= 400


# ---------------------------------------------------------------------------
# Model-quality metrics
# ---------------------------------------------------------------------------

class TestModelQualityMetrics:
    def test_search_records_drift_metrics(self, image_only_settings):
        pytest.importorskip("prometheus_client")
        from app.services import search_pipeline as sp

        method_before = sp.SEARCH_DETECTION_METHOD.labels(method="yolo")._value.get()

        comps = FakeComponents(
            detection=FakeDetection(part_type="brake_pad", confidence=0.9),
            image_results=[(1, 0.9)],
        )
        asyncio.run(SearchPipeline(comps).search(_image_bytes(), top_k=5))

        method_after = sp.SEARCH_DETECTION_METHOD.labels(method="yolo")._value.get()
        assert method_after == method_before + 1

    def test_no_match_counter_increments_on_empty_results(self, image_only_settings):
        pytest.importorskip("prometheus_client")
        from app.services import search_pipeline as sp

        no_match_before = sp.SEARCH_NO_MATCH._value.get()

        comps = FakeComponents(detection=None, image_results=[])  # nothing found
        asyncio.run(SearchPipeline(comps).search(_image_bytes(), top_k=5))

        no_match_after = sp.SEARCH_NO_MATCH._value.get()
        assert no_match_after == no_match_before + 1
