"""Image search pipeline orchestration.

`SearchPipeline` owns the full search-by-image flow — validation,
preprocessing, YOLO/OCR, CLIP embedding, FAISS + catalog search, and the
weighted merge — independent of any HTTP transport. The FastAPI endpoint is
a thin adapter over `SearchPipeline.search()`.

Errors are raised as domain exceptions (`ImageValidationError`,
`PipelineStageError`); the transport layer maps them to HTTP responses.
"""
import asyncio
import json
import logging
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

from app.config import settings
from pipeline.preprocessor import validate_image_full
from pipeline.query_rules import extract_part_number, extract_part_type_from_text
from search.merger import SearchResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model-quality metrics (drift signals)
#
# Exposed on /metrics via the prometheus instrumentator in app/main.py.
# The detection-method distribution is the cheapest drift detector we have:
# a rising "clip_only" share means YOLO is failing on live traffic.
# ---------------------------------------------------------------------------
try:
    from prometheus_client import Counter, Histogram

    _CONFIDENCE_BUCKETS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

    SEARCH_DETECTION_METHOD = Counter(
        "ml_search_detection_method_total",
        "Search requests by detection method (yolo | ocr | clip_only)",
        ["method"],
    )
    SEARCH_QUERY_CONFIDENCE = Histogram(
        "ml_search_query_confidence",
        "Query confidence derived from YOLO/OCR/brand extraction",
        buckets=_CONFIDENCE_BUCKETS,
    )
    SEARCH_TOP_SCORE = Histogram(
        "ml_search_top_result_score",
        "Score of the top merged search result",
        buckets=_CONFIDENCE_BUCKETS,
    )
    SEARCH_NO_MATCH = Counter(
        "ml_search_no_match_total",
        "Searches that returned no results above the no-match threshold",
    )
    _METRICS_ENABLED = True
except ImportError:  # pragma: no cover — prometheus_client always ships with the service
    _METRICS_ENABLED = False


class ImageValidationError(Exception):
    """Uploaded image failed validation (bad format, too large, poor quality)."""

    def __init__(self, http_status: int, detail: str):
        self.http_status = http_status
        self.detail = detail
        super().__init__(detail)


class PipelineStageError(Exception):
    """A pipeline stage failed irrecoverably (preprocessing, embedding, ...)."""

    def __init__(self, stage: str, detail: str):
        self.stage = stage
        self.detail = detail
        super().__init__(f"{stage}: {detail}")


@dataclass
class SearchOutcome:
    """Result of a full pipeline run, transport-agnostic."""

    part_type: Optional[str]
    brand_name: Optional[str]
    part_number: Optional[str]
    confidence: float
    detection_method: str  # "yolo" | "ocr" | "clip_only"
    results: List[SearchResult] = field(default_factory=list)
    warning: Optional[str] = None


class SearchPipeline:
    """Orchestrates the image search pipeline over injected components.

    Components are injected (rather than imported) so the pipeline can be
    unit-tested with fakes and reused outside the HTTP layer.
    """

    def __init__(self, components):
        self.components = components

    # ------------------------------------------------------------------
    # Pipeline steps
    # ------------------------------------------------------------------

    async def _preprocess_image(self, image) -> np.ndarray:
        try:
            processed = self.components.adaptive_preprocessor.preprocess(image)
            analysis = self.components.adaptive_preprocessor.get_last_analysis()
            logger.debug(
                "Image analysis: brightness=%.1f contrast=%.1f dark=%s bright=%s",
                analysis.get('brightness', 0), analysis.get('contrast', 0),
                analysis.get('is_dark', False), analysis.get('is_bright', False),
            )
            return processed
        except Exception as e:
            logger.error("Preprocessing failed: %s", type(e).__name__, exc_info=True)
            raise PipelineStageError("preprocessing", type(e).__name__)

    async def _run_detection_and_ocr(self, processed: np.ndarray, original_image=None):
        loop = asyncio.get_event_loop()
        detection_result = await loop.run_in_executor(
            None, self.components.detector.detect, processed
        )

        ocr_results = []
        if settings.ENABLE_OCR:
            try:
                from PIL import ImageFilter
                if original_image is not None:
                    # Use original full-resolution image — text is not yet degraded by the 640px resize
                    ocr_pil = original_image.convert("RGB")
                    w, h = ocr_pil.size
                    max_side = settings.OCR_MAX_SIZE
                    if max(w, h) > max_side:
                        scale = max_side / max(w, h)
                        ocr_pil = ocr_pil.resize(
                            (int(w * scale), int(h * scale)), Image.Resampling.LANCZOS
                        )
                else:
                    # Fallback when original is unavailable
                    ocr_pil = Image.fromarray(processed).resize(
                        (settings.OCR_MAX_SIZE, settings.OCR_MAX_SIZE), Image.Resampling.LANCZOS
                    )
                ocr_pil = ocr_pil.filter(ImageFilter.SHARPEN)
                ocr_image = np.array(ocr_pil)
            except Exception:
                ocr_image = processed
            ocr_results = await loop.run_in_executor(
                None, self.components.ocr.extract_all, ocr_image
            )

        return detection_result, ocr_results

    def _build_query_params(self, detection_result, ocr_results):
        part_type = detection_result.part_type if detection_result else None

        all_ocr_texts = [r.text for r in ocr_results if r.text] if ocr_results else []
        ocr_text = ' '.join(all_ocr_texts) if all_ocr_texts else None

        if not part_type or part_type == 'unknown':
            text_part_type = extract_part_type_from_text(ocr_text)
            if text_part_type:
                part_type = text_part_type
                logger.info("OCR fallback part_type: %s from text: %s", part_type, ocr_text)

        brand_name = None
        brand_confidence = 0.0
        part_number = None

        if ocr_text:
            best_brand = next((r for r in ocr_results if r.is_brand), None)
            if not best_brand and ocr_results:
                best_brand = max(ocr_results, key=lambda x: x.confidence)

            if best_brand and best_brand.is_brand:
                brand_name = best_brand.text
                brand_confidence = best_brand.confidence
                logger.info("OCR detected brand: %s (confidence: %.2f)", brand_name, brand_confidence)
            else:
                brand_name, brand_confidence = \
                    self.components.brand_matcher.match_with_confidence(ocr_text)
                if brand_name:
                    logger.info("Matched brand: %s (confidence: %.2f)", brand_name, brand_confidence)

            part_number = extract_part_number(ocr_text)
            if part_number:
                logger.info("Extracted part number: %s", part_number)

        ocr_conf = max(r.confidence for r in ocr_results) if ocr_results else 0.0
        confidence = max(
            detection_result.confidence if detection_result else 0.0,
            ocr_conf,
            brand_confidence,
        )

        return part_type, brand_name, part_number, confidence, ocr_text, ocr_conf

    async def _generate_clip_embedding(self, processed: np.ndarray, detection_result) -> np.ndarray:
        loop = asyncio.get_event_loop()
        try:
            processed_pil = Image.fromarray(processed)
            w, h = processed_pil.size

            if detection_result and detection_result.bbox:
                # Square crop with 15% padding — preserves aspect ratio for CLIP
                from PIL import ImageOps
                x1, y1, x2, y2 = detection_result.bbox
                bw, bh = x2 - x1, y2 - y1
                pad_w, pad_h = int(bw * 0.15), int(bh * 0.15)
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                side = max(bw + 2 * pad_w, bh + 2 * pad_h)
                nx1 = max(0, cx - side / 2)
                ny1 = max(0, cy - side / 2)
                nx2 = min(w, cx + side / 2)
                ny2 = min(h, cy + side / 2)
                image_for_clip = processed_pil.crop((nx1, ny1, nx2, ny2))
                image_for_clip = ImageOps.pad(image_for_clip, (int(side), int(side)), color=(0, 0, 0))
            else:
                # 70% center crop reduces background noise when no detection
                left = (w - w * 0.7) / 2
                top = (h - h * 0.7) / 2
                right = (w + w * 0.7) / 2
                bottom = (h + h * 0.7) / 2
                image_for_clip = processed_pil.crop((left, top, right, bottom))

            return await loop.run_in_executor(
                None, self.components.embedder.encode_image, image_for_clip
            )
        except Exception as e:
            logger.error("Embedding generation failed: %s", type(e).__name__, exc_info=True)
            raise PipelineStageError("embedding", type(e).__name__)

    async def _search_catalog(self, part_type, brand_name, part_number, top_k) -> list:
        search_params = {"limit": top_k * 2}
        try:
            if part_type:
                await self.components.catalog_client._load_categories()
                category_id = self.components.catalog_client.get_category_id(part_type)
                if category_id:
                    search_params["category_id"] = category_id
                    logger.info("Resolved category '%s' → ID %d", part_type, category_id)
                else:
                    logger.warning("Unknown category '%s' — skipping category filter", part_type)

            if brand_name:
                search_params["brand"] = brand_name
            if part_number:
                search_params["name"] = part_number

            if len(search_params) > 1:
                results = await self.components.catalog_client.search_by_params(**search_params)
                logger.info("Catalog search found %d results", len(results))
                return results

            logger.info("Skipping catalog search — no category, brand, or part number")
        except Exception as e:
            logger.warning("Catalog search failed (API may be down): %s", type(e).__name__)

        return []

    def _log_unknown_part(self, image_bytes: bytes, yolo_conf: float, ocr_text: Optional[str]) -> None:
        """Persist low-confidence images so they can be labeled and added to training data."""
        try:
            log_dir = settings.UNKNOWN_PARTS_LOG_DIR
            os.makedirs(log_dir, exist_ok=True)
            uid = uuid.uuid4().hex[:12]
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
            stem = f"{ts}_{uid}"
            with open(os.path.join(log_dir, f"{stem}.jpg"), "wb") as f:
                f.write(image_bytes)
            meta = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "yolo_confidence": round(yolo_conf, 4),
                "ocr_text": ocr_text,
            }
            with open(os.path.join(log_dir, f"{stem}.json"), "w") as f:
                json.dump(meta, f, indent=2)
            logger.info("Unknown part logged → %s/%s.jpg", log_dir, stem)
        except Exception as e:
            logger.warning("Failed to log unknown part: %s", type(e).__name__)

    @staticmethod
    def _select_weights(ocr_conf: float) -> Tuple[float, float, float]:
        """Pick (alpha, beta, gamma) = (image, text, meta) fusion weights."""
        if ocr_conf < settings.OCR_CONFIDENCE_GATE:
            return 0.75, 0.0, 0.25   # image-only scenario
        return 0.4, 0.4, 0.2         # balanced scenario

    @staticmethod
    def _record_metrics(outcome: "SearchOutcome") -> None:
        """Record model-quality drift signals for this search."""
        if not _METRICS_ENABLED:
            return
        SEARCH_DETECTION_METHOD.labels(method=outcome.detection_method).inc()
        SEARCH_QUERY_CONFIDENCE.observe(outcome.confidence)
        if outcome.results:
            SEARCH_TOP_SCORE.observe(outcome.results[0].score)
        else:
            SEARCH_NO_MATCH.inc()

    @staticmethod
    def _build_warning(validation_warning: Optional[str], results: List[SearchResult]) -> Optional[str]:
        if validation_warning:
            return f"Image quality warning: {validation_warning}"
        if not results:
            return "No matching products found. Try a clearer photo or different angle."
        if results[0].score < settings.NO_MATCH_THRESHOLD:
            return "No confident match found. Please verify the product or try another photo."
        if results[0].score < 0.6:
            return "Low confidence match. Please verify the product or try another photo."
        return None

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    async def search(self, raw_bytes: bytes, top_k: int = 10) -> SearchOutcome:
        """Run the full pipeline on raw image bytes.

        Runs validation → preprocessing → YOLO/OCR → CLIP embedding →
        FAISS search → catalog search → weighted merge.

        Raises:
            ImageValidationError: image failed validation
            PipelineStageError: a pipeline stage failed irrecoverably
        """
        # 1. Validate (magic bytes, size, EXIF strip, quality checks)
        validation = validate_image_full(raw_bytes)
        if not validation.valid:
            raise ImageValidationError(validation.http_status, validation.error)

        # 2. Adaptive preprocessing (brightness / contrast / denoise)
        processed = await self._preprocess_image(validation.image)

        # 3. YOLO detection + OCR
        # YOLO uses the 640×640 preprocessed image; OCR uses the original for full text detail
        detection_result, ocr_results = await self._run_detection_and_ocr(
            processed, original_image=validation.image
        )

        # 4. Build query parameters from detection / OCR output
        part_type, brand_name, part_number, confidence, ocr_text, ocr_conf = \
            self._build_query_params(detection_result, ocr_results)
        logger.info(
            "Query: part_type=%s brand=%s part_number=%s confidence=%.2f",
            part_type, brand_name, part_number, confidence,
        )

        # 5. CLIP embedding (square-padded bbox crop or 70% center crop)
        embedding = await self._generate_clip_embedding(processed, detection_result)

        # 6. FAISS image search
        image_results = self.components.faiss_index.search(embedding, k=top_k * 2)

        # 6b. FAISS text search (only when OCR text and feature flag are available)
        text_results = []
        if settings.ENABLE_TEXT_SEARCH and ocr_text:
            try:
                loop = asyncio.get_event_loop()
                text_embedding = await loop.run_in_executor(
                    None, self.components.text_embedder.encode_text, ocr_text
                )
                text_results = self.components.text_faiss_index.search(text_embedding, k=top_k * 2)
                logger.info("Text FAISS search found %d results", len(text_results))
            except Exception as e:
                logger.warning("Text FAISS search failed: %s", type(e).__name__)

        # 7. Dynamic weights + detection method tracking
        yolo_conf = detection_result.confidence if detection_result else 0.0

        if yolo_conf >= settings.YOLO_CONFIDENCE_GATE:
            detection_method = "yolo"
        elif part_type:
            detection_method = "ocr"
        else:
            detection_method = "clip_only"
            self._log_unknown_part(raw_bytes, yolo_conf, ocr_text)

        alpha, beta, gamma = self._select_weights(ocr_conf)

        if yolo_conf < settings.YOLO_CONFIDENCE_GATE:
            part_type = None
            logger.info(
                "YOLO confidence %.2f below gate — CLIP-only search (method=%s)",
                yolo_conf, detection_method,
            )

        if image_results:
            before = len(image_results)
            image_results = [
                (pid, sim) for pid, sim in image_results if sim >= settings.NO_MATCH_THRESHOLD
            ]
            filtered = before - len(image_results)
            if filtered:
                logger.debug(
                    "Filtered %d low-similarity FAISS results (threshold=%.2f)",
                    filtered, settings.NO_MATCH_THRESHOLD,
                )

        # 8. Catalog metadata search (category + brand + part number)
        catalog_results = await self._search_catalog(part_type, brand_name, part_number, top_k)

        # 9. Merge: α·image + β·text + γ·catalog
        merged_results = self.components.merger.merge(
            catalog_results, image_results, confidence,
            max_results=top_k, alpha=alpha, beta=beta, gamma=gamma, text_results=text_results,
        )

        outcome = SearchOutcome(
            part_type=part_type,
            brand_name=brand_name,
            part_number=part_number,
            confidence=confidence,
            detection_method=detection_method,
            results=merged_results,
            warning=self._build_warning(validation.warning, merged_results),
        )
        self._record_metrics(outcome)
        return outcome


_pipeline: Optional[SearchPipeline] = None


def get_search_pipeline() -> SearchPipeline:
    """Return the shared SearchPipeline wired to the global component container."""
    global _pipeline
    if _pipeline is None:
        from app.services.components import components
        _pipeline = SearchPipeline(components)
    return _pipeline
