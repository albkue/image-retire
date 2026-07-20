"""Result Merger Module.

Combines results from multiple search sources (catalog DB, FAISS image
index, FAISS text index) into a single ranked list.

`ResultMerger` is a *dumb combiner*: it applies the α/β/γ weights it is
given. The fusion strategy — choosing weights from detection/OCR confidence —
is owned by `SearchPipeline._select_weights` in
`app/services/search_pipeline.py`.
"""
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Single search result with metadata."""
    product_id: int
    score: float
    match_type: str  # 'image', 'text', 'metadata', 'hybrid'
    confidence: float
    source_scores: Optional[Dict[str, float]] = None


class ResultMerger:
    """Merges and ranks results from multiple search sources."""

    # Default fusion weights when the caller supplies none — the image-only
    # scenario (mirrors SearchPipeline._select_weights with low OCR confidence).
    DEFAULT_ALPHA = 0.75  # image (CLIP) weight
    DEFAULT_BETA = 0.0    # text (BGE) weight
    DEFAULT_GAMMA = 0.25  # catalog / metadata weight

    def merge(
        self,
        catalog_results: List[Dict],
        image_results: List[Tuple[int, float]],
        detection_confidence: float,
        max_results: int = 20,
        alpha: Optional[float] = None,
        beta: Optional[float] = None,
        gamma: Optional[float] = None,
        text_results: Optional[List[Tuple[int, float]]] = None
    ) -> List[SearchResult]:
        """Merge image, text, and catalog search results.

        Implements  α·image_score + β·text_score + γ·meta  re-ranking.

        Args:
            catalog_results: Results from catalog metadata search
            image_results: Results from FAISS image (CLIP) index
            detection_confidence: Confidence from YOLO/OCR detection
                (recorded on each result; does not influence weighting)
            max_results: Maximum number of results to return
            alpha: Image weight (defaults to DEFAULT_ALPHA)
            beta: Text weight (defaults to DEFAULT_BETA)
            gamma: Catalog/meta weight (defaults to DEFAULT_GAMMA)
            text_results: Results from FAISS text (BGE-M3) index

        Returns:
            Merged and ranked list of SearchResult objects
        """
        text_results = text_results or []

        image_weight = self.DEFAULT_ALPHA if alpha is None else alpha
        text_weight = self.DEFAULT_BETA if beta is None else beta
        catalog_weight = self.DEFAULT_GAMMA if gamma is None else gamma
        logger.debug(
            f"Fusion weights: alpha(image)={image_weight}, "
            f"beta(text)={text_weight}, gamma(meta)={catalog_weight}"
        )

        # Aggregate scores by product ID
        product_scores = defaultdict(lambda: {"image": 0.0, "text": 0.0, "catalog": 0.0})

        # Add catalog (metadata) scores
        for result in catalog_results:
            product_id = result.get('product_id')
            if product_id is None:
                continue
            score = result.get('score', 1.0)
            product_scores[product_id]["catalog"] = catalog_weight * score

        # Add image (vector) scores
        for product_id, similarity in image_results:
            product_scores[product_id]["image"] = image_weight * similarity

        # Add text scores
        for product_id, similarity in text_results:
            product_scores[product_id]["text"] = text_weight * similarity

        # Calculate combined scores and determine match types
        results = []
        catalog_ids = {r.get('product_id') for r in catalog_results if r.get('product_id')}
        image_ids = {p[0] for p in image_results}
        text_ids = {p[0] for p in text_results}

        for product_id, scores in product_scores.items():
            combined_score = scores["image"] + scores["text"] + scores["catalog"]

            # Determine match type per diagram: image | text | metadata | hybrid
            sources = []
            if product_id in image_ids:
                sources.append('image')
            if product_id in text_ids:
                sources.append('text')
            if product_id in catalog_ids:
                sources.append('metadata')

            if len(sources) >= 2:
                match_type = 'hybrid'
            elif sources:
                match_type = sources[0]
            else:
                match_type = 'unknown'

            results.append(SearchResult(
                product_id=product_id,
                score=combined_score,
                match_type=match_type,
                confidence=detection_confidence,
                source_scores={
                    "image": scores["image"],
                    "text": scores["text"],
                    "catalog": scores["catalog"]
                }
            ))

        # Sort by combined score
        results.sort(key=lambda x: x.score, reverse=True)

        # Log top results
        if results:
            top_result = results[0]
            logger.info(
                f"Top result: product_id={top_result.product_id}, "
                f"score={top_result.score:.3f}, match_type={top_result.match_type}"
            )

        return results[:max_results]


def format_results_for_response(
    results: List[SearchResult],
    products_data: Optional[Dict[int, Dict]] = None
) -> List[Dict]:
    """Format search results for API response.

    Args:
        results: List of SearchResult objects
        products_data: Optional product details by ID

    Returns:
        List of formatted result dictionaries
    """
    formatted = []

    for result in results:
        item = {
            "product_id": result.product_id,
            "score": round(result.score, 3),
            "match_type": result.match_type,
            "confidence": round(result.confidence, 3)
        }

        # Add product details if available
        if products_data and result.product_id in products_data:
            item["product"] = products_data[result.product_id]

        formatted.append(item)

    return formatted
