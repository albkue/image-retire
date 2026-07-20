"""ML Search Service API Endpoints.

Thin transport layer: routes validate transport-level input, delegate to
`SearchPipeline` / components, and map domain results to response schemas.
Pipeline orchestration lives in `app/services/search_pipeline.py`.
"""
import logging
import os
import shutil

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, Query, UploadFile

from app.config import settings
from app.services.components import Components, components  # noqa: F401 — re-exported for compatibility
from app.services.search_pipeline import (
    ImageValidationError,
    PipelineStageError,
    get_search_pipeline,
)
from pipeline.preprocessor import validate_image
from pipeline.query_rules import (  # noqa: F401 — re-exported for compatibility
    TEXT_PART_KEYWORDS,
    extract_part_number,
    extract_part_type_from_text,
)
from .schemas import (
    ImageSearchQuery,
    ImageSearchResponse,
    IndexProductResponse,
    RebuildIndexResponse,
    SearchResult as SearchResultSchema,
)

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/search-by-image", response_model=ImageSearchResponse)
async def search_by_image(
    file: UploadFile = File(..., description="Image file to search"),
    top_k: int = Query(10, ge=1, le=50, description="Number of results to return")
):
    """Search products by image using ML pipeline.

    Runs validation → preprocessing → YOLO/OCR → CLIP embedding →
    FAISS search → catalog search → weighted merge.
    """
    raw_bytes = await file.read()

    try:
        outcome = await get_search_pipeline().search(raw_bytes, top_k=top_k)
    except ImageValidationError as e:
        raise HTTPException(status_code=e.http_status, detail=e.detail)
    except PipelineStageError as e:
        raise HTTPException(500, f"Image {e.stage} failed: {e.detail}")

    return ImageSearchResponse(
        query=ImageSearchQuery(
            part_type=outcome.part_type,
            brand_name=outcome.brand_name,
            part_number=outcome.part_number,
            confidence=round(outcome.confidence, 3),
        ),
        results=[
            SearchResultSchema(product_id=r.product_id, score=round(r.score, 3), match_type=r.match_type)
            for r in outcome.results
        ],
        detection_method=outcome.detection_method,
        message=outcome.warning,
    )


@router.post("/index-product", response_model=IndexProductResponse)
async def index_product(
    product_id: int = Query(..., description="Product ID to index"),
    image_url: str = Query(..., description="URL of product image")
):
    """Add a product image to the FAISS index."""
    import httpx

    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            response = await client.get(image_url)
            if response.status_code != 200:
                raise HTTPException(400, f"Could not download image from {image_url}")
            image_data = response.content
        except httpx.RequestError as e:
            logger.error("Error downloading image: %s", type(e).__name__, exc_info=True)
            raise HTTPException(400, f"Could not download image: {type(e).__name__}")

    image = validate_image(image_data)
    if image is None:
        raise HTTPException(400, "Invalid image file")

    try:
        embedding = components.embedder.encode_image(image)
    except Exception as e:
        logger.error("Error generating embedding: %s", type(e).__name__, exc_info=True)
        raise HTTPException(500, f"Embedding generation failed: {type(e).__name__}")

    try:
        components.faiss_index.add_embeddings(embedding.reshape(1, -1), [product_id])
        components.faiss_index.save_index()
    except Exception as e:
        logger.error("Error adding to index: %s", type(e).__name__, exc_info=True)
        raise HTTPException(500, f"Failed to add to index: {type(e).__name__}")

    return IndexProductResponse(status="indexed", product_id=product_id)


@router.post("/rebuild-index", response_model=RebuildIndexResponse)
async def rebuild_index(
    background_tasks: BackgroundTasks,
    batch_size: int = Query(100, ge=10, le=500, description="Products per batch")
):
    """Rebuild the FAISS index from all product images (background task)."""
    async def rebuild_task():
        logger.info("Starting index rebuild...")
        try:
            # Checkpoint the existing index so a failed rebuild is recoverable
            index_path = components.faiss_index.index_path
            backup_path = f"{index_path}.backup"
            if os.path.exists(index_path):
                shutil.copytree(index_path, backup_path, dirs_exist_ok=True)
                logger.info("Index backed up to %s", backup_path)

            components.faiss_index.clear()
            skip = 0
            total_indexed = 0

            while True:
                products = await components.catalog_client.get_all_products_with_images(
                    skip=skip, limit=batch_size
                )
                if not products:
                    break

                for product in products:
                    try:
                        import httpx
                        async with httpx.AsyncClient(timeout=30.0) as client:
                            response = await client.get(product["image_url"])
                            if response.status_code != 200:
                                continue
                            image = validate_image(response.content)
                            if image is None:
                                continue
                            embedding = components.embedder.encode_image(image)
                            components.faiss_index.add_embeddings(
                                embedding.reshape(1, -1), [product["product_id"]]
                            )
                            total_indexed += 1
                    except Exception as e:
                        logger.warning(
                            "Error indexing product %s: %s",
                            product.get('product_id'), type(e).__name__,
                        )
                        continue

                skip += batch_size

            components.faiss_index.save_index()
            logger.info("Index rebuild complete. Indexed %d products.", total_indexed)

        except Exception as e:
            logger.error("Index rebuild failed: %s", type(e).__name__, exc_info=True)

    background_tasks.add_task(rebuild_task)
    return RebuildIndexResponse(status="started", message="Index rebuild started in background")


@router.get("/index/stats")
async def get_index_stats():
    """Get statistics about the FAISS index."""
    return components.faiss_index.get_stats()


@router.get("/health/catalog")
async def check_catalog_health():
    """Check if main API catalog is accessible."""
    is_healthy = await components.catalog_client.health_check()
    return {"catalog_healthy": is_healthy, "catalog_url": settings.MAIN_API_URL}


@router.get("/brands")
async def get_known_brands():
    """Get list of known auto parts brands."""
    brands = components.brand_matcher.get_all_brands()
    return {"brands": brands, "count": len(brands)}


@router.get("/categories")
async def get_supported_categories():
    """Get list of supported auto part categories."""
    return {"categories": components.detector.get_supported_categories()}
