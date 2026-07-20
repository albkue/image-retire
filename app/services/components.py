"""Lazy-loaded ML pipeline component container.

Single dependency-injection point shared by the API routes and the
SearchPipeline. Models are loaded on first access so that startup RAM stays
low and feature-flagged components (OCR, text search) are never loaded when
disabled.
"""
from app.config import settings
from pipeline.adaptive_preprocessor import AdaptivePreprocessor
from pipeline.brand_matcher import get_brand_matcher
from pipeline.embedding import CLIPEmbedding
from pipeline.ocr_extractor import OCRExtractor
from pipeline.text_embedding import TextEmbedding
from pipeline.yolo_detector import YOLOPartDetector
from search.catalog_client import CatalogClient
from search.faiss_index import FAISSIndex
from search.merger import ResultMerger


class Components:
    """Lazy-loaded ML pipeline components."""

    _preprocessor = None
    _adaptive_preprocessor = None
    _detector = None
    _ocr = None
    _embedder = None
    _text_embedder = None
    _faiss_index = None
    _text_faiss_index = None
    _catalog_client = None
    _merger = None
    _brand_matcher = None

    @property
    def brand_matcher(self):
        if self._brand_matcher is None:
            self._brand_matcher = get_brand_matcher()
        return self._brand_matcher

    @property
    def preprocessor(self):
        if self._preprocessor is None:
            from pipeline.preprocessor import ImagePreprocessor
            self._preprocessor = ImagePreprocessor()
        return self._preprocessor

    @property
    def adaptive_preprocessor(self):
        if self._adaptive_preprocessor is None:
            self._adaptive_preprocessor = AdaptivePreprocessor()
        return self._adaptive_preprocessor

    @property
    def detector(self):
        if self._detector is None:
            self._detector = YOLOPartDetector(
                settings.YOLO_MODEL,
                settings.YOLO_CONFIDENCE_THRESHOLD,
                settings.USE_GPU
            )
        return self._detector

    @property
    def ocr(self):
        if self._ocr is None:
            self._ocr = OCRExtractor(
                settings.OCR_CONFIDENCE_THRESHOLD,
                settings.USE_GPU,
                rec_model_dir=settings.OCR_REC_MODEL_DIR or None,
                rec_char_dict_path=settings.OCR_REC_CHAR_DICT or None,
            )
        return self._ocr

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = CLIPEmbedding(
                settings.CLIP_MODEL,
                settings.USE_GPU
            )
        return self._embedder

    @property
    def text_embedder(self):
        if self._text_embedder is None:
            self._text_embedder = TextEmbedding(
                settings.TEXT_MODEL,
                settings.USE_GPU
            )
        return self._text_embedder

    @property
    def faiss_index(self):
        if self._faiss_index is None:
            self._faiss_index = FAISSIndex(
                dimension=settings.EMBEDDING_DIMENSION,
                index_path=f"{settings.FAISS_INDEX_PATH}/image",
                index_type="hnsw",
                metric="l2"
            )
            self._faiss_index.load_index()
        return self._faiss_index

    @property
    def text_faiss_index(self):
        if self._text_faiss_index is None:
            self._text_faiss_index = FAISSIndex(
                dimension=settings.TEXT_EMBEDDING_DIMENSION,
                index_path=f"{settings.FAISS_INDEX_PATH}/text",
                index_type="hnsw",
                metric="inner_product"
            )
            self._text_faiss_index.load_index()
        return self._text_faiss_index

    @property
    def catalog_client(self):
        if self._catalog_client is None:
            self._catalog_client = CatalogClient(settings.MAIN_API_URL)
        return self._catalog_client

    @property
    def merger(self):
        if self._merger is None:
            self._merger = ResultMerger()
        return self._merger


# Shared singleton used across the API routes and the SearchPipeline.
components = Components()
