import json
import os
import sys
import uuid

# Disable OneDNN/MKL on Windows before any paddle/paddleocr imports
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

"""ML Search Service - Main Application Entry Point."""
from collections import defaultdict  # noqa: E402
from contextlib import asynccontextmanager  # noqa: E402
import logging  # noqa: E402
import time  # noqa: E402

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402

from .config import settings  # noqa: E402
from .api.endpoints import router  # noqa: E402

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Readiness flag — set True once models finish loading
_models_ready: bool = False


def _validate_config() -> None:
    """Fail fast on missing or invalid configuration before models start loading."""
    errors = []
    if not settings.MAIN_API_URL.startswith("http"):
        errors.append(f"MAIN_API_URL must start with http, got: {settings.MAIN_API_URL!r}")
    if not settings.FAISS_INDEX_PATH:
        errors.append("FAISS_INDEX_PATH must not be empty")
    if errors:
        for msg in errors:
            logger.critical("Config error: %s", msg)
        sys.exit(1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _models_ready

    _validate_config()

    logger.info("Starting %s...", settings.SERVICE_NAME)
    logger.info(
        "Main API: %s  YOLO: %s  CLIP: %s  GPU: %s",
        settings.MAIN_API_URL, settings.YOLO_MODEL, settings.CLIP_MODEL, settings.USE_GPU,
    )

    try:
        logger.info("Pre-loading models...")
        from .services.components import components

        _ = components.detector
        logger.info("YOLO model loaded: %s", settings.YOLO_MODEL)

        _ = components.embedder.model
        _ = components.embedder.processor
        logger.info("CLIP model loaded: %s", settings.CLIP_MODEL)

        # PaddleOCR (~3-4 GB) is intentionally NOT pre-loaded here.
        # It loads on the first search request instead to reduce startup RAM.
        logger.info("OCR will load on first request (lazy) to reduce startup RAM.")

    except Exception as e:
        logger.warning("Could not pre-load models: %s — will load on first request.", e)

    _models_ready = True
    logger.info("%s is ready!", settings.SERVICE_NAME)

    yield

    logger.info("Shutting down %s...", settings.SERVICE_NAME)


app = FastAPI(
    title="ML Search Service",
    description="Machine Learning service for image-based product search",
    version="1.1.0",
    lifespan=lifespan
)

# Prometheus metrics — auto-instruments all routes and exposes /metrics
try:
    from prometheus_fastapi_instrumentator import Instrumentator
    Instrumentator().instrument(app).expose(app)
except ImportError:
    logger.warning("prometheus-fastapi-instrumentator not installed — /metrics unavailable")

# CORS middleware
# credentials=True is incompatible with wildcard origins per the CORS spec
_origins = [o.strip() for o in settings.CORS_ORIGINS.split(",") if o.strip()]
_allow_credentials = "*" not in _origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins if _origins else ["*"],
    allow_credentials=_allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Paths that bypass auth and rate limiting
_PUBLIC_PATHS = {"/health", "/ready", "/", "/docs", "/redoc", "/openapi.json", "/metrics"}

# Rate limiting — sliding-window counter per client IP.
# Limits the expensive /search-by-image endpoint to 20 req/min.
# NOTE: in-process only — does not survive restarts and does not coordinate
# across multiple workers or replicas. Use Redis-backed rate limiting for
# multi-instance deployments.
_rate_counts: dict = defaultdict(list)
_RATE_LIMIT = 20
_RATE_WINDOW = 60  # seconds


@app.middleware("http")
async def observability_middleware(request: Request, call_next):
    """Attach a request ID and emit a structured JSON access log for every request."""
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    start = time.monotonic()
    response = await call_next(request)
    latency_ms = round((time.monotonic() - start) * 1000, 1)
    if request.url.path not in _PUBLIC_PATHS:
        logger.info(json.dumps({
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status": response.status_code,
            "latency_ms": latency_ms,
        }))
    response.headers["X-Request-ID"] = request_id
    return response


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    if request.url.path == "/api/v1/search-by-image":
        client_ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        cutoff = now - _RATE_WINDOW
        _rate_counts[client_ip] = [t for t in _rate_counts[client_ip] if t > cutoff]
        if len(_rate_counts[client_ip]) >= _RATE_LIMIT:
            return JSONResponse(
                status_code=429,
                content={"detail": f"Rate limit exceeded. Max {_RATE_LIMIT} requests per minute."}
            )
        _rate_counts[client_ip].append(now)
    return await call_next(request)


@app.middleware("http")
async def api_key_middleware(request: Request, call_next):
    if settings.API_KEY:
        if request.url.path not in _PUBLIC_PATHS:
            key = request.headers.get("X-API-Key")
            if key != settings.API_KEY:
                return JSONResponse(status_code=401, content={"detail": "Invalid or missing API key"})
    return await call_next(request)


app.include_router(router, prefix="/api/v1")


@app.get("/")
def root():
    return {"service": settings.SERVICE_NAME, "status": "running", "version": "1.1.0"}


@app.get("/health")
def health_check():
    """Liveness probe — returns 200 if the process is alive."""
    return {"status": "healthy"}


@app.get("/ready")
def readiness_check():
    """Readiness probe — 503 until models are loaded and indices are consistent."""
    if not _models_ready:
        raise HTTPException(503, "Models are still loading")

    # Verify FAISS indices match the configured embedding dimensions.
    # A model/index mismatch (512D vs 768D) must fail readiness loudly instead
    # of crashing inside FAISS on the first search request.
    from search.faiss_index import IndexDimensionMismatchError
    from .services.components import components
    try:
        _ = components.faiss_index
        if settings.ENABLE_TEXT_SEARCH:
            _ = components.text_faiss_index
    except IndexDimensionMismatchError as e:
        logger.critical("Readiness failed: %s", e)
        raise HTTPException(503, f"FAISS index dimension mismatch: {e}")

    return {"status": "ready"}
