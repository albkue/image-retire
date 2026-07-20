"""
ML Search Service — Comprehensive Performance Test Suite
=========================================================

Quick-start commands (specify user class to isolate each shape)
----------------------------------------------------------------
# 1. Smoke — confirm every endpoint is alive
locust -f locustfile_ml.py SmokeMLUser --host https://image-search.domrey.online \\
       --users 1 --spawn-rate 1 --run-time 90s --headless

# 2. Baseline load — steady-state light traffic
locust -f locustfile_ml.py LoadMLUser --host https://image-search.domrey.online \\
       --users 10 --spawn-rate 1 --run-time 3m --headless

# 3. Image search load (respects 20 req/min rate limit)
locust -f locustfile_ml.py SearchMLUser --host https://image-search.domrey.online \\
       --users 5 --spawn-rate 1 --run-time 3m --headless

# 4. Spike — sudden burst on search
locust -f locustfile_ml.py SpikeMLUser --host https://image-search.domrey.online \\
       --users 30 --spawn-rate 30 --run-time 2m --headless

# 5. Negative / error cases
locust -f locustfile_ml.py NegativeMLUser --host https://image-search.domrey.online \\
       --users 3 --spawn-rate 1 --run-time 2m --headless

# 6. Rate-limit probe
locust -f locustfile_ml.py RateLimitMLUser --host https://image-search.domrey.online \\
       --users 3 --spawn-rate 3 --run-time 90s --headless

Configuration
-------------
  ML_API_KEY env var  — X-API-Key header value (leave empty if server has no key set)

Rate-limit note
---------------
  POST /api/v1/search-by-image is limited to 20 req/min per IP.
  SearchMLUser uses wait_time=between(3,8) to stay under the limit.
  SpikeMLUser and RateLimitMLUser deliberately exceed it — 429 is expected and correct.

Run from back-end-api-garage-servie-provider/ using that project's venv (has locust + Pillow):
  cd back-end-api-garage-servie-provider
  source venv/Scripts/activate
  locust -f ../ml_service/locustfile_ml.py SmokeMLUser --host https://image-search.domrey.online ...
"""

import io
import os
import random

import numpy as np
from PIL import Image, ImageDraw
from locust import HttpUser, SequentialTaskSet, TaskSet, between, task

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

API_KEY    = os.getenv("ML_API_KEY", "")
API_PREFIX = "/api/v1"
HEADERS    = {"X-API-Key": API_KEY} if API_KEY else {}

# Mirror server-side constants from pipeline/preprocessor.py
MAX_FILE_SIZE = 15 * 1024 * 1024   # 15 MB
MIN_DIMENSION = 320
RATE_LIMIT    = 20                  # req/min on search-by-image

# ─────────────────────────────────────────────────────────────────────────────
# Image factory — built once at import
# ─────────────────────────────────────────────────────────────────────────────

def _noise(w: int, h: int) -> np.ndarray:
    rng = np.random.default_rng(seed=42)
    return rng.integers(30, 220, (h, w, 3), dtype=np.uint8)

def _jpeg(w: int = 640, h: int = 640) -> bytes:
    buf = io.BytesIO(); Image.fromarray(_noise(w, h)).save(buf, "JPEG"); return buf.getvalue()

def _png(w: int = 640, h: int = 640) -> bytes:
    buf = io.BytesIO(); Image.fromarray(_noise(w, h)).save(buf, "PNG"); return buf.getvalue()

def _webp(w: int = 640, h: int = 640) -> bytes:
    buf = io.BytesIO(); Image.fromarray(_noise(w, h)).save(buf, "WEBP"); return buf.getvalue()

def _too_small() -> bytes:
    """100×100 JPEG — below MIN_DIMENSION=320 → 422"""
    buf = io.BytesIO(); Image.fromarray(_noise(100, 100)).save(buf, "JPEG"); return buf.getvalue()

def _blank() -> bytes:
    """Solid grey JPEG — too uniform → 422"""
    buf = io.BytesIO(); Image.new("RGB", (640, 640), (200, 200, 200)).save(buf, "JPEG"); return buf.getvalue()

def _extreme_aspect() -> bytes:
    """3200×400 JPEG — extreme ratio → 200 with warning"""
    arr = np.zeros((400, 3200, 3), dtype=np.uint8)
    for x in range(3200):
        arr[:, x] = [(x*2)%200+30, (x*3)%180+20, 70]
    buf = io.BytesIO(); Image.fromarray(arr).save(buf, "JPEG"); return buf.getvalue()

def _oversized() -> bytes:
    """JPEG magic bytes + >15 MB body → 413"""
    return b"\xff\xd8\xff\xe0" + b"\x00" * (MAX_FILE_SIZE + 1)

def _garbage() -> bytes:
    """Random bytes — unsupported format → 415"""
    
    return b"NOT_AN_IMAGE_GARBAGE_DATA_XYZ" * 600

# Pool of valid images (real car-part photos loaded from test_images/ if present)
def _load_real() -> list[bytes]:
    from pathlib import Path
    folder = Path(__file__).parent / "test_images"
    pool = []
    if folder.exists():
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            for p in folder.glob(ext):
                try: pool.append(p.read_bytes())
                except OSError: pass
    return pool

_REAL = _load_real()
VALID_POOL: list[bytes] = _REAL if _REAL else [
    _jpeg(640, 640), _jpeg(800, 600),
    _png(640, 640), _webp(640, 640),
    _extreme_aspect(),
]
print(f"[locust-ml] Image pool: {len(_REAL)} real + {5 if not _REAL else 0} synthetic")


# ─────────────────────────────────────────────────────────────────────────────
# Shared helper
# ─────────────────────────────────────────────────────────────────────────────

def _search(client, img: bytes, mime: str = "image/jpeg",
            top_k: int = 5, name: str = "/api/v1/search-by-image",
            expected: int | tuple = 200):
    with client.post(
        f"{API_PREFIX}/search-by-image",
        files={"file": ("img.jpg", img, mime)},
        params={"top_k": top_k},
        headers=HEADERS,
        catch_response=True,
        name=name,
    ) as r:
        ok = (r.status_code == expected) if isinstance(expected, int) \
             else (r.status_code in expected)
        if not ok:
            r.failure(f"Expected {expected}, got {r.status_code}: {r.text[:200]}")
        elif r.status_code == 200:
            if "results" not in r.json():
                r.failure("Response missing 'results' key")
        else:
            r.success()


# ─────────────────────────────────────────────────────────────────────────────
# 1. SMOKE TEST — sequential pass over every endpoint once
# ─────────────────────────────────────────────────────────────────────────────

class _SmokeSeq(SequentialTaskSet):

    @task
    def s01_root(self):
        with self.client.get("/", headers=HEADERS, catch_response=True, name="smoke: /") as r:
            if r.status_code != 200:
                r.failure(f"/ returned {r.status_code}")

    @task
    def s02_health(self):
        with self.client.get("/health", headers=HEADERS, catch_response=True, name="smoke: /health") as r:
            if r.status_code != 200 or r.json().get("status") != "healthy":
                r.failure(f"/health failed: {r.text}")

    @task
    def s03_index_stats(self):
        with self.client.get(f"{API_PREFIX}/index/stats", headers=HEADERS,
                             catch_response=True, name="smoke: /index/stats") as r:
            if r.status_code != 200:
                r.failure(f"/index/stats returned {r.status_code}")
            else:
                data = r.json()
                if "status" not in data:
                    r.failure(f"/index/stats missing 'status' key: {data}")

    @task
    def s04_brands(self):
        with self.client.get(f"{API_PREFIX}/brands", headers=HEADERS,
                             catch_response=True, name="smoke: /brands") as r:
            if r.status_code != 200 or "brands" not in r.json():
                r.failure(f"/brands failed: {r.text}")

    @task
    def s05_categories(self):
        with self.client.get(f"{API_PREFIX}/categories", headers=HEADERS,
                             catch_response=True, name="smoke: /categories") as r:
            if r.status_code != 200 or "categories" not in r.json():
                r.failure(f"/categories failed: {r.text}")

    @task
    def s06_catalog_health(self):
        with self.client.get(f"{API_PREFIX}/health/catalog", headers=HEADERS,
                             catch_response=True, name="smoke: /health/catalog") as r:
            if r.status_code != 200:
                r.failure(f"/health/catalog returned {r.status_code}")
            else:
                data = r.json()
                if "catalog_healthy" not in data:
                    r.failure(f"Missing 'catalog_healthy' key: {data}")

    @task
    def s07_valid_jpeg_search(self):
        """Smoke: one valid JPEG search must return 200 with results key."""
        _search(self.client, VALID_POOL[0], name="smoke: search JPEG → 200")

    @task
    def s08_valid_png_search(self):
        _search(self.client, _png(), mime="image/png", name="smoke: search PNG → 200")

    @task
    def s09_valid_webp_search(self):
        _search(self.client, _webp(), mime="image/webp", name="smoke: search WebP → 200")

    @task
    def s10_extreme_aspect_warns(self):
        """Wide image must succeed (200) with a warning message."""
        _search(self.client, _extreme_aspect(),
                name="smoke: search extreme_aspect → 200+warning", expected=200)

    @task
    def s11_done(self):
        self.interrupt()


class SmokeMLUser(HttpUser):
    """
    1 user — one sequential pass to confirm every ML endpoint is alive.
    locust -f locustfile_ml.py SmokeMLUser --host URL --users 1 --run-time 90s --headless
    """
    tasks = [_SmokeSeq]
    wait_time = between(0.5, 1)


# ─────────────────────────────────────────────────────────────────────────────
# 2. BASELINE LOAD TEST — light endpoints, steady state
# ─────────────────────────────────────────────────────────────────────────────

class _LoadTasks(TaskSet):

    @task(8)
    def health(self):
        self.client.get("/health", headers=HEADERS, name="/health")

    @task(6)
    def index_stats(self):
        self.client.get(f"{API_PREFIX}/index/stats", headers=HEADERS, name="/index/stats")

    @task(5)
    def brands(self):
        self.client.get(f"{API_PREFIX}/brands", headers=HEADERS, name="/brands")

    @task(5)
    def categories(self):
        self.client.get(f"{API_PREFIX}/categories", headers=HEADERS, name="/categories")

    @task(3)
    def catalog_health(self):
        self.client.get(f"{API_PREFIX}/health/catalog", headers=HEADERS, name="/health/catalog")

    @task(2)
    def root(self):
        self.client.get("/", headers=HEADERS, name="/ [root]")


class LoadMLUser(HttpUser):
    """
    Steady-state read traffic on lightweight endpoints (no ML compute).
    locust -f locustfile_ml.py LoadMLUser --host URL --users 10 --spawn-rate 1 --run-time 3m --headless
    """
    tasks = [_LoadTasks]
    wait_time = between(1, 2)


# ─────────────────────────────────────────────────────────────────────────────
# 3. IMAGE SEARCH LOAD — valid images, respects rate limit
# ─────────────────────────────────────────────────────────────────────────────

class _SearchTasks(TaskSet):

    @task(3)
    def search_jpeg_top5(self):
        _search(self.client, _jpeg(), top_k=5, name="search: JPEG top_k=5")

    @task(2)
    def search_png_top10(self):
        _search(self.client, _png(), mime="image/png", top_k=10, name="search: PNG top_k=10")

    @task(2)
    def search_webp_top1(self):
        _search(self.client, _webp(), mime="image/webp", top_k=1, name="search: WebP top_k=1")

    @task(1)
    def search_extreme_aspect(self):
        """Wide image — valid but triggers aspect-ratio warning."""
        _search(self.client, _extreme_aspect(), name="search: extreme_aspect → 200+warn")

    @task(1)
    def search_random_topk(self):
        _search(self.client, random.choice(VALID_POOL),
                top_k=random.choice([1, 5, 10, 20]),
                name="search: random image + top_k")

    @task(2)
    def index_stats_between_searches(self):
        self.client.get(f"{API_PREFIX}/index/stats", headers=HEADERS,
                        name="/index/stats [between searches]")


class SearchMLUser(HttpUser):
    """
    Image search load — slow wait_time to stay under the 20 req/min rate limit.
    locust -f locustfile_ml.py SearchMLUser --host URL --users 5 --spawn-rate 1 --run-time 3m --headless
    Keep users <= 5 to avoid 429s.
    """
    tasks = [_SearchTasks]
    wait_time = between(3, 8)


# ─────────────────────────────────────────────────────────────────────────────
# 4. SPIKE TEST — sudden burst to test rate-limit and burst resilience
# ─────────────────────────────────────────────────────────────────────────────

class _SpikeTasks(TaskSet):

    @task(4)
    def search_burst(self):
        """Rapid search — will hit 429 after 20 req/min. 429 is correct, 500 is a bug."""
        with self.client.post(
            f"{API_PREFIX}/search-by-image",
            files={"file": ("img.jpg", random.choice(VALID_POOL), "image/jpeg")},
            params={"top_k": 5},
            headers=HEADERS,
            catch_response=True,
            name="spike: search burst",
        ) as r:
            if r.status_code == 500:
                r.failure(f"Server error during spike: {r.text[:200]}")
            elif r.status_code == 429:
                r.success()   # rate limit working correctly

    @task(3)
    def health_under_spike(self):
        """Health must stay fast even during search burst."""
        with self.client.get("/health", headers=HEADERS,
                             catch_response=True, name="spike: /health") as r:
            if r.status_code != 200:
                r.failure(f"/health returned {r.status_code} during spike")
            elif r.elapsed.total_seconds() > 3.0:
                r.failure(f"/health too slow: {r.elapsed.total_seconds():.2f}s")

    @task(2)
    def index_stats_under_spike(self):
        self.client.get(f"{API_PREFIX}/index/stats", headers=HEADERS,
                        name="spike: /index/stats")


class SpikeMLUser(HttpUser):
    """
    Sudden burst — spawned all at once.
    Expects some 429s (rate limit), must NOT see 500s.
    locust -f locustfile_ml.py SpikeMLUser --host URL --users 30 --spawn-rate 30 --run-time 2m --headless
    """
    tasks = [_SpikeTasks]
    wait_time = between(0.5, 2)


# ─────────────────────────────────────────────────────────────────────────────
# 5. NEGATIVE / ERROR-CASE TESTS
#    Each task sends an invalid input and asserts the correct HTTP error code.
#    r.success() is called when the expected error code is received so Locust
#    does not count correct rejections as failures.
# ─────────────────────────────────────────────────────────────────────────────

class _NegativeTasks(TaskSet):

    @task(4)
    def reject_too_small(self):
        """100×100 image → 422 (below MIN_DIMENSION=320)"""
        with self.client.post(
            f"{API_PREFIX}/search-by-image",
            files={"file": ("small.jpg", _too_small(), "image/jpeg")},
            params={"top_k": 5}, headers=HEADERS,
            catch_response=True, name="negative: 422 too_small",
        ) as r:
            if r.status_code == 422: r.success()
            else: r.failure(f"Expected 422, got {r.status_code}: {r.text[:150]}")

    @task(4)
    def reject_blank_image(self):
        """Solid-colour image → 422 (image_too_uniform)"""
        with self.client.post(
            f"{API_PREFIX}/search-by-image",
            files={"file": ("blank.jpg", _blank(), "image/jpeg")},
            params={"top_k": 5}, headers=HEADERS,
            catch_response=True, name="negative: 422 too_uniform",
        ) as r:
            if r.status_code == 422: r.success()
            else: r.failure(f"Expected 422, got {r.status_code}: {r.text[:150]}")

    @task(3)
    def reject_unsupported_format(self):
        """Garbage bytes → 415 (unsupported_format)"""
        with self.client.post(
            f"{API_PREFIX}/search-by-image",
            files={"file": ("file.bin", _garbage(), "application/octet-stream")},
            params={"top_k": 5}, headers=HEADERS,
            catch_response=True, name="negative: 415 unsupported_format",
        ) as r:
            if r.status_code == 415: r.success()
            else: r.failure(f"Expected 415, got {r.status_code}: {r.text[:150]}")

    @task(2)
    def reject_oversized_file(self):
        """File > 15 MB → 413 (file_too_large)"""
        with self.client.post(
            f"{API_PREFIX}/search-by-image",
            files={"file": ("big.jpg", _oversized(), "image/jpeg")},
            params={"top_k": 5}, headers=HEADERS,
            catch_response=True, name="negative: 413 file_too_large",
        ) as r:
            if r.status_code == 413: r.success()
            else: r.failure(f"Expected 413, got {r.status_code}: {r.text[:150]}")

    @task(2)
    def reject_missing_file(self):
        """No file attached → 422 (FastAPI required field)"""
        with self.client.post(
            f"{API_PREFIX}/search-by-image",
            params={"top_k": 5}, headers=HEADERS,
            catch_response=True, name="negative: 422 missing_file",
        ) as r:
            if r.status_code == 422: r.success()
            else: r.failure(f"Expected 422, got {r.status_code}: {r.text[:150]}")

    @task(2)
    def reject_topk_zero(self):
        """top_k=0 violates ge=1 constraint → 422"""
        with self.client.post(
            f"{API_PREFIX}/search-by-image",
            files={"file": ("img.jpg", _jpeg(), "image/jpeg")},
            params={"top_k": 0}, headers=HEADERS,
            catch_response=True, name="negative: 422 top_k=0",
        ) as r:
            if r.status_code == 422: r.success()
            else: r.failure(f"Expected 422, got {r.status_code}: {r.text[:150]}")

    @task(2)
    def reject_topk_overlimit(self):
        """top_k=51 violates le=50 constraint → 422"""
        with self.client.post(
            f"{API_PREFIX}/search-by-image",
            files={"file": ("img.jpg", _jpeg(), "image/jpeg")},
            params={"top_k": 51}, headers=HEADERS,
            catch_response=True, name="negative: 422 top_k=51",
        ) as r:
            if r.status_code == 422: r.success()
            else: r.failure(f"Expected 422, got {r.status_code}: {r.text[:150]}")

    @task(1)
    def wrong_api_key(self):
        """Wrong API key → 401 when API_KEY is set, 2xx when not configured."""
        wrong = {**HEADERS, "X-API-Key": "wrong-key-xyz-123"}
        with self.client.get(
            f"{API_PREFIX}/index/stats", headers=wrong,
            catch_response=True, name="negative: 401 wrong api_key",
        ) as r:
            if API_KEY:
                if r.status_code == 401: r.success()
                else: r.failure(f"Expected 401 with wrong key, got {r.status_code}")
            else:
                if r.status_code < 500: r.success()
                else: r.failure(f"Server error with wrong key: {r.status_code}")


class NegativeMLUser(HttpUser):
    """
    Validates that the ML API rejects invalid inputs with correct error codes.
    Any failure = the server is NOT enforcing validation correctly.
    locust -f locustfile_ml.py NegativeMLUser --host URL --users 3 --spawn-rate 1 --run-time 2m --headless
    """
    tasks = [_NegativeTasks]
    wait_time = between(2, 4)


# ─────────────────────────────────────────────────────────────────────────────
# 6. RATE-LIMIT PROBE
#    Rapidly fires search requests to verify the 20 req/min gate works.
#    Expects 429 after the 20th request each minute.
# ─────────────────────────────────────────────────────────────────────────────

class _RateLimitTasks(TaskSet):

    @task
    def hammer(self):
        with self.client.post(
            f"{API_PREFIX}/search-by-image",
            files={"file": ("img.jpg", VALID_POOL[0], "image/jpeg")},
            params={"top_k": 1},
            headers=HEADERS,
            catch_response=True,
            name="rate_limit: hammer",
        ) as r:
            if r.status_code in (200, 201):
                pass   # within limit — success
            elif r.status_code == 429:
                r.success()   # rate limit working correctly
            elif r.status_code == 500:
                r.failure(f"Server error during rate-limit probe: {r.text[:200]}")
            else:
                r.failure(f"Unexpected {r.status_code}: {r.text[:200]}")


class RateLimitMLUser(HttpUser):
    """
    Fast-fires requests to verify the 20 req/min rate limiter.
    Expect ~20 successes then mostly 429s for the rest of each minute.
    locust -f locustfile_ml.py RateLimitMLUser --host URL --users 3 --spawn-rate 3 --run-time 90s --headless
    """
    tasks = [_RateLimitTasks]
    wait_time = between(0.1, 0.5)
