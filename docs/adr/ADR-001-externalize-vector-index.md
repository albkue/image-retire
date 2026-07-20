# ADR-001: Externalize the Vector Index for Horizontal Scaling

**Status:** Proposed
**Date:** 2026-07-20
**Deciders:** ML service owner

## Context

The FAISS index in the ML search service is an **in-process, mutable, disk-backed**
object (`search/faiss_index.py`). `/index-product` and `/rebuild-index` mutate it
live inside the API process, and the rate limiter (`app/main.py`) is a
process-local dict.

Consequences of the current design:

- Two replicas behind a load balancer would have **divergent indices** — a write
  hits one replica only.
- Rate limit counters are per-process, so N replicas allow N× the intended rate.
- `rebuild-index` clears the live index before repopulating; a worker restart
  mid-rebuild leaves an empty index until the next full rebuild.
- Writes race: `/index-product` mutates and saves the on-disk files with no lock.

This caps the service at one replica: reads cannot scale out and writes are not
durable or shared. Load testing exists (`locustfile_ml.py`), so throughput is a
real concern.

## Decision

Adopt **Option A**: serve searches from a read-only index artifact built by a
separate indexer job, published atomically, and hot-reloaded by API replicas.
Pair the change with Redis-backed rate limiting so the whole service becomes
replica-safe at once.

## Options Considered

### Option A: Read-only index artifact + separate indexer (chosen)

API replicas load an immutable index built by an offline `rebuild` job; a new
artifact is published (versioned directory or object storage) and replicas
hot-reload it.

| Dimension | Assessment |
|-----------|------------|
| Complexity | Low–Med |
| Cost | None new |
| Scalability | Reads scale horizontally |
| Team familiarity | High (keeps FAISS) |

**Pros:**
- N read replicas; atomic index swaps
- Removes write races from the request path
- Keeps existing FAISS code and knowledge

**Cons:**
- Near-real-time indexing needs a rebuild cadence
- `/index-product` becomes "enqueue for next build", not "apply now"

### Option B: Managed vector DB (Qdrant / Milvus / pgvector)

Move vectors to an external store all replicas share.

| Dimension | Assessment |
|-----------|------------|
| Complexity | Med |
| Cost | New infra to run |
| Scalability | Reads + writes scale; real deletes |
| Team familiarity | Low–Med |

**Pros:**
- True CRUD including deletes (FAISS HNSW cannot delete vectors)
- Live per-item writes
- Filtered search (category + vector in one query) — would subsume part of
  `search/catalog_client.py`

**Cons:**
- Operational overhead of running the store
- A network hop per search
- Rewrite of the `search/` layer

### Option C: Keep single-instance, scale vertically

Do nothing; grow the box.

**Pros:** zero work.
**Cons:** hard ceiling; no write durability; the rate limiter and index remain
per-process forever.

## Trade-off Analysis

The read path (`/search-by-image`) is the hot path. The write path
(`/index-product`, `/rebuild-index`) is low-frequency and already tolerant of
eventual consistency — `rebuild-index` is a full batch job today. That asymmetry
favors Option A: horizontal read scaling for the least change, keeping the FAISS
code already in place.

Move to Option B only when one of these becomes a requirement:
- live per-item index writes (sub-minute freshness), or
- vector search with metadata filtering in a single query.

Either would also eliminate the FAISS no-delete limitation and much of the
catalog round-trip.

## Consequences

**Easier:**
- Stateless API replicas; horizontal scaling of reads
- Atomic index swaps; failed rebuilds never leave an empty live index
- Write races leave the request path entirely

**Harder:**
- An index-publishing/reload mechanism must be built (version file or mtime
  polling, plus a reload endpoint or signal)
- `/index-product` semantics change to asynchronous ("accepted", not "indexed")

**Revisit:**
- Redis-backed rate limiting should land in the same change (the in-process
  caveat is already documented in `app/main.py`)
- Re-evaluate Option B if near-real-time indexing or filtered vector search
  becomes a product requirement

## Action Items

1. [ ] Extract `SearchPipeline.search()` out of the endpoint (unblocks testing + reuse)
2. [ ] Add `index.d == dimension` guard in `load_index()` and fail `/ready` on mismatch
3. [ ] Collapse the two weighting systems (endpoint α/β/γ vs merger internals) into one owner
4. [ ] Normalize both FAISS indices to cosine so fused scores are comparable
5. [ ] Make `rebuild-index` build-new-then-atomic-swap with bounded-concurrency downloads
6. [ ] Split the indexer into its own job/worker; publish versioned index artifacts
7. [ ] Move rate limiting to Redis in the same change
