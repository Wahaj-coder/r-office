"""
search_api.py
-------------
Embed query → Qdrant search → expand via calls/called_by → dedup → rerank → top-k.

Flow:
  1. Embed query
  2. Qdrant vector search (candidate_k results)
  3. Collect all calls + N levels of called_by from results
  4. Fetch those chunks from Qdrant by id
  5. Merge + dedup by (file_path, name)
  6. Rerank
  7. Return top-k
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, List, Dict, Any

from embedder import embed_texts
from qdrant_store import search as qdrant_search, fetch_by_ids
from describer import rerank

app = FastAPI(title="RAG Search API")


class SearchRequest(BaseModel):
    query:          str
    collection:     str
    top_k:          int           = 5
    branch:         Optional[str] = None
    repo_url:       Optional[str] = None
    use_rerank:     bool          = False
    expand_calls:   bool          = True  # follow calls (all callees of results)
    called_by_hops: int           = 2     # how many levels back to follow called_by


# ─────────────────────────────────────────────────────────────────────────────
# Expand via calls / called_by using ids already in Qdrant payload
# ─────────────────────────────────────────────────────────────────────────────

def _expand(
    vector_results: List[Dict[str, Any]],
    collection: str,
    called_by_hops: int,
    expand_calls: bool,
) -> List[Dict[str, Any]]:
    """
    From vector results, collect:
      - ALL ids in their `calls` list (every callee, no limit)
      - `called_by` ids for N hops back (callers of callers)

    Fetches those chunks from Qdrant by their payload `id` field.
    Returns expanded chunks only (caller merges with vector_results).
    """
    fetched_ids = set()
    to_fetch    = set()

    for r in vector_results:
        if expand_calls:
            for cid in r.get("calls", []):
                to_fetch.add(cid)
        for cid in r.get("called_by", []):
            to_fetch.add(cid)

    if not to_fetch:
        return []

    # First expansion fetch
    expanded     = fetch_by_ids(collection, list(to_fetch))
    all_expanded = list(expanded)
    fetched_ids |= to_fetch

    # Follow called_by for remaining hops
    for _ in range(called_by_hops - 1):
        next_fetch = set()
        for r in expanded:
            for cid in r.get("called_by", []):
                if cid not in fetched_ids:
                    next_fetch.add(cid)
        if not next_fetch:
            break
        more = fetch_by_ids(collection, list(next_fetch))
        all_expanded.extend(more)
        fetched_ids |= next_fetch
        expanded = more

    return all_expanded


# ─────────────────────────────────────────────────────────────────────────────
# Dedup by (file_path, name) — chunker guarantees this is unique per chunk
# ─────────────────────────────────────────────────────────────────────────────

def _dedup(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen, unique = set(), []
    for r in results:
        key = (r.get("file_path", ""), r.get("name", ""))
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return unique


# ─────────────────────────────────────────────────────────────────────────────
# Search endpoint
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/search")
def search_endpoint(req: SearchRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="query cannot be empty")

    # 1. Embed
    query_vector = embed_texts([req.query])[0]

    # 2. Vector search — wider candidate set for reranking
    candidate_k = req.top_k * 4 if req.use_rerank else req.top_k

    vector_results = qdrant_search(
        collection_name=req.collection,
        query_vector=query_vector,
        top_k=candidate_k,
        filter_repo=req.repo_url,
        filter_branch=req.branch,
    )

    # 3. Expand: follow calls + called_by using ids in payload
    expanded = _expand(
        vector_results,
        collection=req.collection,
        called_by_hops=req.called_by_hops,
        expand_calls=req.expand_calls,
    )

    # 4. Merge — vector results first so reranker sees best candidates early
    merged = _dedup(vector_results + expanded)

    if not merged:
        return {"results": [], "count": 0}

    # 5. Rerank full merged set
    if req.use_rerank:
        results = rerank(query=req.query, results=merged, top_k=req.top_k)
    else:
        results = merged[: req.top_k]

    return {
        "results": results,
        "count":   len(results),
        "sources": {
            "vector":   len(vector_results),
            "expanded": len(expanded),
            "merged":   len(merged),
        },
    }


@app.get("/health")
def health():
    return {"status": "ok"}