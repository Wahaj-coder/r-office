"""
webhook_server.py
-----------------
FastAPI server. Receives GitHub / Bitbucket push webhooks.

Features:
  - Per-repo queue + lock (sequential per repo, parallel across repos)
  - Job persistence to disk (survives crash/restart)
  - Self-cleaning worker threads (no background cleanup thread)
  - Repo rename: set_payload only, no collection copy
  - File rename: set_payload only, no re-embed
"""
import os, hmac, hashlib, json, threading, time, shutil
from queue import Queue, Empty
from pathlib import Path
from fastapi import FastAPI, Request, HTTPException
from dotenv import load_dotenv

from ingestor import ingest, _repo_name

load_dotenv()

WEBHOOK_SECRET      = os.getenv("WEBHOOK_SECRET", "").encode()
DEFAULT_BRANCH      = os.getenv("DEFAULT_BRANCH", "main")
JOBS_DIR            = Path(os.getenv("JOBS_DIR", "./jobs"))
WORKER_IDLE_TIMEOUT = int(os.getenv("WORKER_IDLE_TIMEOUT", "1800"))  # 30 min

JOBS_DIR.mkdir(exist_ok=True)
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app):
    _recover_jobs()
    yield

app = FastAPI(title="RAG Webhook Server", lifespan=lifespan)


# ─────────────────────────────────────────────────────────────────────────────
# Per-repo state
# ─────────────────────────────────────────────────────────────────────────────

class _RepoState:
    def __init__(self):
        self.queue  = Queue()
        self.lock   = threading.Lock()
        self.thread = None


_repos:        dict = {}
_registry_lock = threading.Lock()


def _get_state(repo: str) -> _RepoState:
    with _registry_lock:
        if repo not in _repos:
            state        = _RepoState()
            _repos[repo] = state
            state.thread = threading.Thread(target=_worker, args=(repo,), daemon=True)
            state.thread.start()
        return _repos[repo]


# ─────────────────────────────────────────────────────────────────────────────
# Worker — self-cleans after WORKER_IDLE_TIMEOUT seconds with no new jobs
# ─────────────────────────────────────────────────────────────────────────────

def _worker(repo: str):
    while True:
        state = _repos.get(repo)
        if state is None:
            break
        try:
            job = state.queue.get(timeout=WORKER_IDLE_TIMEOUT)
        except Empty:
            with _registry_lock:
                if repo in _repos and _repos[repo].queue.empty():
                    del _repos[repo]
                    print(f"[webhook] worker idle timeout — cleaned up repo={repo}")
            break
        try:
            with state.lock:
                ingest(**job)
            _delete_job(repo, job)
        except Exception as e:
            print(f"[webhook] ingest failed for repo={repo}: {e}")
            _delete_job(repo, job)
        finally:
            state.queue.task_done()


def _enqueue(repo: str, job: dict):
    _persist_job(repo, job)
    state = _get_state(repo)
    state.queue.put(job)
    print(f"[webhook] enqueued job for repo={repo} queue_size={state.queue.qsize()}")


# ─────────────────────────────────────────────────────────────────────────────
# Job persistence
# ─────────────────────────────────────────────────────────────────────────────

def _job_file(repo: str) -> Path:
    return JOBS_DIR / f"{repo}.jsonl"


def _persist_job(repo: str, job: dict):
    with open(_job_file(repo), "a") as f:
        f.write(json.dumps({"job": job, "ts": time.time()}) + "\n")


def _delete_job(repo: str, job: dict):
    path = _job_file(repo)
    if not path.exists():
        return
    lines     = path.read_text().splitlines()
    remaining = [l for l in lines if l and json.loads(l).get("job") != job]
    if remaining:
        path.write_text("\n".join(remaining) + "\n")
    else:
        path.unlink(missing_ok=True)


def _recover_jobs():
    recovered = 0
    for path in JOBS_DIR.glob("*.jsonl"):
        repo = path.stem
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                job = json.loads(line)["job"]
                _get_state(repo).queue.put(job)
                recovered += 1
                print(f"[webhook] recovered job for repo={repo}")
            except Exception as e:
                print(f"[webhook] could not recover job from {path}: {e}")
    if recovered:
        print(f"[webhook] recovered {recovered} jobs from disk")


# ─────────────────────────────────────────────────────────────────────────────
# Signature verification
# ─────────────────────────────────────────────────────────────────────────────

def verify_github_signature(body: bytes, sig_header: str) -> bool:
    if not sig_header or not sig_header.startswith("sha256="):
        return False
    expected = "sha256=" + hmac.new(WEBHOOK_SECRET, body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, sig_header)


# ─────────────────────────────────────────────────────────────────────────────
# GitHub webhook
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/webhook/github")
async def github_webhook(request: Request):
    token = request.query_params.get("token")
    body  = await request.body()
    sig   = request.headers.get("X-Hub-Signature-256", "")

    if WEBHOOK_SECRET and not verify_github_signature(body, sig):
        raise HTTPException(status_code=401, detail="Invalid signature")

    event   = request.headers.get("X-GitHub-Event", "")
    payload = json.loads(body)

    if event == "push":
        repo_url = payload["repository"]["clone_url"]
        branch   = payload["ref"].replace("refs/heads/", "")
        repo     = _repo_name(repo_url)

        changed_files = list({
            f
            for commit in payload.get("commits", [])
            for f in commit.get("added", []) + commit.get("modified", [])
        })
        removed_files = list({
            f
            for commit in payload.get("commits", [])
            for f in commit.get("removed", [])
        })

        print(f"[github] push → {repo_url} branch={branch} "
              f"changed={len(changed_files)} removed={len(removed_files)}")

        if removed_files:
            from qdrant_store import delete_chunks_for_files
            delete_chunks_for_files(repo, removed_files)

        if changed_files:
            _enqueue(repo, dict(
                repo_url=repo_url, branch=branch,
                changed_files=changed_files, token=token,
            ))

    return {"status": "queued"}


# ─────────────────────────────────────────────────────────────────────────────
# Bitbucket webhook
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/webhook/bitbucket")
async def bitbucket_webhook(request: Request):
    token   = request.query_params.get("token")
    body    = await request.body()
    payload = json.loads(body)
    event   = request.headers.get("X-Event-Key", "")

    if event == "repo:push":
        repo_url = payload["repository"].get("links", {}).get("html", {}).get("href")
        if not repo_url:
            repo_url = payload["repository"].get("full_name")
            if repo_url:
                repo_url = f"https://bitbucket.org/{repo_url}"

        repo = _repo_name(repo_url)

        for change in payload.get("push", {}).get("changes", []):
            branch     = change.get("new", {}).get("name", DEFAULT_BRANCH)
            before_sha = change.get("old", {}).get("target", {}).get("hash")
            after_sha  = change.get("new", {}).get("target", {}).get("hash")

            print(f"[bitbucket] push → {repo_url} branch={branch}")

            _enqueue(repo, dict(
                repo_url=repo_url, branch=branch,
                changed_files=None,
                before_sha=before_sha, after_sha=after_sha,
                token=token,
            ))

    return {"status": "queued"}


# ─────────────────────────────────────────────────────────────────────────────
# Manual trigger
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/trigger")
async def manual_trigger(request: Request):
    body     = await request.json()
    repo_url = body.get("repo_url")
    branch   = body.get("branch", "main")
    full     = body.get("full", True)
    token    = body.get("token")

    if not repo_url:
        raise HTTPException(status_code=400, detail="repo_url required")

    repo = _repo_name(repo_url)
    _enqueue(repo, dict(
        repo_url=repo_url, branch=branch,
        changed_files=None if full else body.get("changed_files", []),
        token=token,
    ))
    return {"status": "queued", "repo_url": repo_url, "branch": branch}


# ─────────────────────────────────────────────────────────────────────────────
# Repo rename — set_payload only, no collection copy
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/rename")
async def rename_repo(request: Request):
    """
    Repo URL changed (renamed/moved/transferred).
    Updates repo_url field in ALL chunk payloads via set_payload.
    Renames local clone folder.
    Collection name stays the same — it's keyed by old repo name which is fine.
    No re-chunking, no re-embedding, no collection copy.

    Body: { "old_repo_url": "...", "new_repo_url": "..." }
    """
    body    = await request.json()
    old_url = body.get("old_repo_url")
    new_url = body.get("new_repo_url")

    if not old_url or not new_url:
        raise HTTPException(status_code=400, detail="old_repo_url and new_repo_url required")

    collection = _repo_name(old_url)  # collection name stays as old repo name

    from qdrant_store import get_client
    client   = get_client()
    existing = [c.name for c in client.get_collections().collections]

    if collection not in existing:
        raise HTTPException(status_code=404, detail=f"collection '{collection}' not found")

    # Scroll all chunks, set_payload repo_url in batches — no copy, no delete
    updated, offset = 0, None
    while True:
        results, offset = client.scroll(
            collection_name=collection,
            limit=500,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )
        if not results:
            break
        client.set_payload(
            collection_name=collection,
            payload={"repo_url": new_url},
            points=[r.id for r in results],
        )
        updated += len(results)
        if offset is None:
            break

    print(f"[webhook] repo rename: updated repo_url in {updated} chunks in '{collection}'")

    # Rename local clone folder
    local_repos_dir = os.getenv("LOCAL_REPOS_DIR", "./repos")
    old_path = Path(local_repos_dir) / collection
    new_name = _repo_name(new_url)
    new_path = Path(local_repos_dir) / new_name
    if old_path.exists() and old_path != new_path:
        shutil.move(str(old_path), str(new_path))
        print(f"[webhook] repo rename: local clone '{old_path}' → '{new_path}'")

    return {
        "status":         "done",
        "collection":     collection,
        "chunks_updated": updated,
        "new_repo_url":   new_url,
    }


# ─────────────────────────────────────────────────────────────────────────────
# File rename — set_payload only, scoped to collection
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/rename-file")
async def rename_file(request: Request):
    """
    File renamed/moved within a repo.
    Updates file_path in all chunk payloads for that file.
    Scoped to collection_name so repos stay isolated.
    No re-chunking, no re-embedding.

    Body: { "repo_url": "...", "old_file_path": "src/old.py", "new_file_path": "src/new.py" }
    """
    body          = await request.json()
    repo_url      = body.get("repo_url")
    old_file_path = body.get("old_file_path")
    new_file_path = body.get("new_file_path")

    if not repo_url or not old_file_path or not new_file_path:
        raise HTTPException(status_code=400, detail="repo_url, old_file_path, new_file_path required")

    collection = _repo_name(repo_url)

    from qdrant_store import get_client
    from qdrant_client.models import Filter, FieldCondition, MatchValue

    client   = get_client()
    existing = [c.name for c in client.get_collections().collections]

    if collection not in existing:
        raise HTTPException(status_code=404, detail=f"collection '{collection}' not found")

    # Scroll only chunks matching old_file_path in this collection
    updated, offset = 0, None
    file_filter = Filter(must=[
        FieldCondition(key="file_path", match=MatchValue(value=old_file_path))
    ])

    while True:
        results, offset = client.scroll(
            collection_name=collection,
            scroll_filter=file_filter,
            limit=500,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )
        if not results:
            break
        client.set_payload(
            collection_name=collection,
            payload={"file_path": new_file_path},
            points=[r.id for r in results],
        )
        updated += len(results)
        if offset is None:
            break

    print(f"[webhook] file rename: '{old_file_path}' → '{new_file_path}' "
          f"in '{collection}', {updated} chunks updated")

    return {
        "status":         "done",
        "collection":     collection,
        "old_file_path":  old_file_path,
        "new_file_path":  new_file_path,
        "chunks_updated": updated,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Health
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status":       "ok",
        "active_repos": len(_repos),
        "queues":       {repo: s.queue.qsize() for repo, s in _repos.items()},
    }


# ─────────────────────────────────────────────────────────────────────────────
# Startup
# ─────────────────────────────────────────────────────────────────────────────

from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    _recover_jobs()   # startup logic
    yield             # app runs here
    # (optional shutdown logic here)