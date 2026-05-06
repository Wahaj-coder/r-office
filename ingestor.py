"""
ingestor.py
-----------
Full ingest pipeline with LLM descriptions:
  1. Clone or pull repo via git
  2. Chunk repo
  3. Generate parallel LLM descriptions (qwen2.5:0.5b)
  4. Fuse description + code into embed_text
  5. Embed via Ollama
  6. Upsert to Qdrant
"""

import os
import re
import subprocess
import argparse
from dotenv import load_dotenv

from chunker import chunk_repo
from embedder import embed_chunks
from qdrant_store import delete_chunks_for_files, upsert_chunks
from describer import describe_chunks, enrich_embed_text, patch_embedder

patch_embedder()  # patches embed_chunks to use embed_text when present

load_dotenv()

LOCAL_REPOS_DIR = os.getenv("LOCAL_REPOS_DIR", "./repos")


# ─────────────────────────────────────────────────────────────────────────────
# Git helpers
# ─────────────────────────────────────────────────────────────────────────────

def _repo_name(repo_url: str) -> str:
    clean = re.sub(r"https://[^@]+@", "https://", repo_url)
    name  = clean.rstrip("/").split("/")[-1].replace(".git", "")
    return re.sub(r"[^a-zA-Z0-9_-]", "_", name)


def _inject_token(repo_url: str, token: str) -> str:
    if "bitbucket.org" in repo_url:
        return repo_url.replace("https://", f"https://x-token-auth:{token}@")
    elif "github.com" in repo_url:
        username = repo_url.split("github.com/")[1].split("/")[0]
        return repo_url.replace("https://", f"https://{username}:{token}@")
    return repo_url


def clone_or_pull(repo_url: str, branch: str = "main", token: str = None) -> str:
    local_path = os.path.join(LOCAL_REPOS_DIR, _repo_name(repo_url))
    os.makedirs(LOCAL_REPOS_DIR, exist_ok=True)
    clone_url = _inject_token(repo_url, token) if token else repo_url

    if not os.path.exists(local_path):
        print(f"[ingestor] Cloning → {local_path}")
        subprocess.run(
            ["git", "clone", "--branch", branch, clone_url, local_path],
            check=True
        )
    else:
        print(f"[ingestor] Pulling latest in {local_path}")
        if token:
            subprocess.run(
                ["git", "-C", local_path, "remote", "set-url", "origin", clone_url],
                check=True
            )
        subprocess.run(["git", "-C", local_path, "pull"], check=True)
        if token:
            subprocess.run(
                ["git", "-C", local_path, "remote", "set-url", "origin", repo_url],
                check=True
            )
    return local_path


def get_current_commit(local_path: str) -> str:
    result = subprocess.run(
        ["git", "-C", local_path, "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def get_changed_files(local_path: str, before_sha: str, after_sha: str) -> list:
    try:
        result = subprocess.run(
            ["git", "-C", local_path, "diff", "--name-only", before_sha, after_sha],
            capture_output=True, text=True, check=True
        )
        files = result.stdout.strip().splitlines()
        print(f"[ingestor] Incremental: {len(files)} files changed between commits")
        return files
    except subprocess.CalledProcessError:
        print("[ingestor] Could not diff commits, falling back to full ingest")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Main ingest
# ─────────────────────────────────────────────────────────────────────────────

def ingest(
    repo_url: str,
    branch: str = "main",
    changed_files: list = None,
    before_sha: str = None,
    after_sha: str = None,
    token: str = None,
    collection_name: str = None,
):
    collection = collection_name or _repo_name(repo_url)

    # 1. Git clone / pull
    local_path = clone_or_pull(repo_url, branch, token=token)
    commit_sha = get_current_commit(local_path)
    print(f"[ingestor] Commit: {commit_sha[:8]}")

    # 2. Resolve changed files
    if changed_files is None and before_sha and after_sha:
        changed_files = get_changed_files(local_path, before_sha, after_sha)

    # 3. Delete stale chunks
    if changed_files:
        print(f"[ingestor] Deleting old chunks for {len(changed_files)} files...")
        delete_chunks_for_files(collection, changed_files)

    # 4. Chunk
    print(f"[ingestor] Chunking {'changed files' if changed_files else 'entire repo'}...")
    chunks = chunk_repo(local_path, changed_files=changed_files)

    if not chunks:
        print("[ingestor] No chunks produced. Done.")
        return

    print(f"[ingestor] {len(chunks)} chunks produced.")

    # 5. Add metadata
    for chunk in chunks:
        chunk["repo_url"]   = repo_url
        chunk["branch"]     = branch
        chunk["commit_sha"] = commit_sha

    # 6. Generate descriptions in parallel (qwen2.5:0.5b)
    print("[ingestor] Generating descriptions...")
    chunks = describe_chunks(chunks)

    # 7. Fuse description + code into embed_text
    chunks = enrich_embed_text(chunks)

    # 8. Embed (patched — uses embed_text not raw text)
    print("[ingestor] Embedding...")
    chunks_with_vectors = embed_chunks(chunks)

    # 9. Upsert to Qdrant (description saved in payload too)
    print("[ingestor] Upserting to Qdrant...")
    upsert_chunks(collection, chunks_with_vectors)

    print(f"[ingestor] ✅ Done. {len(chunks_with_vectors)} chunks indexed into '{collection}'.")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo",       required=True)
    parser.add_argument("--branch",     default="main")
    parser.add_argument("--token",      default=None)
    parser.add_argument("--collection", default=None)
    parser.add_argument("--no-llm",     action="store_true")
    args = parser.parse_args()

    if args.no_llm:
        os.environ["USE_LLM_DESCRIPTIONS"] = "false"

    ingest(
        repo_url=args.repo,
        branch=args.branch,
        token=args.token,
        collection_name=args.collection,
    )