#!/usr/bin/env bash
# Render build script: install dependencies and build the RAG index so the
# deployed service can boot without paying the indexing cost at startup.
#
# Render runs this from the repository root (rootDir in render.yaml).
set -euo pipefail

echo "==> Upgrade pip"
python -m pip install --upgrade pip

echo "==> Install dependencies"
pip install -r requirements.txt

echo "==> Pre-build RAG index"
# Build the FAISS vector store into ./data/vector_store so the app boots
# with a warm index on the first cold start. Skip if the policies directory
# is missing (e.g. during a smoke deploy) so we never block the build.
#
# The active embedder is selected via EMBEDDING_BACKEND (see .env / TODO
# for "切换到云端 API"). RAGPipeline.build_index() honors that variable:
#
#   EMBEDDING_BACKEND=local  -> fastembed MiniLM-L6   (384-d, default)
#   EMBEDDING_BACKEND=api    -> OpenAI-compatible HTTP (e.g. BGE-Large
#                               on SiliconFlow, 1024-d)
#
# When switching from local to api (or vice versa) the existing index
# is incompatible (different dim), so we delete it first and rebuild
# from scratch. Without that step the API would either re-create a
# second index with a different file name or, worse, load a wrong-dim
# FAISS index and crash on the first query.
if [ -d "policies" ] && [ -n "$(ls -A policies 2>/dev/null)" ]; then
  if [ -d "data/vector_store" ] && [ -n "$(ls -A data/vector_store 2>/dev/null)" ]; then
    echo "==> Removing stale data/vector_store (will rebuild with current EMBEDDING_BACKEND=${EMBEDDING_BACKEND:-local})"
    rm -rf data/vector_store
  fi
  python -c "from src.rag.rag_pipeline import RAGPipeline; RAGPipeline.build_index()"
else
  echo "==> WARN: policies/ directory missing or empty; skipping RAG pre-build"
fi

echo "==> Build complete"
