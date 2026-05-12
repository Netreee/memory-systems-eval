#!/usr/bin/env bash
set -euo pipefail

# Letta server for AgeMem memgpt bench
# Backend: local PostgreSQL 17 + pgvector 0.8.2 (db=letta)
# LLM/Embedding: dashscope qwen-plus + text-embedding-v3 (1024 dim)
#   Note: adapter calls retrieve() directly, so Letta's own LLM is unused.
#   We still set OPENAI_* so agent creation doesn't fail validation.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export LETTA_PG_URI="${LETTA_PG_URI:-postgresql://${USER:-postgres}@127.0.0.1:5432/letta}"
export LETTA_DIR="${LETTA_DIR:-$SCRIPT_DIR/.letta}"

# dashscope is OpenAI-compatible -> Letta can call it directly, no proxy needed
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://dashscope.aliyuncs.com/compatible-mode/v1}"
if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "OPENAI_API_KEY must be set before starting Letta." >&2
  exit 1
fi

mkdir -p "$LETTA_DIR"

if [[ -n "${LETTA_VENV:-}" ]]; then
  exec "$LETTA_VENV/bin/letta" server --port "${LETTA_PORT:-8283}"
fi

exec letta server --port "${LETTA_PORT:-8283}"
