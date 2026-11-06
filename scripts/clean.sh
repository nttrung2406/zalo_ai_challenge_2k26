#!/usr/bin/env bash
# Remove what a run leaves behind. Outputs ($OUT_DIR) and runs/ are never touched.
#   scripts/clean.sh         llama.cpp package, server pid, Python caches, pickled tables in the cache
#                            (keeps generated loaders + LLM responses: recreating them costs API quota)
#   scripts/clean.sh --all   also the GGUF model weights, the whole cache dir, .venv and the API Docker image
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
[ -f .env ] && { set -a; . ./.env; set +a; }
ALL=0; [ "${1:-}" = "--all" ] && ALL=1
CACHE_DIR=${DM_CACHE:-.cache}
MODEL_FILE=${MODEL_FILE:-src/local/models/model.gguf}

say() { echo ">> $*"; }

if [ -f src/local/.server.pid ] && kill -0 "$(cat src/local/.server.pid)" 2>/dev/null; then
  say "stopping llama-server (pid $(cat src/local/.server.pid))"; kill "$(cat src/local/.server.pid)" || true
fi
rm -f src/local/.server.pid

say "removing llama.cpp package (src/local/llama.cpp)"; rm -rf src/local/llama.cpp
say "removing Python caches"
find . -path ./.venv -prune -o -type d \( -name __pycache__ -o -name .pytest_cache \) -print0 | xargs -0 rm -rf
rm -rf /tmp/dm_cache

if [ "$ALL" = 1 ]; then
  say "removing model weights ($MODEL_FILE, src/local/models)"; rm -rf "$MODEL_FILE" "$MODEL_FILE.part" src/local/models
  say "removing cache dir ($CACHE_DIR)"; rm -rf "$CACHE_DIR"
  say "removing .venv"; rm -rf .venv
  if command -v docker > /dev/null && docker image inspect "${DOCKER_IMAGE:-datamate-api}" > /dev/null 2>&1; then
    say "removing Docker image ${DOCKER_IMAGE:-datamate-api}"; docker image rm "${DOCKER_IMAGE:-datamate-api}" > /dev/null
  fi
elif [ -d "$CACHE_DIR" ]; then
  say "removing pickled tables in $CACHE_DIR (loaders/ and llm/ kept)"; find "$CACHE_DIR" -maxdepth 1 -name "*.pkl" -delete
fi
say "clean done"
