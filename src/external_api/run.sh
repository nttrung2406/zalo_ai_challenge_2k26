#!/usr/bin/env bash
# API mode: build the Docker image and answer every question of $DATA_DIR into $OUT_DIR.
# Settings come from .env (see .env.example). Usage: src/external_api/run.sh   (or: make api)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
[ -f .env ] || { echo "Missing .env: copy .env.example to .env and fill it in." >&2; exit 1; }
set -a; . ./.env; set +a

IMAGE=${DOCKER_IMAGE:-datamate-api}
DATA_DIR=$(realpath "${DATA_DIR:-public_test}")
OUT_DIR=${OUT_DIR:-output}
CACHE_DIR=${DM_CACHE:-.cache}
mkdir -p "$OUT_DIR" "$CACHE_DIR"
OUT_DIR=$(realpath "$OUT_DIR"); CACHE_DIR=$(realpath "$CACHE_DIR")

[ -f "$DATA_DIR/questions.jsonl" ] || { echo "No questions.jsonl in $DATA_DIR (set DATA_DIR in .env)." >&2; exit 1; }
if [ -z "${api_token_gg_stu:-}" ] && [ -z "${ANTHROPIC_API_KEY:-}" ]; then
  echo "Set api_token_gg_stu (Gemini) or ANTHROPIC_API_KEY (Claude) in .env." >&2; exit 1
fi

echo ">> building image $IMAGE"
docker build -f src/external_api/Dockerfile -t "$IMAGE" .

echo ">> answering $DATA_DIR -> $OUT_DIR"
# The cache volume keeps generated loaders and LLM responses between runs (saves API quota).
docker run --rm --user "$(id -u):$(id -g)" \
  --env-file .env -e DM_PROVIDER=api -e DM_CACHE=/cache \
  -v "$DATA_DIR":/data:ro -v "$OUT_DIR":/result -v "$CACHE_DIR":/cache \
  "$IMAGE"

echo ">> done: $OUT_DIR/submission.jsonl ($(wc -l < "$OUT_DIR/submission.jsonl") answers)"
