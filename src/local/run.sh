#!/usr/bin/env bash
# Local mode: start llama.cpp's llama-server with the GGUF model, answer every question of $DATA_DIR into $OUT_DIR,
# then stop the server. Settings come from .env (see .env.example). Usage: src/local/run.sh   (or: make local)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
HERE="$ROOT/src/local"
cd "$ROOT"
[ -f .env ] && { set -a; . ./.env; set +a; }

PY=${PYTHON:-.venv/bin/python}
MODEL_FILE=${MODEL_FILE:-src/local/models/model.gguf}
HOST=${LLAMA_HOST:-127.0.0.1}
PORT=${LLAMA_PORT:-8080}
CTX=${LLAMA_CTX:-32768}
PARALLEL=${LLAMA_PARALLEL:-1}
NGL=${LLAMA_GPU_LAYERS:-0}
THREADS=${LLAMA_THREADS:-$(nproc)}
DATA_DIR=${DATA_DIR:-public_test}
OUT_DIR=${OUT_DIR:-output}
SERVER="$HERE/llama.cpp/llama-server"
LOG="$OUT_DIR/llama-server.log"

[ -x "$SERVER" ] || { echo "llama.cpp is not installed: run 'make local-setup' first." >&2; exit 1; }
[ -s "$MODEL_FILE" ] || { echo "Model not found at $MODEL_FILE: run 'make local-setup' first." >&2; exit 1; }
[ -x "$PY" ] || { echo "Python env not found ($PY): run 'make setup' first." >&2; exit 1; }
[ -f "$DATA_DIR/questions.jsonl" ] || { echo "No questions.jsonl in $DATA_DIR (set DATA_DIR in .env)." >&2; exit 1; }
mkdir -p "$OUT_DIR/logs"

# The alias names the model in the LLM cache, so answers of different GGUF files never mix.
ALIAS=${LOCAL_MODEL_ALIAS:-$(basename "$MODEL_FILE" .gguf)}

echo ">> starting llama-server ($MODEL_FILE, ctx $CTX x $PARALLEL slot(s), gpu layers $NGL, $THREADS threads)"
# Each slot gets CTX tokens: llama-server splits --ctx-size evenly across --parallel slots.
LD_LIBRARY_PATH="$HERE/llama.cpp:${LD_LIBRARY_PATH:-}" "$SERVER" \
  -m "$MODEL_FILE" --alias "$ALIAS" --host "$HOST" --port "$PORT" \
  --ctx-size $((CTX * PARALLEL)) --parallel "$PARALLEL" -ngl "$NGL" --threads "$THREADS" \
  --jinja ${LLAMA_EXTRA_ARGS:-} > "$LOG" 2>&1 &
SERVER_PID=$!
echo "$SERVER_PID" > "$HERE/.server.pid"
stop() { kill "$SERVER_PID" 2>/dev/null && wait "$SERVER_PID" 2>/dev/null; rm -f "$HERE/.server.pid"; }
trap stop EXIT

echo -n ">> waiting for the model to load"
for _ in $(seq 1 600); do
  if curl -sf "http://$HOST:$PORT/health" > /dev/null; then echo " ok"; break; fi
  kill -0 "$SERVER_PID" 2>/dev/null || { echo; echo "llama-server exited, see $LOG" >&2; tail -20 "$LOG" >&2; exit 1; }
  echo -n "."; sleep 2
done
curl -sf "http://$HOST:$PORT/health" > /dev/null || { echo "llama-server did not become ready, see $LOG" >&2; exit 1; }

echo ">> answering $DATA_DIR -> $OUT_DIR"
rm -f "$OUT_DIR/submission.jsonl"
DM_PROVIDER=local LOCAL_LLM_URL="http://$HOST:$PORT/v1" LOCAL_MODEL_ALIAS="$ALIAS" \
  "$PY" -m src run --split "$DATA_DIR" --out "$OUT_DIR" --finalize

echo ">> done: $OUT_DIR/submission.jsonl ($(wc -l < "$OUT_DIR/submission.jsonl") answers)"
