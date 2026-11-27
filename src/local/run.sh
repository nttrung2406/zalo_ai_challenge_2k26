#!/usr/bin/env bash
# Local mode: start llama.cpp's llama-server with the GGUF model, answer every question of $DATA_DIR into $OUT_DIR,
# then stop the server. Settings come from .env (see .env.example). Usage: src/local/run.sh   (or: make local)
#
# The defaults mirror predict.sh (the submission run), so a local score predicts the submission score:
#   Qwen3-14B (Q8_0 GGUF, the closest to the image's BF16 weights), all layers on GPU, 98,304-token context per slot
#   with YaRN x4, thinking on, temperature 0.6 / top_p 0.95 / top_k 20 / min_p 0, seed 42, 16,384 new tokens per call,
#   DM_VOTERS=1, and 4 businesses answered in parallel (biggest first), one llama-server slot each.
# Differences that remain: GGUF Q8_0 instead of BF16 and a q8_0 KV cache (so 4 x 98k-token slots fit in 2 x 32 GB);
# llama.cpp's sampler is not vLLM's, so answers are close to the submission's but not identical.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
HERE="$ROOT/src/local"
cd "$ROOT"
[ -f .env ] && { set -a; . ./.env; set +a; }

PY=${PYTHON:-.venv/bin/python}
MODEL_FILE=${MODEL_FILE:-src/local/models/Qwen3-14B-Q8_0.gguf}
HOST=${LLAMA_HOST:-127.0.0.1}
PORT=${LLAMA_PORT:-8080}
CTX=${LLAMA_CTX:-98304}                 # tokens per slot (predict.sh: --max-model-len 98304)
WORKERS=${DM_WORKERS:-4}                # businesses answered in parallel (predict.sh: WORKERS=4)
PARALLEL=${LLAMA_PARALLEL:-$WORKERS}    # one server slot per worker (each worker sends one request at a time)
NGL=${LLAMA_GPU_LAYERS:-99}             # 99 = every layer on GPU; 0 = CPU only
KV_TYPE=${LLAMA_KV_TYPE:-q8_0}          # KV cache type: f16 needs ~16 GB per 98k-token slot, q8_0 half that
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

# ---- pipeline settings: the same fixed values as predict.sh (each overridable from .env) ---------------------------
export DM_PROVIDER=local DM_LLM_CACHE=${DM_LLM_CACHE:-1} DM_VOTERS=${DM_VOTERS:-1}
export LOCAL_LLM_URL="http://$HOST:$PORT/v1" LOCAL_MODEL_ALIAS="$ALIAS" LOCAL_MAX_TOKENS=${LOCAL_MAX_TOKENS:-16384}
export LOCAL_ENABLE_THINKING=${LOCAL_ENABLE_THINKING:-1} LOCAL_TEMPERATURE=${LOCAL_TEMPERATURE:-0.6}
export LOCAL_TOP_P=${LOCAL_TOP_P:-0.95} LOCAL_TOP_K=${LOCAL_TOP_K:-20} LOCAL_MIN_P=${LOCAL_MIN_P:-0}
export LOCAL_SEED=${LOCAL_SEED:-42} PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false

echo ">> starting llama-server ($MODEL_FILE, ctx $CTX x $PARALLEL slot(s), kv $KV_TYPE, gpu layers $NGL)"
# llama-server splits --ctx-size evenly across --parallel slots, so each slot gets CTX tokens.
# YaRN x4 over Qwen3's native 32,768 tokens, as predict.sh passes to vLLM with --hf-overrides.
LD_LIBRARY_PATH="$HERE/llama.cpp:${LD_LIBRARY_PATH:-}" "$SERVER" \
  -m "$MODEL_FILE" --alias "$ALIAS" --host "$HOST" --port "$PORT" \
  --ctx-size $((CTX * PARALLEL)) --parallel "$PARALLEL" -ngl "$NGL" --threads "$THREADS" \
  --rope-scaling yarn --rope-scale 4 --yarn-orig-ctx 32768 \
  --flash-attn on --cache-type-k "$KV_TYPE" --cache-type-v "$KV_TYPE" \
  --seed 42 --jinja --reasoning-format deepseek ${LLAMA_EXTRA_ARGS:-} > "$LOG" 2>&1 &
SERVER_PID=$!
echo "$SERVER_PID" > "$HERE/.server.pid"
stop() { kill "$SERVER_PID" 2>/dev/null && wait "$SERVER_PID" 2>/dev/null; rm -f "$HERE/.server.pid"; }
trap stop EXIT

echo -n ">> waiting for the model to load"
for _ in $(seq 1 900); do
  if curl -sf "http://$HOST:$PORT/health" > /dev/null; then echo " ok"; break; fi
  kill -0 "$SERVER_PID" 2>/dev/null || { echo; echo "llama-server exited, see $LOG" >&2; tail -20 "$LOG" >&2; exit 1; }
  echo -n "."; sleep 2
done
curl -sf "http://$HOST:$PORT/health" > /dev/null || { echo "llama-server did not become ready, see $LOG" >&2; exit 1; }

# ---- answer, business by business, WORKERS at a time (biggest first, as predict.sh) ------------------------------
rm -f "$OUT_DIR/submission.jsonl"
BIZ_LIST=$("$PY" -c "
import json, collections
c = collections.Counter(json.loads(l)['business_id'] for l in open('$DATA_DIR/questions.jsonl') if l.strip())
print(' '.join(b for b, _ in c.most_common()))")
echo ">> answering $DATA_DIR -> $OUT_DIR: $(echo "$BIZ_LIST" | wc -w) businesses, $WORKERS workers"
run_biz() {
  "$PY" -m src run --split "$DATA_DIR" --out "$OUT_DIR" --biz "$1" >> "$OUT_DIR/workers.log" 2>&1 \
    || echo "[$1] worker exit $?" | tee -a "$OUT_DIR/run.log"
}
export -f run_biz
export PY DATA_DIR OUT_DIR
echo "$BIZ_LIST" | tr ' ' '\n' | grep -v '^$' | xargs -P "$WORKERS" -I{} bash -c 'run_biz "$@"' _ {}

# ---- one line per question, in order -------------------------------------------------------------------------------
"$PY" -m src finalize --split "$DATA_DIR" --out "$OUT_DIR"
echo ">> done: $OUT_DIR/submission.jsonl ($(wc -l < "$OUT_DIR/submission.jsonl") answers)"
