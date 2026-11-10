#!/usr/bin/env bash
# DataMate submission entry point (Zalo AI Challenge 2026). Run with no arguments:
#   bash /code/predict.sh        reads /data, writes /result/submission.jsonl and /result/logs/<id>.json
#
# 1. starts vLLM serving the packaged Qwen3-14B (both GPUs, tensor parallel), fully offline;
# 2. answers the businesses with DM_WORKERS pipeline processes in parallel. Each answer is appended to
#    /result/submission.jsonl as soon as it is computed, and its log is written to /result/logs/;
# 3. stops starting new work at the soft deadline, then rewrites submission.jsonl with one line per question.
# Every setting below is a fixed default (model, seed, sampling, batch size): the organizers run it unchanged.
set -uo pipefail

CODE=/code
DATA=/data
OUT=/result
# test-only overrides (unset in the scoring run): PREDICT_CODE / PREDICT_DATA / PREDICT_OUT / PREDICT_APP_PY,
# PREDICT_LLM_URL = use an already running OpenAI-compatible server instead of starting vLLM
CODE=${PREDICT_CODE:-$CODE}; DATA=${PREDICT_DATA:-$DATA}; OUT=${PREDICT_OUT:-$OUT}
MODEL_DIR=$CODE/models/Qwen3-14B
SERVED=qwen3-14b
PORT=8000
WORKERS=4                    # businesses answered in parallel (each one sends one LLM request at a time)
SOFT_DEADLINE_S=20400        # 5 h 40 min: stop starting new businesses, leave time to finalize (limit 6 h)
APP_PY=${PREDICT_APP_PY:-/opt/app/bin/python}   # app venv (pandas 3 / numpy 2.4), separate from vLLM's Python

mkdir -p "$OUT/logs"
rm -f "$OUT/submission.jsonl"
T0=$(date +%s)
log() { echo "[predict.sh $(date -u +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }

# ---- fixed pipeline settings ----------------------------------------------------------------------------------
export DM_PROVIDER=local DM_CACHE=/tmp/dm_cache DM_LLM_CACHE=1 DM_VOTERS=1
export LOCAL_LLM_URL=http://127.0.0.1:$PORT/v1 LOCAL_MODEL_ALIAS=$SERVED LOCAL_MAX_TOKENS=16384
# Qwen3 thinking mode with its recommended sampling, pinned seed (per-request) for reproducibility
export LOCAL_ENABLE_THINKING=1 LOCAL_TEMPERATURE=0.6 LOCAL_TOP_P=0.95 LOCAL_TOP_K=20 LOCAL_MIN_P=0 LOCAL_SEED=42
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1} PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false
mkdir -p "$DM_CACHE"

# ---- 1. vLLM server ---------------------------------------------------------------------------------------------
if [ -n "${PREDICT_LLM_URL:-}" ]; then
  export LOCAL_LLM_URL=$PREDICT_LLM_URL LOCAL_MODEL_ALIAS=${PREDICT_LLM_MODEL:-$SERVED}
  log "test mode: using the server at $LOCAL_LLM_URL"
  READY=1
else
NGPU=$(nvidia-smi -L 2>/dev/null | grep -c "^GPU" || true)
[ "${NGPU:-0}" -ge 1 ] || NGPU=1
TP=1; [ "$NGPU" -ge 2 ] && TP=2
log "start vLLM: $MODEL_DIR tp=$TP gpus=$NGPU"
# Prompts reach ~70k tokens (loader review) + thinking: YaRN x4 (Qwen3's documented long-context setting).
python3 -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_DIR" --served-model-name "$SERVED" \
  --host 127.0.0.1 --port "$PORT" \
  --tensor-parallel-size "$TP" --dtype bfloat16 --seed 42 \
  --max-model-len 98304 \
  --hf-overrides '{"rope_scaling": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}}' \
  --gpu-memory-utilization 0.90 --max-num-seqs 16 \
  --enable-prefix-caching \
  --reasoning-parser qwen3 \
  > "$OUT/vllm.log" 2>&1 &
VLLM_PID=$!
cleanup() { kill "$VLLM_PID" 2>/dev/null; wait "$VLLM_PID" 2>/dev/null; }
trap cleanup EXIT

for _ in $(seq 1 900); do
  curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && break
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then log "vLLM exited:"; tail -30 "$OUT/vllm.log" | tee -a "$OUT/run.log"; break; fi
  sleep 2
done
READY=0
if curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; then
  READY=1
  log "vLLM ready after $(( $(date +%s) - T0 )) s (load_model_ms=$(( ($(date +%s) - T0) * 1000 )))"
else
  log "vLLM not ready: every question will be abstained"
fi
fi

# ---- 2. answer, business by business, WORKERS at a time --------------------------------------------------------
cd "$CODE"
BIZ_LIST=$("$APP_PY" -c "
import json, collections
c = collections.Counter(json.loads(l)['business_id'] for l in open('$DATA/questions.jsonl') if l.strip())
print(' '.join(b for b, _ in c.most_common()))")   # biggest first: better packing of the parallel workers
log "$(echo "$BIZ_LIST" | wc -w) businesses, $(grep -c . "$DATA/questions.jsonl") questions, $WORKERS workers"

run_biz() {  # one business; skipped once the soft deadline has passed
  local biz=$1 left=$(( SOFT_DEADLINE_S - ($(date +%s) - T0) ))
  if [ "$left" -le 60 ]; then echo "[$biz] skipped: soft deadline reached" >> "$OUT/run.log"; return 0; fi
  timeout --signal=TERM "$left" "$APP_PY" -m src run --split "$DATA" --out "$OUT" --biz "$biz" \
    >> "$OUT/workers.log" 2>&1 || echo "[$biz] worker exit $?" >> "$OUT/run.log"
}
export -f run_biz
export T0 SOFT_DEADLINE_S APP_PY DATA OUT
if [ "$READY" = 1 ]; then
  echo "$BIZ_LIST" | tr ' ' '\n' | grep -v '^$' | xargs -P "$WORKERS" -I{} bash -c 'run_biz "$@"' _ {}
fi

# ---- 3. one line per question, in order --------------------------------------------------------------------------
"$APP_PY" -m src finalize --split "$DATA" --out "$OUT"
log "done in $(( $(date +%s) - T0 )) s: $(grep -c . "$OUT/submission.jsonl") lines in $OUT/submission.jsonl"
