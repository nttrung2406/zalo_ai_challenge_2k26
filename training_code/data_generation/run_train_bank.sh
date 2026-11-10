#!/usr/bin/env bash
# Few-shot bank + loader library generation (no model training): answer a fixed sample of the TRAIN split with the API pipeline,
# starting from an EMPTY example bank, then keep only programs whose answers match train/answers.jsonl.
#   DM_CACHE  holds the generated loaders + every prompt/response (saved as evidence in training_code/logs/)
# Usage (from the repo root, Gemini key in .env):  bash training_code/data_generation/run_train_bank.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export DM_CACHE=${DM_CACHE:-.cache_bank} DM_PROVIDER=api DM_VOTERS=1
# Start from an EMPTY cache (no loaders, no responses from other splits): everything in it then comes from this run
# and is copied to training_code/logs/ as evidence. Re-running resumes (answered questions and cached calls are reused).
OUT=training_code/data_generation/runs/train_bank
LIMIT=${LIMIT:-24}          # questions per train business (30 businesses -> 720 questions)
PY=${PYTHON:-.venv/bin/python}
mkdir -p "$OUT/parts"
ls train/data | xargs -P 4 -I{} sh -c "$PY -m src run --split train --biz {} --limit $LIMIT \
  --bank training_code/data_generation/empty_bank.jsonl --out $OUT/parts/{} > $OUT/parts/{}.log 2>&1"
$PY -m src merge --split train --out "$OUT" "$OUT"/parts/*/
$PY -m src build-bank "$OUT"/parts/*/ --bank src/example_bank.jsonl
# reusable loader library: the train loaders this run generated (fresh cache), keyed by raw-file signature
rm -rf src/loader_library
$PY -m src build-library --split train
# evidence: every prompt/response of the run (LLM cache) + the train loaders it used, then the manifest
mkdir -p training_code/logs/llm training_code/logs/loaders
cp -a "$DM_CACHE"/llm/. training_code/logs/llm/
cp -a "$DM_CACHE"/loaders/biz_*.py training_code/logs/loaders/ 2>/dev/null || true
$PY training_code/data_generation/make_manifest.py
echo ">> bank: $(grep -c . src/example_bank.jsonl) train examples -> src/example_bank.jsonl"
