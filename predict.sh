#!/usr/bin/env bash
# Reads the test split from /data (rulebook.md, calendar.csv, questions.jsonl, data/<biz>/...)
# and writes /result/submission.jsonl plus per-question logs in /result/logs/.
set -euo pipefail
DATA=${1:-/data}
OUT=${2:-/result}
mkdir -p "$OUT/logs"
rm -f "$OUT/submission.jsonl"
export DM_CACHE=${DM_CACHE:-/tmp/dm_cache}
cd "$(dirname "$0")"
python -m src run --split "$DATA" --out "$OUT" --finalize
