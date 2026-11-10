#!/usr/bin/env bash
# Run on the GPU machine after `make submission`: the guide's scoring command on public_test, then the checks of
# guide section 10, scored against our best public answers (runs/claude_v3/submission.jsonl, never shipped).
#   bash scripts/test_submission.sh          one run  -> output_submit/
#   RUNS=2 bash scripts/test_submission.sh   two runs -> also compares them (reproducibility, guide section 6)
set -euo pipefail
cd "$(dirname "$0")/.."
TAG=zaic2026_datamate_${TEAM:-ntrung}:final
DATA=$(realpath "${DATA_DIR:-public_test}")
KEY=runs/claude_v3/submission.jsonl
PY=${PYTHON:-.venv/bin/python}

docker image inspect "$TAG" > /dev/null 2>&1 || { echo "!! image $TAG not found: run 'make submission' first" >&2; exit 1; }
command -v nvidia-smi > /dev/null && [ "$(nvidia-smi -L | grep -c '^GPU')" -ge 2 ] || {
  echo "!! this test needs 2 NVIDIA GPUs + NVIDIA Container Toolkit (the scoring machine has 2x RTX 5090)." >&2
  echo "   Run it on the GPU machine: docker load < zaic2026_datamate_ntrung.tar.gz; make submission-test" >&2
  exit 1; }
[ -f "$DATA/questions.jsonl" ] || { echo "!! no questions.jsonl in $DATA (set DATA_DIR)" >&2; exit 1; }

for n in $(seq 1 "${RUNS:-1}"); do
  OUT=$PWD/output_submit
  if [ "$n" -gt 1 ]; then OUT=${OUT}_$n; fi
  rm -rf "$OUT" && mkdir -p "$OUT"
  echo ">> run $n -> $OUT"
  t0=$(date +%s)
  docker run --rm --gpus '"device=0,1"' --network none --shm-size=16g --entrypoint bash \
    -v "$DATA":/data:ro -v "$OUT":/result "$TAG" /code/predict.sh
  echo ">> run $n wall time: $(( $(date +%s) - t0 )) s (limit 21600 s for the private test)"

  "$PY" - "$DATA/questions.jsonl" "$OUT" <<'EOF'
import json, os, sys
qs = [json.loads(l)["id"] for l in open(sys.argv[1]) if l.strip()]
out = sys.argv[2]
sub = [json.loads(l) for l in open(os.path.join(out, "submission.jsonl")) if l.strip()]
assert [r["id"] for r in sub] == qs, "submission.jsonl must have one line per question, in order"
miss = [i for i in qs if not os.path.exists(os.path.join(out, "logs", f"{i}.json"))]
bad = []
for i in qs:
    p = os.path.join(out, "logs", f"{i}.json")
    if os.path.exists(p):
        d = json.load(open(p))
        if not all(k in d for k in ("id", "answer", "elapsed_ms", "thinking")) or not isinstance(d["elapsed_ms"], int):
            bad.append(i)
types = {}
for r in sub:
    types[r["type"]] = types.get(r["type"], 0) + 1
print(f">> {len(sub)} answers {types}; logs missing {len(miss)}, logs without required fields {len(bad)}")
EOF
  [ -f "$KEY" ] && "$PY" -m src score "$KEY" "$OUT/submission.jsonl"
done

if [ "${RUNS:-1}" -ge 2 ]; then
  echo ">> run 1 vs run 2 (should differ by at most 0.03 PA)"
  "$PY" -m src score output_submit/submission.jsonl output_submit_2/submission.jsonl
fi
