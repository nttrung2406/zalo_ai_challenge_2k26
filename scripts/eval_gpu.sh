#!/usr/bin/env bash
# Measure the submission pipeline on a TRAIN sample, on the GPU machine, in minutes instead of a full public run.
# Uses the built image (vLLM + Qwen3-14B + venv) but mounts the LOCAL src/ and predict.sh over it, so code / setting
# changes are tested without rebuilding. Train has answers.jsonl, so every answer is scored.
#
#   bash scripts/eval_gpu.sh [label]                 all 30 train businesses, 12 questions each
#   N_BIZ=8 Q_PER_BIZ=20 bash scripts/eval_gpu.sh x  smaller / larger sample (fixed seed: same sample every time)
#   then compare labels:  .venv/bin/python scripts/eval_report.py eval_runs/<a> eval_runs/<b>
#
# Note: the loader library is built from train, so the matcher skips a business's own loader (no leakage), but
# loaders of sibling train businesses of the same template are fair game, as they will be for the private test.
set -euo pipefail
cd "$(dirname "$0")/.."
TAG=zaic2026_datamate_${TEAM:-ntrung}:final
LABEL=${1:-$(date +%m%d_%H%M)}
EVAL=$PWD/eval_runs/$LABEL
N_BIZ=${N_BIZ:-30}
Q_PER_BIZ=${Q_PER_BIZ:-12}
SEED=${SEED:-7}

docker image inspect "$TAG" > /dev/null 2>&1 || { echo "!! image $TAG not found: make submission (or docker load)" >&2; exit 1; }
rm -rf "$EVAL" && mkdir -p "$EVAL/data/data" "$EVAL/out"

python3 - "$EVAL/data" "$N_BIZ" "$Q_PER_BIZ" "$SEED" <<'EOF'
import json, os, random, shutil, sys
dst, n_biz, q_per, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
qs = [json.loads(l) for l in open("train/questions.jsonl") if l.strip()]
ans = {json.loads(l)["id"]: l for l in open("train/answers.jsonl") if l.strip()}
bizs = sorted({q["business_id"] for q in qs})
rnd = random.Random(seed)
pick = sorted(rnd.sample(bizs, min(n_biz, len(bizs))))
sel = []
for b in pick:
    bq = [q for q in qs if q["business_id"] == b]
    sel += rnd.sample(bq, min(q_per, len(bq)))  # random questions, not the first ones (the bank used the first 24)
    shutil.copytree(os.path.join("train/data", b), os.path.join(dst, "data", b))
for f in ("rulebook.md", "calendar.csv"):
    shutil.copy(os.path.join("train", f), dst)
with open(os.path.join(dst, "questions.jsonl"), "w") as f:
    f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in sel)
with open(os.path.join(dst, "answers.jsonl"), "w") as f:
    f.writelines(ans[q["id"]] for q in sel)
print(f">> sample: {len(pick)} businesses, {len(sel)} questions -> {dst}")
EOF

echo ">> run $LABEL (local src/ and predict.sh mounted over the image)"
t0=$(date +%s)
docker run --rm --gpus '"device=0,1"' --network none --shm-size=16g --entrypoint bash \
  -v "$PWD/src":/code/src:ro -v "$PWD/predict.sh":/code/predict.sh:ro \
  -v "$EVAL/data":/data:ro -v "$EVAL/out":/result "$TAG" /code/predict.sh
echo ">> wall time $(( $(date +%s) - t0 )) s"
${PYTHON:-.venv/bin/python} scripts/eval_report.py "$EVAL"
