#!/usr/bin/env bash
# Build, check and export the submission image (docker submission guide, sections 9-11).
#   bash scripts/build_submission.sh            build + checks
#   EXPORT=1 bash scripts/build_submission.sh   also docker save | pigz -> .tar.gz, size and .md5
set -euo pipefail
cd "$(dirname "$0")/.."
TEAM=${TEAM:-ntrung}
TAG=zaic2026_datamate_${TEAM}:final
ARCHIVE=zaic2026_datamate_${TEAM}.tar.gz

say() { echo ">> $*"; }
fail() { echo "!! $*" >&2; exit 1; }

# ---- pre-flight -----------------------------------------------------------------------------------------------------
[ -s models/Qwen3-14B/model-00008-of-00008.safetensors ] || fail "model missing: bash scripts/download_model.sh"
[ -s src/example_bank.jsonl ] || fail "src/example_bank.jsonl missing: run training_code/data_generation/run_train_bank.sh"
python3 - <<'EOF' || fail "example bank must contain train businesses only (Rule 6)"
import json, sys
bad = [l for l in open("src/example_bank.jsonl") if l.strip() and not json.loads(l)["business_id"].startswith("biz_")]
sys.exit(1 if bad else 0)
EOF
[ -s src/loader_library/index.json ] || fail "src/loader_library missing: DM_CACHE=.cache_bank python -m src build-library --split train"
ls src/loader_library/*.py | xargs -n1 basename | grep -qv "^biz_" && fail "loader library must contain train businesses only"
grep -rqE "\b(dev_0[0-9]{2}|q_[0-9a-f]{12})\b" src --include=*.py && fail "src references public-test IDs"
[ -s training_code/data_manifest.json ] || fail "training_code/data_manifest.json missing: python3 training_code/data_generation/make_manifest.py"

# ---- build ----------------------------------------------------------------------------------------------------------
say "docker build $TAG"
DOCKER_BUILDKIT=1 docker build --platform linux/amd64 -t "$TAG" .
docker image inspect -f '{{.Os}}/{{.Architecture}} {{.Size}}' "$TAG"

# ---- offline checks without GPU ----------------------------------------------------------------------------------------
say "layout"
docker run --rm --network none --entrypoint "" "$TAG" bash -c \
  'cd /code && find . -maxdepth 2 -not -path "./models/*/*" -not -path "./training_code/data/*" | sort; du -sh /code/models/*'
say "pipeline imports + vLLM version (offline)"
docker run --rm --network none --entrypoint "" "$TAG" bash -c \
  'cd /code && /opt/app/bin/python -c "import src.entrypoints.cli, pandas, numpy; print(\"app ok\", pandas.__version__, numpy.__version__)" &&
   python3 -c "import vllm, torch; print(\"vllm\", vllm.__version__, \"torch\", torch.__version__)"'

cat <<EOF
>> image ready: $TAG
   GPU test (scoring command):
   docker run --rm --gpus '"device=0,1"' --network none --shm-size=16g --entrypoint bash \\
     -v \$PWD/public_test:/data:ro -v \$PWD/output_submit:/result $TAG /code/predict.sh
EOF

# ---- export -----------------------------------------------------------------------------------------------------------
if [ "${EXPORT:-0}" = 1 ]; then
  set -o pipefail
  Z=gzip; command -v pigz > /dev/null && Z="pigz -p 8"
  say "docker save | $Z > $ARCHIVE"
  docker save "$TAG" | $Z > "$ARCHIVE"
  say "uncompressed .tar size (bytes): $($Z -dc "$ARCHIVE" | wc -c)"
  md5sum "$ARCHIVE" > "$ARCHIVE.md5"
  say "md5: $(cat "$ARCHIVE.md5")"
fi
