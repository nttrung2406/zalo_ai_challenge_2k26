#!/usr/bin/env bash
# Download the inference model (Qwen/Qwen3-14B, Apache-2.0) at a FIXED revision into models/Qwen3-14B/ and check
# every file against the SHA-256 recorded by Hugging Face (LFS files) before it is baked into the image.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=Qwen/Qwen3-14B
REV=${QWEN_REV:-40c069824f4251a91eefaf281ebe4c544efd3e18}
DST=models/Qwen3-14B
mkdir -p "$DST"
FILES="config.json generation_config.json merges.txt vocab.json tokenizer.json tokenizer_config.json LICENSE README.md
model.safetensors.index.json $(printf 'model-%05d-of-00008.safetensors ' 1 2 3 4 5 6 7 8)"
for f in $FILES; do
  if [ -s "$DST/$f" ]; then echo "have $f"; continue; fi
  echo "get  $f"
  curl -fL --retry 5 -C - --progress-bar -o "$DST/$f.part" "https://huggingface.co/$REPO/resolve/$REV/$f"
  mv "$DST/$f.part" "$DST/$f"
done
echo "$REPO@$REV" > "$DST/REVISION"
# verify LFS files against the hub's sha256
curl -s "https://huggingface.co/api/models/$REPO/tree/$REV" | python3 -c '
import hashlib, json, sys, os
bad = 0
for e in json.load(sys.stdin):
    lfs = e.get("lfs")
    p = os.path.join(sys.argv[1], e["path"])
    if not lfs or not os.path.exists(p):
        continue
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    ok = h.hexdigest() == lfs["oid"]
    bad += not ok
    print(("OK  " if ok else "BAD ") + e["path"])
sys.exit(1 if bad else 0)' "$DST"
