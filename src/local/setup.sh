#!/usr/bin/env bash
# Local mode setup: download a prebuilt llama.cpp release and the GGUF model weights into src/local/.
# Settings come from .env (see .env.example). Usage: src/local/setup.sh   (or: make local-setup)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
HERE="$ROOT/src/local"
cd "$ROOT"
[ -f .env ] && { set -a; . ./.env; set +a; }

VER=${LLAMA_CPP_VERSION:-b11765}
BACKEND=${LLAMA_CPP_BACKEND:-cuda-12.8}     # cpu | cuda-12.8 | cuda-13.4 | vulkan  (Linux x64 builds)
MODEL_FILE=${MODEL_FILE:-src/local/models/Qwen3-14B-Q8_0.gguf}
# default: the submission's model (Qwen3-14B), official Q8_0 GGUF, the closest quantization to its BF16 weights
MODEL_URL=${MODEL_URL:-https://huggingface.co/Qwen/Qwen3-14B-GGUF/resolve/main/Qwen3-14B-Q8_0.gguf}
LLAMA_DIR="$HERE/llama.cpp"

# 1) llama.cpp binaries ------------------------------------------------------------------------------------------
if [ -x "$LLAMA_DIR/llama-server" ] && [ "$(cat "$LLAMA_DIR/.version" 2>/dev/null)" = "$VER-$BACKEND" ]; then
  echo ">> llama.cpp $VER ($BACKEND) already installed"
else
  if [ -n "${LLAMA_CPP_URL:-}" ]; then
    URL=$LLAMA_CPP_URL
  elif [ "$BACKEND" = "cpu" ]; then
    URL="https://github.com/ggml-org/llama.cpp/releases/download/$VER/llama-$VER-bin-ubuntu-x64.tar.gz"
  else
    URL="https://github.com/ggml-org/llama.cpp/releases/download/$VER/llama-$VER-bin-ubuntu-$BACKEND-x64.tar.gz"
  fi
  echo ">> downloading llama.cpp: $URL"
  TMP=$(mktemp -d)
  trap 'rm -rf "$TMP"' EXIT
  curl -fL --progress-bar --retry 3 -o "$TMP/llama.tar.gz" "$URL"
  mkdir -p "$TMP/x" && tar -xzf "$TMP/llama.tar.gz" -C "$TMP/x"
  SERVER=$(find "$TMP/x" -type f -name llama-server | head -1)
  [ -n "$SERVER" ] || { echo "llama-server not found in the archive" >&2; exit 1; }
  rm -rf "$LLAMA_DIR" && mkdir -p "$LLAMA_DIR"
  cp -a "$(dirname "$SERVER")"/. "$LLAMA_DIR"/   # binary + its shared libraries
  echo "$VER-$BACKEND" > "$LLAMA_DIR/.version"
  echo ">> llama.cpp installed in $LLAMA_DIR"
fi
"$LLAMA_DIR/llama-server" --version 2>&1 | head -2 || true

# 2) model weights ------------------------------------------------------------------------------------------------
if [ -s "$MODEL_FILE" ]; then
  echo ">> model already present: $MODEL_FILE ($(du -h "$MODEL_FILE" | cut -f1))"
else
  [ -n "${MODEL_URL:-}" ] || { echo "Set MODEL_URL in .env (a .gguf download link) or put the file at $MODEL_FILE." >&2; exit 1; }
  mkdir -p "$(dirname "$MODEL_FILE")"
  echo ">> downloading model: $MODEL_URL"
  AUTH=()
  [ -n "${HF_TOKEN:-}" ] && AUTH=(-H "Authorization: Bearer $HF_TOKEN")   # only for gated Hugging Face repos
  curl -fL --progress-bar --retry 3 -C - "${AUTH[@]}" -o "$MODEL_FILE.part" "$MODEL_URL"
  mv "$MODEL_FILE.part" "$MODEL_FILE"
  echo ">> model saved: $MODEL_FILE ($(du -h "$MODEL_FILE" | cut -f1))"
fi
