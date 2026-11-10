"""Write training_code/data_manifest.json: local paths, sizes, SHA-256 and counts of the shipped data artifacts.

Run from the repository root (paths in the manifest are as they appear inside the image, under /code/).
"""
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IMAGE_PATH = {  # repo path -> path inside the image
    "train": "/code/training_code/data/train",
    "training_code": "/code/training_code",
    "src": "/code/src",
    "models": "/code/models",
}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def image_path(rel):
    top, _, rest = rel.partition("/")
    return os.path.join(IMAGE_PATH.get(top, "/code/" + top), rest) if top in IMAGE_PATH else "/code/" + rel


def files(rel_dir, skip=()):
    out = []
    for d, _, fs in os.walk(os.path.join(ROOT, rel_dir)):
        for f in sorted(fs):
            p = os.path.join(d, f)
            rel = os.path.relpath(p, ROOT)
            if any(s in rel for s in skip):
                continue
            out.append({"path": image_path(rel), "bytes": os.path.getsize(p), "sha256": sha256(p)})
    return sorted(out, key=lambda e: e["path"])


def count_lines(p):
    with open(os.path.join(ROOT, p), encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def main():
    bank = [json.loads(line) for line in open(os.path.join(ROOT, "src/example_bank.jsonl"), encoding="utf-8")
            if line.strip()]
    leaks = [e for e in bank if not str(e.get("business_id", "")).startswith("biz_")]
    lib_dir = os.path.join(ROOT, "src/loader_library")
    if os.path.isdir(lib_dir):
        leaks += [{"business_id": f} for f in os.listdir(lib_dir) if f.endswith(".py") and not f.startswith("biz_")]
    if leaks:
        sys.exit(f"example bank contains {len(leaks)} non-train items (e.g. {leaks[0]['business_id']})")
    run = "training_code/data_generation/runs/train_bank/submission.jsonl"
    manifest = {
        "training_performed": False,
        "note": "No model training or fine-tuning. The only data-derived artifact is the few-shot bank "
                "/code/src/example_bank.jsonl, generated from the provided train split (see training_code/README.md).",
        "inference_model": {
            "name": "Qwen3-14B", "source": "https://huggingface.co/Qwen/Qwen3-14B",
            "revision": "40c069824f4251a91eefaf281ebe4c544efd3e18", "license": "Apache-2.0",
            "parameters": "14.8B", "files": files("models"),
        },
        "datasets": {
            "train": {"source": "Zalo AI Challenge 2026 DataMate, provided train split (unchanged)",
                      "businesses": len(os.listdir(os.path.join(ROOT, "train/data"))),
                      "questions": count_lines("train/questions.jsonl"),
                      "answers": count_lines("train/answers.jsonl"), "files": files("train")},
            "bank_generation_sample": {"description": "first 24 questions of each train business (--limit 24)",
                                       "questions": count_lines(run) if os.path.exists(os.path.join(ROOT, run)) else None},
            "example_bank": {"path": "/code/src/example_bank.jsonl", "items": len(bank),
                             "businesses": len({e["business_id"] for e in bank}),
                             "sha256": sha256(os.path.join(ROOT, "src/example_bank.jsonl"))},
            "loader_library": {"path": "/code/src/loader_library",
                               "loaders": sorted(f[:-3] for f in os.listdir(os.path.join(ROOT, "src/loader_library"))
                                                 if f.endswith(".py")) if os.path.isdir(os.path.join(ROOT, "src/loader_library")) else [],
                               "files": files("src/loader_library") if os.path.isdir(os.path.join(ROOT, "src/loader_library")) else []},
            "validation": "none (no model training)",
        },
        "generation_artifacts": files("training_code", skip=("data_manifest.json", "__pycache__")),
        "generator": {"pipeline": "/code/src (DM_PROVIDER=api)", "models": "Gemini, src/config.py DEFAULT_MODELS order",
                      "command": "bash training_code/data_generation/run_train_bank.sh"},
    }
    with open(os.path.join(ROOT, "training_code/data_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print(f"manifest: bank {len(bank)} items, {len(manifest['generation_artifacts'])} artifact files, "
          f"{len(manifest['inference_model']['files'])} model files")


if __name__ == "__main__":
    main()
