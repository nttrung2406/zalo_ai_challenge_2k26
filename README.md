# DataMate agent

Answers Vietnamese questions over a small business's raw files (CSV / Excel / SQLite).

**Stage A, once per business.** An LLM writes a loader that converts the raw files into a fixed set of standard
tables. The loader is run, checked and repaired in a loop, then cached.

**Stage B, per question.** The LLM writes a short program against those tables using a tested rules library
(`src/domain`). The program runs in a sandbox, and its result is formatted into the submission line.

The LLM can be reached in two ways:

| Mode    | LLM                                                       | Runs in                  | Code              |
|---------|-----------------------------------------------------------|--------------------------|-------------------|
| `api`   | hosted model via API token: Gemini, or Claude if a key is set | Docker                   | `src/external_api/` |
| `local` | GGUF model served by [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server` | this machine, no network | `src/local/`        |

## Quick start

Requirements: Linux x64, `make`, `curl`, Python 3.11+, and either Docker for `api` mode or about 6–12 GB of free
RAM for `local` mode (depending on model size).

```bash
make env          # creates .env from .env.example
nano .env         # set MODE=api or MODE=local, DATA_DIR, and the settings of that mode
make run          # runs the chosen mode (asks for a choice when MODE is not set)
```

The answers are written to `$OUT_DIR/submission.jsonl` (default `output/`). Per-question logs go to
`$OUT_DIR/logs/<id>.json` and the run log to `$OUT_DIR/run.log`.

### Mode `api`: hosted LLM in Docker

1. In `.env`, set `MODE=api` and `api_token_gg_stu=<Gemini key>`. Alternatively, set `ANTHROPIC_API_KEY` to use
   Claude.
2. Run `make api`, or `make run`.

`src/external_api/run.sh` builds the `datamate-api` image (`src/external_api/Dockerfile`) and runs it. It mounts
`DATA_DIR` read-only at `/data`, `OUT_DIR` at `/result`, and `DM_CACHE` at `/cache`, so generated loaders and LLM
responses are reused across runs. The keys are passed with `--env-file .env` and are never stored in the image.

To run the image by hand:

```bash
docker build -f src/external_api/Dockerfile -t datamate-api .
docker run --rm --env-file .env -v $PWD/public_test:/data:ro -v $PWD/output:/result datamate-api
```

### Mode `local`: llama.cpp + GGUF weights

1. In `.env`, set `MODE=local`. Choose the model with `MODEL_URL`, or place a `.gguf` file at `MODEL_FILE`. The
   default is Qwen2.5-Coder-7B-Instruct Q4_K_M (4.7 GB). The competition limit is under 15B parameters.
2. Choose the llama.cpp build: `LLAMA_CPP_BACKEND=cpu` (default), `cuda-12.8`, `cuda-13.4` or `vulkan`. On a GPU,
   set `LLAMA_GPU_LAYERS=99`.
3. Run `make local`, or `make run`. This runs three steps:
   - `make setup` creates `.venv` and installs `requirements.txt`.
   - `make local-setup` (`src/local/setup.sh`) downloads the prebuilt llama.cpp release `LLAMA_CPP_VERSION` into
     `src/local/llama.cpp/` and the model into `MODEL_FILE`. Both downloads are skipped when already present.
   - `make local-run` (`src/local/run.sh`) starts `llama-server` on `LLAMA_HOST:LLAMA_PORT` and waits until the
     model is loaded. It then runs the pipeline with `DM_PROVIDER=local`, which uses the OpenAI-compatible endpoint
     through `src/adapters/llm/llamacpp.py`, and stops the server at the end. The server log is
     `$OUT_DIR/llama-server.log`.

Context size matters. The loader-writing prompts are long: 15–30k tokens, and up to about 70k for a loader review.
Keep `LLAMA_CTX` at 32768 or more. A request that does not fit fails, and the error appears in `run.log`.
`LLAMA_PARALLEL` sets how many requests run at once; each one gets `LLAMA_CTX` tokens.

## Cleaning up

```bash
make clean        # llama.cpp package, Python caches, pickled tables (keeps loaders + LLM responses)
make clean-all    # also model weights, the whole cache dir, .venv and the Docker image
```

To clean automatically after every successful `make run`, `make api` or `make local`, set `CLEAN_AFTER_RUN=1`.
Outputs (`OUT_DIR`) and `runs/` are never deleted.

## Settings (.env)

| Variable | Mode | Meaning |
|---|---|---|
| `MODE` | both | `api` or `local` |
| `DATA_DIR`, `OUT_DIR` | both | test split folder (with `questions.jsonl`), output folder |
| `DM_CACHE` | both | cache of generated loaders, LLM responses and parsed tables (default `.cache`) |
| `DM_VOTERS` | both | programs per question, combined by majority vote (default 1) |
| `CLEAN_AFTER_RUN` | both | `1` = run `scripts/clean.sh` after a successful run |
| `api_token_gg_stu` | api | Gemini API key |
| `DM_MODELS` | api | Gemini models in order of preference, comma separated |
| `ANTHROPIC_API_KEY`, `DM_ANTHROPIC_MODELS` | api | use Claude instead of Gemini |
| `DOCKER_IMAGE` | api | image name (default `datamate-api`) |
| `LLAMA_CPP_VERSION`, `LLAMA_CPP_BACKEND`, `LLAMA_CPP_URL` | local | llama.cpp release tag, build flavour, or a direct archive URL |
| `MODEL_URL`, `MODEL_FILE`, `HF_TOKEN` | local | GGUF download link, where to keep it, token for gated repos |
| `LLAMA_HOST`, `LLAMA_PORT` | local | where `llama-server` listens |
| `LLAMA_CTX`, `LLAMA_PARALLEL`, `LLAMA_GPU_LAYERS`, `LLAMA_THREADS`, `LLAMA_EXTRA_ARGS` | local | server tuning |
| `LOCAL_MAX_TOKENS` | local | max tokens generated per call (default 4096) |

## Layout: hexagonal (ports and adapters)

```
src/
  domain/        pure rules, no I/O: parsing, periods, the Biz entity, metrics, schema, scoring, answer format
    rules.py     names available to generated answer code
  ports/         Protocol interfaces: LLMPort, RawDataPort, LoaderRepository, LoaderRunner, CodeSandbox,
                 SplitRepository, ResultSink, ExampleRepository
  application/   use cases: profiling, loader_generation, canonicalization, question_answering, examples,
                 pipeline (RunSplit); prompts/ holds the prompt texts
  adapters/      llm/ (Gemini, Claude, llama.cpp server + on-disk cache), storage/ (raw files, loaders, split dir,
                 example bank), sandbox/ (in-process loader runner, forked answer sandbox), output/ (JSONL sink + logs)
  entrypoints/   cli.py, container.py (wires adapters into use cases; DM_PROVIDER picks the LLM adapter)
  config.py      settings from env / .env
  external_api/  deployment for mode api: Dockerfile, predict.sh (container entry), run.sh (build + run)
  local/         deployment for mode local: setup.sh (llama.cpp + model download), run.sh (serve + run)
scripts/clean.sh  clean-up after a run
Makefile          entry point: make run | api | local | clean
```

Dependencies point inwards only: `domain` imports nothing from the other layers, and `application` imports only
`domain` and `ports`. `external_api/` and `local/` contain only launch scripts, not Python code.

## Development commands

```bash
python -m src run --split train --out runs/x --biz biz_111 --limit 16   # scored automatically when answers.jsonl exists
python -m src run --split public_test --out runs/pub --finalize
python -m src gen-loader train/data/biz_111 [--force]
python -m src build-bank runs/x                                          # keeps verified-correct code as few-shot examples
python -m src score train/answers.jsonl runs/x/submission.jsonl
python -m src profile train/data/biz_111
python -m src devcheck biz_111                                           # checks loaders and rules without calling the LLM
make test
```
