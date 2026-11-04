# DataMate agent

Answers Vietnamese questions over a small business's raw files (CSV / Excel / SQLite).

**Stage A, once per business.** Gemini writes a loader that converts the raw files into a fixed set of
standard tables. The loader is run, checked and repaired in a loop, then cached.

**Stage B, per question.** Gemini writes a short program against those tables using a tested rules library
(`src/domain`). The program runs in a sandbox, and its result is formatted into the submission line.

## Layout: hexagonal (ports and adapters)

```
src/
  domain/        pure rules, no I/O: parsing, periods, the Biz entity, metrics, schema, scoring, answer format
    rules.py     names available to generated answer code
  ports/         Protocol interfaces: LLMPort, RawDataPort, LoaderRepository, LoaderRunner, CodeSandbox,
                 SplitRepository, ResultSink, ExampleRepository
  application/   use cases: profiling, loader_generation, canonicalization, question_answering, examples,
                 pipeline (RunSplit); prompts/ holds the prompt texts
  adapters/      llm/ (Gemini + on-disk cache), storage/ (raw files, loaders, split dir, example bank),
                 sandbox/ (in-process loader runner, forked answer sandbox), output/ (JSONL sink + logs)
  entrypoints/   cli.py, container.py (wires adapters into use cases), devcheck.py (dev only)
  config.py      settings from env / .env
```

Dependencies point inwards only: `domain` imports nothing from the other layers, and `application` imports only
`domain` and `ports`.

## Usage

```bash
python -m src run --split train --out runs/x --biz biz_111 --limit 16   # scored automatically when answers.jsonl exists
python -m src run --split public_test --out runs/pub --finalize
python -m src gen-loader train/data/biz_111 [--force]
python -m src build-bank runs/x                                          # keeps verified-correct code as few-shot examples
python -m src score train/answers.jsonl runs/x/submission.jsonl
python -m src profile train/data/biz_111
python -m src devcheck biz_111                                           # checks loaders and rules without calling the LLM
python -m pytest tests
```

## Environment

- `api_token_gg_stu`: the Gemini API key, read from `.env`. It is never baked into the Docker image.
- `DM_CACHE`: the cache directory. Default `.cache/`.
- `DM_MODELS`: the model preference order, as a comma-separated list.
- `DM_LLM_CACHE=0`: turns off the LLM response cache.

## Docker

```bash
docker build -t datamate .
docker run --rm -e api_token_gg_stu=... -v $PWD/public_test:/data -v $PWD/out:/result datamate
```

The container writes these files:
- `/result/submission.jsonl`: one line per question.
- `/result/logs/<id>.json`: the question, generated code, execution history, final answer and elapsed time.
- `/result/run.log`: the run log.
