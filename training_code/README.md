# training_code: no training was performed

**No model was trained or fine-tuned.** At inference the image uses Qwen3-14B (Qwen/Qwen3-14B @
`40c069824f4251a91eefaf281ebe4c544efd3e18`) unmodified.

Two artifacts are derived from data, both from the **train split only**:
- the **few-shot example bank**, `/code/src/example_bank.jsonl`: (question → program) pairs that the answering
  prompt shows as examples, retrieved by word overlap;
- the **loader library**, `/code/src/loader_library/`: the loaders generated for the train businesses during the
  same run, each with a signature of its raw files (`index.json`). They are reused for new businesses of the same
  export template (see the main README, Approach step 2).

This folder holds everything needed to verify and reproduce both.

## Contents

| Path | What |
|---|---|
| `data/train/` | the provided train split, unchanged: 30 businesses, `questions.jsonl` and `answers.jsonl` with 3,000 questions each, `rulebook.md`, `calendar.csv` |
| `data_generation/run_train_bank.sh` | the generation command |
| `data_generation/empty_bank.jsonl` | the empty bank the generation run starts from, so no examples leak in |
| `data_generation/runs/train_bank/` | the generation run: `submission.jsonl`, per-question logs (`parts/<biz>/logs/<id>.json`: question, every generated program, results, score against `answers.jsonl`) and run logs |
| `logs/llm/` | every prompt/response pair of the run (the pipeline's on-disk LLM cache: JSON with model, text) and `usage.jsonl` (model, tag, seconds, tokens per call) |
| `logs/loaders/` | the generated train loaders used by the run |
| `data_manifest.json` | local paths, sizes, SHA-256 and counts for all of the above, the bank, and the model files |

## How the bank was made

1. **Data.** The provided train split only. Public and private test data were not used, and no test answers were
   collected.
2. **Generator.** The same pipeline as inference (`src/`) in API mode: `DM_PROVIDER=api`, Gemini models in the
   default preference order of `src/config.py` (`gemini-3.5-flash` first), one voter, one reviewer round,
   batches of 8.
3. **Sample.** The first 24 questions of each of the 30 train businesses (`--limit 24`), 720 questions.
4. **Loader library.** `python -m src build-library --split train` copies the train loaders generated in this
   run (cache `DM_CACHE/loaders`) into `src/loader_library/`, keyed by raw-file signature. The command refuses a
   split without `answers.jsonl`, so test data can never be used.
5. **Filter.** `python -m src build-bank` keeps a program only if its answer is scored correct against
   `train/answers.jsonl` (`src/application/examples.py::verified_examples`). The result is
   `src/example_bank.jsonl`. Its counts are in `data_manifest.json`.

Reproduce from the repository root, with a Gemini key in `.env` as `api_token_gg_stu`:

```bash
make setup
bash training_code/data_generation/run_train_bank.sh      # about 1-2 h, ~250 API calls
python training_code/data_generation/make_manifest.py     # rewrites data_manifest.json
```

**Non-deterministic step.** Hosted Gemini responses are not reproducible bit for bit. The exact responses used
are saved in `logs/llm/`. Running with `DM_CACHE` pointing at a cache that contains them replays the run exactly,
with no API calls.

**Hardware and runtime.** A laptop CPU (WSL2, 12 threads, 15 GB RAM); no GPU is needed. The run took about 1–2
hours, bounded by the API rate.
