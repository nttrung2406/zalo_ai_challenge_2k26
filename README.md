# DataMate agent: Zalo AI Challenge 2026

This agent answers Vietnamese questions about a small business's raw files (CSV, Excel, SQLite). It writes
small Python programs against standardized tables and runs them. Inference is fully offline: the submission
image serves **Qwen3-14B** with vLLM on the test machine (2× RTX 5090).

## Submission image

| | |
|---|---|
| Image | `zaic2026_datamate_ntrung:final` (linux/amd64), built from `./Dockerfile` |
| Entry point | `bash /code/predict.sh`, with no arguments. It reads `/data` and writes `/result/submission.jsonl` and `/result/logs/<id>.json` |
| Network | not used. `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and every model file is in `/code/models/` |

Scoring command, from the guide:

```bash
docker run --rm --gpus '"device=0,1"' --network none --shm-size=16g --entrypoint bash \
  -v /path/to/public_test:/data:ro -v /path/to/output:/result \
  zaic2026_datamate_ntrung:final /code/predict.sh
```

Build, test and export on the GPU machine, in this order:

```bash
make setup
bash training_code/data_generation/run_train_bank.sh   # 1. few-shot bank from train only (Gemini key in .env)
bash scripts/download_model.sh                          # 2. Qwen3-14B at a fixed revision (SHA-256 checked)
make submission                                         # 3. manifest + docker build + offline checks
make submission-test                                    # 4. scoring command on public_test; PA vs runs/claude_v3
RUNS=2 bash scripts/test_submission.sh                  #    optional: two runs, reproducibility check
make submission-export                                  # 5. docker save | pigz -> .tar.gz, .tar size, .md5
```

To measure a code or setting change on the GPU machine without rebuilding, use the train-sample harness. It
mounts the local `src/` and `predict.sh` over the built image, then reports PA, the stage where each point was
lost, how each loader was obtained and the timing:

```bash
bash scripts/eval_gpu.sh base                        # 30 train businesses x 12 questions (fixed seed)
# ...edit src/ or predict.sh...
bash scripts/eval_gpu.sh try1
.venv/bin/python scripts/eval_report.py eval_runs/base eval_runs/try1   # which questions got fixed / broken
```

`runs/claude_v3/submission.jsonl` holds our best public-test answers. It is the local reference for scoring
(`make score OUT=<dir>`), and like the rest of `runs/` it is never copied into the image.

### Upload and the MD5 check (guide section 11)

`make submission-export` writes three things to the repository root:

| Output | What it is |
|---|---|
| `zaic2026_datamate_ntrung.tar.gz` | the image (`docker save`, compressed with pigz); this is the file you upload |
| `zaic2026_datamate_ntrung.tar.gz.md5` | one line: `<md5>  zaic2026_datamate_ntrung.tar.gz`, the checksum of the archive |
| uncompressed `.tar` size in bytes | printed on screen; copy it down, the organizers ask for it |

The organizers check their downloaded copy against the `.md5` file. **Do not rename or recompress the archive
after the `.md5` file is made**: the file name is written inside it, and any change gives a different checksum.

1. **Check the archive locally**, right after export:

   ```bash
   md5sum -c zaic2026_datamate_ntrung.tar.gz.md5     # must print: zaic2026_datamate_ntrung.tar.gz: OK
   cat zaic2026_datamate_ntrung.tar.gz.md5           # the line to send to the organizers
   ```

2. **Upload both files to Google Drive.** The archive is about 35–40 GB, which needs a Google One plan with
   100 GB or more. Third-party tools such as `rclone` may be blocked by Google or by a Workspace admin ("Access
   blocked" at login), so use Google's own client, **Google Drive for desktop** (Windows/macOS), which uploads in
   the background, retries and resumes after a restart or a network drop:

   1. Install it from <https://www.google.com/drive/download/> and sign in. Drive appears as a drive letter,
      usually `G:\My Drive`.
   2. It copies the file into its local cache before uploading, so the cache disk (by default `C:`) needs about
      40 GB free. To use another disk: Drive for desktop → Settings (gear) → Preferences → Local cached files
      directory.
   3. Copy the two files into `G:\My Drive\zaic2026\`. From WSL, the files are visible in Windows Explorer at
      `\\wsl.localhost\<distro>\home\<user>\zl_challenge\` (run `wslpath -w .` in the repo to print the exact
      path); drag them across. Or copy from a WSL shell after mounting the Drive letter:

      ```bash
      sudo mkdir -p /mnt/g && sudo mount -t drvfs G: /mnt/g
      mkdir -p "/mnt/g/My Drive/zaic2026"
      cp zaic2026_datamate_ntrung.tar.gz zaic2026_datamate_ntrung.tar.gz.md5 "/mnt/g/My Drive/zaic2026/"
      ```

   4. Wait until the Drive for desktop tray icon shows the upload as finished. Keep the PC awake and do not delete
      the local files until then; a 35–40 GB upload takes hours on most connections.

   Without Drive for desktop, the browser upload at drive.google.com also works (Chrome, **New → File upload**).
   It resumes after short network drops but not after the tab or the PC is closed, so keep both open until it ends.

   Then share the files: in drive.google.com, right-click each file (or the `zaic2026` folder), choose **Share**,
   set General access to **Anyone with the link: Viewer**, and click **Copy link**. Keep the archive's name exactly
   as it is.

3. **Verify the link from another machine** (or a fresh folder) before sending it. Download both files exactly as
   the organizers will, keep the original file names, then check. You can download in the browser (for a file
   this large, Drive shows a "can't scan for viruses" page; click **Download anyway**) or with `gdown`:

   ```bash
   pip install -U gdown
   gdown --fuzzy "<share link of the .tar.gz>"       # keeps the original file name
   gdown --fuzzy "<share link of the .md5>"
   md5sum -c zaic2026_datamate_ntrung.tar.gz.md5     # OK = the link works and the file is intact
   ```

   `FAILED` means the copy is damaged or incomplete: upload again (do not regenerate the `.md5` unless you also
   re-exported the image). On macOS, use `md5 -r zaic2026_datamate_ntrung.tar.gz` and compare by eye. If `gdown`
   reports "too many users have viewed or downloaded this file", Drive's daily download quota for the file was hit;
   wait a few hours or download it in the browser while signed in.

4. **Send the organizers:**
   - the Google Drive link of the `.tar.gz`;
   - the `.md5` line (or the `.md5` file's link);
   - the uncompressed `.tar` size in bytes.

   Optionally confirm the image loads on a Docker machine with `docker load < zaic2026_datamate_ntrung.tar.gz`,
   which prints `Loaded image: zaic2026_datamate_ntrung:final`.

After the solution deadline, do not upload a new archive or replace the files on Drive: the image must stay frozen.

### Folder layout in the image

```
/code/
  predict.sh            entry point (fixed settings, see below)
  README.md             this file
  requirements.txt      pipeline dependencies, installed in /opt/app (a venv separate from vLLM's Python)
  src/                  inference code (hexagonal: domain / ports / application / adapters / entrypoints)
  models/Qwen3-14B/     model weights, tokenizer and configs (Qwen/Qwen3-14B @ 40c0698)
  training_code/        no training was done: few-shot bank generation, its data, logs and data_manifest.json
```

## Approach

1. **Serving.** `predict.sh` starts vLLM 0.10.1.1 with Qwen3-14B in BF16, tensor parallel over the two GPUs,
   with the `qwen3` reasoning parser. Context is extended to 98,304 tokens with YaRN ×4, the documented Qwen3
   long-context setting. It then answers the businesses with 4 pipeline processes in parallel, largest
   business first.
2. **Reading the data (stage A, once per business).** The business files come from a few recurring export
   templates. Matching to a loader library goes first:
   - Each **train** business's loader is kept in `src/loader_library/`, indexed by a signature of its file names
     and column headers.
   - For a new business, the 3 most similar library loaders are run on its raw files, first as they are and then
     through a deterministic **column alignment** (`src/application/column_align.py`). Same-template businesses
     differ by synonym column names in shuffled order, optional columns, header position, file names, status
     wording and subtotal rows. The alignment renames this business's columns to the names the loader expects,
     matching them by generic point-of-sale vocabulary and by data profile. It also maps status words by meaning,
     drops summary rows the template did not have, and leaves missing optional columns empty.
   - The first one that passes every deterministic check is used, with no LLM call. The checks are:
     - it runs and the schema is valid;
     - every data file is read;
     - the data reaches the README's last date;
     - dates and amounts parse;
     - the canonical statuses agree, in both directions, with the raw status words (cancelled, returned,
       in delivery).
   - A near miss (it runs but fails a check) becomes the starting draft that the LLM repairs.

   Only when nothing similar exists does the LLM write a loader from scratch, as follows. The raw files are
   profiled: every sheet, file and table, with column statistics and samples. The LLM writes a *loader*, a Python function that converts the raw files
   into a fixed schema of standard tables (orders, lines, products, customers, payments, debts, installments,
   warranty, ...). The loader runs in-process and is checked by deterministic audits (schema, totals,
   duplicates, dates). It is then reviewed and repaired by the LLM in a loop. A deterministic clean-up step
   (`src/domain/schema.py::finalize_tables`) runs on every loader's output.
   **Businesses that are not shops (free-form mode).** The private round adds records that have no orders or
   item lines: a household spending ledger, school grade books, timesheets and payroll, a boarding house, a pawn
   book, wedding-dress rental slips. One cached LLM call per business (`src/application/freeform.py`) classifies
   it as `sales` or `other`. An `other` business, or a sales shop whose canonical loader fails, gets a
   **free-form loader** instead: the LLM writes `load(raw)` returning whatever tidy tables fit the data (one row per
   real record, every column kept, parsed dates and money, directory ids) plus NOTES. It is run, checked for
   errors, empty tables and unparsed date or money columns, and repaired for up to 3 rounds. Answer programs then
   work on these tables (`src/domain/free_business.py`) with the period, lunar and parsing helpers.

   **Adapting to the private rounds.** Every split ships its own `rulebook.md`. The pipeline reads the rulebook
   of the split it is answering, passes it to every loader and answer prompt, and hard-codes no rule that differs
   between releases. Two private releases were handled:

   | | private test (v1) | private test v2 |
   |---|---|---|
   | Businesses / questions | 14 / 500 | 17 / 500 (8 new businesses; the data of the other 9 regenerated) |
   | Returned orders | counted as orders (only cancelled orders dropped) | dropped entirely, even when only partly returned (same as public) |
   | Section numbering | §5 industry, §6 unanswerable, §7 file conventions, §8 answer format | public numbering: §6 industry, §7 unanswerable, §8 file conventions, §9 answer format, §10 vocabulary |
   | New industries / rules | ledger, school, payroll, boarding house, pawn book, dress rental, bakery, florist, online shop | adds holiday windows (14/2, 8/3, 20/10, 20/11), rainy / dry season, 3-month trend, "đơn bị bom", per-day averages over calendar days |

   The fixes, in the order they were needed:
   - **Counted order statuses come from the rulebook text** (`src/domain/business.py::set_counted_statuses`),
     not from a constant. A rulebook that says *"đơn tính là đơn không huỷ, gồm đơn trả hàng"* (v1) counts
     returned orders; one that says *"không huỷ và không trả hàng"* (public, v2) drops them. When unsure, returns
     are dropped. The choice is logged at the start of each run.
   - **Free-form mode** (described above) for the non-shop businesses the private rounds introduced.
   - **Parsers for the private files' formats:** money as `3 củ 5 xị`, `6 lít 5`, `50 cá`, `1m077`, `6tr3`;
     dates as `T1/25`, `Thứ ba, 01/07/2025`, `3 thg 4 2026`, Excel serials; lunar notes (`rằm tháng Giêng`,
     `17/8 ÂL`) via `parse_lunar` and `calendar.csv`.
   - **Prompts name rulebook sections by title, not number.** v2 renumbered the sections, so a prompt saying
     "§5 has the industry rules" sent the model to the stock section. The prompts now say "section *Theo ngành*",
     "*Cách ghi trong file*", "*Không trả lời được*", which hold in every release.
   - **Period helpers for v2's new time rules** (`src/domain/periods.py`, exposed to every answer program):
     `holiday(Y, m, d)` (3 days before the holiday through the day itself), `days_before(p, n)`,
     `rainy_season(Y)`, `dry_season(Y)` and `trend_months(Y, m, n=3)`. The free-form API doc now also lists
     `prev_month_same_days`, `before_tet` and `shift_years`.
   - **Tests** pin both readings (`tests/test_private_round.py`, `tests/test_private_v2.py`).

3. **Answering (stage B, batches of 8 questions).** One LLM call writes a short program per question. Programs
   run against the business's tables and a tested rules library (`src/domain`, listed in `src/domain/rules.py`).
   The library covers periods and as-of dates, the lunar calendar, revenue, debt ageing, rankings and the
   answer formats of the rulebook. Each program runs in a forked sandbox with a timeout, on a view of the data
   restricted to the question's as-of date.
4. **Choosing the answer.** Results are coerced to the rulebook answer types. Deterministic sanity checks flag
   errors, empty or implausible values, type mismatches and undefined judgement terms. A reviewer call sees the
   questions, programs, results and flags, and rewrites programs only where needed. The rewritten version is
   kept only if it is better. A question whose data cannot support it gets `unanswerable` with a reason. So does a
   question whose premise the data contradicts (the person, class or room does not exist, the event happened on
   another date or with another status, or a name fits two people): programs check the premise first and give a
   reason starting with `PREMISE:`, which the checks treat differently from a failed name lookup.
   Questions without a usable result are abstained.
5. **Writing.** Each answer is appended to `/result/submission.jsonl` as soon as it is computed. The log
   `/result/logs/<id>.json` is one JSON object on one line with these fields:
   - `id`, `answer`.
   - `elapsed_ms`: measured from when the question's batch starts.
   - `thinking`: Qwen3's reasoning as generated, as a list in call order, or `null`.
   - `code`: the program that was executed for the final answer.
   - `output`: that program's return value, or its error.
   - Extra fields: `history` (every program tried) and `stdout`.

   At the end, `submission.jsonl` is rewritten with one line per question, in order. Questions that have no
   answer get `abstain`.

**Fixed settings** (`predict.sh`): model `qwen3-14b`, thinking on, temperature 0.6, top_p 0.95, top_k 20,
min_p 0. These are Qwen3's recommended thinking-mode values; greedy decoding is discouraged because it causes
repetition. The seed is 42 for every request plus vLLM `--seed 42`. Batch size is 8, with 1 reviewer round,
16,384 max new tokens per call and 4 parallel workers. New businesses stop being started 5 h 40 min after
the start (soft deadline).

No logic is keyed on question or business IDs, and no answers are hard-coded.

## Models

| Name | Source | Revision | Released | License | Parameters |
|---|---|---|---|---|---|
| Qwen3-14B | https://huggingface.co/Qwen/Qwen3-14B | `40c069824f4251a91eefaf281ebe4c544efd3e18` | 2025-04-29 | Apache-2.0 | 14.8B |

This is the only model used at inference, so the total is 14.8B parameters, within the 15B limit. It is used
unmodified: there is no fine-tuning and no adapter. The YaRN rope scaling is passed at serve time
(`--hf-overrides`). The weight files are listed with their SHA-256 in `training_code/data_manifest.json`.

## Data

- **No training or fine-tuning was performed.**
- **Few-shot example bank** (`src/example_bank.jsonl`): (question → program) pairs shown to the model as
  examples.
  - It is built only from the provided **train** split (`train/`, 30 businesses, 3,000 questions with
    `answers.jsonl`).
  - The API pipeline (Gemini, `DM_PROVIDER=api`) answered a fixed sample of 24 questions per train business,
    starting from an empty bank.
  - Only programs whose answer matches `train/answers.jsonl` were kept.
  - Commands, run logs, every prompt and response, and counts are in `training_code/`.
- The public and private test data were never used to build any artifact in this image. No test answers were
  collected.

## Development: running outside the submission image

`make` shows every target. Settings live in `.env` (see `.env.example`).

| Mode | LLM | Code |
|---|---|---|
| `make api` | hosted model (Gemini, or Claude if `ANTHROPIC_API_KEY` is set) in Docker | `src/external_api/` |
| `make local` | Qwen3-14B (Q8_0 GGUF) served by llama.cpp on this machine, with `predict.sh`'s settings by default | `src/local/` |
| `make submission` | builds the offline vLLM image above | `Dockerfile`, `predict.sh` |

```bash
python -m src run --split train --out runs/x --biz biz_111 --limit 16   # scored automatically when answers.jsonl exists
python -m src score train/answers.jsonl runs/x/submission.jsonl
python -m src finalize --split public_test --out runs/x                  # one line per question
make score-private-v2 OUT=runs/x    # PA against runs/private_claude_v2 (offline key for private_test_v2, not in the image)
make test
make clean / make clean-all
```

`predict.sh` can be tested without GPUs against any OpenAI-compatible server. These variables are for testing
only and are unset in the scoring run:

```bash
PREDICT_CODE=$PWD PREDICT_DATA=public_test PREDICT_OUT=out PREDICT_APP_PY=.venv/bin/python \
PREDICT_LLM_URL=http://127.0.0.1:8080/v1 bash predict.sh
```
