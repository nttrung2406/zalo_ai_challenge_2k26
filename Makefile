# DataMate agent. Settings live in .env (copy .env.example). Run `make` for help.
SHELL := /bin/bash
.DEFAULT_GOAL := help

# MODE (api | local) comes from the command line (make run MODE=local) or from .env
MODE ?= $(shell sed -n 's/^MODE=//p' .env 2>/dev/null | tail -1 | tr -d '"'"'"' \r')
CLEAN_AFTER_RUN ?= $(shell sed -n 's/^CLEAN_AFTER_RUN=//p' .env 2>/dev/null | tail -1 | tr -d '"'"'"' \r')
PYTHON ?= python3

.PHONY: help env setup run api local local-setup local-run test clean clean-all submission submission-export submission-test score score-private score-private-v2

help:
	@echo "DataMate agent"
	@echo ""
	@echo "  make env           create .env from .env.example (then edit it)"
	@echo "  make setup         create .venv and install Python requirements"
	@echo "  make run           run with MODE from .env (asks when unset); or: make run MODE=api|local"
	@echo "  make api           API mode: build the Docker image (src/external_api) and run it"
	@echo "  make local         local mode: download llama.cpp + GGUF model (src/local), serve it, run"
	@echo "  make local-setup   local mode: only download llama.cpp and the model"
	@echo "  make submission    offline vLLM + Qwen3-14B image zaic2026_datamate_ntrung:final (see README)"
	@echo "  make submission-export   ... and docker save | pigz -> .tar.gz + .md5"
	@echo "  make submission-test     GPU machine: scoring command on public_test, checks"
	@echo "  make score OUT=dir  PA of dir/submission.json"
	@echo "  make score-private-v2 OUT=dir"
	@echo "  make test          run the unit tests"
	@echo "  make clean         remove llama.cpp package, Python caches, pickled tables"
	@echo "  make clean-all     also remove model weights, the cache dir, .venv and the Docker image"
	@echo ""
	@echo "  current MODE: $(if $(MODE),$(MODE),<unset>)"

env:
	@if [ -f .env ]; then echo ".env already exists"; else cp .env.example .env && echo "created .env: fill it in"; fi

.venv/bin/python: requirements.txt
	$(PYTHON) -m venv .venv
	.venv/bin/pip install -q --upgrade pip
	.venv/bin/pip install -q -r requirements.txt pytest
	@touch .venv/bin/python

setup: .venv/bin/python

run:
	@mode="$(MODE)"; \
	if [ -z "$$mode" ]; then \
	  echo "Choose how to run the LLM:"; echo "  1) api   - hosted model through an API token (Docker)"; \
	  echo "  2) local - GGUF model served by llama.cpp on this machine"; \
	  read -p "Enter 1 or 2: " c; case "$$c" in 1|api) mode=api;; 2|local) mode=local;; *) echo "invalid choice"; exit 1;; esac; \
	fi; \
	case "$$mode" in api|local) $(MAKE) --no-print-directory $$mode;; *) echo "MODE must be api or local, got '$$mode'"; exit 1;; esac

api:
	bash src/external_api/run.sh
	@if [ "$(CLEAN_AFTER_RUN)" = "1" ]; then bash scripts/clean.sh; fi

local: setup local-setup local-run
	@if [ "$(CLEAN_AFTER_RUN)" = "1" ]; then bash scripts/clean.sh; fi

local-setup:
	bash src/local/setup.sh

local-run:
	bash src/local/run.sh

test: setup
	.venv/bin/python -m pytest -q tests

clean:
	bash scripts/clean.sh

clean-all:
	bash scripts/clean.sh --all

models/Qwen3-14B/model-00008-of-00008.safetensors:
	bash scripts/download_model.sh

submission: models/Qwen3-14B/model-00008-of-00008.safetensors
	python3 training_code/data_generation/make_manifest.py
	bash scripts/build_submission.sh

submission-export: models/Qwen3-14B/model-00008-of-00008.safetensors
	python3 training_code/data_generation/make_manifest.py
	EXPORT=1 bash scripts/build_submission.sh

submission-test:
	bash scripts/test_submission.sh

OUT ?= output
score:
	.venv/bin/python -m src score runs/claude_v3/submission.jsonl $(OUT)/submission.jsonl

score-private:  ## make score-private OUT=output_dir  (against runs/private_claude_v1, Claude's private-test answers)
	.venv/bin/python -m src score runs/private_claude_v1/submission.jsonl $(OUT)/submission.jsonl

score-private-v2:  ## make score-private-v2 OUT=output_dir  (against runs/private_claude_v2, Claude's private_test_v2 answers)
	.venv/bin/python -m src score runs/private_claude_v2/submission.jsonl $(OUT)/submission.jsonl
