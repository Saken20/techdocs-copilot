# TechDocs Copilot - dev shortcuts. Windows without make: run the commands directly,
# e.g. .venv\Scripts\python.exe -m pytest | docker compose up -d --build

ifeq ($(OS),Windows_NT)
VENV_PY := .venv/Scripts/python.exe
else
VENV_PY := .venv/bin/python
endif
PY ?= $(if $(wildcard $(VENV_PY)),$(VENV_PY),python)
COMPOSE ?= docker compose
EVAL_ARGS ?=
API_URL ?= http://localhost:8000

.DEFAULT_GOAL := help
.PHONY: help install install-all up up-vllm up-ollama down logs data ingest ingest-docker \
        test lint format typecheck check eval eval-ablation eval-voice eval-fake load demo \
        demo-offline serve

help: ## list targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

install: ## package + dev extras
	$(PY) -m pip install -e ".[dev,gen]"

install-all: ## + ocr, reranker, voice, load-test extras
	$(PY) -m pip install -e ".[dev,gen,ocr,rerank,voice,load]"

up: ## docker stack: qdrant, postgres, jaeger, ingest-worker, api (LLM = host Ollama)
	$(COMPOSE) up -d --build
	@echo "UI: $(API_URL)  Jaeger: http://127.0.0.1:16686"

up-vllm: ## + vLLM (set DOCKER_LLM_BASE_URL=http://vllm:8000/v1)
	$(COMPOSE) --profile vllm up -d --build

up-ollama: ## + containerised Ollama (DOCKER_LLM_BASE_URL=http://ollama:11434/v1)
	$(COMPOSE) --profile ollama up -d --build

down: ## stop everything
	$(COMPOSE) --profile vllm --profile ollama down

logs: ## follow logs
	$(COMPOSE) logs -f --tail=100

data: ## regenerate the synthetic corpus + questions (deterministic)
	$(PY) data/generate.py

ingest: ## incremental local ingest (embedded qdrant + SQLite under var/)
	$(PY) -m techdocs.ingest --report var/ingest_report.json

ingest-docker: ## re-run the ingest worker inside the stack
	$(COMPOSE) run --rm ingest-worker

serve: ## local API + UI on :8000
	$(PY) -m techdocs.api

test: ## pytest + coverage, offline fakes only
	$(PY) -m pytest --cov-fail-under=60

lint: ## ruff lint + format check
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format: ## apply ruff fixes and formatting
	$(PY) -m ruff check --fix .
	$(PY) -m ruff format .

typecheck: ## mypy (strict for core/llm)
	$(PY) -m mypy

check: lint typecheck test ## everything CI runs

eval: ## live evals, test split, default pipeline -> evals/results.md
	$(PY) -m evals.run $(EVAL_ARGS)

eval-ablation: ## live evals for all 5 pipelines on the test split (hours on a 4 GB GPU)
	$(PY) -m evals.run --pipeline all --split test $(EVAL_ARGS)

eval-voice: ## Piper-synthesized ru/kk questions -> Whisper -> RAG -> Piper, WER + latency
	$(PY) -m evals.voice

eval-fake: ## evals smoke with offline fakes
	$(PY) -m evals.run --fake $(EVAL_ARGS)

load: ## locust at 1/10/50 users against a running API -> evals/runs/load.json
	$(PY) -m evals.load --host $(API_URL) --users 1 10 50

demo: ## DoD scenarios against live models and the local index (run `make ingest` first)
	$(PY) -m techdocs.demo

demo-offline: ## same scenarios with offline fakes and a temp index
	$(PY) -m techdocs.demo --offline
