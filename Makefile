# llmbench Makefile
PWD := $(shell pwd)
export UV_CACHE_DIR := $(PWD)/.cache/uv
export UV_PYTHON_INSTALL_DIR := $(PWD)/.cache/uv-python
export UV_PYTHON_BIN_DIR := $(PWD)/.cache/uv-python-bin
export UV_PYTHON_PREFERENCE := only-managed
export UV_PYTHON_DOWNLOADS := never
export UV_PROJECT_ENVIRONMENT := $(PWD)/.venv

UV := ./bin/uv

.PHONY: setup test lint fmt typecheck check doctor serve bench-perf bench-smoke bench-quality bench-expert tasks-validate

setup:
	$(UV) sync

test:
	$(UV) run pytest -q --cov=src/llmbench --cov-report=term-missing --cov-fail-under=85

lint:
	$(UV) run ruff check src tests
	$(UV) run ruff format --check src tests

fmt:
	$(UV) run ruff check --fix src tests
	$(UV) run ruff format src tests

typecheck:
	$(UV) run mypy

check: lint typecheck test

doctor:
	$(UV) run llmbench doctor

serve:
	scripts/ollama-serve.sh

bench-perf:
	.venv/bin/llmbench bench perf $(if $(MODELS),--models $(MODELS),)

bench-smoke:
	.venv/bin/llmbench bench perf --grid smoke --repeats 2 --warmup 1 $(if $(MODELS),--models $(MODELS),)

bench-quality:
	.venv/bin/llmbench bench quality --suite $(or $(SUITE),quick) $(if $(MODELS),--models $(MODELS),)

bench-expert:
	.venv/bin/llmbench expert bench $(MODEL)

tasks-validate:
	$(UV) run llmbench tasks validate --suite standard
