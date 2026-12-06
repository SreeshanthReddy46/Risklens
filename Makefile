.PHONY: help setup lint typecheck test data features train evaluate all up down replay monitor loadtest clean

PYTHON := python3
PYTEST := pytest
RUFF := ruff
MYPY := mypy

help:
	@echo "RiskLens MLOps & Engineering Commands:"
	@echo "  make setup       Install package + dev dependencies"
	@echo "  make lint        Run ruff linter and formatter check"
	@echo "  make typecheck   Run mypy static type checker"
	@echo "  make test        Run full unit, leakage, parity, and API test suite"
	@echo "  make all         Reproduce full DVC pipeline (validate -> split -> features -> train -> evaluate)"
	@echo "  make up          Start all Docker Compose services (api, redis, postgres, mlflow, frontend, monitor)"
	@echo "  make down        Stop Docker Compose services"
	@echo "  make replay      Stream test transactions through live /v1/score API"
	@echo "  make loadtest    Verify <50ms p95 latency at 100 RPS"

setup:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"
	mkdir -p data/raw data/interim data/processed data/external models reports/figures

lint:
	$(RUFF) check src tests services scripts
	$(RUFF) format --check src tests services scripts

typecheck:
	$(MYPY) src

test:
	$(PYTEST) tests/unit tests/data tests/integration

data:
	$(PYTHON) -m risklens.data.download
	$(PYTHON) -m risklens.data.validate
	$(PYTHON) -m risklens.data.split

features:
	$(PYTHON) -m risklens.features.pipeline

train:
	$(PYTHON) -m risklens.training.train

evaluate:
	$(PYTHON) -m risklens.training.evaluate
	$(PYTHON) -m risklens.training.ablation

all:
	dvc repro

up:
	docker compose up -d --build

down:
	docker compose down

replay:
	$(PYTHON) services/replayer/replay.py --speed 25.0 --limit 2000

monitor:
	$(PYTHON) -m risklens.monitoring.drift

loadtest:
	$(PYTEST) tests/model/test_load_latency.py

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist *.egg-info