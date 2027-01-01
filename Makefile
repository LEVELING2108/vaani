ifeq ($(OS),Windows_NT)
BASE_PYTHON ?= py -3.12
PY := .venv/Scripts/python.exe
else
BASE_PYTHON ?= python3.12
PY := .venv/bin/python
endif

COMPOSE := docker compose -f infra/docker-compose.yml

.PHONY: install lint format test up down

install:
	$(BASE_PYTHON) -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install --group dev --group ingestion --group retrieval --group api
	$(PY) -m pre_commit install

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .
	$(PY) -m mypy backend ingestion

format:
	$(PY) -m ruff check --fix --exit-zero .
	$(PY) -m ruff format .

test:
	$(PY) -m pytest

up:
	$(COMPOSE) up -d --wait

down:
	$(COMPOSE) down
