ifeq ($(OS),Windows_NT)
BASE_PYTHON ?= py -3.12
PY := .venv/Scripts/python.exe
else
BASE_PYTHON ?= python3.12
PY := .venv/bin/python
endif

COMPOSE := docker compose -f infra/docker-compose.yml

.PHONY: install lint format test eval eval-answers up down

install:
	$(BASE_PYTHON) -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install --group dev --group ingestion --group retrieval --group api
	$(PY) -m pre_commit install

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .
	$(PY) -m mypy backend ingestion eval ml

format:
	$(PY) -m ruff check --fix --exit-zero .
	$(PY) -m ruff format .

test:
	$(PY) -m pytest

eval:
	$(PY) -m eval.retrieval_eval

eval-answers:
	$(PY) -m eval.answer_eval

up:
	$(COMPOSE) up -d --wait

down:
	$(COMPOSE) down
