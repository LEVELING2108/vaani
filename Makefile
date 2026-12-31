ifeq ($(OS),Windows_NT)
BASE_PYTHON ?= py -3.12
PY := .venv/Scripts/python.exe
else
BASE_PYTHON ?= python3.12
PY := .venv/bin/python
endif

COMPOSE := docker compose -f infra/docker-compose.yml

.PHONY: install lint format up down

install:
	$(BASE_PYTHON) -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install --group dev
	$(PY) -m pre_commit install

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format:
	$(PY) -m ruff check --fix .
	$(PY) -m ruff format .

up:
	$(COMPOSE) up -d --wait

down:
	$(COMPOSE) down
