# Tribunal task runner. Works on Unix make and GNU make on Windows (git-bash/mingw).
# On plain Windows PowerShell without make, see the README "Without make" commands.

VENV ?= .venv
ifeq ($(OS),Windows_NT)
  BIN := $(VENV)/Scripts
else
  BIN := $(VENV)/bin
endif
PYTHON := $(BIN)/python
Q ?= Does intermittent fasting improve metabolic health?

.PHONY: install research research-baseline serve eval sample test frontend frontend-build docker clean help

help:
	@echo "install            create venv and install deps"
	@echo "research Q=\"...\"   run a question end to end (CLI)"
	@echo "research-baseline  run the same question with the critic disabled"
	@echo "serve              start the FastAPI backend on :8000"
	@echo "frontend           start the Vite dev server on :5173"
	@echo "eval               run the critic evaluation (precision/recall + baseline)"
	@echo "sample             regenerate the UI sample report from the labeled set"
	@echo "test               run the pytest suite"
	@echo "docker             cp .env if needed, then docker compose up --build"

install:
	python -m venv $(VENV)
	$(PYTHON) -m pip install -U pip
	$(PYTHON) -m pip install -r requirements.txt

research:
	$(PYTHON) -m tribunal.cli "$(Q)" --show-trace

research-baseline:
	$(PYTHON) -m tribunal.cli "$(Q)" --no-critic --show-trace

serve:
	$(PYTHON) -m uvicorn server.main:app --reload --host 127.0.0.1 --port 8000

eval:
	$(PYTHON) -m eval.run_eval

sample:
	$(PYTHON) -m eval.make_sample_report

test:
	$(PYTHON) -m pytest -q

frontend:
	cd frontend && npm install && npm run dev

frontend-build:
	cd frontend && npm install && npm run build

docker:
	@[ -f .env ] || cp .env.example .env
	docker compose up --build

clean:
	rm -rf $(VENV) .pytest_cache **/__pycache__ eval/results.json frontend/node_modules frontend/dist
