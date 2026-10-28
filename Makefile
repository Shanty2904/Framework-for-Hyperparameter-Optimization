# Makefile for F-HGA-PSO Cardiovascular Disease Optimization Framework

PYTHON := .venv/Scripts/python.exe
STREAMLIT := .venv/Scripts/streamlit.exe
PYTEST := .venv/Scripts/pytest.exe

.PHONY: help install data test exp-fast exp-full app clean

help:
	@echo "Available commands:"
	@echo "  make install    - Install virtual environment dependencies"
	@echo "  make data       - Ingest, harmonize, clean, and split datasets"
	@echo "  make test       - Run unit and integration tests (pytest)"
	@echo "  make exp-fast   - Run fast benchmark across all 8 methods (5 seeds)"
	@echo "  make exp-full   - Run full 30-seed benchmark"
	@echo "  make app        - Launch the interactive Streamlit demo app"
	@echo "  make clean      - Clean temporary cache and artifacts"

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

data:
	$(PYTHON) scripts/download_data.py

test:
	$(PYTEST) -v tests/

exp-fast:
	$(PYTHON) scripts/run_experiments.py --fast

exp-full:
	$(PYTHON) scripts/run_experiments.py --seeds 30

app:
	$(STREAMLIT) run app.py

clean:
	rm -rf __pycache__ .pytest_cache results/plots/*.png
