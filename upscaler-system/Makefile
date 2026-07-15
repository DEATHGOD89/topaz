# AI Super Upscaler - developer entry points
#
# Usage:
#   make install     - install Python deps
#   make models      - download Real-ESRGAN weights
#   make test        - run pytest
#   make run         - launch the Gradio UI on 127.0.0.1:7860
#   make lint        - ruff check
#   make format      - ruff format
#   make clean       - remove build artifacts and __pycache__

PY ?= python
PIP ?= $(PY) -m pip
PORT ?= 7860

.PHONY: install models test run lint format clean help

help:
	@echo "Targets:"
	@echo "  install   - pip install -r requirements.txt"
	@echo "  models    - download Real-ESRGAN weights via install_models.sh"
	@echo "  test      - run pytest"
	@echo "  run       - launch the Gradio UI on 127.0.0.1:$(PORT)"
	@echo "  lint      - ruff check"
	@echo "  format    - ruff format"
	@echo "  clean     - remove caches and build artifacts"

install:
	$(PIP) install -r requirements.txt

models:
ifeq ($(OS),Windows_NT)
	@./install_models.bat
else
	@./install_models.sh
endif

test:
	$(PY) -m pytest tests/

run:
	$(PY) app.py --host 127.0.0.1 --port $(PORT)

lint:
	$(PY) -m ruff check .

format:
	$(PY) -m ruff format .

clean:
	rm -rf .pytest_cache .ruff_cache build dist
	rm -rf *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; exit 0