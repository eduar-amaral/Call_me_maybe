SHELL := /bin/bash

UV := uv

PROJECT_DIR := $(CURDIR)
UV_CACHE := $(PROJECT_DIR)/.cache/uv
HF_CACHE := $(PROJECT_DIR)/.cache/huggingface
VENV := $(PROJECT_DIR)/.venv

UV_ENV := UV_CACHE_DIR=$(UV_CACHE) \
          UV_PROJECT_ENVIRONMENT=$(VENV) \
          HF_HOME=$(HF_CACHE)

prepare-cache:
	@mkdir -p "$(UV_CACHE)" "$(HF_CACHE)"

check-install:
	@test -x "$(VENV)/bin/python" || \
		(echo "Dependencies not installed. Run 'make install'."; exit 1)

install: prepare-cache
	@echo "Installing dependencies..."
	$(UV_ENV) $(UV) sync
	@echo "Installation complete."

run: check-install
	@echo "Starting Call_me_maybe..."
	@$(UV_ENV) $(UV) run --quiet python -m src

debug: check-install
	@echo "Starting debugger..."
	@$(UV_ENV) $(UV) run --quiet python -m pdb -m src

lint: check-install
	@echo "Running Flake8..."
	@$(UV_ENV) $(UV) run --quiet flake8 .
	@echo "Running MyPy..."
	@$(UV_ENV) $(UV) run --quiet mypy . \
		--warn-return-any \
		--warn-unused-ignores \
		--ignore-missing-imports \
		--disallow-untyped-defs \
		--check-untyped-defs
	@echo "Lint complete."

lint-strict: check-install
	@echo "Running strict lint..."
	@$(UV_ENV) $(UV) run --quiet flake8 .
	@$(UV_ENV) $(UV) run --quiet mypy . --strict
	@echo "Strict lint complete."

clean:
	@echo "Cleaning temporary files..."
	@find . -type d \( \
		-name "__pycache__" -o \
		-name ".mypy_cache" -o \
		-name ".pytest_cache" -o \
		-name ".ruff_cache" -o \
		-name ".tox" \
	\) -prune -exec rm -rf {} +
	@find . -type f \( -name "*.pyc" -o -name "*.pyo" \) -delete
	@rm -rf .coverage coverage.xml htmlcov
	@echo "Cleanup complete."

fclean: clean
	@echo "Removing virtual environment, caches and generated output..."
	@rm -rf "$(VENV)" "$(UV_CACHE)" "$(HF_CACHE)" data/output
	@echo "Full cleanup complete."

re:
	@$(MAKE) fclean
	@$(MAKE) install

.PHONY: prepare-cache check-install install run debug lint lint-strict clean fclean re