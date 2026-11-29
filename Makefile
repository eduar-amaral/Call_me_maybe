SHELL := /bin/bash

UV := uv
SGOINFRE := $(shell if [ -d /sgoinfre/$(USER) ]; then echo /sgoinfre/$(USER); else echo $(HOME); fi)

UV_ENV := UV_CACHE_DIR=$(SGOINFRE)/.cache/uv \
          UV_PROJECT_ENVIRONMENT=$(SGOINFRE)/.venv_cmm \
          HF_HOME=$(SGOINFRE)/.cache/huggingface

prepare-cache:
	mkdir -p "$(SGOINFRE)/.cache/uv"
	mkdir -p "$(SGOINFRE)/.cache/huggingface"

check-install:
	@if [ ! -x "$(SGOINFRE)/.venv_cmm/bin/python" ]; then \
		echo "Dependencies are not installed. Run 'make install' first."; \
		exit 1; \
	fi

install: prepare-cache
	$(UV_ENV) $(UV) sync

run: prepare-cache check-install
	$(UV_ENV) $(UV) run python -m src

debug: prepare-cache check-install
	$(UV_ENV) $(UV) run python -m pdb -m src

lint: prepare-cache check-install
	$(UV_ENV) $(UV) run flake8 .
	$(UV_ENV) $(UV) run mypy . \
		--warn-return-any \
		--warn-unused-ignores \
		--ignore-missing-imports \
		--disallow-untyped-defs \
		--check-untyped-defs

lint-strict: prepare-cache check-install
	$(UV_ENV) $(UV) run flake8 .
	$(UV_ENV) $(UV) run mypy . --strict

clean:
	find . -type d \( \
		-name "__pycache__" -o \
		-name ".mypy_cache" -o \
		-name ".pytest_cache" -o \
		-name ".ruff_cache" -o \
		-name ".tox" \
	\) -prune -exec rm -rf {} +
	find . -type f \( \
		-name "*.pyc" -o \
		-name "*.pyo" \
	\) -delete
	rm -rf .coverage coverage.xml htmlcov

fclean: clean
	rm -rf .venv
	rm -rf "$(SGOINFRE)/.venv_cmm"

re:
	$(MAKE) fclean
	$(MAKE) install

.PHONY: install run debug lint lint-strict clean fclean re prepare-cache check-install