.DEFAULT_GOAL := help
PYTHON ?= python3
BUILD_DIR ?= build/sdk
RELEASE_BUILD_DIR ?= $(BUILD_DIR)
THREADS ?= 2

export OMP_NUM_THREADS := $(THREADS)
export MKL_NUM_THREADS := $(THREADS)
export OPENBLAS_NUM_THREADS := $(THREADS)
export PYTHONPATH := $(CURDIR)/src
export PYTHONDONTWRITEBYTECODE := 1

export PYTHON OUT BUILD_DIR RELEASE_BUILD_DIR
CLI = "$$PYTHON" -B -m off_block_hessian
MAINTAIN = "$$PYTHON" -I -B tools/project.py

.PHONY: help install prepare lint format-check typecheck check test clean release
.PHONY: reproduce tables verify-data smoke export-data

help:
	@printf '%s\n' 'make smoke         Show the measured losses for one checkpoint' \
	  'make verify-data   Check file integrity, paired losses and decisions' \
	  'make tables        Recalculate tables and coordinates on the CPU' \
	  'make reproduce     Recalculate tables and render five figures'

	@printf '%s\n' 'make export-data   Export observations and contrasts' \
	  'make install       Install the SDK and development dependencies' \
	  'make check         Run Ruff, mypy and the CPU tests' \
	  'make release       Build the source ZIP' \
	  'OUT is a new directory. PYTHON selects the interpreter.'

install:
	"$$PYTHON" -m pip install '.[measure,dev]'

smoke:
	$(CLI) inspect resnet18-cub 105 20

verify-data:
	$(CLI) verify-data

reproduce tables: OUT ?= runs/article
reproduce:
	$(CLI) reproduce "$$OUT"

tables:
	$(CLI) reproduce "$$OUT" --tables-only

export-data: OUT ?= runs/records
export-data:
	$(CLI) export "$$OUT"

prepare:
	$(MAINTAIN) prepare --build-dir "$$BUILD_DIR"

lint: prepare
	"$$PYTHON" -m ruff check --cache-dir "$$BUILD_DIR/ruff" src tests tools reproduce.py

format-check: prepare
	"$$PYTHON" -m ruff check --preview --select E2,E3,Q000,COM818 \
	  --cache-dir "$$BUILD_DIR/ruff" src tests tools reproduce.py

typecheck: prepare
	"$$PYTHON" -m mypy --cache-dir "$$BUILD_DIR/mypy" src tests tools reproduce.py

test: prepare
	@test "$(THREADS)" -ge 1 || { echo 'THREADS must be a positive integer'; exit 2; }
	CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
	  "$$PYTHON" -m pytest -q -o cache_dir="$$BUILD_DIR/pytest" tests

check: lint format-check typecheck test

release: verify-data
	$(MAINTAIN) release --build-dir "$$RELEASE_BUILD_DIR"

clean:
	$(MAINTAIN) clean --build-dir "$$BUILD_DIR"
