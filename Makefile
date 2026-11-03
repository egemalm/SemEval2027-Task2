PYTHON ?= python3.12
VENV ?= .venv
VENV_PYTHON := $(VENV)/bin/python
TRAIN := data/raw/train/dico_nli_train_track1_participant_labeled.csv
DEV := data/raw/dev/dico_nli_dev_track1_participant_labeled.csv
DEV_REF := data/raw/dev/dico_nli_dev_track1_reference.csv
RUN_DIR ?=
DEVICE ?= auto
MODEL_REVISION ?= 8ccc9b6f36199bec6961081d44eb72fb3f7353f3
TRAIN_ARGS ?=

.PHONY: setup fetch-data test test-official lint train-dev score-dev compare

setup:
	$(PYTHON) -m venv $(VENV)
	$(VENV_PYTHON) -m pip install --upgrade pip
	$(VENV_PYTHON) -m pip install -e '.[dev]'

fetch-data:
	$(VENV_PYTHON) scripts/fetch_official_assets.py --include-scorer

test:
	$(VENV_PYTHON) -m pytest

test-official:
	DICO_REQUIRE_OFFICIAL=1 $(VENV_PYTHON) -m pytest

lint:
	$(VENV_PYTHON) -m ruff check src tests scripts

train-dev:
	$(VENV_PYTHON) -m dico_nli.train \
		--train-file $(TRAIN) \
		--dev-file $(DEV) \
		--reference-file $(DEV_REF) \
		$(if $(RUN_DIR),--output-dir $(RUN_DIR),) \
		--model-name microsoft/deberta-v3-base \
		--model-revision $(MODEL_REVISION) \
		--device $(DEVICE) --decode independent --selection-metric weighted_f1 \
		--deterministic $(TRAIN_ARGS)

score-dev:
	$(VENV_PYTHON) -m dico_nli.score \
		--reference-file $(DEV_REF) \
		--prediction-file $(PREDICTIONS) --official-cache .cache/official_dico_nli

compare:
	$(VENV_PYTHON) -m dico_nli.experiments
