PYTHON ?= python
QUERIES_PATH ?= artifacts/data/hotpot_validation_queries.jsonl
CORPUS_PATH ?= artifacts/data/hotpot_validation_paragraphs.jsonl
INDEX_DIR ?= artifacts/index
MAX_QUERIES ?= 20

.PHONY: install lint format test build-corpus build-index run-offline run-offline-smoke-20 run-profile-sweep-20 summarize-results compare-generators

install:
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	ruff check src tests

format:
	ruff format src tests

test:
	pytest -q

build-corpus:
	$(PYTHON) -m distributed_rag.cli build-corpus --split validation --output-dir artifacts/data

build-index:
	$(PYTHON) -m distributed_rag.cli build-index \
		--corpus-path artifacts/data/hotpot_validation_paragraphs.jsonl \
		--index-dir artifacts/index

run-offline:
	$(PYTHON) -m distributed_rag.cli run-offline \
		--queries-path $(QUERIES_PATH) \
		--corpus-path $(CORPUS_PATH) \
		--index-dir $(INDEX_DIR) \
		--output-dir artifacts/runs/offline_baseline

run-offline-smoke-20:
	$(PYTHON) -m distributed_rag.cli run-offline \
		--queries-path $(QUERIES_PATH) \
		--corpus-path $(CORPUS_PATH) \
		--index-dir $(INDEX_DIR) \
		--output-dir artifacts/runs/offline_smoke_20_flan \
		--max-queries $(MAX_QUERIES) \
		--generator-config-path configs/generator_flan_t5_smoke.yaml

run-profile-sweep-20:
	$(PYTHON) -m distributed_rag.cli run-profile-sweep \
		--queries-path $(QUERIES_PATH) \
		--corpus-path $(CORPUS_PATH) \
		--index-dir $(INDEX_DIR) \
		--output-root artifacts/runs/profile_sweep_20_t5gemma \
		--max-queries $(MAX_QUERIES) \
		--generator-config-path configs/generator_t5gemma.yaml

summarize-results:
	$(PYTHON) -m distributed_rag.cli summarize-results --results-path artifacts/runs/offline_smoke_20_flan

compare-generators:
	$(PYTHON) -m distributed_rag.cli compare-results \
		--left-results-path artifacts/batch20_offline_flan \
		--right-results-path artifacts/batch20_offline_longt5 \
		--left-label flan \
		--right-label longt5
