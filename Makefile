.PHONY: setup install ingest ingest-dry-run serve query evaluate generate-golden test test-unit test-integration lint clean

# ── Environment ───────────────────────────────────────────────────────────────
setup: install
	python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
	@echo "Setup complete. Copy .env.example to .env and fill in your API keys."

install:
	pip install -r requirements.txt
	pip install ruff black mypy pytest pytest-cov

# ── Data Pipeline ─────────────────────────────────────────────────────────────
ingest:
	python -m src.ingestion.pipeline --config config/document_sources.yaml

ingest-dry-run:
	python -m src.ingestion.pipeline --config config/document_sources.yaml --dry-run

ingest-source:
	python -m src.ingestion.pipeline --config config/document_sources.yaml --source $(SOURCE)

# ── Serving ───────────────────────────────────────────────────────────────────
serve:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

serve-prod:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 2

# ── Query CLI ─────────────────────────────────────────────────────────────────
query:
	python -m src.cli.query_cmd "$(Q)"

# ── Evaluation ────────────────────────────────────────────────────────────────
generate-golden:
	python -m evaluation.golden_dataset.generate_golden_qa --count 200 --output evaluation/golden_dataset/golden_qa_v1.json

evaluate:
	python -m evaluation.ragas_evaluator \
		--dataset evaluation/golden_dataset/golden_qa_v1.json \
		--output evaluation_results.json
	python -m evaluation.metrics_reporter \
		--results evaluation_results.json \
		--thresholds evaluation/thresholds.yaml

evaluate-ci:
	python -m evaluation.ragas_evaluator \
		--dataset evaluation/golden_dataset/golden_qa_v1.json \
		--output evaluation_results.json \
		--limit 50
	python -m evaluation.metrics_reporter \
		--results evaluation_results.json \
		--thresholds evaluation/thresholds.yaml \
		--fail-on-regression

# ── Testing ───────────────────────────────────────────────────────────────────
test:
	pytest tests/ -v --cov=src --cov-report=term-missing

test-unit:
	pytest tests/unit/ -v

test-integration:
	pytest tests/integration/ -v -m integration

lint:
	ruff check src/ tests/ evaluation/
	black --check src/ tests/ evaluation/

# ── Cleanup ───────────────────────────────────────────────────────────────────
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; true
	find . -name "*.pyc" -delete 2>/dev/null; true
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage

clean-data:
	@echo "This will delete all downloaded and processed data. Are you sure? (Ctrl+C to cancel)"
	@sleep 3
	rm -rf data/raw data/processed data/chroma_db data/bm25_index
	mkdir -p data/raw/{bis,bafin,kfw,eba_psd2} data/processed data/chroma_db data/bm25_index
