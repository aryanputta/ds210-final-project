.PHONY: setup download-data run test validate clean-outputs

setup:
	bash scripts/setup.sh

download-data:
	python3 scripts/download_dataset.py

run:
	.venv/bin/python scripts/verify_upstream.py
	.venv/bin/python src/run_project.py
	.venv/bin/python src/evaluate_models.py

test:
	.venv/bin/python -m pytest -q

validate: run test
	.venv/bin/python scripts/validate_postgresql.py
	.venv/bin/python scripts/audit_evidence.py
