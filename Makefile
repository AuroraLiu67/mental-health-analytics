.PHONY: install test smoke-app build-index eval-retrieval eval-safety demo-product-metrics health train-smoke run

install:
	python3 -m venv .venv
	.venv/bin/python -m pip install -r requirements.txt

test:
	PYTHONPYCACHEPREFIX=/tmp/mindharbor-pycache .venv/bin/python -m pytest -q

smoke-app:
	MPLCONFIGDIR=/tmp/mindharbor-matplotlib .venv/bin/python -c 'from streamlit.testing.v1 import AppTest; app=AppTest.from_file("app.py").run(timeout=30); assert not app.exception'

build-index:
	.venv/bin/python scripts/build_index.py --reset

eval-retrieval:
	.venv/bin/python scripts/evaluate_retrieval.py --k 3

eval-safety:
	.venv/bin/python scripts/evaluate_safety.py

demo-product-metrics:
	.venv/bin/python scripts/generate_synthetic_product_data.py --force
	.venv/bin/python scripts/product_metrics.py --database-path evaluation/runs/synthetic_product_metrics.db

health:
	.venv/bin/python scripts/healthcheck.py --require-index

train-smoke:
	.venv/bin/python scripts/train_distilbert.py --smoke --cpu --output-dir models/emotion-smoke

run:
	.venv/bin/streamlit run app.py
