.PHONY: install test compile smoke-app build-index eval-retrieval eval-retrieval-offline eval-safety eval-emotion-checkpoint quality-gates demo-product-metrics health train-smoke run

install:
	python3 -m venv .venv
	.venv/bin/python -m pip install -r requirements.txt

test:
	PYTHONPYCACHEPREFIX=/tmp/mindharbor-pycache .venv/bin/python -m pytest -q

compile:
	PYTHONPYCACHEPREFIX=/tmp/mindharbor-pycache .venv/bin/python -m compileall -q app.py src scripts tests

smoke-app:
	MPLCONFIGDIR=/tmp/mindharbor-matplotlib .venv/bin/python -c 'from streamlit.testing.v1 import AppTest; app=AppTest.from_file("app.py").run(timeout=30); assert not app.exception'

build-index:
	.venv/bin/python scripts/build_index.py --reset

eval-retrieval:
	.venv/bin/python scripts/evaluate_retrieval.py --k 3 --min-hit-at-k 0.80 --min-mrr 0.70

eval-retrieval-offline:
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/evaluate_retrieval.py --k 3 --min-hit-at-k 0.80 --min-mrr 0.70

eval-safety:
	.venv/bin/python scripts/evaluate_safety.py

quality-gates: compile test eval-safety smoke-app

demo-product-metrics:
	.venv/bin/python scripts/generate_synthetic_product_data.py --force
	.venv/bin/python scripts/product_metrics.py --database-path evaluation/runs/synthetic_product_metrics.db

health:
	.venv/bin/python scripts/healthcheck.py --require-index

train-smoke:
	.venv/bin/python scripts/train_distilbert.py --smoke --cpu --output-dir models/emotion-smoke

eval-emotion-checkpoint:
	.venv/bin/python scripts/evaluate_emotion_checkpoint.py --cpu --min-accuracy 0.89 --min-macro-f1 0.85

run:
	.venv/bin/streamlit run app.py
