PY ?= python
export PYTHONPATH := src

.PHONY: all data audit features models evaluate explain figures clean

all: data audit features models evaluate explain figures

data:
	$(PY) experiments/e0_parse.py

audit:
	$(PY) experiments/e1_audit.py
	$(PY) experiments/e1b_verify_trends.py

features:
	$(PY) experiments/e2_features.py

models:
	$(PY) experiments/e3b_orders.py
	$(PY) experiments/e3_baselines.py
	$(PY) experiments/e4_gbm.py
	$(PY) experiments/e5_dl.py

evaluate:
	$(PY) experiments/e6_significance.py
	$(PY) experiments/e7_dl_ablation.py
	$(PY) experiments/e8_spatial.py
	$(PY) experiments/e9_regimes.py

explain:
	$(PY) experiments/e10_explain.py
	$(PY) experiments/e11_forecast.py

figures:
	$(PY) experiments/e12_figures.py
	$(PY) experiments/e16_figures.py
	$(PY) experiments/e17_zones.py
	$(PY) experiments/e19_diagrams.py

clean:
	rm -rf results/predictions data/interim data/processed
