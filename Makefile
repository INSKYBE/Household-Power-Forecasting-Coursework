PYTHON := .venv/bin/python
PIP := .venv/bin/pip
TEX := tectonic

.PHONY: setup data full figures report verify clean

setup:
	python3 -m venv .venv
	$(PIP) install -r requirements.txt

data:
	$(PYTHON) scripts/prepare_data.py

full: data
	$(PYTHON) scripts/run_experiments.py --epochs 24 --runs 5 --device cpu
	$(PYTHON) scripts/make_report_assets.py
	$(TEX) -o report report/main.tex

figures:
	$(PYTHON) scripts/make_report_assets.py

report:
	$(TEX) -o report report/main.tex

verify:
	$(PYTHON) -m py_compile src/data.py src/windowing.py src/metrics.py src/models.py scripts/prepare_data.py scripts/run_experiments.py scripts/make_report_assets.py
	$(TEX) -o report report/main.tex

clean:
	rm -rf src/__pycache__ scripts/__pycache__ report/*.aux report/*.log report/*.out report/*.xdv
