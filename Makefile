PYTHON := .venv/bin/python
TEX := tectonic

.PHONY: setup data metadata quick full figures report verify draft-check final-check finalize package clean

setup:
	uv venv .venv
	uv pip install --python $(PYTHON) -r requirements.txt

data:
	$(PYTHON) scripts/prepare_data.py

metadata:
	$(PYTHON) scripts/update_metadata.py --name "$(NAME)" --student-id "$(STUDENT_ID)" --research-area "$(AREA)" --github-url "$(GITHUB_URL)"

quick:
	$(PYTHON) scripts/run_experiments.py --quick --device cpu
	$(PYTHON) scripts/make_report_assets.py
	$(TEX) -o report report/main.tex

full:
	$(PYTHON) scripts/run_experiments.py --epochs 24 --runs 5 --device cpu
	$(PYTHON) scripts/make_report_assets.py
	$(TEX) -o report report/main.tex

figures:
	$(PYTHON) scripts/make_report_assets.py

report:
	$(TEX) -o report report/main.tex

verify:
	$(PYTHON) -m py_compile src/data.py src/windowing.py src/metrics.py src/models.py scripts/prepare_data.py scripts/run_experiments.py scripts/make_report_assets.py scripts/check_submission.py scripts/update_metadata.py scripts/package_submission.py
	$(TEX) -o report report/main.tex

draft-check: verify
	$(PYTHON) scripts/check_submission.py --allow-placeholders

final-check: verify
	$(PYTHON) scripts/check_submission.py

finalize: metadata final-check

package: draft-check
	$(PYTHON) scripts/package_submission.py

clean:
	rm -rf src/__pycache__ scripts/__pycache__ tmp/pdfs/report_page-*.png
