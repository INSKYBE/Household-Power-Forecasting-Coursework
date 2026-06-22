# Household Power Forecasting Coursework

This repository contains a complete, reproducible solution for the 2026 professional master's Machine Learning course project. It trains three models for multivariate household electricity forecasting:

- LSTM encoder
- Transformer encoder
- Multi-scale convolution-attention model proposed for this report

The task uses the UCI Individual Household Electric Power Consumption dataset, aggregates minute-level measurements into daily features, and trains separate models for 90-day and 365-day forecasting horizons.

## Artifacts

- Report PDF: [`report/main.pdf`](report/main.pdf)
- Report source: [`report/main.tex`](report/main.tex)
- Personal metadata placeholder: [`report/metadata.tex`](report/metadata.tex)
- Result summary: [`RESULTS.md`](RESULTS.md)
- Requirement audit: [`SUBMISSION_AUDIT.md`](SUBMISSION_AUDIT.md)
- Prediction figures: [`figures/`](figures/)
- Experiment outputs: [`results/`](results/)

## Project Layout

```text
src/                  model, data, windowing, and metric code
scripts/              data preparation, training, plotting, checks, packaging
data/processed/       generated daily train/test CSV files
results/              metrics and prediction CSV files
figures/              screenshots and plots used by the report
report/               LaTeX source and compiled PDF
```

## Reproduce

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python scripts/run_experiments.py --epochs 24 --runs 5
.venv/bin/python scripts/make_report_assets.py
tectonic -o report report/main.tex
```

For a fast smoke test:

```bash
.venv/bin/python scripts/run_experiments.py --quick
.venv/bin/python scripts/make_report_assets.py
tectonic -o report report/main.tex
```

Convenience targets are also available:

```bash
make quick        # smoke-test training, figures, and report
make full         # full five-run experiments, figures, and report
make draft-check  # verify current draft; placeholders are allowed
make final-check  # verify final submission; placeholders are not allowed
make finalize     # fill metadata, rebuild report, and run final-check
make package      # create a clean local zip under dist/
```

To fill the report metadata without editing LaTeX by hand:

```bash
make metadata NAME="范子昕" STUDENT_ID="20255227111" GITHUB_URL="https://github.com/INSKYBE/Household-Power-Forecasting-Coursework"
make report
```

For the final pass after you know the GitHub URL:

```bash
make finalize NAME="范子昕" STUDENT_ID="20255227111" GITHUB_URL="https://github.com/INSKYBE/Household-Power-Forecasting-Coursework"
```

This command fills `report/metadata.tex`, rebuilds the PDF, and runs the strict final checker.

## Outputs

- `data/processed/daily_power.csv`: daily aggregated data
- `data/processed/train.csv`: chronological training split
- `data/processed/test.csv`: chronological test split
- `results/metrics.csv`: all individual runs
- `results/summary.csv`: mean and standard deviation over repeated runs
- `results/predictions_h90.csv`: test-curve predictions for the 90-day task
- `results/predictions_h365.csv`: test-curve predictions for the 365-day task
- `figures/*.png`: report figures and screenshot-style result panels
- `report/main.pdf`: compiled coursework report
- `RESULTS.md`: concise result summary for GitHub readers

## Notes

The original assignment references provided `train.csv` and `tes.csv` files, but this workspace only contained the PDF instructions. The scripts therefore download the official UCI dataset and build a chronological train/test split locally. The test split starts on 2009-11-27, giving exactly 365 held-out days for the long-horizon task.

The report metadata has been filled with the student name, student ID, and GitHub URL in `report/metadata.tex`.
