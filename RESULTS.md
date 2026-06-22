# Experiment Results

This page summarizes the generated results used in `report/main.pdf`.

## Experimental Setup

- Dataset: UCI Individual Household Electric Power Consumption
- Daily split: train from 2006-12-16 to 2009-11-26, test from 2009-11-27 to 2010-11-26
- Input window: 90 days
- Forecast horizons: 90 days and 365 days
- Models: LSTM, Transformer, Conv-Transformer
- Repeated runs: 5 seeds (`13`, `29`, `43`, `71`, `101`)
- Metrics: MSE and MAE on inverse-transformed daily global active power

## Five-run Summary

| Horizon | Model | MSE mean +/- std | MAE mean +/- std |
|---:|---|---:|---:|
| 90 | LSTM | 147479.51 +/- 2879.53 | 292.41 +/- 2.67 |
| 90 | Conv-Transformer | 149787.55 +/- 5648.63 | 295.68 +/- 7.87 |
| 90 | Transformer | 151860.29 +/- 2981.24 | 297.58 +/- 4.69 |
| 365 | Conv-Transformer | 158912.22 +/- 3077.26 | 304.00 +/- 4.31 |
| 365 | LSTM | 159484.57 +/- 2377.52 | 305.99 +/- 1.98 |
| 365 | Transformer | 161864.14 +/- 3777.82 | 307.83 +/- 4.83 |

## Main Findings

- The LSTM baseline performs best on the 90-day forecasting task.
- The proposed Conv-Transformer performs best by average MSE on the 365-day forecasting task.
- All three direct multi-step models capture the broad seasonal trend but smooth out sharp non-periodic peaks.

## Sanity Check

The result scale is reasonable for the daily aggregated target. The test target has mean `1567.47` and standard deviation `499.67`. A train-mean baseline gives MSE/MAE `253493.97 / 396.57` on the 90-day rolling task and `248992.86 / 393.95` on the 365-day task. A persistence baseline gives MSE/MAE `389687.06 / 493.40` on the 90-day task. The neural models are substantially better than these baselines, so they are learning seasonal and contextual structure rather than only predicting a global average.

## Generated Figures

- Dataset overview: `figures/daily_power_overview.png`
- Model diagram: `figures/model_diagram.png`
- Metrics screenshot: `figures/metrics_table.png`
- 90-day prediction curve: `figures/prediction_h90.png`
- 365-day prediction curve: `figures/prediction_h365.png`

## Reproduce

```bash
make full
```

For a faster smoke test:

```bash
make quick
```
