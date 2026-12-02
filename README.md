# IDC6940 Capstone: LSTM Networks on the OpenRCA Dataset

## Group

- Duc Nguyen
- Luis Madrigal

## About

Our group is studying Long Short-Term Memory (LSTM) networks applied to the
OpenRCA dataset as part of our IDC6940 Capstone Project in Data Science.

- Report: `index.qmd` (rendered: `index.html`)
- Slides: `slides.qmd` (rendered: `slides.html`)

## Repository layout

| Path | Contents |
|---|---|
| `data/` | Fault records (`record.csv`) for the Bank and Telecom systems |
| `code/failure_prediction/build/` | Minute-level metric telemetry, labels and usable-minute masks for each system |
| `code/failure_prediction/` | Shared pipeline: data loading, day-grouped splits, scaling, feature selection, windows |
| `code/run_lstm.py` | Trains the LSTM (and the logistic-regression baseline) and writes the evaluation CSVs |
| `code/export_drift.py`, `code/export_eda.py` | Data for the drift and exploration figures |
| `code/study_lstm.py` | Look-back, hidden-size and seed experiments; gate values and saliency |
| `code/run_all.sh` | Runs everything above for both systems |
| `results/` | Every CSV the report reads |
| `figures/` | Static figures used in the report |

## Reproducing the results

The report only reads the CSVs in `results/`, so rendering it does not retrain
anything. To regenerate `results/` from the data:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
PYTHON=.venv/bin/python bash code/run_all.sh
```

A full run takes about 15 minutes on a laptop CPU. Single runs:

```bash
python code/run_lstm.py --system bank --split chrono --inputs level
python code/study_lstm.py telecom
```

## Rendering the report

Requires [Quarto](https://quarto.org) and R with the `tidyverse`, `knitr` and
`scales` packages:

```bash
quarto render index.qmd
quarto render slides.qmd
```
