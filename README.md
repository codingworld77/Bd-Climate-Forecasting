# Monthly humidity and temperature forecasting for Bangladesh

Benchmarking study of statistical, machine-learning and deep-learning models for
one-step-ahead forecasts of relative humidity and air temperature at 22 Bangladesh
Meteorological Department stations, 1981-2025.

The repository contains the complete analysis pipeline: data parsing and quality
control, panel construction, feature engineering, the model ladder (reference,
statistical, machine-learning and deep-learning models), walk-forward and
leave-stations-out evaluation, significance testing, Shapley attribution, and the
figure and table generation used in the manuscript.

## Main results

Evaluated on 22 stations, 540 consecutive months and 11,880 station-months with no
imputed values, and validated on six temporal partitions and five spatial
partitions:

* A per-station SARIMA is the strongest model for temperature and joint leader with
  a seasonal-difference VAR for humidity. On the 2016-2025 holdout it lowers
  humidity error from 3.80 to 2.71 percentage points and temperature error from
  0.98 to 0.74 degrees Celsius.
* No deep model is significantly better than SARIMA on any fold. The best deep
  model reaches 3.16 (humidity) and 0.86 degrees Celsius.
* Removing predictors improves the CNN-LSTM, and adding covariates degrades
  SARIMA. For temperature, 56 percent of the model's attribution is the seasonal
  calendar against 12 percent for the target's own history.

## Repository layout

```
.
├── src/bdclimate/          analysis package
│   ├── io.py               parsers for the BMD monthly reports
│   ├── panel.py            station metadata, completeness, analysis windows
│   ├── audit.py            stationarity, trend, change-point and outlier tests
│   ├── features.py         lags, rolling means, SPI-3/6, calendar terms
│   ├── splits.py           holdout, walk-forward and leave-stations-out folds
│   ├── evaluate.py         metrics, Diebold-Mariano, block bootstrap
│   ├── zones.py            coastal, inland and hill classification
│   ├── figstyle.py         shared figure style
│   └── models/             baselines, SARIMA, VAR, XGBoost, deep models
├── experiments/            pipeline stages E0-E20, run in order
├── tools/                  environment helper
├── data/                   input data (not included, see data/README.md)
└── results/                metrics, tables and figures produced by the stages
```

## Data

The Bangladesh Meteorological Department records are not redistributed here.
Place the eight monthly reports and the station coordinate file under `data/` as
described in `data/README.md`. The expected schema is validated at stage E0, which
checks row counts, station identifiers, calendar domain and physical bounds before
any analysis runs.

## Reproducing the analysis

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export PYTHONPATH=src                                # Windows: set PYTHONPATH=src

python experiments/e0_parse.py          # parse, verify, build the panel
python experiments/e1_audit.py          # audit and panel definition
python experiments/e1b_verify_trends.py # cross-check the trend estimates
python experiments/e2_features.py       # features, splits, leakage tests
python experiments/e3b_orders.py        # SARIMA order selection
python experiments/e3_baselines.py      # references, SARIMA, VAR
python experiments/e4_gbm.py            # Ridge, XGBoost
python experiments/e5_dl.py             # deep-learning ladder
python experiments/e6_significance.py   # Diebold-Mariano, bootstrap, Friedman
python experiments/e7_dl_ablation.py    # tuning and predictor ablation
python experiments/e8_spatial.py        # leave-stations-out transfer
python experiments/e9_regimes.py        # seasons, extremes, ENSO years
python experiments/e10_explain.py       # TreeSHAP attributions
python experiments/e11_forecast.py      # forecasts to 2035 with intervals
python experiments/e12_figures.py       # data figures
python experiments/e13_manuscript_tables.py
python experiments/e14_verify_manuscript.py
python experiments/e15_build_docx.py    # optional, requires python-docx
python experiments/e16_figures.py       # publication figures
python experiments/e17_zones.py         # zonal comparison
python experiments/e18_verify_math.py   # verify every formula in the manuscript
python experiments/e19_diagrams.py      # schematics
python experiments/e20_audit.py         # manuscript consistency audit
```

Each stage writes a machine-readable check log and exits non-zero on failure. The
completed study reports 301 checks with no failures.

For a higher-resolution figure set (600 dpi PNG and vector PDF):

```bash
FIG_DIR=results/figures FIG_DPI=600 FIG_PDF=1 python experiments/e16_figures.py
FIG_DIR=results/figures FIG_DPI=600 FIG_PDF=1 python experiments/e17_zones.py
FIG_DIR=results/figures FIG_DPI=600 FIG_PDF=1 python experiments/e19_diagrams.py
```


Four stages operate on the manuscript rather than on the data: `e13_manuscript_tables.py`,
`e14_verify_manuscript.py` and `e15_build_docx.py` and `e20_audit.py` expect
`MANUSCRIPT.md` at the repository root and, for `e14`, the prediction files written by
the model stages. The manuscript source is not included here, so these stages are
reproducible only once it is present and the model stages have been run.

## Environment

Python 3.10 or later. The pipeline was run with the versions in
`requirements.txt`: numpy 2.0, pandas 2.3, scipy 1.15, scikit-learn 1.7,
statsmodels 0.15, xgboost 2.1, shap 0.48 and PyTorch 2.5. The deep models train on
a GPU when one is available and fall back to CPU otherwise.

## Notes on the evaluation design

* All scalers, climatologies and SPI distributions are fitted on training data only.
* A causality test corrupts future rainfall and asserts that earlier features are
  unchanged; it fails the run if any transform uses future information.
* Fold indices are written to disk and reloaded, so a run cannot regenerate them
  differently.
* Deep-model results are reported as the mean over seeds, with the seed spread
  given alongside.

## Licence and citation

The code is released for research use. The input data remain the property of the
Bangladesh Meteorological Department and are not covered by any licence granted
here. Please cite the accompanying manuscript if you use this code.
