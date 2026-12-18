# When Does Neural Residual Correction Help?

**SARIMA-ANN and SARIMA-LSTM hybrids for reservoir storage forecasting, with residual predictability as the deciding factor.**

![Python 3.12](https://img.shields.io/badge/python-3.12-blue)

A two-stage hybrid forecaster fits SARIMA first, then trains a neural network (ANN or LSTM) on SARIMA's residuals. Hybrids like this are widely reported to beat SARIMA alone, but rarely tested for *when* the neural stage has anything to learn. This repo answers that on 19 years of monthly storage data from a Chennai reservoir by sweeping the SARIMA forecast horizon from 1 to 35 months while keeping the SARIMA parameters and the trained networks fixed.

## Findings

| | |
|---|---|
| **1-step (rolling) forecasts** | Residuals are white noise (Ljung-Box p = 0.94). Neither hybrid helps: ANN −4.4 ± 3.6 %, LSTM −1.9 ± 1.0 % RMSE change over 10 seeds; Diebold-Mariano p > 0.5. |
| **Longer horizons** | Residuals become autocorrelated. The LSTM gain rises with residual predictability (Spearman ρ = 0.81 against −log₁₀ p), reaching +28.5 ± 3.8 % at 35 months. The ANN is unstable (+7.5 ± 17.3 %, −19 % to +45 % across seeds). |
| **Persistence baseline** | Repeating the previous residual needs no parameters and gives +86.8 % at 35 months. It beats both networks at every horizon of 8 months or more. |
| **Takeaway** | A Ljung-Box test on the SARIMA residuals is a cheap check to run *before* training a neural corrector, and persistence is the baseline a residual network has to beat. |

Improvement = 100 × (1 − RMSE_hybrid / RMSE_SARIMA); positive is better.

![Dose-response figure](results/fig_dose_response.png)

RMSE improvement over SARIMA alone, by horizon (mean ± s.d. over 10 seeds):

| h (months) | Ljung-Box p | Persistence | SARIMA-ANN | SARIMA-LSTM |
|---:|---:|---:|---:|---:|
| 1 | 0.94 | −40.2 | −4.5 ± 3.6 | −2.0 ± 1.0 |
| 3 | 0.041 | −4.8 | −6.2 ± 8.2 | −4.4 ± 1.3 |
| 6 | 0.016 | −4.0 | −6.7 ± 10.3 | −4.9 ± 1.5 |
| 8 | < 0.001 | 35.7 | 6.3 ± 8.3 | 3.7 ± 1.1 |
| 12 | 0.003 | 13.8 | 10.5 ± 5.2 | 3.4 ± 0.8 |
| 18 | < 0.001 | 54.5 | 19.3 ± 7.2 | 17.6 ± 3.8 |
| 24 | < 0.001 | 53.5 | 15.9 ± 7.2 | 20.4 ± 3.0 |
| 35 | < 0.001 | 86.9 | 7.5 ± 17.3 | 28.5 ± 3.8 |

Full table: `results/horizon_sweep.csv`. Bootstrap CIs, Diebold-Mariano tests and the drop-two-extreme-months check: `results/phase5_stats.csv`.

### Limitations

- One reservoir and 35 test months. The test period contains the series' historical maximum.
- The horizons share the same test months, so the dose-response statistics are descriptive.
- Horizon changes both residual predictability and residual scale. A matched-distribution retraining ablation was not run, so the ANN-vs-LSTM contrast at 35 months mixes architecture with distribution shift.
- The networks always receive the *true* residuals up to t−1, so the long-horizon gain is an information effect, not evidence that the network learned a trend.
- Network architectures and hyperparameters were not tuned.

## Repository layout

```
├── data/
│   └── reservoir_raw.csv              # wide format: Year, Jan..Dec (million cubic feet)
├── src/                               # original two-arm pipeline (rolling vs static SARIMA)
│   ├── data_utils.py                  # reshape + ADF test
│   ├── sarima_model.py                # order search, rolling + static forecasts
│   ├── residual_pipeline.py           # scaling + sliding windows (rolling arm)
│   ├── residual_pipeline_static.py    # scaling + sliding windows (static arm)
│   ├── ann_model.py, lstm_model.py    # residual correctors (reference run, seed 42)
│   ├── evaluate_static.py             # trained models applied to static-arm residuals
│   └── evaluate.py                    # reconstruction, metrics, plots
├── experiments/                       # horizon sweep, multi-seed runs, statistics
│   ├── common.py                      # data loading and model builders
│   ├── phase1_audit.py                # validation split, parameter counts, leakage checks
│   ├── phase2_multiseed.py            # 10 seeds x {ANN, LSTM}, both arms
│   ├── phase2_baselines.py            # persistence / AR(1) / ridge baselines + Ljung-Box
│   ├── phase3_horizon.py              # horizon sweep h = 1..35 (main result)
│   ├── phase5_stats.py                # block bootstrap, Diebold-Mariano, drop-top-2
│   └── data/                          # inputs for the scripts above (see below)
├── app.py                             # Streamlit dashboard (original two-arm comparison)
├── models/                            # saved .keras models
├── results/                           # plots, csv and npy outputs
└── requirements.txt
```

## Setup

Python 3.12 is required.

```cmd
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux, activate with `source venv/bin/activate`. `scipy==1.11.4` is pinned on purpose: newer versions break `pmdarima`.

## Reproducing the results

### 1. Original pipeline (produces the residuals and the reference run)

Run from the project root, in order:

```cmd
python src\data_utils.py
python src\sarima_model.py
python src\residual_pipeline.py
python src\residual_pipeline_static.py
python src\ann_model.py
python src\lstm_model.py
python src\evaluate_static.py
python src\evaluate.py
```

The reference run (seed 42) gives:

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| SARIMA, h = 1 | 277.66 | 177.63 | 0.948 |
| + ANN | 286.74 | 198.89 | 0.945 |
| + LSTM | 284.50 | 185.86 | 0.946 |
| SARIMA, h = 35 | 2259.44 | 1852.61 | −2.42 |
| + ANN | 2206.27 | 1752.72 | −2.26 |
| + LSTM | 1679.61 | 1398.07 | −0.89 |

A single run is not reliable evidence: the ANN's 35-month result ranges from −19 % to +45 % across seeds. Use the multi-seed numbers above. R² is unstable with n = 35.

### 2. Experiments (multi-seed, horizon sweep, statistics)

The scripts read their inputs from `experiments/data/`, or from the folder in the `DATA_DIR` environment variable. Copy these files into it:

```cmd
mkdir experiments\data
copy results\train_residuals.csv experiments\data\
copy results\static_test_residuals.csv experiments\data\
copy results\X_train.npy experiments\data\
copy results\y_train.npy experiments\data\
copy results\y_test.npy experiments\data\
cd src
python -c "from data_utils import load_and_reshape as l; l('../data/reservoir_raw.csv')['level'].to_csv('../experiments/data/series.csv')"
cd ..
```

Then, from `experiments\`:

```cmd
cd experiments
python phase1_audit.py
python phase2_multiseed.py
python phase2_baselines.py
python phase3_horizon.py
python phase5_stats.py
```

Outputs are written to `experiments/results/`. All runs use seeds 0–9. Training is small (158 windows) and takes a few minutes per script on a CPU. TensorFlow results can differ slightly across versions and hardware, so expect small numerical differences from the tables above.

SARIMA order: `auto_arima` on the training split selects SARIMA(0,1,1)(2,0,0)₁₂, fitted once and then held fixed. `phase3_horizon.py` has it hard-coded.

## Dashboard

```cmd
streamlit run app.py
```

Opens at `http://localhost:8501`. It shows the original two-arm comparison (rolling vs static SARIMA) with interactive Plotly charts and a metrics table, and falls back to synthetic demo data if files in `results/` are missing. It does not include the horizon sweep.

## Data

Monthly storage volume (million cubic feet) of one reservoir in the Chennai supply system, January 2003 to December 2021: 228 observations, no missing values. Chronological split: 193 months for training (2003-01 to 2019-01) and 35 for testing (2019-02 to 2021-12). Strong annual seasonality (m = 12) tied to the northeast monsoon.

<!-- TODO before publishing: name the organisation that publishes this data and confirm its terms allow redistribution. -->

## Citation

```bibtex
@misc{sivaprakasam2026residual,
  author = {Sivaprakasam, Santhosh},
  title  = {When Does Neural Residual Correction Help? Evaluating SARIMA-Neural Reservoir Storage Hybrids},
  year   = {2026},
  note   = {Manuscript in preparation},
  url    = {https://github.com/santhoshnotfound/reservoir-forecasting}
}
```

## Tech stack

Python, pandas, statsmodels, pmdarima, TensorFlow/Keras, scikit-learn, SciPy, matplotlib, Streamlit, Plotly.

## License

<!-- TODO: add a LICENSE file (e.g. MIT for the code) and state it here. -->
