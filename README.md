# Optiver Realized Volatility Prediction

Forecasting the realized volatility of the **next** 10 minutes for 112 stocks from order book and
trade data (Kaggle, Optiver). 428,932 training rows, evaluated with RMSPE.

## Results

| Model | RMSPE | vs baseline |
|---|---|---|
| Naive persistence (current window volatility) | 0.341 | |
| LightGBM, random split (leaky, not trusted) | 0.220 | |
| **LightGBM, 5-fold GroupKFold on time_id** | **0.228** | **33% lower error** |

## Approach

- **Features (64):** weighted average price, log returns, realized volatility, spreads, depth,
  volume imbalance and trade activity, each computed over the full window, the last 5 minutes
  and the last 2.5 minutes, plus market-wide and per-stock context features.
- **Metric-aligned loss:** sample weights of 1/y² make the L2 loss equal to RMSPE.
- **Leakage-safe validation:** `GroupKFold` on `time_id`, because every stock shares the same
  market time slice. The notebook measures how optimistic a random split would be.
- **Model:** LightGBM with early stopping, five fold models averaged at inference.

## Experiment tracking (MLflow)

Each run logs parameters, the baseline, the leakage experiment, every fold score, the final
out-of-fold RMSPE, diagnostic plots, the five fold models and the submission file.

```bash
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

## Run it

**Kaggle:** add the competition data to the notebook and click *Run All*.

**Docker:**

```bash
docker build -t optiver-rv .
docker run --rm \
  -v /path/to/optiver-realized-volatility-prediction:/data \
  -v "$(pwd)/outputs":/app/outputs \
  optiver-rv
```

The executed notebook, MLflow runs, plots and models are written to `outputs/`.

**Locally:**

```bash
pip install -r requirements.txt
DATA_DIR=/path/to/optiver-realized-volatility-prediction jupyter notebook optiver_realized_volatility.ipynb
```

## Speed

Engineered features are cached to Parquet after the first run, data is stored as float32, and
every model uses early stopping, so re-runs skip the slow feature step and go straight to modelling.

## Tech stack

Python, Pandas, NumPy, LightGBM, Scikit-learn, Joblib, Matplotlib, Seaborn, MLflow, Docker
