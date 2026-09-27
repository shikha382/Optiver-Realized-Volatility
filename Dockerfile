# Reproducible run of the Optiver realized volatility pipeline.
# Mount the Kaggle competition data at /data and a folder at /app/outputs to keep results.
FROM python:3.11-slim

# LightGBM needs the OpenMP runtime
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY optiver_realized_volatility.ipynb .

ENV DATA_DIR=/data \
    CACHE_DIR=/app/outputs/cache \
    ART_DIR=/app/outputs/artifacts \
    MLFLOW_DIR=/app/outputs/mlruns \
    MPLBACKEND=Agg \
    MLFLOW_DISABLE_AGENT_HINT=1

CMD ["jupyter", "nbconvert", "--to", "notebook", "--execute", \
     "optiver_realized_volatility.ipynb", \
     "--output-dir", "/app/outputs", "--output", "executed_notebook", \
     "--ExecutePreprocessor.timeout=-1"]
