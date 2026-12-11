# Market Excursion Monitor

How far could BTC move in either direction over the next ten minutes? This project uses the last hour of closed one-minute candles to estimate two price boundaries, then checks them against what actually happened.

![Actual and predicted upward excursions across the first 240 BTCUSDT test forecasts](docs/test-excursions.svg)

## Run locally

Install Docker with Compose, clone this repository, and run this command from its directory:

```sh
docker compose up --build
```

Open **[the dashboard](http://localhost:8765)**. The image includes BTCUSDT history, trained weights, and evaluation results. You can explore the saved results immediately. The initial build downloads TensorFlow and its dependencies.

| Dashboard control | What it does |
| --- | --- |
| Start live testing | Connects to Binance public market data. Each closed candle gets a timestamped forecast. Ten candles later, the actual excursions appear alongside it. |
| Start training | Trains a separate model on the latest 30,000 candles in the included file. A running live session keeps its original weights. |
| Significant move (%) | Changes the cutoff used to calculate precision, recall, and F1 for each direction. |

Press **Ctrl+C** to stop. Models and live history persist in a Docker volume. If port 8765 is busy, run `DASHBOARD_PORT=8766 docker compose up --build` and open port 8766. Live testing requires access to Binance REST and WebSocket endpoints. No exchange account or API keys are needed.

## How a forecast works

```mermaid
flowchart LR
    A[60 closed candles] --> B[40 feature vectors]
    B --> C[1D CNN + Transformer]
    C --> D[Upper and lower price levels]
    D --> E[Score after 10 candles]
```

The first 20 candles supply rolling context. The model sees returns, candle shape, relative volume, volatility, slope, and R². Both targets are non-negative percentages measured from the last input close. Chronological splitting happens before windows are built, and only training data sets the normalization parameters.

## What the saved run shows

The model reduced error against the training-mean baseline on **4,431 held-out forecasts**. Errors below are in percentage points.

| Direction | Model RMSE | Baseline RMSE | Recall at a 0.50% move |
| --- | ---: | ---: | ---: |
| Up | 0.319 | 0.351 | 7.5% |
| Down | 0.239 | 0.263 | 0.9% |

Large moves remain difficult. The chart shows how the forecast smooths over sharp peaks. The [executed notebook](train.ipynb) follows a candle window through feature engineering, training and evaluation, then compares the original model with volatility-based baselines and a movement classifier.

## Reproduce the checks

With Compose running, replay real candles to check batch/stream prediction parity and ten-minute settlement:

```sh
docker compose exec dashboard python verify.py
```

To train on a different period, use UTC dates with an exclusive end date:

```sh
docker compose exec dashboard python train.py --symbol BTCUSDT --start 20260101 --end 20260201 --rows 44640
```

For notebook development, run `uv sync --locked --group notebook` and select the project's Python 3.12 environment as the kernel in your notebook editor.
