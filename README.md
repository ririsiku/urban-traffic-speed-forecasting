# Urban Traffic Speed Forecasting with ST-GNN

都市高速道路ネットワークの交通速度を対象に、道路区間の接続関係を用いた **ST-GNN（Spatio-Temporal Graph Neural Network）** と、比較用の **LSTM baseline** を実装した研究用ポートフォリオです。

## Project overview

- **Task**: 1 step ahead traffic speed forecasting
- **Target**: Road-segment level time-series data around an urban expressway network
- **Main model**: Graph-WaveNet-style ST-GNN with fixed highway adjacency and adaptive adjacency
- **Baseline**: Per-segment LSTM model
- **Outputs**: RMSE / MAE, prediction CSV, per-segment plots, model summary JSON

> The raw research dataset is not included in this public repository because it contains research-use data.  
> To reproduce the experiment, place the CSV file at `data/data_sudo_final.csv` or pass `--data-path`.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── data/
│   └── .gitkeep
├── examples/
│   └── data_schema.csv
├── scripts/
│   ├── train_stgnn.py
│   └── train_lstm_baseline.py
└── src/
    └── traffic_forecasting/
        ├── config.py
        ├── data.py
        ├── graph.py
        ├── metrics.py
        └── models.py
```

## Data format

The input CSV must contain:

- `datetime`: timestamp column
- `is_holiday`: holiday flag
- `time_0` to `time_23`: one-hot or dummy variables for hour of day
- road-segment columns ending with `_V`, such as `00-01-01_V`

See `examples/data_schema.csv` for the expected header format.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

## Run ST-GNN

```bash
python scripts/train_stgnn.py \
  --data-path data/data_sudo_final.csv \
  --epochs 100 \
  --time-window 24
```

The script saves outputs to `outputs/stgnn/` by default.

## Run LSTM baseline

```bash
python scripts/train_lstm_baseline.py \
  --data-path data/data_sudo_final.csv \
  --epochs 50 \
  --time-window 24
```

The script saves outputs to `outputs/lstm_baseline/` by default.

## Default experiment setting

The default split follows the original research script:

- Training: `2018-07-01` to `2018-10-01`, and `2019-08-01` to `2019-10-01`
- Evaluation: `2021-07-01` to `2021-10-01`
- Forecast horizon: 1 step ahead

You can override the date ranges from the command line:

```bash
python scripts/train_stgnn.py \
  --train-range 2018-07-01:2018-10-01 \
  --train-range 2019-08-01:2019-10-01 \
  --test-range 2021-07-01:2021-10-01
```

## Notes for public release

This repository is intended to show the implementation quality and research process.  
Do not commit private datasets, API keys, personal information, or unpublished confidential research material.
