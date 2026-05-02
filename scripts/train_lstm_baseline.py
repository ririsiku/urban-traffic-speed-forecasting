#!/usr/bin/env python3
"""Train and evaluate an LSTM baseline for each road segment.

Example:
    python scripts/train_lstm_baseline.py --data-path data/data_sudo_final.csv --epochs 50
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from traffic_forecasting.config import (  # noqa: E402
    DEFAULT_DATA_PATH,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_TEST_RANGE,
    DEFAULT_TRAIN_RANGES,
    FEATURE_COLS,
    PREDICT_STEP,
    RANDOM_SEED,
)
from traffic_forecasting.data import (  # noqa: E402
    coerce_numeric_and_fill,
    infer_traffic_columns,
    make_lstm_sequences,
    normalize_columns,
    prepare_datetime,
    range_mask,
    read_csv_robust,
)
from traffic_forecasting.graph import traffic_col_to_node_id  # noqa: E402
from traffic_forecasting.metrics import regression_metrics  # noqa: E402
from traffic_forecasting.models import LSTMRegressor  # noqa: E402


class SeqDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        self.x = torch.from_numpy(x.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.float32)).unsqueeze(-1)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(force_cpu: bool = False) -> torch.device:
    if torch.cuda.is_available() and not force_cpu:
        torch.backends.cudnn.benchmark = True
        return torch.device("cuda")
    return torch.device("cpu")


def train_epoch(model: LSTMRegressor, loader: DataLoader, optimizer, criterion, device: torch.device) -> float:
    model.train()
    losses: list[float] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def predict(model: LSTMRegressor, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds: list[np.ndarray] = []
    trues: list[np.ndarray] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        pred = model(x)
        preds.append(pred.cpu().numpy().ravel())
        trues.append(y.numpy().ravel())
    return np.concatenate(preds), np.concatenate(trues)


def parse_range(value: str) -> tuple[str, str]:
    try:
        start, end = value.split(":", maxsplit=1)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Date ranges must be START:END, e.g. 2021-07-01:2021-10-01") from exc
    return start, end


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a per-segment LSTM baseline.")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "lstm_baseline")
    parser.add_argument("--train-range", type=parse_range, action="append", default=None,
                        help="Half-open training range START:END. Can be repeated.")
    parser.add_argument("--test-range", type=parse_range, default=DEFAULT_TEST_RANGE)
    parser.add_argument("--time-window", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--hidden-size", type=int, default=96)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-segments", type=int, default=None,
                        help="Optional debug limit for the number of road segments.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--no-plots", action="store_true", help="Skip per-segment prediction plots.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    set_seed(args.seed)
    device = get_device(args.force_cpu)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = args.output_dir / "plots"
    if not args.no_plots:
        plots_dir.mkdir(parents=True, exist_ok=True)

    train_ranges = args.train_range or DEFAULT_TRAIN_RANGES
    test_range = args.test_range

    print(f"Device: {device}")
    print(f"Data: {args.data_path}")

    df = read_csv_robust(args.data_path)
    df = normalize_columns(df)
    df = prepare_datetime(df)
    traffic_cols = infer_traffic_columns(df)
    if args.max_segments is not None:
        traffic_cols = traffic_cols[: args.max_segments]
    feature_cols = [col for col in FEATURE_COLS if col in df.columns]
    if len(feature_cols) != len(FEATURE_COLS):
        missing = sorted(set(FEATURE_COLS) - set(feature_cols))
        raise ValueError(f"Missing feature columns: {missing}")

    train_df = df.loc[range_mask(df["datetime"], train_ranges)].copy()
    test_df = df.loc[range_mask(df["datetime"], [test_range])].copy()
    if train_df.empty or test_df.empty:
        raise ValueError("Train or test range produced no rows. Please check date ranges.")

    node_cols = feature_cols + traffic_cols
    train_df = coerce_numeric_and_fill(train_df, node_cols)
    test_df = coerce_numeric_and_fill(test_df, node_cols)

    all_prediction_rows: list[dict[str, float | str]] = []
    all_metrics: dict[str, dict[str, float]] = {}
    failed: dict[str, str] = {}

    pin_memory = torch.cuda.is_available() and device.type == "cuda"
    for idx, target_col in enumerate(traffic_cols, start=1):
        segment_id = traffic_col_to_node_id(target_col)
        print(f"\n[{idx}/{len(traffic_cols)}] Training LSTM baseline: {segment_id}")
        try:
            x_scaler = StandardScaler()
            y_scaler = StandardScaler()

            x_train_raw = train_df[feature_cols].values
            y_train_raw = train_df[target_col].values.reshape(-1, 1)
            x_test_raw = test_df[feature_cols].values
            y_test_raw = test_df[target_col].values.reshape(-1, 1)

            x_train = x_scaler.fit_transform(x_train_raw)
            x_test = x_scaler.transform(x_test_raw)
            y_train = y_scaler.fit_transform(y_train_raw).ravel()
            y_test = y_scaler.transform(y_test_raw).ravel()

            # Use the recent observed target value as an autoregressive feature.
            x_train_in = np.concatenate([x_train, y_train.reshape(-1, 1)], axis=1)
            x_test_in = np.concatenate([x_test, y_test.reshape(-1, 1)], axis=1)

            xtr, ytr = make_lstm_sequences(x_train_in, y_train, args.time_window, PREDICT_STEP)
            xte, yte = make_lstm_sequences(x_test_in, y_test, args.time_window, PREDICT_STEP)
            if len(xtr) == 0 or len(xte) == 0:
                raise ValueError("Not enough rows to create sequences.")

            train_loader = DataLoader(
                SeqDataset(xtr, ytr),
                batch_size=args.batch_size,
                shuffle=True,
                pin_memory=pin_memory,
            )
            test_loader = DataLoader(
                SeqDataset(xte, yte),
                batch_size=args.batch_size,
                shuffle=False,
                pin_memory=pin_memory,
            )

            model = LSTMRegressor(
                input_size=xtr.shape[-1],
                hidden_size=args.hidden_size,
                num_layers=args.num_layers,
                dropout=args.dropout,
            ).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
            criterion = nn.MSELoss()

            history = []
            for epoch in range(1, args.epochs + 1):
                train_mse = train_epoch(model, train_loader, optimizer, criterion, device)
                history.append({"epoch": epoch, "train_mse": train_mse})
                if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
                    print(f"  Epoch {epoch:03d}/{args.epochs} - train MSE: {train_mse:.6f}")

            pred_scaled, true_scaled = predict(model, test_loader, device)
            pred = y_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).ravel()
            true = y_scaler.inverse_transform(true_scaled.reshape(-1, 1)).ravel()
            metrics = dict(regression_metrics(true, pred))
            all_metrics[segment_id] = metrics

            timestamp_offset = args.time_window + PREDICT_STEP - 1
            timestamps = test_df["datetime"].iloc[timestamp_offset:].reset_index(drop=True)
            min_len = min(len(timestamps), len(pred), len(true))
            timestamps = timestamps.iloc[:min_len]
            pred = pred[:min_len]
            true = true[:min_len]

            for t_idx, timestamp in enumerate(timestamps):
                all_prediction_rows.append(
                    {
                        "datetime": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                        "segment_id": segment_id,
                        "actual": float(true[t_idx]),
                        "predicted": float(pred[t_idx]),
                    }
                )

            if not args.no_plots:
                fig, ax = plt.subplots(figsize=(12, 4))
                ax.plot(timestamps, true, label="actual", linewidth=1.3)
                ax.plot(timestamps, pred, label="predicted", linewidth=1.1)
                ax.set_title(f"LSTM baseline prediction - {segment_id}")
                ax.set_xlabel("time")
                ax.set_ylabel("traffic speed / volume")
                ax.legend()
                ax.grid(True, alpha=0.3)
                fig.autofmt_xdate()
                fig.tight_layout()
                fig.savefig(plots_dir / f"lstm_{segment_id}.png", dpi=150)
                plt.close(fig)

            pd.DataFrame(history).to_csv(
                args.output_dir / f"lstm_training_history_{segment_id}.csv",
                index=False,
                encoding="utf-8-sig",
            )
            print(f"  RMSE={metrics['RMSE']:.4f}, MAE={metrics['MAE']:.4f}")

        except Exception as exc:  # keep remaining segments running
            failed[segment_id] = str(exc)
            print(f"  Failed: {exc}")

    pd.DataFrame(all_prediction_rows).to_csv(
        args.output_dir / "lstm_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    metric_values = list(all_metrics.values())
    mean_metrics = None
    if metric_values:
        mean_metrics = {
            "RMSE": float(np.mean([m["RMSE"] for m in metric_values])),
            "MAE": float(np.mean([m["MAE"] for m in metric_values])),
        }

    summary = {
        "model": "LSTM baseline",
        "data_path": str(args.data_path),
        "train_ranges": train_ranges,
        "test_range": test_range,
        "num_segments": len(traffic_cols),
        "num_succeeded": len(all_metrics),
        "num_failed": len(failed),
        "time_window": args.time_window,
        "predict_step": PREDICT_STEP,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "mean_metrics": mean_metrics,
        "per_segment_metrics": all_metrics,
        "failed_segments": failed,
    }
    with open(args.output_dir / "lstm_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== LSTM baseline evaluation ===")
    print(json.dumps(mean_metrics, ensure_ascii=False, indent=2))
    print(f"Saved outputs to: {args.output_dir}")


if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    main()
