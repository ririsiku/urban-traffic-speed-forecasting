#!/usr/bin/env python3
"""Train and evaluate the ST-GNN traffic forecasting model.

Example:
    python scripts/train_stgnn.py --data-path data/data_sudo_final.csv --epochs 100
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
    make_stgnn_sequences,
    normalize_columns,
    prepare_datetime,
    range_mask,
    read_csv_robust,
)
from traffic_forecasting.graph import build_highway_adjacency  # noqa: E402
from traffic_forecasting.metrics import regression_metrics  # noqa: E402
from traffic_forecasting.models import STGNN  # noqa: E402


class STGNNDataset(Dataset):
    def __init__(self, x_traffic: np.ndarray, x_exog: np.ndarray, y: np.ndarray) -> None:
        self.x_traffic = torch.from_numpy(x_traffic.astype(np.float32))
        self.x_exog = torch.from_numpy(x_exog.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.float32))

    def __len__(self) -> int:
        return int(self.x_traffic.shape[0])

    def __getitem__(self, idx: int):
        return self.x_traffic[idx], self.x_exog[idx], self.y[idx]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(force_cpu: bool = False) -> torch.device:
    if torch.cuda.is_available() and not force_cpu:
        torch.backends.cudnn.benchmark = True
        return torch.device("cuda")
    return torch.device("cpu")


def train_epoch(model: STGNN, loader: DataLoader, optimizer, criterion, device: torch.device) -> float:
    model.train()
    losses: list[float] = []
    for x_traffic, x_exog, y in loader:
        x_traffic = x_traffic.to(device, non_blocking=True)
        x_exog = x_exog.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        pred = model(x_traffic, x_exog)
        loss = criterion(pred, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def predict(model: STGNN, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds: list[np.ndarray] = []
    trues: list[np.ndarray] = []
    for x_traffic, x_exog, y in loader:
        x_traffic = x_traffic.to(device, non_blocking=True)
        x_exog = x_exog.to(device, non_blocking=True)
        pred = model(x_traffic, x_exog)
        preds.append(pred.cpu().numpy())
        trues.append(y.numpy())
    return np.concatenate(preds, axis=0), np.concatenate(trues, axis=0)


def parse_range(value: str) -> tuple[str, str]:
    try:
        start, end = value.split(":", maxsplit=1)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Date ranges must be START:END, e.g. 2021-07-01:2021-10-01") from exc
    return start, end


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a ST-GNN for traffic speed forecasting.")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "stgnn")
    parser.add_argument("--train-range", type=parse_range, action="append", default=None,
                        help="Half-open training range START:END. Can be repeated.")
    parser.add_argument("--test-range", type=parse_range, default=DEFAULT_TEST_RANGE)
    parser.add_argument("--time-window", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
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
    feature_cols = [col for col in FEATURE_COLS if col in df.columns]
    if len(feature_cols) != len(FEATURE_COLS):
        missing = sorted(set(FEATURE_COLS) - set(feature_cols))
        raise ValueError(f"Missing feature columns: {missing}")

    node_ids, adjacency, matched_edges = build_highway_adjacency(traffic_cols)
    print(f"Road segments: {len(node_ids)} / matched graph edges: {matched_edges}")

    train_df = df.loc[range_mask(df["datetime"], train_ranges)].copy()
    test_df = df.loc[range_mask(df["datetime"], [test_range])].copy()
    if train_df.empty or test_df.empty:
        raise ValueError("Train or test range produced no rows. Please check date ranges.")

    node_cols = feature_cols + traffic_cols
    train_df = coerce_numeric_and_fill(train_df, node_cols)
    test_df = coerce_numeric_and_fill(test_df, node_cols)

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_df[node_cols].values)
    test_scaled = scaler.transform(test_df[node_cols].values)
    target_start_idx = len(feature_cols)

    train_exog = train_scaled[:, :target_start_idx]
    test_exog = test_scaled[:, :target_start_idx]
    train_traffic = train_scaled[:, target_start_idx:]
    test_traffic = test_scaled[:, target_start_idx:]

    xtr_traffic, xtr_exog, ytr = make_stgnn_sequences(train_traffic, train_exog, args.time_window, PREDICT_STEP)
    xte_traffic, xte_exog, yte = make_stgnn_sequences(test_traffic, test_exog, args.time_window, PREDICT_STEP)
    if len(xtr_traffic) == 0 or len(xte_traffic) == 0:
        raise ValueError("Not enough rows to create sequences. Reduce --time-window or check data ranges.")

    pin_memory = torch.cuda.is_available() and device.type == "cuda"
    train_loader = DataLoader(
        STGNNDataset(xtr_traffic, xtr_exog, ytr),
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        STGNNDataset(xte_traffic, xte_exog, yte),
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=pin_memory,
    )

    model = STGNN(
        num_nodes=len(traffic_cols),
        adjacency=adjacency,
        input_channels=1,
        exog_dim=xtr_exog.shape[1],
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=8)
    criterion = nn.MSELoss()

    history: list[dict[str, float | int]] = []
    for epoch in range(1, args.epochs + 1):
        train_mse = train_epoch(model, train_loader, optimizer, criterion, device)
        scheduler.step(train_mse)
        history.append({"epoch": epoch, "train_mse": train_mse})
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:03d}/{args.epochs} - train MSE: {train_mse:.6f}")

    pred_scaled, true_scaled = predict(model, test_loader, device)
    target_means = scaler.mean_[target_start_idx:]
    target_scales = scaler.scale_[target_start_idx:]
    pred = pred_scaled * target_scales + target_means
    true = true_scaled * target_scales + target_means

    total_metrics = regression_metrics(true.reshape(-1), pred.reshape(-1))
    per_segment: dict[str, dict[str, float]] = {}
    for idx, node_id in enumerate(node_ids):
        per_segment[node_id] = dict(regression_metrics(true[:, idx], pred[:, idx]))

    timestamp_offset = args.time_window + PREDICT_STEP - 1
    timestamps = test_df["datetime"].iloc[timestamp_offset:].reset_index(drop=True)
    if len(timestamps) != pred.shape[0]:
        min_len = min(len(timestamps), pred.shape[0])
        timestamps = timestamps.iloc[:min_len]
        true = true[:min_len]
        pred = pred[:min_len]

    prediction_rows = []
    for idx, node_id in enumerate(node_ids):
        for t_idx, timestamp in enumerate(timestamps):
            prediction_rows.append(
                {
                    "datetime": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                    "segment_id": node_id,
                    "actual": float(true[t_idx, idx]),
                    "predicted": float(pred[t_idx, idx]),
                }
            )
    pd.DataFrame(prediction_rows).to_csv(args.output_dir / "stgnn_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(history).to_csv(args.output_dir / "stgnn_training_history.csv", index=False, encoding="utf-8-sig")

    if not args.no_plots:
        for idx, node_id in enumerate(node_ids):
            fig, ax = plt.subplots(figsize=(12, 4))
            ax.plot(timestamps, true[:, idx], label="actual", linewidth=1.3)
            ax.plot(timestamps, pred[:, idx], label="predicted", linewidth=1.1)
            ax.set_title(f"ST-GNN prediction - {node_id}")
            ax.set_xlabel("time")
            ax.set_ylabel("traffic speed / volume")
            ax.legend()
            ax.grid(True, alpha=0.3)
            fig.autofmt_xdate()
            fig.tight_layout()
            fig.savefig(plots_dir / f"stgnn_{node_id}.png", dpi=150)
            plt.close(fig)

    summary = {
        "model": "ST-GNN",
        "data_path": str(args.data_path),
        "train_ranges": train_ranges,
        "test_range": test_range,
        "num_segments": len(node_ids),
        "matched_graph_edges": matched_edges,
        "time_window": args.time_window,
        "predict_step": PREDICT_STEP,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "metrics": total_metrics,
        "per_segment_metrics": per_segment,
    }
    with open(args.output_dir / "stgnn_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    torch.save(model.state_dict(), args.output_dir / "stgnn_model_state.pt")
    print("\n=== ST-GNN evaluation ===")
    print(json.dumps(total_metrics, ensure_ascii=False, indent=2))
    print(f"Saved outputs to: {args.output_dir}")


if __name__ == "__main__":
    # Avoid OpenMP duplicate runtime issues in some local Python environments.
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    main()
