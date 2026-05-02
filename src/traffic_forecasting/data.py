"""Data loading and sequence utilities."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


def read_csv_robust(path: str | Path) -> pd.DataFrame:
    """Read CSV files while trying common Japanese/Korean encodings."""
    path = Path(path)
    for encoding in ("utf-8-sig", "utf-8", "cp932", "euc-kr"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("unknown", b"", 0, 1, f"CSV encoding not supported: {path}")


def normalize_hyphen(text: str) -> str:
    """Normalize multiple Unicode hyphen variants to ASCII hyphen."""
    return (
        str(text)
        .replace("‐", "-")  # U+2010
        .replace("‑", "-")  # U+2011
        .replace("–", "-")  # U+2013
        .replace("—", "-")  # U+2014
        .replace("−", "-")  # U+2212
    )


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names and remove duplicated columns."""
    df = df.copy()
    df.columns = [normalize_hyphen(c) for c in df.columns]
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()].copy()
    return df


def infer_traffic_columns(df: pd.DataFrame) -> list[str]:
    """Infer road-segment traffic speed/volume columns.

    The original research dataset used columns such as ``00-01-01_V``.
    This function keeps the public code reusable without hard-coding all nodes.
    """
    cols = [c for c in df.columns if str(c).endswith("_V")]
    if not cols:
        raise ValueError("No traffic columns ending with '_V' were found.")
    return cols


def prepare_datetime(df: pd.DataFrame) -> pd.DataFrame:
    """Parse, sort and deduplicate a DataFrame by the datetime column."""
    if "datetime" not in df.columns:
        raise ValueError("Missing required column: datetime")

    df = df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    df = df.dropna(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)

    # Aggregate duplicate timestamps by numeric mean.
    if df["datetime"].duplicated().any():
        value_cols = [c for c in df.columns if c != "datetime"]
        for col in value_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = (
            df.groupby("datetime", as_index=False)[value_cols]
            .mean(numeric_only=True)
            .sort_values("datetime")
            .reset_index(drop=True)
        )
    return df


def range_mask(datetime_series: pd.Series, ranges: Iterable[tuple[str, str]]) -> pd.Series:
    """Build a boolean mask for half-open date ranges."""
    mask = pd.Series(False, index=datetime_series.index)
    for start, end in ranges:
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)
        mask |= (datetime_series >= start_ts) & (datetime_series < end_ts)
    return mask


def coerce_numeric_and_fill(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Convert columns to numeric and fill missing values in a time-series-safe way."""
    df = df.copy()
    for col in columns:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[list(columns)] = df[list(columns)].ffill().bfill().fillna(0.0)
    return df


def make_stgnn_sequences(
    traffic_nodes: np.ndarray,
    exog_features: np.ndarray,
    window: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create ST-GNN sequences.

    Returns
    -------
    X_traffic: (samples, nodes, 1, window)
    X_exog:    (samples, exogenous_features, window)
    y:         (samples, nodes)
    """
    traffic_nodes = np.asarray(traffic_nodes, dtype=np.float32)
    exog_features = np.asarray(exog_features, dtype=np.float32)
    total_steps, num_nodes = traffic_nodes.shape
    _, exog_dim = exog_features.shape
    end = total_steps - window - horizon + 1
    if end <= 0:
        return (
            np.empty((0, num_nodes, 1, window), dtype=np.float32),
            np.empty((0, exog_dim, window), dtype=np.float32),
            np.empty((0, num_nodes), dtype=np.float32),
        )

    X_traffic = np.zeros((end, num_nodes, 1, window), dtype=np.float32)
    X_exog = np.zeros((end, exog_dim, window), dtype=np.float32)
    y = np.zeros((end, num_nodes), dtype=np.float32)

    for i in range(end):
        X_traffic[i, :, 0, :] = traffic_nodes[i : i + window].T
        X_exog[i, :, :] = exog_features[i : i + window].T
        y[i, :] = traffic_nodes[i + window + horizon - 1, :]
    return X_traffic, X_exog, y


def make_lstm_sequences(
    features: np.ndarray,
    target: np.ndarray,
    window: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Create standard many-to-one LSTM sequences."""
    features = np.asarray(features, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    end = len(features) - window - horizon + 1
    if end <= 0:
        return (
            np.empty((0, window, features.shape[1]), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )
    X = np.zeros((end, window, features.shape[1]), dtype=np.float32)
    y = np.zeros((end,), dtype=np.float32)
    for i in range(end):
        X[i, :, :] = features[i : i + window]
        y[i] = target[i + window + horizon - 1]
    return X, y
