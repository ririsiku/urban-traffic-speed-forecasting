"""Default configuration for the traffic speed forecasting project."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "data_sudo_final.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"

FEATURE_COLS = [
    "is_holiday",
    *[f"time_{i}" for i in range(24)],
]

# Ranges are half-open: [start, end).
DEFAULT_TRAIN_RANGES = [
    ("2018-07-01", "2018-10-01"),
    ("2019-08-01", "2019-10-01"),
]
DEFAULT_TEST_RANGE = ("2021-07-01", "2021-10-01")

PREDICT_STEP = 1
RANDOM_SEED = 42
