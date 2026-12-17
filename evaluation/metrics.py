"""Benchmark metrics (P2 part 1), re-exported from the canonical module."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wattwise.forecast_experiments import (  # noqa: E402,F401
    bias,
    mae,
    paired_block_bootstrap,
    pinball_loss,
    rmse,
)
