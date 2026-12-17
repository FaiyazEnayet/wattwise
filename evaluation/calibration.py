"""Prequential calibration evaluation (P8).

Canonical implementation lives in ``wattwise.calibration`` so the
installed package and the repository evaluation surface cannot drift
apart; this module re-exports the calibration names.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wattwise.calibration import (  # noqa: E402,F401
    CALIBRATION_METHODS,
    evaluate_calibration,
    interval_score,
)
