"""Frozen candidate registry for the horizon-aware benchmark (P2).

The registry itself lives in ``wattwise.forecast_experiments`` beside the
harness that runs it, so the preregistration, the manifest and the code
cannot drift apart. This module is the experiment-facing surface: the
candidate set, the frozen baseline and the preregistration record.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wattwise.forecast_experiments import (  # noqa: E402,F401
    BASELINE_CANDIDATE,
    CANDIDATES,
    ENSEMBLE_MEMBERS,
    ENSEMBLE_WEIGHTS,
    evaluate_promotion,
    experiment_manifest,
    fresh_data_requirement,
    predict_candidate,
    preregistration,
    preregistration_digest,
    run_rolling_outer_windows,
)
