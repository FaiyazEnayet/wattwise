"""Origin, embargo and outer-window primitives for the forecast benchmark.

Canonical implementations live in ``wattwise.forecast_experiments`` so the
installed package and the repository evaluation surface cannot drift apart;
this module re-exports the origin-side names.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wattwise.forecast_experiments import (  # noqa: E402,F401
    FeatureSpec,
    TemporalIntegrityError,
    admissible_rows,
    assert_target_end_embargo,
    benchmark_origins,
    build_feature_row,
    calibration_origins,
    daily_feature_specs,
    direct_training_origins,
    issue_time_dataset,
    outer_window_origins,
    quarter_hour_issue_time_dataset,
    rolling_origins,
    run_rolling_outer_windows,
)
