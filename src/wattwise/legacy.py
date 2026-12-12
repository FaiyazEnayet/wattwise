"""Archival namespace for the legacy and modeled paths.

The seeded demo generator, the measured-anchor profile with its
modeled appliance split, the what-if scenarios, the optimizer, the
bill forecast, and the insights report all predate the validated
current report. They are retained as research history and keep
working, collected here under one explicit archival namespace so
their status is visible at the import site.

Migration notice: existing imports such as
``from wattwise import make_demo_profile`` keep working unchanged;
nothing was moved or renamed. New code should import these
entrypoints from ``wattwise.legacy`` so the quarantine is explicit,
and should use ``wattwise.decision_analysis.build_report`` or
``wattwise.household.build_household_report`` for observed
household results. Every output of these entrypoints carries
scenario or demo provenance (see ``wattwise.provenance``) and must
not be used as a source for household claims.
"""

from .forecast import BillForecaster, forecast_month_bill
from .insights import (cost_drivers, detect_anomalies, forecast_next_bill,
                       peak_drift, report, seasonal_outlook, what_if)
from .measured import make_measured_profile
from .optimize import (optimize_consecutive_cycles, optimize_load_shift,
                       optimize_month)
from .profile import make_demo_profile, make_demo_weather
from .whatif import ev_scenario, heat_pump_scenario, solar_scenario

__all__ = [
    "BillForecaster", "forecast_month_bill",
    "cost_drivers", "detect_anomalies", "forecast_next_bill",
    "peak_drift", "report", "seasonal_outlook", "what_if",
    "make_measured_profile",
    "optimize_consecutive_cycles", "optimize_load_shift",
    "optimize_month",
    "make_demo_profile", "make_demo_weather",
    "ev_scenario", "heat_pump_scenario", "solar_scenario",
]
