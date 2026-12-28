"""wattwise: home energy analytics for a Long Island house on PSEG.

Bill forecasting, time-of-use vs flat rate comparison, a
linear-programming load-shifting optimizer, appliance disaggregation,
anomaly detection, weather correlation, and what-if scenarios
(solar, EV, heat pump) — all against real PSEG Long Island
residential rate structures.
"""

from .rates import Rate180, Rate194, is_peak_hour, is_summer
from .greenbutton import read_greenbutton_xml
from .profile import make_demo_profile, make_demo_weather
from .measured import (load_billing_history, load_appliance_estimates,
                       load_monthly, load_hourly_oct17, make_measured_profile,
                       history_summary)
from .appliances import APPLIANCES, FLEXIBLE_NAMES
from .disagg import clock_hour_vector, disaggregate, learn_shapes
from .forecast import BillForecaster, forecast_month_bill
from .anomalies import daily_anomalies, explain_anomaly, typical_weekday_profile
from .weather import temperature_sensitivity, degree_days
from .optimize import (SchedulerInfeasibleError, optimize_consecutive_cycles,
                       optimize_load_shift, optimize_month)
from .scheduler import (BoundOnlyEstimate, EndToEndEvaluation,
                        HouseholdLimits, InfeasibleScheduleError,
                        PriceScenario, ScheduleCertificate, ScheduleResult,
                        SchedulingProblem, TaskSpec,
                        aggregate_shift_bound, brute_force_objective,
                        capture_baseline, evaluate_end_to_end,
                        price_sensitivity_scenarios, recommend_action,
                        schedule_payload, solve_schedule, verify_schedule)
from .tariff_engine import (TariffPolicy, TariffPolicyMismatchError,
                            assert_same_policy, flat_policy,
                            rate194_policy)
from .tariff_sweep import (documented_supply_grid,
                       monthly_energy_cost,
                       sweep_tariff_assumptions)
from .whatif import solar_scenario, ev_scenario, heat_pump_scenario
from .analyze import (monthly_bill, compare_plans, peak_share,
                      appliance_breakdown, savings_waterfall)
from .insights import (forecast_next_bill, peak_drift, what_if,
                       seasonal_outlook, cost_drivers, detect_anomalies)
from .household import (FlatTariff, TimeOfUseTariff, HouseholdDataset,
                        SchemaError, build_household_report,
                        load_household_bills, load_household_intervals, load_tariff_config,
                        rate194_tariff, summarize_household, tariff_from_spec,
                        interval_coverage)
from .bill_explainer import (BillExplanation, explain_bill_change,
                             load_daily_temperatures)
from .tariff_choice import TariffChoice, compare_tariffs
from .provenance import (Provenance, ProvenanceError, attach_provenance,
                         audit_corpus, canonical_import_violations,
                         classify_entrypoint, classify_path, mark_current,
                         numeric_fingerprint, provenance_block,
                         require_current, require_household_claim_source,
                         validate_provenance)
from . import legacy

__all__ = [
    "Rate180", "Rate194", "is_peak_hour", "is_summer",
    "read_greenbutton_xml",
    "make_demo_profile", "make_demo_weather",
    "load_billing_history", "load_appliance_estimates", "load_monthly",
    "load_hourly_oct17", "make_measured_profile", "history_summary",
    "APPLIANCES", "FLEXIBLE_NAMES",
    "clock_hour_vector", "disaggregate", "learn_shapes",
    "BillForecaster", "forecast_month_bill",
    "daily_anomalies", "explain_anomaly", "typical_weekday_profile",
    "temperature_sensitivity", "degree_days",
    "SchedulerInfeasibleError", "optimize_consecutive_cycles",
    "optimize_load_shift", "optimize_month",
    "solar_scenario", "ev_scenario", "heat_pump_scenario",
    "monthly_bill", "compare_plans", "peak_share",
    "BoundOnlyEstimate", "EndToEndEvaluation", "HouseholdLimits",
    "InfeasibleScheduleError", "PriceScenario", "ScheduleCertificate",
    "ScheduleResult", "SchedulingProblem", "TaskSpec",
    "aggregate_shift_bound", "brute_force_objective",
    "capture_baseline", "evaluate_end_to_end",
    "price_sensitivity_scenarios", "recommend_action",
    "schedule_payload", "solve_schedule", "verify_schedule",
    "TariffPolicy", "TariffPolicyMismatchError", "assert_same_policy",
    "flat_policy", "rate194_policy",
    "documented_supply_grid", "monthly_energy_cost",
    "sweep_tariff_assumptions",
    "appliance_breakdown", "savings_waterfall",
    "forecast_next_bill", "peak_drift", "what_if",
    "seasonal_outlook", "cost_drivers", "detect_anomalies",
    "FlatTariff", "TimeOfUseTariff", "HouseholdDataset", "SchemaError",
    "build_household_report", "load_household_bills",
    "load_household_intervals", "load_tariff_config", "rate194_tariff", "summarize_household",
    "tariff_from_spec", "interval_coverage",
    "Provenance", "ProvenanceError", "attach_provenance", "audit_corpus",
    "canonical_import_violations", "classify_entrypoint", "classify_path",
    "mark_current", "numeric_fingerprint", "provenance_block",
    "require_current", "require_household_claim_source",
    "validate_provenance", "legacy",
    "BillExplanation", "explain_bill_change", "load_daily_temperatures",
    "TariffChoice", "compare_tariffs",
]

__version__ = "1.3.0"
