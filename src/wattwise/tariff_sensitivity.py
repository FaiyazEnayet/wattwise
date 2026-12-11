"""Tariff sensitivity (P5): how robust is a rate recommendation?

Rate 195 beats the Rate 194 control by $12.71 a year under the one
standardized supply assumption ($0.139822/kWh), but a single-point
advantage cannot be treated as a stable recommendation. This module
asks, on the interval-level tariff replay (not the monthly aggregates
of `tariff_sweep`):

- the supply-rate scenario grid: the annual differential at every
  documented supply value;
- the break-even crossing: the exact supply rate where an alternative
  ties the control, and whether that crossing falls inside the
  documented range;
- leave-one-month-out regret: the annual differential with each
  calendar month removed, and whether the conclusion survives every
  removal;
- the monthly negative-regret count: in how many months the
  alternative costs less than the control (a negative monthly
  differential), and in how many it costs more;
- optional bounds for the documented billing-day proration
  uncertainty on the Rate 180 summer tier: the tier resets monthly
  in the standardized scenario, while actual billing cycles run
  28-34 days, so the bound replays Rate 180 with the tier resetting
  at each documented billing-period start instead.

Only documented supply values are used: the realized monthly blended
supply rates from the billed periods plus the two published scalars
(see `tariff_sweep.documented_supply_grid`). No adjustment rate is
invented. Every conclusion carries its axis, its source and its
threshold. Alternative rates are labelled eligibility-dependent, and
no figure is presented as a promised saving or as an actual
household bill: this is a standardized counterfactual replay, not a
reconstruction of historical alternative bills.
"""

from __future__ import annotations

import math
import os

import pandas as pd

from .decision_analysis import (DEFAULT_SUPPLY, RATE_SOURCE,
                                TARIFF_SCHEDULES, tariff_replay)
from .tariff_sweep import documented_supply_grid

CONTROL_PLAN = "194"
ALTERNATIVE_PLANS = ("180", "195")
PLANS = ("180", "194", "195")

# Schedule 2026.1, in force from 2026-01-01: the source date carried
# on every sensitivity conclusion.
SOURCE_DATE = "2026-01-01"
TARIFF_VERSION = TARIFF_SCHEDULES[0].version

CAVEATS = (
    "Standardized 2026 delivery schedule replay (schedule 2026.1, "
    "effective 2026-01-01); energy subtotal only.",
    "Taxes, adjustments, and billing-cycle tier proration are excluded; "
    "enrollment eligibility for Rate 180 and Rate 195 applies.",
    "Alternative rates are eligibility-dependent.",
    "Differentials are conditional on the supply assumption shown; no "
    "figure here is a promised saving.",
    "Not historical alternative bills: this is a standardized "
    "counterfactual replay, not a reconstruction of actual household "
    "bills.",
)

_DEMO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "..", "..", "demo")


def _validate_plan(plan: str) -> None:
    if plan not in PLANS:
        raise ValueError(f"Unknown plan {plan!r}; expected one of "
                         "180, 194, 195")


def _validate_supply(supply: float) -> None:
    if not math.isfinite(supply) or supply < 0:
        raise ValueError("Supply rate must be finite and nonnegative")


def _validate_alternative(plan: str) -> None:
    _validate_plan(plan)
    if plan == CONTROL_PLAN:
        raise ValueError("the control plan cannot be an alternative")


def documented_billing_periods(path=None) -> list:
    """Documented billing periods as (start, end) timestamps.

    From demo/pseg_bills.csv, the declared billing history: periods
    run 28-34 days, which is the documented billing-day spread the
    Rate 180 proration bound is built on.
    """
    if path is None:
        path = os.path.join(_DEMO_DIR, "pseg_bills.csv")
    history = pd.read_csv(path, parse_dates=["period_start", "period_end"])
    periods = sorted(
        (pd.Timestamp(row.period_start), pd.Timestamp(row.period_end))
        for row in history.itertuples())
    if not periods or any(start >= end for start, end in periods):
        raise ValueError("documented billing periods must be non-empty")
    return periods


def _monthly_costs(iv, plan, supply):
    """Monthly energy cost ($/kWh replay, resampled to calendar months)."""
    costs, _ = tariff_replay(iv, plan, supply, allow_unresolved_dst=True)
    return costs.resample("MS").sum()


def _annual_differential(iv, plan, supply, control=CONTROL_PLAN):
    """Annual cost of an alternative plan minus the Rate 194 control.

    The service charge is identical for every plan, so it cancels out
    of the differential.
    """
    _validate_alternative(plan)
    _validate_supply(supply)
    alt, _ = tariff_replay(iv, plan, supply, allow_unresolved_dst=True)
    base, _ = tariff_replay(iv, control, supply,
                             allow_unresolved_dst=True)
    return float(alt.sum() - base.sum())


def sensitivity_grid(iv, plans=ALTERNATIVE_PLANS, supply_grid=None,
                     base_supply=DEFAULT_SUPPLY,
                     control=CONTROL_PLAN) -> dict:
    """Annual and monthly differentials at every documented supply value.

    ``supply_grid`` defaults to the documented supply grid (realized
    monthly blended supply rates plus the two published scalars).
    Each monthly differential is alternative minus control; a negative
    monthly differential is a month of negative regret, i.e. a month
    the alternative costs less than the control.
    """
    for plan in plans:
        _validate_alternative(plan)
    _validate_supply(base_supply)
    grid = sorted(supply_grid if supply_grid is not None
                  else documented_supply_grid())
    if not grid or any((not math.isfinite(v)) or v <= 0 for v in grid):
        raise ValueError("supply grid must be positive and finite")

    plan_results = {}
    for plan in plans:
        by_supply = []
        for supply in grid:
            alt_monthly = _monthly_costs(iv, plan, supply)
            control_monthly = _monthly_costs(iv, control, supply)
            monthly = []
            for month in alt_monthly.index:
                differential = float(alt_monthly[month]
                                     - control_monthly[month])
                monthly.append({
                    "month": month.strftime("%Y-%m"),
                    "control_usd": float(control_monthly[month]),
                    "alternative_usd": float(alt_monthly[month]),
                    "differential_usd": differential,
                    "regret_usd": max(differential, 0.0),
                })
            by_supply.append({
                "supply_usd_per_kwh": supply,
                "annual_control_usd": float(control_monthly.sum()),
                "annual_alternative_usd": float(alt_monthly.sum()),
                "annual_differential_usd": float(
                    alt_monthly.sum() - control_monthly.sum()),
                "annual_regret_usd": sum(r["regret_usd"]
                                         for r in monthly),
                "months_alternative_wins": sum(
                    1 for r in monthly if r["differential_usd"] < 0),
                "months_alternative_loses": sum(
                    1 for r in monthly if r["differential_usd"] > 0),
                "monthly": monthly,
            })
        plan_results[plan] = {"by_supply": by_supply}
    return {
        "control": control,
        "base_supply_usd_per_kwh": base_supply,
        "supply_grid_usd_per_kwh": grid,
        "tariff_version": TARIFF_VERSION,
        "source": RATE_SOURCE,
        "source_date": SOURCE_DATE,
        "caveats": list(CAVEATS),
        "plans": plan_results,
    }


def break_even_crossing(iv, plan, supply_grid=None,
                        control=CONTROL_PLAN) -> dict:
    """Exact supply rate where an alternative ties the control.

    The annual differential is affine in the supply rate (every price
    is delivery plus a supply multiplier times the supply rate), so
    the crossing is the exact linear solve from the replay at supply
    0 and supply 1. Returns None for the break-even when the two
    plans are parallel (no crossing). The crossing direction names
    which side of the break-even the alternative wins on. Every
    conclusion carries its axis, source and threshold: the axis is
    the supply rate, the source is the published tariff, and the
    threshold is the break-even supply itself.
    """
    _validate_alternative(plan)
    grid = sorted(supply_grid if supply_grid is not None
                  else documented_supply_grid())
    at_zero = _annual_differential(iv, plan, 0.0, control)
    slope = _annual_differential(iv, plan, 1.0, control) - at_zero
    if slope == 0:
        return {
            "break_even_supply_usd_per_kwh": None,
            "break_even_in_documented_range": False,
            "crossing_direction": None,
            "axis": "supply_usd_per_kwh",
            "source": RATE_SOURCE,
            "source_date": SOURCE_DATE,
            "tariff_version": TARIFF_VERSION,
            "threshold": None,
        }
    break_even = -at_zero / slope
    direction = ("alternative_wins_above" if slope < 0
                 else "alternative_wins_below")
    return {
        "break_even_supply_usd_per_kwh": break_even,
        "break_even_in_documented_range": (
            grid[0] <= break_even <= grid[-1]),
        "crossing_direction": direction,
        "axis": "supply_usd_per_kwh",
        "source": RATE_SOURCE,
        "source_date": SOURCE_DATE,
        "tariff_version": TARIFF_VERSION,
        "threshold": break_even,
    }


def leave_one_month_out(iv, plan, supply=DEFAULT_SUPPLY,
                        control=CONTROL_PLAN) -> dict:
    """Annual differential with each calendar month removed in turn.

    The conclusion is stable when every leave-one-month-out
    differential keeps the sign of the full-year differential: no
    single month decides the recommendation. The axis is the excluded
    month and the threshold is a zero differential.
    """
    _validate_alternative(plan)
    _validate_supply(supply)
    full = _annual_differential(iv, plan, supply, control)
    months = sorted(set(iv.index.to_period("M")))
    if not months:
        raise ValueError("leave-one-month-out needs at least one month")
    rows = []
    for month in months:
        kept = iv[iv.index.to_period("M") != month]
        rows.append({
            "excluded_month": str(month),
            "differential_excluding_month_usd": _annual_differential(
                kept, plan, supply, control),
        })
    diffs = [r["differential_excluding_month_usd"] for r in rows]
    return {
        "full_differential_usd": full,
        "months": rows,
        "min_differential_usd": min(diffs),
        "max_differential_usd": max(diffs),
        "conclusion_stable": all((d > 0) == (full > 0) for d in diffs),
        "axis": "excluded_month",
        "source": RATE_SOURCE,
        "source_date": SOURCE_DATE,
        "tariff_version": TARIFF_VERSION,
        "threshold": 0.0,
    }


def monthly_negative_regret_count(iv, plan, supply=DEFAULT_SUPPLY,
                                  control=CONTROL_PLAN) -> dict:
    """How many months the alternative beats (or loses to) the control.

    A month of negative regret is a month whose differential
    (alternative minus control) is negative: the alternative costs
    less that month. The count is reported alongside the losing
    months so a small annual advantage is not mistaken for a win in
    every month.
    """
    _validate_alternative(plan)
    _validate_supply(supply)
    alt_monthly = _monthly_costs(iv, plan, supply)
    control_monthly = _monthly_costs(iv, control, supply)
    diffs = alt_monthly - control_monthly
    return {
        "months": len(diffs),
        "months_alternative_wins": int((diffs < 0).sum()),
        "months_alternative_loses": int((diffs > 0).sum()),
        "months_tied": int((diffs == 0).sum()),
        "worst_month_usd": float(diffs.max()),
        "best_month_usd": float(diffs.min()),
        "axis": "month",
        "source": RATE_SOURCE,
        "source_date": SOURCE_DATE,
        "tariff_version": TARIFF_VERSION,
        "threshold": 0.0,
    }


def proration_bounds(iv, plan, supply=DEFAULT_SUPPLY,
                     billing_periods=None) -> dict:
    """Bounds for the documented billing-day proration uncertainty.

    The standardized scenario resets the Rate 180 summer tier each
    calendar month; actual billing cycles run 28-34 days, so the tier
    may in practice reset on billing-period boundaries instead. The
    bound replays the plan with the tier resetting at each documented
    billing-period start and reports the spread against the
    calendar-month reset. Rate 194 and Rate 195 have no tier, so
    proration cannot move them and the spread is zero.
    """
    _validate_plan(plan)
    _validate_supply(supply)
    calendar, _ = tariff_replay(iv, plan, supply,
                                allow_unresolved_dst=True)
    calendar_usd = float(calendar.sum())
    if plan != "180":
        return {
            "calendar_month_reset_usd": calendar_usd,
            "billing_period_reset_usd": calendar_usd,
            "lower_usd": calendar_usd,
            "upper_usd": calendar_usd,
            "spread_usd": 0.0,
            "billing_periods_used": 0,
            "axis": "tier_reset_convention",
            "source": RATE_SOURCE,
            "source_date": SOURCE_DATE,
            "tariff_version": TARIFF_VERSION,
            "threshold": None,
        }
    periods = (billing_periods if billing_periods is not None
               else documented_billing_periods())
    clipped = [(max(start, iv.index.min()),
                min(end, iv.index.max() + pd.Timedelta(minutes=15)))
               for start, end in periods
               if end > iv.index.min()
               and start < iv.index.max() + pd.Timedelta(minutes=15)]
    billed, _ = tariff_replay(iv, plan, supply,
                              allow_unresolved_dst=True,
                              tier_periods=clipped)
    billed_usd = float(billed.sum())
    return {
        "calendar_month_reset_usd": calendar_usd,
        "billing_period_reset_usd": billed_usd,
        "lower_usd": min(calendar_usd, billed_usd),
        "upper_usd": max(calendar_usd, billed_usd),
        "spread_usd": abs(billed_usd - calendar_usd),
        "billing_periods_used": len(clipped),
        "axis": "tier_reset_convention",
        "source": RATE_SOURCE,
        "source_date": SOURCE_DATE,
        "tariff_version": TARIFF_VERSION,
        "threshold": None,
    }


def analyze_tariff_sensitivity(iv, plans=ALTERNATIVE_PLANS,
                               supply_grid=None,
                               base_supply=DEFAULT_SUPPLY,
                               control=CONTROL_PLAN) -> dict:
    """Full sensitivity analysis for the alternative plans.

    Combines the supply-rate scenario grid, the exact break-even
    crossing, the leave-one-month-out regret, the monthly
    negative-regret count and the billing-day proration bounds, with
    every conclusion carrying its axis, source and threshold, and
    every alternative labelled eligibility-dependent.
    """
    grid_result = sensitivity_grid(iv, plans=plans,
                                   supply_grid=supply_grid,
                                   base_supply=base_supply, control=control)
    plan_results = {}
    for plan in plans:
        base_row = next(
            r for r in grid_result["plans"][plan]["by_supply"]
            if r["supply_usd_per_kwh"] == base_supply)
        plan_results[plan] = {
            "label": "eligibility-dependent",
            "by_supply": grid_result["plans"][plan]["by_supply"],
            "annual_differential_at_base_supply_usd":
                base_row["annual_differential_usd"],
            "break_even": break_even_crossing(
                iv, plan, supply_grid=grid_result["supply_grid_usd_per_kwh"],
                control=control),
            "leave_one_month_out": leave_one_month_out(
                iv, plan, supply=base_supply, control=control),
            "negative_regret": monthly_negative_regret_count(
                iv, plan, supply=base_supply, control=control),
            "proration_bounds": proration_bounds(
                iv, plan, supply=base_supply),
        }
    return {
        "control": control,
        "base_supply_usd_per_kwh": base_supply,
        "supply_grid_usd_per_kwh": grid_result["supply_grid_usd_per_kwh"],
        "tariff_version": TARIFF_VERSION,
        "source": RATE_SOURCE,
        "source_date": SOURCE_DATE,
        "caveats": list(CAVEATS),
        "plans": plan_results,
    }
