"""Stage 3 P5: robust rate regret and threshold sensitivity.

Rate 195 beats Rate 194 by $12.71 a year under the one standardized
supply assumption, but that single-point advantage cannot be treated
as a stable recommendation. The sensitivity layer reports the
supply-rate scenario grid, the exact break-even crossing, the
leave-one-month-out regret and the monthly negative-regret count,
all from the interval-level tariff replay, with every conclusion
carrying its axis, its source and its threshold.

Known-answer pins:
- With equal supply assumptions the Rate 195 / Rate 194 annual
  differential reconciles exactly to -$12.712874466587891 (Rate 195
  cheaper by $12.712874466587891) on the Oct 2025 to Sep 2026 replay.
- The break-even supply found by the module matches an independent
  bisection over tariff_replay.
- Leave-one-month-out differentials and the monthly negative-regret
  count match an independent monthly resample of tariff_replay.
- The billing-day proration bound for Rate 180 brackets the
  calendar-month tier reset between the billing-period reset and
  itself, with a non-negative spread.
"""

from pathlib import Path

import pandas as pd
import pytest

from wattwise.decision_analysis import (DEFAULT_SUPPLY, read_intervals,
                                        tariff_replay)
from wattwise.tariff_sensitivity import (
    analyze_tariff_sensitivity,
    break_even_crossing,
    documented_billing_periods,
    leave_one_month_out,
    monthly_negative_regret_count,
    proration_bounds,
    sensitivity_grid,
)
from wattwise.tariff_sweep import documented_supply_grid

ROOT = Path(__file__).resolve().parents[1]
REPLAY_START = pd.Timestamp("2025-10-01")
REPLAY_END = pd.Timestamp("2026-10-01")
BASE_SUPPLY = DEFAULT_SUPPLY
# Exact frozen-report differential, Rate 195 minus Rate 194 energy cost
# on the Oct 2025 to Sep 2026 replay at the base supply.
EXPECTED_DIFFERENTIAL_195 = -12.712874466587891


@pytest.fixture(scope="module")
def replay():
    iv = read_intervals(ROOT / "demo" / "pseg_interval_15min.csv")
    return iv[(iv.index >= REPLAY_START) & (iv.index < REPLAY_END)]


def _monthly_costs(iv, plan, supply):
    costs, _ = tariff_replay(iv, plan, supply, allow_unresolved_dst=True)
    return costs.resample("MS").sum()


def _annual_differential(iv, plan, supply):
    alt, _ = tariff_replay(iv, plan, supply, allow_unresolved_dst=True)
    control, _ = tariff_replay(iv, "194", supply, allow_unresolved_dst=True)
    return float(alt.sum() - control.sum())


def test_stage3_wattwise_5_equal_supply_differential_is_exact(replay):
    result = sensitivity_grid(replay, supply_grid=[BASE_SUPPLY])
    row = result["plans"]["195"]["by_supply"][0]
    assert row["annual_differential_usd"] == pytest.approx(
        EXPECTED_DIFFERENTIAL_195, abs=1e-9)
    assert abs(row["annual_differential_usd"]) == pytest.approx(
        12.712874466587891, abs=1e-9)
    # Independent oracle: direct tariff_replay, no sensitivity code.
    assert _annual_differential(replay, "195", BASE_SUPPLY) == pytest.approx(
        EXPECTED_DIFFERENTIAL_195, abs=1e-9)


def test_stage3_wattwise_5_grid_spans_documented_supply_values(replay):
    grid = documented_supply_grid()
    result = sensitivity_grid(replay, supply_grid=grid)
    assert result["supply_grid_usd_per_kwh"] == grid
    assert result["base_supply_usd_per_kwh"] == BASE_SUPPLY
    for plan in ("180", "195"):
        rows = result["plans"][plan]["by_supply"]
        assert [r["supply_usd_per_kwh"] for r in rows] == grid
        for row in rows:
            assert row["annual_differential_usd"] == pytest.approx(
                _annual_differential(replay, plan,
                                     row["supply_usd_per_kwh"]), abs=1e-6)


def test_stage3_wattwise_5_break_even_matches_bisection(replay):
    for plan in ("180", "195"):
        found = break_even_crossing(replay, plan)
        assert found["axis"] == "supply_usd_per_kwh"
        assert found["source"] == "https://www.psegliny.com/aboutpseglongisland/ratesandtariffs/-/media/A0FDA80A6FE44A45973922422E86BD9E.ashx"
        assert found["threshold"] is not None
        assert found["tariff_version"] == "2026.1"
        if found["break_even_supply_usd_per_kwh"] is None:
            continue
        be = found["break_even_supply_usd_per_kwh"]
        if not 0.0 <= be <= 1.0:
            # No crossing inside [0, 1]: the differential keeps one
            # sign there, so bisection has nothing to bracket.
            assert _annual_differential(replay, plan, 0.0) * _annual_differential(
                replay, plan, 1.0) > 0
            continue
        # Independent bisection over tariff_replay.
        lo, hi = 0.0, 1.0
        assert _annual_differential(replay, plan, lo) * _annual_differential(
            replay, plan, hi) < 0
        for _ in range(60):
            mid = (lo + hi) / 2
            if _annual_differential(replay, plan, lo) * _annual_differential(
                    replay, plan, mid) <= 0:
                hi = mid
            else:
                lo = mid
        assert found["break_even_supply_usd_per_kwh"] == pytest.approx(
            (lo + hi) / 2, abs=1e-6)
        grid = documented_supply_grid()
        assert found["break_even_in_documented_range"] == (
            grid[0] <= found["break_even_supply_usd_per_kwh"] <= grid[-1])


def test_stage3_wattwise_5_leave_one_month_out_matches_oracle(replay):
    result = leave_one_month_out(replay, "195", supply=BASE_SUPPLY)
    assert len(result["months"]) == 12
    for row in result["months"]:
        excluded = pd.Timestamp(row["excluded_month"])
        kept = replay[(replay.index.to_period("M").to_timestamp()
                       != excluded)]
        assert row["differential_excluding_month_usd"] == pytest.approx(
            _annual_differential(kept, "195", BASE_SUPPLY), abs=1e-6)
    diffs = [r["differential_excluding_month_usd"]
             for r in result["months"]]
    assert result["min_differential_usd"] == pytest.approx(min(diffs))
    assert result["max_differential_usd"] == pytest.approx(max(diffs))
    full = result["full_differential_usd"]
    assert full == pytest.approx(
        _annual_differential(replay, "195", BASE_SUPPLY), abs=1e-6)
    assert result["conclusion_stable"] == all(
        (d > 0) == (full > 0) for d in diffs)
    assert result["axis"] == "excluded_month"
    assert result["threshold"] == 0.0


def test_stage3_wattwise_5_monthly_negative_regret_count(replay):
    for plan in ("180", "195"):
        monthly_alt = _monthly_costs(replay, plan, BASE_SUPPLY)
        monthly_control = _monthly_costs(replay, "194", BASE_SUPPLY)
        diffs = monthly_alt - monthly_control
        expected_negative = int((diffs < 0).sum())
        expected_losing = int((diffs > 0).sum())
        count = monthly_negative_regret_count(replay, plan,
                                              supply=BASE_SUPPLY)
        assert count["months_alternative_wins"] == expected_negative
        assert count["months_alternative_loses"] == expected_losing
        assert (count["months_alternative_wins"]
                + count["months_alternative_loses"]
                + int((diffs == 0).sum()) == 12)
        assert count["axis"] == "month"
        assert count["source_date"] == "2026-01-01"


def test_stage3_wattwise_5_proration_bounds_bracket_calendar_reset(replay):
    periods = documented_billing_periods()
    assert periods, "documented billing periods are required for the bound"
    assert min(p[1] - p[0] for p in periods).days == 28
    assert max(p[1] - p[0] for p in periods).days == 34
    bounds = proration_bounds(replay, plan="180")
    calendar, _ = tariff_replay(replay, "180", BASE_SUPPLY,
                                allow_unresolved_dst=True)
    assert bounds["calendar_month_reset_usd"] == pytest.approx(
        float(calendar.sum()), abs=1e-6)
    assert bounds["billing_period_reset_usd"] >= 0
    assert bounds["spread_usd"] == pytest.approx(
        abs(bounds["billing_period_reset_usd"]
            - bounds["calendar_month_reset_usd"]), abs=1e-9)
    assert bounds["spread_usd"] >= 0
    low = min(bounds["calendar_month_reset_usd"],
              bounds["billing_period_reset_usd"])
    high = max(bounds["calendar_month_reset_usd"],
               bounds["billing_period_reset_usd"])
    assert bounds["lower_usd"] == pytest.approx(low)
    assert bounds["upper_usd"] == pytest.approx(high)
    # No tier in 194/195, so proration cannot move them.
    for plan in ("194", "195"):
        assert proration_bounds(replay, plan=plan)["spread_usd"] == 0.0


def test_stage3_wattwise_5_analysis_labels_eligibility_and_source(replay):
    result = analyze_tariff_sensitivity(replay)
    assert result["tariff_version"] == "2026.1"
    assert result["source_date"] == "2026-01-01"
    assert "eligibility" in " ".join(result["caveats"]).lower()
    assert result["control"] == "194"
    assert result["base_supply_usd_per_kwh"] == BASE_SUPPLY
    for plan in ("180", "195"):
        entry = result["plans"][plan]
        assert entry["label"] == "eligibility-dependent"
        assert entry["break_even"]["axis"] == "supply_usd_per_kwh"
        assert entry["break_even"]["source"].startswith("https://")
        assert entry["break_even"]["threshold"] is not None
        assert entry["leave_one_month_out"]["axis"] == "excluded_month"
        assert entry["negative_regret"]["axis"] == "month"
    # No figure is presented as an actual household bill.
    caveats = " ".join(result["caveats"]).lower()
    assert "actual-bill" not in caveats
    assert "not historical alternative bills" in caveats
