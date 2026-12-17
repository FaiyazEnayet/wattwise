"""Stage 3 WW5: robust bill-aware model-predictive scheduling.

Independent fixture: bills and violations are recomputed here from the
returned schedules, not taken from the module's own accounting. The
known-answer case is a four-slot peak-charge problem where the spike
slot is uncertain: spreading evenly (the deterministic plan) sets a
higher realized peak than pre-positioning energy before the uncertain
slots (the scenario plan), and the exact bills are computable by hand.
"""

import numpy as np
import pytest

from wattwise.optimize import (
    MPCAppliance,
    MPCProblem,
    cvar,
    run_mpc_benchmark,
    seeded_mpc_demo,
)


def _independent_bill(problem, schedule, actual_inflexible):
    flex = sum(np.asarray(v, dtype=float) for v in schedule.values())
    total = np.asarray(actual_inflexible, dtype=float) + flex
    return float((problem.price_per_hour * total).sum()
                 + problem.peak_charge_per_kw * total.max())


def _independent_violations(problem, schedule):
    residual = 0.0
    cycle = comfort = window = 0
    for app in problem.appliances:
        x = np.asarray(schedule[app.name], dtype=float)
        residual = max(residual, abs(float(x.sum()) - app.demand_kwh))
        lo, hi = app.window
        window += int((np.abs(x[:lo]) > 1e-9).sum()
                      + (np.abs(x[hi:]) > 1e-9).sum())
        if app.comfort_by_hour is not None:
            if x[:app.comfort_by_hour].sum() < app.comfort_min_kwh - 1e-9:
                comfort += 1
        if app.cycle_hours is not None:
            on = np.flatnonzero(x > 1e-9)
            power = app.demand_kwh / app.cycle_hours
            if (len(on) != app.cycle_hours
                    or (len(on) and on[-1] - on[0] != app.cycle_hours - 1)
                    or not np.allclose(x[on], power, atol=1e-9)):
                cycle += 1
    return residual, cycle, comfort, window


def test_cvar_known_answer():
    # Worst 20% of [1..10] is {9, 10}; CVaR_0.8 = 9.5 exactly.
    assert cvar(np.arange(1.0, 11.0), 0.8) == pytest.approx(9.5)
    assert cvar(np.full(5, 3.0), 0.9) == pytest.approx(3.0)
    with pytest.raises(ValueError):
        cvar(np.array([1.0]), 1.0)


def _spike_problem():
    # Four slots, early energy at $0.25 and late at $0.10, $2/kW peak charge. One flexible
    # load needs 2 kWh at up to 1 kW inside slots 0-3. The inflexible
    # load is 0.5 kW plus a 2.5 kW spike in either slot 2 or slot 3.
    # Eight scenarios: a 2.5 kW spike in slot 2 in one, in slot 3 in
    # one, and flat load in the rest, so the mean forecast only
    # faintly shows the spike risk.
    scenarios = np.full((8, 4), 0.5)
    scenarios[0, 2] = 3.0
    scenarios[1, 3] = 3.0
    return MPCProblem(
        appliances=(MPCAppliance("flex", demand_kwh=2.0, max_kw=1.0,
                                 window=(0, 4)),),
        price_per_hour=np.array([0.25, 0.25, 0.10, 0.10]),
        forecast_scenarios=scenarios,
        peak_charge_per_kw=2.0,
        planning_horizon=4,
        overnight_slots=(0, 1),
        cvar_alpha=0.8,
        cvar_weight=1.0,
    )


def test_robust_prepositions_before_uncertain_spike():
    problem = _spike_problem()
    actual = np.array([0.5, 0.5, 3.0, 0.5])  # spike lands in slot 2
    result = run_mpc_benchmark(problem, actual)
    robust = result["robust_mpc"]
    deterministic = result["deterministic_mpc"]
    # Robust plan finishes before the uncertain slots: peak is the
    # 3.0 kW spike itself. Flexible energy 2 kWh at $0.25, inflexible
    # energy $0.60, peak charge 3.0 kW at $2, bill $7.10 exactly.
    assert robust["bill_usd"] == pytest.approx(7.10, abs=1e-6)
    # Deterministic plan spreads against the mean forecast and is
    # still carrying flexible load when the spike lands.
    assert deterministic["bill_usd"] > robust["bill_usd"] + 0.5
    for policy in result.values():
        assert policy["bill_usd"] == pytest.approx(
            _independent_bill(problem, policy["schedule"], actual),
            abs=1e-9)
        residual, cycle, comfort, window = _independent_violations(
            problem, policy["schedule"])
        assert residual <= 1e-8
        assert (cycle, comfort, window) == (0, 0, 0)
        assert policy["compute_seconds"] >= 0.0
    fingerprints = {p["service_constraints"] for p in result.values()}
    assert len(fingerprints) == 1


def test_seeded_demo_twenty_scenarios_acceptance():
    demo = seeded_mpc_demo(n_scenarios=20, seed=20261217)
    assert demo["n_scenarios"] == 20
    assert demo["provenance"]["kind"] == "demo"
    assert "simulation" in demo["label"]
    for name in ("robust_mpc", "deterministic_mpc", "fixed_overnight"):
        policy = demo["policies"][name]
        assert policy["max_energy_residual_kwh"] <= 1e-8
        assert policy["cycle_violations"] == 0
        assert policy["comfort_violations"] == 0
        assert policy["window_violations"] == 0
        assert policy["mean_bill_usd"] > 0
        assert policy["mean_compute_seconds"] >= 0.0
    assert demo["identical_service_constraints"] is True
    # Forecast error is real in the demo: actuals differ from forecasts.
    assert demo["mean_forecast_error_kwh"] > 0.1
