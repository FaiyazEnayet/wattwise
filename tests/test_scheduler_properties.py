"""P3 part 1: scheduler contract properties.

The task schema is the contract: measured or user-declared power,
duration, release time, deadline, interruptibility (default false),
eligible days, circuit assignment, opt-out safety flag, and optional
declared inconvenience cost / power uncertainty. Every emitted cycle
must be contiguous (unless declared interruptible), inside its
release/deadline window, energy-conserving, and inside the combined
load limit. Infeasible and zero-flexibility cases refuse or return
zero instead of emitting an illegal schedule.

Fixtures are synthetic toy horizons; no measured household data.
"""

import pytest

from wattwise.scheduler import (HouseholdLimits, InfeasibleScheduleError,
                                SchedulingProblem, TaskSpec,
                                aggregate_shift_bound, capture_baseline,
                                recommend_action, solve_schedule)
from wattwise.tariff_engine import TariffPolicy

PRICES = (0.30, 0.30, 0.10, 0.10, 0.10, 0.40, 0.40, 0.20)


def _problem(tasks, base=None, limits=None, prices=PRICES, weekday=2):
    return SchedulingProblem(
        tasks=tuple(tasks),
        tariff=TariffPolicy(policy_id="toy-tou-v1",
                            prices_per_kwh=tuple(prices), slot_hours=1.0),
        base_load_kw=tuple(base if base is not None else [0.2] * len(prices)),
        limits=limits or HouseholdLimits(),
        weekday=weekday,
    )


def _dishwasher(**kw):
    spec = dict(name="dishwasher", power_kw=1.0, power_source="declared",
                duration_slots=2, release_slot=0, deadline_slot=8,
                baseline_start_slot=5)
    spec.update(kw)
    return TaskSpec(**spec)


def test_stage3_wattwise_3_part_1_cycle_contiguous_within_window_and_conserved():
    problem = _problem([_dishwasher(),
                        _dishwasher(name="laundry", power_kw=0.5,
                                    duration_slots=3, release_slot=1,
                                    deadline_slot=7, baseline_start_slot=4)])
    result = solve_schedule(problem)
    assert result.optimality == "proven_optimal"
    for task in problem.tasks:
        slots = result.placements[task.name]
        assert len(slots) == task.duration_slots
        assert slots == tuple(range(slots[0], slots[0] + len(slots)))
        assert task.release_slot <= slots[0]
        assert slots[-1] < task.deadline_slot
        energy = len(slots) * task.power_kw * problem.tariff.slot_hours
        assert energy == pytest.approx(
            task.duration_slots * task.power_kw * problem.tariff.slot_hours)
    # Base meter load is preserved, never shifted or dropped.
    assert result.base_load_kw == problem.base_load_kw
    assert result.total_cost_usd == pytest.approx(
        result.base_cost_usd + result.incremental_cost_usd)
    # Calculated, not realized: nothing here was measured after the fact.
    assert result.savings_status == "calculated_not_measured"
    assert result.calculated_savings_usd > 0


def test_stage3_wattwise_3_part_1_overlapping_tasks_respect_combined_limit():
    # Cheapest slots are 2-4; a 1.2 kW combined cap (base 0.2 included)
    # forbids running both 1.0 kW tasks at once, so they must stagger.
    limits = HouseholdLimits(max_simultaneous_load_kw=1.2)
    problem = _problem([_dishwasher(name="a"), _dishwasher(name="b")],
                       limits=limits)
    result = solve_schedule(problem)
    for slot in range(8):
        load = problem.base_load_kw[slot] + sum(
            t.power_kw for t in problem.tasks
            if slot in result.placements[t.name])
        assert load <= 1.2 + 1e-9
    assert not (set(result.placements["a"]) & set(result.placements["b"]))


def test_stage3_wattwise_3_part_1_circuit_cap_respected():
    limits = HouseholdLimits(circuit_caps_kw={"kitchen": 1.0})
    problem = _problem(
        [_dishwasher(name="a", circuit="kitchen"),
         _dishwasher(name="b", circuit="kitchen")], limits=limits)
    result = solve_schedule(problem)
    assert not (set(result.placements["a"]) & set(result.placements["b"]))


def test_stage3_wattwise_3_part_1_zero_flexibility_returns_zero_savings():
    task = _dishwasher(release_slot=5, deadline_slot=7,
                       baseline_start_slot=5)
    result = solve_schedule(_problem([task]))
    assert result.placements["dishwasher"] == (5, 6)
    assert result.calculated_savings_usd == pytest.approx(0.0, abs=1e-12)


def test_stage3_wattwise_3_part_1_infeasible_cases_refuse():
    # Window shorter than the cycle.
    with pytest.raises(InfeasibleScheduleError):
        solve_schedule(_problem([_dishwasher(release_slot=0,
                                             deadline_slot=1,
                                             baseline_start_slot=None)]))
    # Combined cap below base load plus one task.
    with pytest.raises(InfeasibleScheduleError):
        solve_schedule(_problem(
            [_dishwasher()],
            limits=HouseholdLimits(max_simultaneous_load_kw=1.0)))
    # Circuit cap below the task draw.
    with pytest.raises(InfeasibleScheduleError):
        solve_schedule(_problem(
            [_dishwasher(circuit="kitchen")],
            limits=HouseholdLimits(circuit_caps_kw={"kitchen": 0.5})))
    # Not an eligible day.
    with pytest.raises(InfeasibleScheduleError):
        solve_schedule(_problem([_dishwasher(eligible_weekdays=frozenset({5}))],
                                weekday=2))
    # Two tasks that cannot both fit under the cap in the window.
    with pytest.raises(InfeasibleScheduleError):
        solve_schedule(_problem(
            [_dishwasher(name="a", release_slot=0, deadline_slot=2,
                         baseline_start_slot=None),
             _dishwasher(name="b", release_slot=0, deadline_slot=2,
                         baseline_start_slot=None)],
            limits=HouseholdLimits(max_simultaneous_load_kw=1.2)))


def test_stage3_wattwise_3_part_1_opt_out_task_is_never_moved():
    task = _dishwasher(opt_out=True)
    result = solve_schedule(_problem([task]))
    assert result.placements["dishwasher"] == (5, 6)
    assert result.calculated_savings_usd == pytest.approx(0.0, abs=1e-12)
    assert "dishwasher" in result.opted_out_tasks


def test_stage3_wattwise_3_part_1_interruptible_only_when_declared():
    task = _dishwasher(interruptible=True, duration_slots=2)
    result = solve_schedule(_problem([task]))
    slots = result.placements["dishwasher"]
    assert len(slots) == 2
    assert all(0 <= s < 8 for s in slots)
    # Default is noninterruptible.
    assert _dishwasher().interruptible is False


def test_stage3_wattwise_3_part_1_baseline_capture_names_violations():
    limits = HouseholdLimits(max_simultaneous_load_kw=1.2)
    problem = _problem([_dishwasher(name="a"), _dishwasher(name="b")],
                       limits=limits)
    baseline = capture_baseline(problem)
    assert baseline.legal is False
    assert baseline.violations
    # An illegal baseline yields no savings figure, not an invented one.
    result = solve_schedule(problem)
    assert result.calculated_savings_usd is None
    assert result.baseline_cost_usd is None


def test_stage3_wattwise_3_part_1_bound_only_is_separate_from_schedule():
    problem = _problem([_dishwasher()])
    bound = aggregate_shift_bound(problem)
    result = solve_schedule(problem)
    assert bound.optimality == "bound_only_not_a_schedule"
    assert not hasattr(bound, "placements")
    # The bound never understates the achievable saving.
    assert bound.calculated_savings_upper_bound_usd >= \
        result.calculated_savings_usd - 1e-9


def test_stage3_wattwise_3_part_1_recommendation_needs_benefit_over_cost():
    # Saving from moving out of the 0.40 slots is 2*(0.40-0.10) = 0.60.
    cheap = solve_schedule(_problem([_dishwasher(inconvenience_cost_usd=0.10)]))
    rec = recommend_action(cheap, price_uncertainty_fraction=0.2)
    assert rec.recommended is True
    assert rec.worst_case_benefit_usd > 0
    # Declared inconvenience above the saving: no recommendation, and the
    # solver itself keeps the task at its baseline start.
    dear = solve_schedule(_problem([_dishwasher(inconvenience_cost_usd=5.0)]))
    assert dear.placements["dishwasher"] == (5, 6)
    rec = recommend_action(dear, price_uncertainty_fraction=0.2)
    assert rec.recommended is False


def test_stage3_wattwise_3_part_1_schema_validation():
    with pytest.raises(ValueError):
        _dishwasher(power_source="guessed")
    with pytest.raises(ValueError):
        _dishwasher(power_kw=0.0)
    with pytest.raises(ValueError):
        _dishwasher(duration_slots=0)
    with pytest.raises(ValueError):
        _dishwasher(release_slot=6, deadline_slot=6)
    with pytest.raises(ValueError):
        _dishwasher(inconvenience_cost_usd=-1.0)
    with pytest.raises(ValueError):
        _problem([_dishwasher(name="x"), _dishwasher(name="x")])


def test_stage3_wattwise_3_part_1_runtime_measured_and_bounded():
    result = solve_schedule(_problem([_dishwasher()]))
    assert 0.0 <= result.solve_time_s < 30.0
    # Oversized problems are refused up front rather than left to run.
    big = _problem([_dishwasher(name=f"t{i}", deadline_slot=8)
                    for i in range(4)])
    with pytest.raises(ValueError):
        solve_schedule(big, max_variables=4)
