"""P3 part 1: solver objective cross-checked against brute force.

The oracle is plain enumeration of every legal placement combination,
written independently of the solver formulation. On small instances the
exact solver must match the enumerated optimum; on seeded instances it
must match on every draw, feasible or refused.
"""

import itertools
import random

import pytest

from wattwise.scheduler import (HouseholdLimits, InfeasibleScheduleError,
                                SchedulingProblem, TaskSpec, solve_schedule)
from wattwise.tariff_engine import TariffPolicy


def _placements(task, horizon):
    if task.interruptible:
        return [tuple(c) for c in itertools.combinations(
            range(task.release_slot, task.deadline_slot),
            task.duration_slots)]
    return [tuple(range(s, s + task.duration_slots))
            for s in range(task.release_slot,
                           task.deadline_slot - task.duration_slots + 1)]


def _oracle_objective(problem):
    """Enumerated optimum of incremental cost plus inconvenience, or None."""
    tasks = [t for t in problem.tasks if not t.opt_out]
    fixed = [t for t in problem.tasks if t.opt_out]
    horizon = len(problem.base_load_kw)
    prices = problem.tariff.prices_per_kwh
    slot_hours = problem.tariff.slot_hours
    best = None
    for combo in itertools.product(*[_placements(t, horizon) for t in tasks]):
        load = list(problem.base_load_kw)
        circuit_load = {}
        cost = 0.0
        legal = True
        placed = list(zip(tasks, combo)) + [
            (t, tuple(range(t.baseline_start_slot,
                            t.baseline_start_slot + t.duration_slots)))
            for t in fixed]
        for task, slots in placed:
            for s in slots:
                load[s] += task.power_kw
                if task.circuit is not None:
                    key = (task.circuit, s)
                    circuit_load[key] = circuit_load.get(key, 0.0) \
                        + task.power_kw
            if not task.opt_out:
                cost += sum(prices[s] for s in slots) \
                    * task.power_kw * slot_hours
                if task.baseline_start_slot is not None and slots != tuple(
                        range(task.baseline_start_slot,
                              task.baseline_start_slot
                              + task.duration_slots)):
                    cost += task.inconvenience_cost_usd
        cap = problem.limits.max_simultaneous_load_kw
        if cap is not None and any(v > cap + 1e-9 for v in load):
            legal = False
        for (circuit, _s), v in circuit_load.items():
            ccap = problem.limits.circuit_caps_kw.get(circuit)
            if ccap is not None and v > ccap + 1e-9:
                legal = False
        if legal and (best is None or cost < best):
            best = cost
    return best


def _problem(tasks, prices, base=None, limits=None):
    return SchedulingProblem(
        tasks=tuple(tasks),
        tariff=TariffPolicy(policy_id="toy", prices_per_kwh=tuple(prices),
                            slot_hours=0.25),
        base_load_kw=tuple(base if base is not None else [0.3] * len(prices)),
        limits=limits or HouseholdLimits(), weekday=1)


def test_stage3_wattwise_3_part_1_matches_brute_force_hand_fixture():
    prices = [0.5, 0.1, 0.5, 0.1, 0.5, 0.1]
    tasks = [
        TaskSpec(name="a", power_kw=1.0, power_source="measured",
                 duration_slots=2, release_slot=0, deadline_slot=6,
                 baseline_start_slot=0, inconvenience_cost_usd=0.01),
        TaskSpec(name="b", power_kw=0.8, power_source="declared",
                 duration_slots=2, release_slot=1, deadline_slot=6,
                 interruptible=True, baseline_start_slot=4),
    ]
    problem = _problem(tasks, prices,
                       limits=HouseholdLimits(max_simultaneous_load_kw=1.5))
    result = solve_schedule(problem)
    oracle = _oracle_objective(problem)
    assert oracle is not None
    assert result.objective_usd == pytest.approx(oracle, abs=1e-9)


def test_stage3_wattwise_3_part_1_matches_brute_force_seeded():
    rng = random.Random(20261212)
    checked = refused = 0
    for _ in range(60):
        horizon = rng.choice([6, 8])
        prices = [rng.choice([0.08, 0.15, 0.30, 0.45])
                  for _ in range(horizon)]
        tasks = []
        for i in range(rng.choice([1, 2, 3])):
            duration = rng.choice([1, 2, 3])
            release = rng.randrange(0, horizon - duration + 1)
            deadline = rng.randrange(release + duration, horizon + 1)
            tasks.append(TaskSpec(
                name=f"t{i}", power_kw=rng.choice([0.5, 1.0, 1.5]),
                power_source=rng.choice(["measured", "declared"]),
                duration_slots=duration, release_slot=release,
                deadline_slot=deadline,
                interruptible=rng.random() < 0.25,
                circuit=rng.choice([None, "kitchen"]),
                baseline_start_slot=release,
                inconvenience_cost_usd=rng.choice([0.0, 0.02, 0.20]),
            ))
        limits = HouseholdLimits(
            max_simultaneous_load_kw=rng.choice([None, 1.8, 2.3]),
            circuit_caps_kw={"kitchen": rng.choice([1.0, 2.0])})
        problem = _problem(tasks, prices, limits=limits)
        oracle = _oracle_objective(problem)
        if oracle is None:
            with pytest.raises(InfeasibleScheduleError):
                solve_schedule(problem)
            refused += 1
        else:
            result = solve_schedule(problem)
            assert result.objective_usd == pytest.approx(oracle, abs=1e-9)
            checked += 1
    # The seeded draw must exercise both branches to mean anything.
    assert checked >= 20
    assert refused >= 1
