"""Feasibility-certified task scheduling contract and exact solver.

Aggregate percentage shifting can be bounded and energy-conserving yet
physically impossible for a particular task: a dishwasher cycle cannot
split across the two cheapest hours, and two cycles cannot share a
circuit that only carries one. This module is the contract that makes
a schedule legal before it is priced:

- Every task declares its power and where that number came from
  (measured or user-declared), its duration in slots, release time,
  deadline, interruptibility (default false), eligible days, circuit
  assignment, and an opt-out safety flag. Comfort is an optional
  declared inconvenience cost; power uncertainty is an optional
  declared parameter. Nothing is assumed about an appliance that the
  declaration does not state.
- The solver is exact time-indexed mixed-integer optimization
  (binary start variables for noninterruptible tasks, binary run
  variables for declared-interruptible ones) over the incremental
  tariff cost on top of the preserved base meter load, under the
  household max-simultaneous-load limit and per-circuit caps where
  known. If no legal schedule exists it refuses with
  InfeasibleScheduleError; it never emits an illegal schedule.
- A proven-optimal schedule and a bound-only aggregate estimate are
  different types. The bound ignores contiguity conflicts and caps,
  so it can overstate what any legal schedule achieves; it is never
  presented as a schedule.
- Savings are calculated, not realized. They become realized only
  when measured after the fact, which this module cannot know, so
  every result is labelled calculated_not_measured.

Part 1 scope: the source contract, baseline capture, fixtures and the
independent brute-force oracle. No performance claim is made here.
"""

import itertools
import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .optimize import SchedulerInfeasibleError
from .tariff_engine import TariffPolicy

POWER_SOURCES = ("measured", "declared")
_EPS = 1e-9


class InfeasibleScheduleError(SchedulerInfeasibleError):
    """No legal schedule exists for the declared tasks and limits."""


@dataclass(frozen=True)
class TaskSpec:
    """One declared task. Times are slot indices on the problem grid.

    release_slot is the earliest start; deadline_slot is exclusive, so
    a noninterruptible task must satisfy start + duration <= deadline.
    baseline_start_slot is where the task runs today, when known; it
    anchors the baseline capture and the inconvenience cost. An
    opt-out task is never moved: with a baseline start it is fixed
    there, without one it is left out of the schedule entirely.
    """

    name: str
    power_kw: float
    power_source: str
    duration_slots: int
    release_slot: int
    deadline_slot: int
    interruptible: bool = False
    eligible_weekdays: frozenset = None
    circuit: str = None
    opt_out: bool = False
    baseline_start_slot: int = None
    inconvenience_cost_usd: float = 0.0
    power_uncertainty_kw: float = 0.0

    def __post_init__(self):
        if not self.name:
            raise ValueError("task name must be non-empty")
        if not math.isfinite(self.power_kw) or self.power_kw <= 0:
            raise ValueError(f"{self.name}: power_kw must be positive")
        if self.power_source not in POWER_SOURCES:
            raise ValueError(
                f"{self.name}: power_source must be one of {POWER_SOURCES}")
        if self.duration_slots < 1:
            raise ValueError(f"{self.name}: duration_slots must be at least 1")
        if self.release_slot < 0 or self.deadline_slot <= self.release_slot:
            raise ValueError(f"{self.name}: deadline must follow release")
        if self.eligible_weekdays is not None:
            days = frozenset(self.eligible_weekdays)
            if not days or not days.issubset(range(7)):
                raise ValueError(
                    f"{self.name}: eligible_weekdays must be within 0..6")
            object.__setattr__(self, "eligible_weekdays", days)
        if self.baseline_start_slot is not None \
                and self.baseline_start_slot < 0:
            raise ValueError(f"{self.name}: baseline_start_slot is negative")
        if self.inconvenience_cost_usd < 0:
            raise ValueError(f"{self.name}: inconvenience cost is negative")
        if not 0.0 <= self.power_uncertainty_kw <= self.power_kw:
            raise ValueError(
                f"{self.name}: power uncertainty must lie within the power")

    @property
    def energy_kwh_per_slot_hour(self) -> float:
        return self.power_kw * self.duration_slots


@dataclass(frozen=True)
class HouseholdLimits:
    """Declared household limits. Unknown caps stay None, not invented."""

    max_simultaneous_load_kw: float = None
    circuit_caps_kw: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.max_simultaneous_load_kw is not None and (
                not math.isfinite(self.max_simultaneous_load_kw)
                or self.max_simultaneous_load_kw <= 0):
            raise ValueError("max_simultaneous_load_kw must be positive")
        caps = dict(self.circuit_caps_kw)
        for circuit, cap in caps.items():
            if not math.isfinite(cap) or cap <= 0:
                raise ValueError(f"circuit cap for {circuit} must be positive")
        object.__setattr__(self, "circuit_caps_kw", caps)


@dataclass(frozen=True)
class SchedulingProblem:
    """Tasks on one slot grid under one tariff policy.

    base_load_kw is the preserved meter load per slot; weekday is the
    day the grid falls on (Monday 0), checked against eligible days.
    """

    tasks: tuple
    tariff: TariffPolicy
    base_load_kw: tuple
    limits: HouseholdLimits = field(default_factory=HouseholdLimits)
    weekday: int = 0

    def __post_init__(self):
        names = [t.name for t in self.tasks]
        if len(names) != len(set(names)):
            raise ValueError("task names must be unique")
        base = tuple(float(v) for v in self.base_load_kw)
        if len(base) != self.tariff.slots:
            raise ValueError("base_load_kw must match the tariff slot grid")
        if not all(math.isfinite(v) and v >= 0 for v in base):
            raise ValueError("base_load_kw must be finite and nonnegative")
        if not 0 <= self.weekday <= 6:
            raise ValueError("weekday must be within 0..6")
        for task in self.tasks:
            if task.deadline_slot > self.tariff.slots:
                raise ValueError(
                    f"{task.name}: deadline is beyond the horizon")
        object.__setattr__(self, "base_load_kw", base)
        object.__setattr__(self, "tasks", tuple(self.tasks))

    @property
    def horizon_slots(self) -> int:
        return self.tariff.slots


@dataclass(frozen=True)
class BaselineCapture:
    """The as-declared baseline placement and whether it is legal."""

    placements: dict
    legal: bool
    violations: tuple
    incremental_cost_usd: float
    tariff_policy_id: str
    tariff_fingerprint: str


@dataclass(frozen=True)
class ScheduleResult:
    """A proven-optimal legal schedule, priced under one tariff policy."""

    placements: dict
    start_slots: dict
    objective_usd: float
    incremental_cost_usd: float
    base_cost_usd: float
    total_cost_usd: float
    baseline_cost_usd: float
    calculated_savings_usd: float
    declared_inconvenience_usd: float
    opted_out_tasks: tuple
    base_load_kw: tuple
    tariff_policy_id: str
    tariff_fingerprint: str
    solve_time_s: float
    optimality: str = "proven_optimal"
    savings_status: str = "calculated_not_measured"


@dataclass(frozen=True)
class BoundOnlyEstimate:
    """An aggregate bound. Not a schedule; no placement exists for it."""

    incremental_cost_lower_bound_usd: float
    calculated_savings_upper_bound_usd: float
    tariff_policy_id: str
    tariff_fingerprint: str
    optimality: str = "bound_only_not_a_schedule"
    savings_status: str = "calculated_not_measured"


@dataclass(frozen=True)
class Recommendation:
    recommended: bool
    worst_case_benefit_usd: float
    best_case_benefit_usd: float
    reason: str


def _baseline_slots(task):
    if task.baseline_start_slot is None:
        return None
    return tuple(range(task.baseline_start_slot,
                       task.baseline_start_slot + task.duration_slots))


def _load_profile(problem, placements):
    load = list(problem.base_load_kw)
    circuit_load = {}
    for task in problem.tasks:
        for slot in placements.get(task.name, ()):
            load[slot] += task.power_kw
            if task.circuit is not None:
                key = (task.circuit, slot)
                circuit_load[key] = circuit_load.get(key, 0.0) + task.power_kw
    return load, circuit_load


def _violations(problem, placements):
    violations = []
    for task in problem.tasks:
        slots = placements.get(task.name, ())
        if task.eligible_weekdays is not None \
                and problem.weekday not in task.eligible_weekdays:
            violations.append(f"{task.name}: not eligible on this weekday")
        if slots and (slots[0] < task.release_slot
                      or slots[-1] >= task.deadline_slot):
            violations.append(f"{task.name}: outside release/deadline window")
    load, circuit_load = _load_profile(problem, placements)
    cap = problem.limits.max_simultaneous_load_kw
    if cap is not None:
        for slot, value in enumerate(load):
            if value > cap + _EPS:
                violations.append(
                    f"slot {slot}: load {value:.3f} kW over the "
                    f"{cap:.3f} kW combined limit")
    for (circuit, slot), value in sorted(circuit_load.items()):
        ccap = problem.limits.circuit_caps_kw.get(circuit)
        if ccap is not None and value > ccap + _EPS:
            violations.append(
                f"slot {slot}: circuit {circuit} load {value:.3f} kW "
                f"over its {ccap:.3f} kW cap")
    return violations


def _incremental_cost(problem, placements):
    added = [0.0] * problem.horizon_slots
    for task in problem.tasks:
        for slot in placements.get(task.name, ()):
            added[slot] += task.power_kw
    return problem.tariff.incremental_cost_usd(problem.base_load_kw, added)


def capture_baseline(problem: SchedulingProblem) -> BaselineCapture:
    """Capture the declared baseline exactly as declared.

    Tasks without a baseline start are named as a violation rather
    than placed by assumption, and an illegal baseline is reported
    with its violations; callers must not quote savings against it.
    """
    placements = {}
    violations = []
    for task in problem.tasks:
        slots = _baseline_slots(task)
        if slots is None:
            if not task.opt_out:
                violations.append(f"{task.name}: no baseline start declared")
            placements[task.name] = ()
        elif slots[-1] >= problem.horizon_slots:
            violations.append(f"{task.name}: baseline runs past the horizon")
            placements[task.name] = ()
        else:
            placements[task.name] = slots
    violations.extend(_violations(problem, placements))
    return BaselineCapture(
        placements=placements,
        legal=not violations,
        violations=tuple(violations),
        incremental_cost_usd=_incremental_cost(problem, placements),
        tariff_policy_id=problem.tariff.policy_id,
        tariff_fingerprint=problem.tariff.fingerprint,
    )


def _precheck(problem):
    """Refuse plainly infeasible declarations with the reason named."""
    cap = problem.limits.max_simultaneous_load_kw
    if cap is not None and max(problem.base_load_kw) > cap + _EPS:
        raise InfeasibleScheduleError(
            "base meter load alone exceeds the combined limit")
    for task in problem.tasks:
        if task.eligible_weekdays is not None \
                and problem.weekday not in task.eligible_weekdays:
            raise InfeasibleScheduleError(
                f"{task.name}: not eligible on weekday {problem.weekday}")
        if task.duration_slots > task.deadline_slot - task.release_slot:
            raise InfeasibleScheduleError(
                f"{task.name}: {task.duration_slots}-slot cycle cannot fit "
                f"between release {task.release_slot} and deadline "
                f"{task.deadline_slot}")
        if task.circuit is not None:
            ccap = problem.limits.circuit_caps_kw.get(task.circuit)
            if ccap is not None and task.power_kw > ccap + _EPS:
                raise InfeasibleScheduleError(
                    f"{task.name}: draw {task.power_kw} kW exceeds the "
                    f"{task.circuit} circuit cap {ccap} kW")
        if cap is not None and not task.opt_out:
            headroom = max(cap - problem.base_load_kw[s]
                           for s in range(task.release_slot,
                                          task.deadline_slot))
            if task.power_kw > headroom + _EPS:
                raise InfeasibleScheduleError(
                    f"{task.name}: draw {task.power_kw} kW exceeds the "
                    f"combined-limit headroom in its window")


def solve_schedule(problem: SchedulingProblem, max_variables: int = 20000,
                   time_limit_s: float = 30.0) -> ScheduleResult:
    """Solve exactly, or refuse. Never returns an illegal schedule.

    The objective is the incremental tariff cost of the movable tasks
    plus their declared inconvenience cost when moved from baseline.
    Runtime is bounded two ways: problems whose variable count exceeds
    max_variables are refused up front, and the solver runs under
    time_limit_s; a result that is not proven optimal in that budget
    is refused rather than emitted as if it were.
    """
    started = time.perf_counter()
    _precheck(problem)
    prices = problem.tariff.prices_per_kwh
    slot_hours = problem.tariff.slot_hours
    horizon = problem.horizon_slots
    movable = [t for t in problem.tasks if not t.opt_out]
    fixed_placements = {t.name: (_baseline_slots(t) or ())
                        for t in problem.tasks if t.opt_out}
    fixed_load, fixed_circuit = _load_profile(
        problem, {**{t.name: () for t in movable}, **fixed_placements})
    fixed_task_load = [fixed_load[s] - problem.base_load_kw[s]
                       for s in range(horizon)]

    # Variable layout per movable task: start binaries (noninterruptible)
    # or run binaries (interruptible), plus a moved binary when an
    # interruptible task carries an inconvenience cost.
    blocks = []
    pos = 0
    for task in movable:
        if task.interruptible:
            slots = list(range(task.release_slot, task.deadline_slot))
            moved = task.inconvenience_cost_usd > 0 \
                and task.baseline_start_slot is not None
            blocks.append((task, "run", pos, slots, moved))
            pos += len(slots) + (1 if moved else 0)
        else:
            starts = list(range(
                task.release_slot,
                task.deadline_slot - task.duration_slots + 1))
            blocks.append((task, "start", pos, starts, False))
            pos += len(starts)
    n_var = pos
    if n_var > max_variables:
        raise ValueError(
            f"problem needs {n_var} variables, over the declared bound "
            f"{max_variables}; refusing rather than running unbounded")

    c = np.zeros(n_var)
    for task, kind, offset, options, moved in blocks:
        if kind == "start":
            for k, start in enumerate(options):
                c[offset + k] = task.power_kw * slot_hours * sum(
                    prices[start:start + task.duration_slots])
                if task.baseline_start_slot is not None \
                        and start != task.baseline_start_slot:
                    c[offset + k] += task.inconvenience_cost_usd
        else:
            for k, slot in enumerate(options):
                c[offset + k] = task.power_kw * slot_hours * prices[slot]
            if moved:
                c[offset + len(options)] = task.inconvenience_cost_usd

    rows, lbs, ubs = [], [], []

    def add_row(entries, lo, hi):
        row = np.zeros(n_var)
        for index, coeff in entries:
            row[index] += coeff
        rows.append(row)
        lbs.append(lo)
        ubs.append(hi)

    for task, kind, offset, options, moved in blocks:
        if kind == "start":
            add_row([(offset + k, 1.0) for k in range(len(options))], 1, 1)
        else:
            add_row([(offset + k, 1.0) for k in range(len(options))],
                    task.duration_slots, task.duration_slots)
            if moved:
                baseline = set(_baseline_slots(task))
                moved_index = offset + len(options)
                if not baseline.issubset(options):
                    # The baseline block itself is outside the window, so
                    # any legal placement counts as moved.
                    add_row([(moved_index, 1.0)], 1, 1)
                for k, slot in enumerate(options):
                    if slot in baseline:
                        # moved >= 1 - x_slot for each baseline slot.
                        add_row([(moved_index, 1.0), (offset + k, 1.0)],
                                1, np.inf)

    cap = problem.limits.max_simultaneous_load_kw
    if cap is not None:
        for slot in range(horizon):
            entries = []
            for task, kind, offset, options, _moved in blocks:
                if kind == "start":
                    entries += [(offset + k, task.power_kw)
                                for k, s in enumerate(options)
                                if s <= slot < s + task.duration_slots]
                elif slot in options:
                    entries.append(
                        (offset + options.index(slot), task.power_kw))
            if entries:
                add_row(entries, -np.inf,
                        cap - problem.base_load_kw[slot]
                        - fixed_task_load[slot])

    for circuit, ccap in problem.limits.circuit_caps_kw.items():
        for slot in range(horizon):
            entries = []
            for task, kind, offset, options, _moved in blocks:
                if task.circuit != circuit:
                    continue
                if kind == "start":
                    entries += [(offset + k, task.power_kw)
                                for k, s in enumerate(options)
                                if s <= slot < s + task.duration_slots]
                elif slot in options:
                    entries.append(
                        (offset + options.index(slot), task.power_kw))
            fixed = fixed_circuit.get((circuit, slot), 0.0)
            if entries or fixed > ccap + _EPS:
                add_row(entries, -np.inf, ccap - fixed)

    if n_var == 0:
        placements = dict(fixed_placements)
        objective = 0.0
    else:
        res = milp(c, constraints=LinearConstraint(
            np.array(rows), lbs, ubs),
            integrality=np.ones(n_var),
            bounds=Bounds(np.zeros(n_var), np.ones(n_var)),
            options={"time_limit": time_limit_s})
        if res.status == 2:
            raise InfeasibleScheduleError(
                "no legal schedule exists under the declared limits")
        if not res.success or res.x is None:
            raise InfeasibleScheduleError(
                "solver did not prove an optimal legal schedule within "
                f"the {time_limit_s} s budget; refusing to emit one")
        x = np.round(res.x)
        placements = dict(fixed_placements)
        for task, kind, offset, options, _moved in blocks:
            if kind == "start":
                start = options[int(np.argmax(x[offset:offset + len(options)]))]
                placements[task.name] = tuple(
                    range(start, start + task.duration_slots))
            else:
                placements[task.name] = tuple(
                    slot for k, slot in enumerate(options)
                    if x[offset + k] > 0.5)
        objective = float(res.fun)

    violations = _violations(problem, placements)
    if violations:
        raise InfeasibleScheduleError(
            "solver placement failed contract verification: "
            + "; ".join(violations))

    baseline = capture_baseline(problem)
    incremental = _incremental_cost(problem, placements)
    base_cost = problem.tariff.cost_usd(problem.base_load_kw)
    inconvenience = sum(
        task.inconvenience_cost_usd for task in movable
        if task.baseline_start_slot is not None
        and placements[task.name] != _baseline_slots(task))
    return ScheduleResult(
        placements=placements,
        start_slots={name: (slots[0] if slots else None)
                     for name, slots in placements.items()},
        objective_usd=objective,
        incremental_cost_usd=incremental,
        base_cost_usd=base_cost,
        total_cost_usd=base_cost + incremental,
        baseline_cost_usd=(baseline.incremental_cost_usd
                           if baseline.legal else None),
        calculated_savings_usd=(baseline.incremental_cost_usd - incremental
                                if baseline.legal else None),
        declared_inconvenience_usd=inconvenience,
        opted_out_tasks=tuple(t.name for t in problem.tasks if t.opt_out),
        base_load_kw=problem.base_load_kw,
        tariff_policy_id=problem.tariff.policy_id,
        tariff_fingerprint=problem.tariff.fingerprint,
        solve_time_s=time.perf_counter() - started,
    )


def aggregate_shift_bound(problem: SchedulingProblem) -> BoundOnlyEstimate:
    """Bound-only aggregate estimate, kept separate from any schedule.

    Each movable task is priced at its cheapest legal placement
    ignoring every other task and every cap. The result bounds the
    achievable saving from above; no placement realizes it in general.
    """
    _precheck(problem)
    prices = problem.tariff.prices_per_kwh
    slot_hours = problem.tariff.slot_hours
    fixed_placements = {t.name: (_baseline_slots(t) or ())
                        for t in problem.tasks if t.opt_out}
    bound = _incremental_cost(
        problem, {**{t.name: () for t in problem.tasks if not t.opt_out},
                  **fixed_placements})
    for task in problem.tasks:
        if task.opt_out:
            continue
        if task.interruptible:
            window = sorted(prices[task.release_slot:task.deadline_slot])
            cheapest = sum(window[:task.duration_slots])
        else:
            cheapest = min(
                sum(prices[s:s + task.duration_slots])
                for s in range(task.release_slot,
                               task.deadline_slot - task.duration_slots + 1))
        bound += task.power_kw * slot_hours * cheapest
    baseline = capture_baseline(problem)
    return BoundOnlyEstimate(
        incremental_cost_lower_bound_usd=bound,
        calculated_savings_upper_bound_usd=(
            baseline.incremental_cost_usd - bound if baseline.legal else None),
        tariff_policy_id=problem.tariff.policy_id,
        tariff_fingerprint=problem.tariff.fingerprint,
    )


def recommend_action(result: ScheduleResult,
                     price_uncertainty_fraction: float = 0.0) -> Recommendation:
    """Recommend only where benefit beats declared cost under sensitivity.

    The calculated saving is scaled down and up by the declared price
    uncertainty; the action is recommended only when even the
    scaled-down saving exceeds the declared inconvenience cost.
    """
    if not 0.0 <= price_uncertainty_fraction < 1.0:
        raise ValueError("price_uncertainty_fraction must lie in [0, 1)")
    if result.calculated_savings_usd is None:
        return Recommendation(
            recommended=False, worst_case_benefit_usd=0.0,
            best_case_benefit_usd=0.0,
            reason="no legal baseline, so no saving can be claimed")
    saving = result.calculated_savings_usd
    cost = result.declared_inconvenience_usd
    worst = saving * (1.0 - price_uncertainty_fraction) - cost
    best = saving * (1.0 + price_uncertainty_fraction) - cost
    if worst > 0:
        return Recommendation(
            recommended=True, worst_case_benefit_usd=worst,
            best_case_benefit_usd=best,
            reason="calculated saving exceeds the declared inconvenience "
                   "cost even at the scaled-down price")
    return Recommendation(
        recommended=False, worst_case_benefit_usd=worst,
        best_case_benefit_usd=best,
        reason="calculated saving does not clear the declared "
               "inconvenience cost under the sensitivity test")


def brute_force_objective(problem: SchedulingProblem,
                          max_combinations: int = 200000):
    """Independent oracle: enumerated optimum for small instances.

    Plain enumeration of every legal placement combination, sharing no
    formulation with the solver. Returns the optimal objective (the
    same quantity solve_schedule reports), or None when no legal
    schedule exists. Refuses instances past max_combinations.
    """
    _precheck(problem)
    prices = problem.tariff.prices_per_kwh
    slot_hours = problem.tariff.slot_hours
    movable = [t for t in problem.tasks if not t.opt_out]
    options = []
    combinations = 1
    for task in movable:
        if task.interruptible:
            placements = [tuple(c) for c in itertools.combinations(
                range(task.release_slot, task.deadline_slot),
                task.duration_slots)]
        else:
            placements = [tuple(range(s, s + task.duration_slots))
                          for s in range(
                              task.release_slot,
                              task.deadline_slot - task.duration_slots + 1)]
        options.append(placements)
        combinations *= max(len(placements), 1)
    if combinations > max_combinations:
        raise ValueError(
            f"oracle would enumerate {combinations} combinations, over "
            f"the declared bound {max_combinations}")
    fixed = {t.name: (_baseline_slots(t) or ())
             for t in problem.tasks if t.opt_out}
    best = None
    for combo in itertools.product(*options) if options else [()]:
        placements = dict(fixed)
        cost = 0.0
        for task, slots in zip(movable, combo):
            placements[task.name] = slots
            cost += task.power_kw * slot_hours * sum(prices[s] for s in slots)
            if task.baseline_start_slot is not None \
                    and slots != _baseline_slots(task):
                cost += task.inconvenience_cost_usd
        if _violations(problem, placements):
            continue
        if best is None or cost < best:
            best = cost
    return best
