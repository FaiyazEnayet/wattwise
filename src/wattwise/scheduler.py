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

Part 2 completes the engine end to end: multi-day horizons with
per-slot weekday eligibility, declared power uncertainty carried into
cap headroom and the recommendation test, an independent schedule
certificate that recomputes legality and cost from the declaration,
price-sensitivity scenarios each under its own tariff identity, and a
data-only payload for display surfaces. Experiments use declared
fixture tasks only; they are not evidence about any household's
actual appliances, and no saving here is realized until measured.
"""

import itertools
import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .optimize import SchedulerInfeasibleError
from .tariff_engine import TariffPolicy, TariffPolicyMismatchError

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
    A multi-day horizon declares slot_weekdays, one weekday per slot;
    a cycle is then only placed where every occupied slot falls on an
    eligible day. With robust_to_power_uncertainty, the combined and
    circuit caps are checked at each task's declared upper draw
    (power plus uncertainty); energy and cost stay at nominal power.
    """

    tasks: tuple
    tariff: TariffPolicy
    base_load_kw: tuple
    limits: HouseholdLimits = field(default_factory=HouseholdLimits)
    weekday: int = 0
    slot_weekdays: tuple = None
    robust_to_power_uncertainty: bool = False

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
        if self.slot_weekdays is not None:
            days = tuple(self.slot_weekdays)
            if len(days) != self.tariff.slots:
                raise ValueError(
                    "slot_weekdays must match the tariff slot grid")
            if not all(isinstance(d, int) and 0 <= d <= 6 for d in days):
                raise ValueError("slot_weekdays must be within 0..6")
            object.__setattr__(self, "slot_weekdays", days)
        for task in self.tasks:
            if task.deadline_slot > self.tariff.slots:
                raise ValueError(
                    f"{task.name}: deadline is beyond the horizon")
        object.__setattr__(self, "base_load_kw", base)
        object.__setattr__(self, "tasks", tuple(self.tasks))

    @property
    def horizon_slots(self) -> int:
        return self.tariff.slots

    def weekday_at(self, slot: int) -> int:
        if self.slot_weekdays is not None:
            return self.slot_weekdays[slot]
        return self.weekday

    def cap_power_kw(self, task) -> float:
        """Draw charged against caps: upper draw when robust, else nominal."""
        if self.robust_to_power_uncertainty:
            return task.power_kw + task.power_uncertainty_kw
        return task.power_kw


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
    power_uncertainty_fraction: float = 0.0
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


@dataclass(frozen=True)
class ScheduleCertificate:
    """Independent recomputation of a schedule against its declaration."""

    valid: bool
    violations: tuple
    recomputed_incremental_cost_usd: float
    recomputed_calculated_savings_usd: float
    energy_kwh_by_task: dict
    peak_load_kw: float
    peak_load_upper_kw: float
    min_combined_headroom_kw: float
    tariff_policy_id: str
    tariff_fingerprint: str


@dataclass(frozen=True)
class PriceScenario:
    """The same placements repriced under one scaled tariff policy."""

    price_scale: float
    tariff_policy_id: str
    tariff_fingerprint: str
    calculated_savings_usd: float
    benefit_over_declared_cost_usd: float
    recommended: bool
    savings_status: str = "calculated_not_measured"


@dataclass(frozen=True)
class EndToEndEvaluation:
    """Baseline, proven schedule, bound and scenarios, kept separate."""

    baseline: BaselineCapture
    result: ScheduleResult
    bound: BoundOnlyEstimate
    certificate: ScheduleCertificate
    scenarios: tuple
    bound_gap_usd: float
    recommended_across_scenarios: bool
    runtime_s: float


def _baseline_slots(task):
    if task.baseline_start_slot is None:
        return None
    return tuple(range(task.baseline_start_slot,
                       task.baseline_start_slot + task.duration_slots))


def _load_profile(problem, placements, cap_power=False, upper_power=False):
    load = list(problem.base_load_kw)
    circuit_load = {}
    for task in problem.tasks:
        if upper_power:
            power = task.power_kw + task.power_uncertainty_kw
        elif cap_power:
            power = problem.cap_power_kw(task)
        else:
            power = task.power_kw
        for slot in placements.get(task.name, ()):
            load[slot] += power
            if task.circuit is not None:
                key = (task.circuit, slot)
                circuit_load[key] = circuit_load.get(key, 0.0) + power
    return load, circuit_load


def _eligible_slot(problem, task, slot):
    return task.eligible_weekdays is None \
        or problem.weekday_at(slot) in task.eligible_weekdays


def _legal_starts(problem, task):
    return [start for start in range(
        task.release_slot, task.deadline_slot - task.duration_slots + 1)
        if all(_eligible_slot(problem, task, slot)
               for slot in range(start, start + task.duration_slots))]


def _eligible_run_slots(problem, task):
    return [slot for slot in range(task.release_slot, task.deadline_slot)
            if _eligible_slot(problem, task, slot)]


def _violations(problem, placements):
    violations = []
    for task in problem.tasks:
        slots = placements.get(task.name, ())
        if any(not _eligible_slot(problem, task, slot) for slot in slots):
            violations.append(
                f"{task.name}: placed on a weekday it is not eligible for")
        if slots and (min(slots) < task.release_slot
                      or max(slots) >= task.deadline_slot):
            violations.append(f"{task.name}: outside release/deadline window")
    load, circuit_load = _load_profile(problem, placements, cap_power=True)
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
        if task.opt_out and task.baseline_start_slot is None:
            continue
        if not task.opt_out:
            if task.interruptible:
                if len(_eligible_run_slots(problem, task)) \
                        < task.duration_slots:
                    raise InfeasibleScheduleError(
                        f"{task.name}: fewer eligible slots than its "
                        f"{task.duration_slots}-slot duration")
            elif not _legal_starts(problem, task):
                raise InfeasibleScheduleError(
                    f"{task.name}: no eligible contiguous block between "
                    f"release {task.release_slot} and deadline "
                    f"{task.deadline_slot}")
        if task.duration_slots > task.deadline_slot - task.release_slot:
            raise InfeasibleScheduleError(
                f"{task.name}: {task.duration_slots}-slot cycle cannot fit "
                f"between release {task.release_slot} and deadline "
                f"{task.deadline_slot}")
        if task.circuit is not None:
            ccap = problem.limits.circuit_caps_kw.get(task.circuit)
            if ccap is not None \
                    and problem.cap_power_kw(task) > ccap + _EPS:
                raise InfeasibleScheduleError(
                    f"{task.name}: draw {problem.cap_power_kw(task)} kW "
                    f"exceeds the {task.circuit} circuit cap {ccap} kW")
        if cap is not None and not task.opt_out:
            headroom = max(cap - problem.base_load_kw[s]
                           for s in range(task.release_slot,
                                          task.deadline_slot))
            if problem.cap_power_kw(task) > headroom + _EPS:
                raise InfeasibleScheduleError(
                    f"{task.name}: draw {problem.cap_power_kw(task)} kW "
                    f"exceeds the combined-limit headroom in its window")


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
        problem, {**{t.name: () for t in movable}, **fixed_placements},
        cap_power=True)
    fixed_task_load = [fixed_load[s] - problem.base_load_kw[s]
                       for s in range(horizon)]

    # Variable layout per movable task: start binaries (noninterruptible)
    # or run binaries (interruptible), plus a moved binary when an
    # interruptible task carries an inconvenience cost.
    blocks = []
    pos = 0
    for task in movable:
        if task.interruptible:
            slots = _eligible_run_slots(problem, task)
            moved = task.inconvenience_cost_usd > 0 \
                and task.baseline_start_slot is not None
            blocks.append((task, "run", pos, slots, moved))
            pos += len(slots) + (1 if moved else 0)
        else:
            starts = _legal_starts(problem, task)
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
                    entries += [(offset + k, problem.cap_power_kw(task))
                                for k, s in enumerate(options)
                                if s <= slot < s + task.duration_slots]
                elif slot in options:
                    entries.append(
                        (offset + options.index(slot),
                         problem.cap_power_kw(task)))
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
                    entries += [(offset + k, problem.cap_power_kw(task))
                                for k, s in enumerate(options)
                                if s <= slot < s + task.duration_slots]
                elif slot in options:
                    entries.append(
                        (offset + options.index(slot),
                         problem.cap_power_kw(task)))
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
        power_uncertainty_fraction=max(
            (t.power_uncertainty_kw / t.power_kw for t in movable),
            default=0.0),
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
            window = sorted(prices[slot]
                            for slot in _eligible_run_slots(problem, task))
            cheapest = sum(window[:task.duration_slots])
        else:
            cheapest = min(
                sum(prices[s:s + task.duration_slots])
                for s in _legal_starts(problem, task))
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
    uncertainty and by the declared power uncertainty carried on the
    result; the action is recommended only when even the scaled-down
    saving exceeds the declared inconvenience cost.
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
    power_fraction = result.power_uncertainty_fraction
    worst = saving * (1.0 - price_uncertainty_fraction) \
        * (1.0 - power_fraction) - cost
    best = saving * (1.0 + price_uncertainty_fraction) \
        * (1.0 + power_fraction) - cost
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
                _eligible_run_slots(problem, task), task.duration_slots)]
        else:
            placements = [tuple(range(s, s + task.duration_slots))
                          for s in _legal_starts(problem, task)]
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


def verify_schedule(problem: SchedulingProblem,
                    result: ScheduleResult) -> ScheduleCertificate:
    """Recompute a schedule from its declaration; trust nothing on it.

    Contiguity, release/deadline windows, eligible weekdays, opt-out
    placement, combined and circuit caps (at the declared upper draw
    when the problem is robust), energy conservation, incremental and
    baseline cost, declared inconvenience, the objective, and the
    tariff identity are all recomputed. Any mismatch is named in the
    certificate instead of raising, so a caller can show exactly why
    a schedule does not certify.
    """
    violations = []
    placements = {}
    names = {t.name for t in problem.tasks}
    for name in sorted(set(result.placements) - names):
        violations.append(f"{name}: placement for an undeclared task")
    for task in problem.tasks:
        slots = tuple(result.placements.get(task.name, ()))
        placements[task.name] = slots
        if task.name not in result.placements:
            violations.append(f"{task.name}: no placement")
            continue
        if len(set(slots)) != len(slots):
            violations.append(f"{task.name}: duplicate slots")
        if any(not isinstance(s, int) or s < 0
               or s >= problem.horizon_slots for s in slots):
            violations.append(f"{task.name}: slot outside the horizon")
            continue
        if task.opt_out:
            expected = _baseline_slots(task) or ()
            if slots != expected:
                violations.append(
                    f"{task.name}: opt-out task was moved or dropped")
            continue
        if len(slots) != task.duration_slots:
            violations.append(
                f"{task.name}: {len(slots)} slots placed, "
                f"{task.duration_slots} declared")
        if slots and not task.interruptible and slots != tuple(
                range(slots[0], slots[0] + len(slots))):
            violations.append(f"{task.name}: cycle is not contiguous")
        if slots and (min(slots) < task.release_slot
                      or max(slots) >= task.deadline_slot):
            violations.append(
                f"{task.name}: outside release/deadline window")
        if any(not _eligible_slot(problem, task, s) for s in slots):
            violations.append(
                f"{task.name}: placed on a weekday it is not eligible for")

    safe = {name: tuple(s for s in slots
                        if isinstance(s, int)
                        and 0 <= s < problem.horizon_slots)
            for name, slots in placements.items()}
    cap_load, circuit_load = _load_profile(problem, safe, cap_power=True)
    nominal_load, _ = _load_profile(problem, safe)
    upper_load, _ = _load_profile(problem, safe, upper_power=True)
    cap = problem.limits.max_simultaneous_load_kw
    if cap is not None:
        for slot, value in enumerate(cap_load):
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

    slot_hours = problem.tariff.slot_hours
    energy = {t.name: len(safe[t.name]) * t.power_kw * slot_hours
              for t in problem.tasks}
    for task in problem.tasks:
        if not task.opt_out or _baseline_slots(task):
            declared = task.duration_slots * task.power_kw * slot_hours
            if abs(energy[task.name] - declared) > 1e-9:
                violations.append(
                    f"{task.name}: energy {energy[task.name]} kWh is not "
                    f"the declared {declared} kWh")

    incremental = _incremental_cost(problem, safe)
    baseline = capture_baseline(problem)
    savings = (baseline.incremental_cost_usd - incremental
               if baseline.legal else None)
    inconvenience = sum(
        t.inconvenience_cost_usd for t in problem.tasks if not t.opt_out
        and t.baseline_start_slot is not None
        and safe[t.name] != _baseline_slots(t))
    movable_incremental = _incremental_cost(problem, {
        **{t.name: () for t in problem.tasks if t.opt_out},
        **{t.name: safe[t.name] for t in problem.tasks if not t.opt_out}})
    checks = [
        ("incremental cost", result.incremental_cost_usd, incremental),
        ("base cost", result.base_cost_usd,
         problem.tariff.cost_usd(problem.base_load_kw)),
        ("total cost", result.total_cost_usd,
         problem.tariff.cost_usd(problem.base_load_kw) + incremental),
        ("declared inconvenience", result.declared_inconvenience_usd,
         inconvenience),
        ("objective", result.objective_usd,
         movable_incremental + inconvenience),
        ("power uncertainty fraction", result.power_uncertainty_fraction,
         max((t.power_uncertainty_kw / t.power_kw
              for t in problem.tasks if not t.opt_out), default=0.0)),
    ]
    if baseline.legal:
        checks.append(("baseline cost", result.baseline_cost_usd,
                       baseline.incremental_cost_usd))
        checks.append(("calculated savings",
                       result.calculated_savings_usd, savings))
    elif result.calculated_savings_usd is not None:
        violations.append(
            "calculated savings quoted against an illegal baseline")
    for label, claimed, recomputed in checks:
        if claimed is None or abs(claimed - recomputed) > 1e-6:
            violations.append(
                f"{label} {claimed} does not match recomputed {recomputed}")
    if result.base_load_kw != problem.base_load_kw:
        violations.append("base meter load was not preserved")
    if (result.tariff_policy_id, result.tariff_fingerprint) != (
            problem.tariff.policy_id, problem.tariff.fingerprint):
        violations.append(
            "tariff identity does not match the problem tariff policy")
    if result.optimality != "proven_optimal":
        violations.append("result is not labelled proven optimal")
    if result.savings_status != "calculated_not_measured":
        violations.append("savings are not labelled calculated_not_measured")
    return ScheduleCertificate(
        valid=not violations,
        violations=tuple(violations),
        recomputed_incremental_cost_usd=incremental,
        recomputed_calculated_savings_usd=savings,
        energy_kwh_by_task=energy,
        peak_load_kw=max(nominal_load),
        peak_load_upper_kw=max(upper_load),
        min_combined_headroom_kw=(
            min(cap - value for value in cap_load)
            if cap is not None else None),
        tariff_policy_id=problem.tariff.policy_id,
        tariff_fingerprint=problem.tariff.fingerprint,
    )


def price_sensitivity_scenarios(problem: SchedulingProblem,
                                result: ScheduleResult,
                                price_scales) -> tuple:
    """Reprice the same placements under scaled tariff policies.

    Each scale is its own tariff policy with its own identity, so a
    scenario can never be silently mixed with the base calculation.
    A scenario recommends the action only where its calculated saving
    exceeds the declared inconvenience cost. An illegal baseline
    yields no saving and no recommendation at any scale.
    """
    if (result.tariff_policy_id, result.tariff_fingerprint) != (
            problem.tariff.policy_id, problem.tariff.fingerprint):
        raise TariffPolicyMismatchError(
            "result was priced under a different tariff policy")
    scales = tuple(float(scale) for scale in price_scales)
    if not scales or not all(math.isfinite(s) and s > 0 for s in scales):
        raise ValueError("price_scales must be positive finite scales")
    baseline = capture_baseline(problem)
    scenarios = []
    for scale in scales:
        policy = TariffPolicy(
            policy_id=f"{problem.tariff.policy_id}@price-scale-{scale:g}",
            prices_per_kwh=tuple(p * scale
                                 for p in problem.tariff.prices_per_kwh),
            slot_hours=problem.tariff.slot_hours)
        scaled = SchedulingProblem(
            tasks=problem.tasks, tariff=policy,
            base_load_kw=problem.base_load_kw, limits=problem.limits,
            weekday=problem.weekday, slot_weekdays=problem.slot_weekdays,
            robust_to_power_uncertainty=problem.robust_to_power_uncertainty)
        if baseline.legal:
            savings = (
                _incremental_cost(scaled, baseline.placements)
                - _incremental_cost(scaled, result.placements))
            benefit = savings - result.declared_inconvenience_usd
        else:
            savings = None
            benefit = None
        scenarios.append(PriceScenario(
            price_scale=scale,
            tariff_policy_id=policy.policy_id,
            tariff_fingerprint=policy.fingerprint,
            calculated_savings_usd=savings,
            benefit_over_declared_cost_usd=benefit,
            recommended=bool(benefit is not None and benefit > 0),
        ))
    return tuple(scenarios)


def evaluate_end_to_end(problem: SchedulingProblem,
                        price_scales=(0.8, 1.0, 1.2),
                        max_variables: int = 20000,
                        time_limit_s: float = 30.0) -> EndToEndEvaluation:
    """Run the whole engine on one declared problem.

    Baseline capture, the proven-optimal schedule, the bound-only
    aggregate estimate, the independent certificate and the price
    sensitivity scenarios are returned as separate objects. The bound
    gap is how far the legal schedule sits above the bound that
    ignores contiguity conflicts and caps; it is never a saving.
    Infeasible declarations refuse, exactly as solve_schedule does.
    """
    started = time.perf_counter()
    baseline = capture_baseline(problem)
    result = solve_schedule(problem, max_variables=max_variables,
                            time_limit_s=time_limit_s)
    bound = aggregate_shift_bound(problem)
    certificate = verify_schedule(problem, result)
    scenarios = price_sensitivity_scenarios(problem, result, price_scales)
    return EndToEndEvaluation(
        baseline=baseline,
        result=result,
        bound=bound,
        certificate=certificate,
        scenarios=scenarios,
        bound_gap_usd=(result.incremental_cost_usd
                       - bound.incremental_cost_lower_bound_usd),
        recommended_across_scenarios=all(s.recommended for s in scenarios),
        runtime_s=time.perf_counter() - started,
    )


def schedule_payload(problem: SchedulingProblem,
                     evaluation: EndToEndEvaluation) -> dict:
    """Data-only payload for display surfaces; no UI decisions here.

    The proven schedule and the bound-only estimate stay in separate
    sections, every figure carries its tariff identity, and savings
    are labelled calculated_not_measured throughout.
    """
    result, bound = evaluation.result, evaluation.bound
    return {
        "tasks": [{
            "name": t.name,
            "power_kw": t.power_kw,
            "power_source": t.power_source,
            "duration_slots": t.duration_slots,
            "release_slot": t.release_slot,
            "deadline_slot": t.deadline_slot,
            "interruptible": t.interruptible,
            "eligible_weekdays": (sorted(t.eligible_weekdays)
                                  if t.eligible_weekdays is not None
                                  else None),
            "circuit": t.circuit,
            "opt_out": t.opt_out,
            "baseline_start_slot": t.baseline_start_slot,
            "inconvenience_cost_usd": t.inconvenience_cost_usd,
            "power_uncertainty_kw": t.power_uncertainty_kw,
        } for t in problem.tasks],
        "baseline": {
            "placements": {k: list(v) for k, v in
                           evaluation.baseline.placements.items()},
            "legal": evaluation.baseline.legal,
            "violations": list(evaluation.baseline.violations),
            "incremental_cost_usd":
                evaluation.baseline.incremental_cost_usd,
        },
        "schedule": {
            "placements": {k: list(v) for k, v in result.placements.items()},
            "start_slots": dict(result.start_slots),
            "objective_usd": result.objective_usd,
            "incremental_cost_usd": result.incremental_cost_usd,
            "base_cost_usd": result.base_cost_usd,
            "total_cost_usd": result.total_cost_usd,
            "baseline_cost_usd": result.baseline_cost_usd,
            "calculated_savings_usd": result.calculated_savings_usd,
            "declared_inconvenience_usd": result.declared_inconvenience_usd,
            "opted_out_tasks": list(result.opted_out_tasks),
            "optimality": result.optimality,
            "savings_status": result.savings_status,
            "solve_time_s": result.solve_time_s,
            "tariff_policy_id": result.tariff_policy_id,
            "tariff_fingerprint": result.tariff_fingerprint,
        },
        "bound_only": {
            "incremental_cost_lower_bound_usd":
                bound.incremental_cost_lower_bound_usd,
            "calculated_savings_upper_bound_usd":
                bound.calculated_savings_upper_bound_usd,
            "optimality": bound.optimality,
            "savings_status": bound.savings_status,
            "tariff_policy_id": bound.tariff_policy_id,
            "tariff_fingerprint": bound.tariff_fingerprint,
        },
        "bound_gap_usd": evaluation.bound_gap_usd,
        "certificate": {
            "valid": evaluation.certificate.valid,
            "violations": list(evaluation.certificate.violations),
            "energy_kwh_by_task":
                dict(evaluation.certificate.energy_kwh_by_task),
            "peak_load_kw": evaluation.certificate.peak_load_kw,
            "peak_load_upper_kw":
                evaluation.certificate.peak_load_upper_kw,
            "min_combined_headroom_kw":
                evaluation.certificate.min_combined_headroom_kw,
        },
        "scenarios": [{
            "price_scale": s.price_scale,
            "tariff_policy_id": s.tariff_policy_id,
            "tariff_fingerprint": s.tariff_fingerprint,
            "calculated_savings_usd": s.calculated_savings_usd,
            "benefit_over_declared_cost_usd":
                s.benefit_over_declared_cost_usd,
            "recommended": s.recommended,
            "savings_status": s.savings_status,
        } for s in evaluation.scenarios],
        "recommended_across_scenarios":
            evaluation.recommended_across_scenarios,
        "runtime_s": evaluation.runtime_s,
        "savings_status": "calculated_not_measured",
    }
