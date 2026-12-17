"""Linear-programming load-shifting optimizer.

Flexible appliances (dishwasher, laundry, water heater) don't care *when*
they run inside their allowed windows — but under time-of-day rates, *when*
is money. This solves the scheduling LP:

    minimize  sum over appliances a, hours h of price[h] * x[a,h]
    subject to  sum_h x[a,h] = demand[a]      (do the same work)
                0 <= x[a,h] <= cap[a]        (power limits)
                x[a,h] = 0 outside a's window

Inflexible loads stay exactly where they are. The answer is the cheapest
feasible schedule and the dollar savings versus doing nothing.

The LP is an idealized lower bound: it can split an appliance cycle
across non-adjacent hours and stack flexible load without a household
power cap. For schedules that keep noninterruptible appliances
(dishwasher, laundry) in one contiguous block at nameplate power, use
optimize_consecutive_cycles, which adds binary start-time variables and
keeps this LP as the documented lower bound.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import LinearConstraint, Bounds, linprog, milp

from .appliances import BY_NAME
from .provenance import provenance_block


class SchedulerInfeasibleError(RuntimeError):
    """No feasible schedule exists for the declared tasks and limits.

    Raised when the exact scheduler cannot place every noninterruptible
    cycle inside its window under the household power cap: either no
    start hour fits the cycle in its window (a deadline violation by
    construction) or the MILP solver reports the problem infeasible
    (for example a power cap below a single appliance's draw). Input
    problems such as a non-whole-hour cycle stay ValueError.
    """


@dataclass
class OptimizationResult:
    hourly_optimized: pd.Series
    cost_before: float
    cost_after: float
    savings: float
    savings_pct: float
    shifted_kwh: float
    schedule: pd.DataFrame  # appliance x hour kWh
    lower_bound_cost: float | None = None  # relaxed LP cost, MILP results only
    start_hours: dict | None = None  # noninterruptible appliance -> start hour
    # Optimizer schedules are modeled scenarios, never observations.
    provenance: dict | None = None


def optimize_load_shift(hourly: pd.Series, end_use: pd.DataFrame,
                        price_per_hour: np.ndarray,
                        flexible: dict = None,
                        window: tuple = (0, 24)) -> OptimizationResult:
    """Optimize one day (24 hourly values).

    This is the relaxed LP and the documented lower bound for the day: it
    can split an appliance cycle across non-adjacent hours and stack
    flexible load without a household power cap. For one contiguous block
    per noninterruptible appliance, use optimize_consecutive_cycles.

    hourly: 24 hourly kWh (Series, DatetimeIndex not required).
    end_use: DataFrame with per-appliance hourly kWh for the day.
    price_per_hour: 24 marginal $/kWh values.
    flexible: {appliance_name: max_kw}; defaults to all flexible
        appliances at their nameplate power.
    window: global allowed hours for flexible loads, [start, end).
    """
    from .appliances import APPLIANCES
    if flexible is None:
        flexible = {a.name: a.power_kw for a in APPLIANCES if a.flexible}
    names = list(flexible.keys())
    n_app, n_h = len(names), 24
    demand = np.array([end_use[n].sum() for n in names])
    caps = np.array([flexible[n] for n in names])

    allowed = np.zeros((n_app, n_h))
    for i, n in enumerate(names):
        w0, w1 = BY_NAME[n].window
        lo, hi = max(w0, window[0]), min(w1, window[1])
        allowed[i, lo:hi] = 1.0

    # Variables x[a,h] flattened; minimize c^T x.
    c = np.tile(price_per_hour, n_app)
    # Equality: each appliance's energy sums to its demand.
    A_eq = np.zeros((n_app, n_app * n_h))
    for i in range(n_app):
        A_eq[i, i * n_h:(i + 1) * n_h] = 1.0
    # Bounds: 0..cap inside window, 0 outside.
    bounds = []
    for i in range(n_app):
        for h in range(n_h):
            bounds.append((0.0, caps[i] * allowed[i, h]))

    res = linprog(c, A_eq=A_eq, b_eq=demand, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"LP failed: {res.message}")
    X = res.x.reshape(n_app, n_h)

    inflex = end_use.drop(columns=names, errors="ignore").to_numpy()[:24].sum(axis=1)
    opt_total = inflex + X.sum(axis=0)
    cost_before = float((hourly.to_numpy()[:24] * price_per_hour).sum())
    cost_after = float((opt_total * price_per_hour).sum())
    base_flex = end_use[names].to_numpy()[:24].T
    shifted = float(np.abs(X - base_flex).sum() / 2.0)

    idx = hourly.index[:24] if len(hourly.index) >= 24 else pd.RangeIndex(24)
    schedule = pd.DataFrame(X.T, index=idx, columns=names)
    opt_series = pd.Series(opt_total, index=idx, name="kwh")
    savings = cost_before - cost_after
    return OptimizationResult(
        hourly_optimized=opt_series,
        cost_before=cost_before,
        cost_after=cost_after,
        savings=savings,
        savings_pct=100 * savings / max(cost_before, 1e-9),
        shifted_kwh=shifted,
        schedule=schedule,
        provenance=provenance_block(
            "scenario", "current",
            "wattwise.optimize.optimize_load_shift"),
    )


def optimize_consecutive_cycles(hourly: pd.Series, end_use: pd.DataFrame,
                                price_per_hour: np.ndarray,
                                flexible: dict = None,
                                window: tuple = (0, 24),
                                noninterruptible: set = None,
                                power_cap_kw: float = None
                                ) -> OptimizationResult:
    """Schedule one day with consecutive cycles for noninterruptible loads.

    This ports the dashboard task scheduler construction to the Python
    path: each noninterruptible appliance (dishwasher, laundry by
    default) runs exactly one contiguous block at nameplate power, picked
    by binary start-time variables. Interruptible flexible loads (water
    heater) stay continuous, as in the LP. The LP from
    optimize_load_shift is kept as the documented lower bound and is
    returned on the result as lower_bound_cost.

    Cycles are whole hours: an appliance demand must be an exact multiple
    of its nameplate power (within 1e-9), otherwise ValueError. Zero
    demand appliances are skipped. power_cap_kw, when given, caps total
    household load (inflexible plus flexible) in every hour.
    """
    from .appliances import APPLIANCES
    if flexible is None:
        flexible = {a.name: a.power_kw for a in APPLIANCES if a.flexible}
    if power_cap_kw is not None and power_cap_kw <= 0:
        raise ValueError("power_cap_kw must be positive")
    names = list(flexible.keys())
    n_h = 24
    demand = np.array([end_use[n].sum() for n in names])
    caps = np.array([flexible[n] for n in names])
    if noninterruptible is None:
        ni_names = {a.name for a in APPLIANCES
                    if a.flexible and a.noninterruptible} & set(names)
    else:
        ni_names = set(noninterruptible)
        unknown = ni_names - set(names)
        if unknown:
            raise ValueError(
                f"noninterruptible appliances not in flexible: {sorted(unknown)}")

    allowed = {}
    for n in names:
        w0, w1 = BY_NAME[n].window
        allowed[n] = (max(w0, window[0]), min(w1, window[1]))

    # Cycle lengths in whole hours, and feasible start hours per appliance.
    cycles = {}
    starts = {}
    for n in ni_names:
        i = names.index(n)
        if demand[i] <= 1e-12:
            cycles[n] = 0
            starts[n] = []
            continue
        length = demand[i] / caps[i]
        if abs(length - round(length)) > 1e-9 or round(length) < 1:
            raise ValueError(
                f"{n} demand {demand[i]:.4f} kWh at {caps[i]} kW is not a "
                f"whole-hour cycle (length {length:.4f} h)")
        cycles[n] = int(round(length))
        lo, hi = allowed[n]
        feasible = [h for h in range(lo, hi - cycles[n] + 1)]
        if not feasible:
            raise SchedulerInfeasibleError(
                f"{n} has no feasible start for a {cycles[n]} h cycle "
                f"inside window [{lo}, {hi})")
        starts[n] = feasible

    # Variable layout: [start binaries s] [run binaries y] [continuous x].
    ni_active = [n for n in ni_names if cycles[n] > 0]
    int_names = [n for n in names if n not in ni_names]
    s_index, y_index, x_index = {}, {}, {}
    pos = 0
    for n in ni_active:
        s_index[n] = (pos, len(starts[n]))
        pos += len(starts[n])
    for n in ni_active:
        y_index[n] = (pos, n_h)
        pos += n_h
    for n in int_names:
        x_index[n] = (pos, n_h)
        pos += n_h
    n_var = pos

    c = np.zeros(n_var)
    for n in ni_active:
        y0, _ = y_index[n]
        i = names.index(n)
        c[y0:y0 + n_h] = price_per_hour * caps[i]
    for n in int_names:
        x0, _ = x_index[n]
        c[x0:x0 + n_h] = price_per_hour

    integrality = np.zeros(n_var)
    for n in ni_active:
        s0, m = s_index[n]
        y0, _ = y_index[n]
        integrality[s0:s0 + m] = 1
        integrality[y0:y0 + n_h] = 1

    lb = np.zeros(n_var)
    ub = np.ones(n_var)
    for n in int_names:
        x0, _ = x_index[n]
        i = names.index(n)
        lo, hi = allowed[n]
        ub[x0:x0 + n_h] = 0.0
        ub[x0 + lo:x0 + hi] = caps[i]

    rows, lbs, ubs = [], [], []
    # Exactly one start per active noninterruptible appliance.
    for n in ni_active:
        s0, m = s_index[n]
        row = np.zeros(n_var)
        row[s0:s0 + m] = 1.0
        rows.append(row)
        lbs.append(1.0)
        ubs.append(1.0)
    # Run hours follow from the chosen start: y covers the L hours after it.
    for n in ni_active:
        s0, _ = s_index[n]
        y0, _ = y_index[n]
        for h in range(n_h):
            row = np.zeros(n_var)
            row[y0 + h] = 1.0
            for k, start in enumerate(starts[n]):
                if start <= h < start + cycles[n]:
                    row[s0 + k] -= 1.0
            rows.append(row)
            lbs.append(0.0)
            ubs.append(0.0)
    # Interruptible appliances deliver their full demand.
    for n in int_names:
        x0, _ = x_index[n]
        i = names.index(n)
        row = np.zeros(n_var)
        row[x0:x0 + n_h] = 1.0
        rows.append(row)
        lbs.append(demand[i])
        ubs.append(demand[i])
    # Optional household power cap on total load per hour.
    inflex = end_use.drop(columns=names, errors="ignore").to_numpy()[:24].sum(axis=1)
    if power_cap_kw is not None:
        for h in range(n_h):
            row = np.zeros(n_var)
            for n in ni_active:
                y0, _ = y_index[n]
                i = names.index(n)
                row[y0 + h] = caps[i]
            for n in int_names:
                x0, _ = x_index[n]
                row[x0 + h] = 1.0
            rows.append(row)
            lbs.append(-np.inf)
            ubs.append(power_cap_kw - inflex[h])

    res = milp(c, constraints=LinearConstraint(np.array(rows), lbs, ubs),
               integrality=integrality, bounds=Bounds(lb, ub))
    if not res.success:
        raise SchedulerInfeasibleError(f"MILP failed: {res.message}")
    x = res.x

    X = np.zeros((len(names), n_h))
    start_hours = {}
    for n in ni_active:
        y0, _ = y_index[n]
        i = names.index(n)
        X[i] = caps[i] * np.round(x[y0:y0 + n_h])
        s0, _ = s_index[n]
        chosen = int(np.argmax(np.round(x[s0:s0 + len(starts[n])])))
        start_hours[n] = starts[n][chosen]
    for n in ni_names:
        if n not in start_hours:
            start_hours[n] = None
    for n in int_names:
        x0, _ = x_index[n]
        i = names.index(n)
        X[i] = x[x0:x0 + n_h]

    opt_total = inflex + X.sum(axis=0)
    cost_before = float((hourly.to_numpy()[:24] * price_per_hour).sum())
    cost_after = float((opt_total * price_per_hour).sum())
    base_flex = end_use[names].to_numpy()[:24].T
    shifted = float(np.abs(X - base_flex).sum() / 2.0)

    idx = hourly.index[:24] if len(hourly.index) >= 24 else pd.RangeIndex(24)
    schedule = pd.DataFrame(X.T, index=idx, columns=names)
    opt_series = pd.Series(opt_total, index=idx, name="kwh")
    savings = cost_before - cost_after
    lp = optimize_load_shift(hourly, end_use, price_per_hour,
                             flexible=flexible, window=window)
    return OptimizationResult(
        hourly_optimized=opt_series,
        cost_before=cost_before,
        cost_after=cost_after,
        savings=savings,
        savings_pct=100 * savings / max(cost_before, 1e-9),
        shifted_kwh=shifted,
        schedule=schedule,
        lower_bound_cost=lp.cost_after,
        start_hours=start_hours,
        provenance=provenance_block(
            "scenario", "current",
            "wattwise.optimize.optimize_consecutive_cycles"),
    )


def optimize_month(hourly: pd.Series, end_use: pd.DataFrame,
                   rate) -> OptimizationResult:
    """Run the daily optimizer across a month and aggregate."""
    days = pd.unique(hourly.index.date)
    total_before = total_after = shifted = 0.0
    sched_rows = []
    for d in days:
        mask = hourly.index.date == d
        h = hourly.loc[mask]
        if len(h) < 24:
            continue
        eu = end_use.loc[mask]
        prices = np.array([rate.marginal_price(ts) for ts in h.index[:24]])
        r = optimize_load_shift(h, eu, prices)
        total_before += r.cost_before
        total_after += r.cost_after
        shifted += r.shifted_kwh
        sched_rows.append(r.schedule)
    sched = pd.concat(sched_rows) if sched_rows else pd.DataFrame()
    savings = total_before - total_after
    return OptimizationResult(
        hourly_optimized=None,
        cost_before=total_before,
        cost_after=total_after,
        savings=savings,
        savings_pct=100 * savings / max(total_before, 1e-9),
        shifted_kwh=shifted,
        schedule=sched,
        provenance=provenance_block(
            "scenario", "current", "wattwise.optimize.optimize_month"),
    )


# ---------------------------------------------------------------------------
# Robust bill-aware model-predictive scheduling (WW5)
#
# The day-ahead optimizers above plan once against one load picture.
# This layer replans every hour: at each step it solves a scenario
# program over a look-ahead window, implements only the first hour,
# then replans from the updated state. The bill in each forecast-error
# scenario is energy charges plus a declared peak-demand charge, and
# the objective blends the mean bill with the conditional value at
# risk (CVaR) of the bill, so a schedule that only looks cheap on the
# mean forecast pays for the peak it sets when the inflexible load
# lands high. Terminal energy constraints keep a short planning
# window from stranding demand the remaining window cannot deliver,
# and comfort constraints (minimum cumulative energy by a declared
# hour) plus one contiguous block per cycle appliance hold in every
# plan. Nothing here controls a device; schedules are modeled
# scenarios, and the seeded demo is a labeled simulation.
# ---------------------------------------------------------------------------

import time as _time
from dataclasses import dataclass as _dataclass


@_dataclass(frozen=True)
class MPCAppliance:
    """One flexible load under model-predictive scheduling.

    demand_kwh must be delivered inside window [start, end).
    cycle_hours, when set, makes the load noninterruptible: one
    contiguous block at demand_kwh / cycle_hours kW. comfort_by_hour
    with comfort_min_kwh declares a service floor: at least that much
    cumulative energy by that hour (for a cycle load the floor is
    either zero or the full demand, meaning the cycle completes by
    then).
    """

    name: str
    demand_kwh: float
    max_kw: float
    window: tuple = (0, 24)
    cycle_hours: int | None = None
    comfort_by_hour: int | None = None
    comfort_min_kwh: float = 0.0


@_dataclass
class MPCProblem:
    """A declared scheduling problem shared by every policy.

    forecast_scenarios is an (n_scenarios, n_hours) array of
    inflexible-load forecasts in kW; its mean is the deterministic
    forecast. peak_charge_per_kw is a declared scenario parameter
    (dollars per kW of realized peak over the horizon), not a tariff
    claim. overnight_slots declares which hours the fixed overnight
    benchmark prefers. cvar_weight blends mean bill (0) toward CVaR
    of bill (1) at level cvar_alpha for the robust policy.
    """

    appliances: tuple
    price_per_hour: np.ndarray
    forecast_scenarios: np.ndarray
    peak_charge_per_kw: float = 0.0
    planning_horizon: int = 10
    overnight_slots: tuple = (0, 1, 2, 3, 4, 5)
    flexible_cap_kw: float | None = None
    cvar_alpha: float = 0.8
    cvar_weight: float = 0.5

    def __post_init__(self):
        self.price_per_hour = np.asarray(self.price_per_hour, dtype=float)
        self.forecast_scenarios = np.asarray(
            self.forecast_scenarios, dtype=float)
        if self.forecast_scenarios.ndim != 2:
            raise ValueError("forecast_scenarios must be 2-D")
        n_hours = len(self.price_per_hour)
        if self.forecast_scenarios.shape[1] != n_hours:
            raise ValueError("forecast_scenarios width must match prices")
        if not 0.0 < self.cvar_alpha < 1.0:
            raise ValueError("cvar_alpha must lie in (0, 1)")
        if not 0.0 <= self.cvar_weight <= 1.0:
            raise ValueError("cvar_weight must lie in [0, 1]")
        if self.planning_horizon < 1:
            raise ValueError("planning_horizon must be positive")
        names = [a.name for a in self.appliances]
        if len(set(names)) != len(names):
            raise ValueError("appliance names must be unique")
        for app in self.appliances:
            lo, hi = app.window
            if not 0 <= lo < hi <= n_hours:
                raise ValueError(f"{app.name}: window outside horizon")
            if app.demand_kwh < 0 or app.max_kw <= 0:
                raise ValueError(f"{app.name}: bad demand or max_kw")
            if app.cycle_hours is not None:
                if app.cycle_hours < 1 or app.cycle_hours > hi - lo:
                    raise ValueError(f"{app.name}: cycle does not fit window")
                if app.demand_kwh / app.cycle_hours > app.max_kw + 1e-12:
                    raise ValueError(f"{app.name}: cycle power above max_kw")
                if app.comfort_min_kwh not in (0.0, app.demand_kwh):
                    raise ValueError(
                        f"{app.name}: cycle comfort floor must be zero "
                        "or the full demand")
            elif app.demand_kwh > app.max_kw * (hi - lo) + 1e-12:
                raise ValueError(f"{app.name}: demand cannot fit window")
            if app.comfort_by_hour is not None and not (
                    0 < app.comfort_by_hour <= n_hours):
                raise ValueError(f"{app.name}: comfort hour outside horizon")
            if not 0.0 <= app.comfort_min_kwh <= app.demand_kwh:
                raise ValueError(f"{app.name}: comfort floor above demand")

    @property
    def n_hours(self):
        return len(self.price_per_hour)

    @property
    def forecast_mean(self):
        return self.forecast_scenarios.mean(axis=0)

    def service_constraints(self):
        """Fingerprint of the demand/service constraints every policy
        shares, so a benchmark can prove the comparison is identical."""
        return repr((
            tuple((a.name, a.demand_kwh, a.max_kw, a.window,
                   a.cycle_hours, a.comfort_by_hour, a.comfort_min_kwh)
                  for a in self.appliances),
            self.flexible_cap_kw,
        ))


def cvar(values, alpha):
    """Empirical conditional value at risk of a sample at level alpha.

    Exact evaluation of min_eta eta + mean(max(values - eta, 0)) /
    (1 - alpha) over the sample breakpoints.
    """
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        raise ValueError("cvar needs at least one value")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    return float(min(
        eta + np.maximum(values - eta, 0.0).mean() / (1.0 - alpha)
        for eta in values))


def _mpc_plan(problem, t, delivered, cycle_remaining, scenarios,
              cvar_weight, realized_peak_kw):
    """Solve one rolling-horizon scenario program starting at hour t.

    Returns {name: planned kWh per hour over the planning window}.
    Terminal constraints require the plan to deliver at least the
    demand that the window after the planning horizon cannot still
    deliver, so replanning can never strand a load.
    """
    n_hours = problem.n_hours
    e = min(t + problem.planning_horizon, n_hours)
    width = e - t
    price = problem.price_per_hour[t:e]
    n_scen = len(scenarios)

    index = {}
    integrality = []
    lb = []
    ub = []
    cost = []

    def add_var(key, lo, hi, coeff, integer=False):
        index[key] = len(cost)
        lb.append(lo)
        ub.append(hi)
        cost.append(coeff)
        integrality.append(1 if integer else 0)

    mean_weight = 1.0 - cvar_weight
    for app in problem.appliances:
        lo_w, hi_w = app.window
        if app.cycle_hours is not None:
            power = app.demand_kwh / app.cycle_hours
            remaining = cycle_remaining[app.name]
            for h in range(t, e):
                if remaining > 0:
                    fixed = 1.0 if h < t + remaining else 0.0
                    add_var(("y", app.name, h), fixed, fixed,
                            mean_weight * price[h - t] * power,
                            integer=True)
                elif delivered[app.name] >= app.demand_kwh - 1e-12:
                    add_var(("y", app.name, h), 0.0, 0.0, 0.0, integer=True)
                else:
                    add_var(("y", app.name, h), 0.0,
                            1.0 if lo_w <= h < hi_w else 0.0,
                            mean_weight * price[h - t] * power,
                            integer=True)
            if remaining == 0 and delivered[app.name] < app.demand_kwh - 1e-12:
                last_start = min(hi_w - app.cycle_hours, e - 1)
                for s in range(max(t, lo_w), last_start + 1):
                    add_var(("start", app.name, s), 0.0, 1.0, 0.0,
                            integer=True)
        else:
            for h in range(t, e):
                add_var(("x", app.name, h), 0.0,
                        app.max_kw if lo_w <= h < hi_w else 0.0,
                        mean_weight * price[h - t])
    for s in range(n_scen):
        add_var(("peak", s), 0.0, np.inf,
                mean_weight * problem.peak_charge_per_kw / n_scen)
    for s in range(n_scen):
        add_var(("u", s), 0.0, np.inf,
                cvar_weight / ((1.0 - problem.cvar_alpha) * n_scen))
    add_var(("eta",), -np.inf, np.inf, cvar_weight)
    n_var = len(cost)

    rows, row_lb, row_ub = [], [], []

    def add_row(entries, lo, hi):
        row = np.zeros(n_var)
        for key, coeff in entries:
            row[index[key]] += coeff
        rows.append(row)
        row_lb.append(lo)
        row_ub.append(hi)

    def flex_entries(h):
        entries = []
        for app in problem.appliances:
            if app.cycle_hours is not None:
                power = app.demand_kwh / app.cycle_hours
                entries.append((("y", app.name, h), power))
            else:
                entries.append((("x", app.name, h), 1.0))
        return entries

    def planned_entries(app, upto):
        entries = []
        for h in range(t, min(upto, e)):
            if app.cycle_hours is not None:
                power = app.demand_kwh / app.cycle_hours
                entries.append((("y", app.name, h), power))
            else:
                entries.append((("x", app.name, h), 1.0))
        return entries

    for app in problem.appliances:
        lo_w, hi_w = app.window
        remaining_demand = app.demand_kwh - delivered[app.name]
        if app.cycle_hours is not None:
            power = app.demand_kwh / app.cycle_hours
            starts = [s for s in range(t, e)
                      if ("start", app.name, s) in index]
            if starts or (cycle_remaining[app.name] == 0
                          and remaining_demand > 1e-12):
                # Run hours follow from the chosen start, if any.
                for h in range(t, e):
                    entries = [(("y", app.name, h), 1.0)]
                    entries += [(("start", app.name, s), -1.0)
                                for s in starts
                                if s <= h < s + app.cycle_hours]
                    add_row(entries, 0.0, 0.0)
                # Terminal energy: planned delivery, plus what a later
                # start could still deliver, plus the forced
                # continuation of a cycle started inside the window,
                # must cover the full demand.
                later_fits = any(
                    s + app.cycle_hours <= hi_w
                    for s in range(max(e, lo_w), hi_w))
                entries = planned_entries(app, e)
                entries += [(("start", app.name, s),
                             power * max(0, s + app.cycle_hours - e)
                             - (app.demand_kwh if later_fits else 0.0))
                            for s in starts]
                # The constant later-start term moves to the bound:
                # planned + sum_s coeff_s start_s >= demand - later.
                later = app.demand_kwh if later_fits else 0.0
                add_row(entries, remaining_demand - later, np.inf)
                # At most one start, ever.
                if starts:
                    add_row([(("start", app.name, s), 1.0)
                             for s in starts], -np.inf, 1.0)
                # Comfort: the cycle completes by the comfort hour, in
                # this window or from a later start that still can.
                # Starting too late forfeits the later-start option.
                if (app.comfort_by_hour is not None
                        and app.comfort_min_kwh > 0):
                    later_comfort = any(
                        s + app.cycle_hours <= app.comfort_by_hour
                        for s in range(max(e, lo_w), hi_w))
                    entries = [(("start", app.name, s),
                                1.0 if s + app.cycle_hours
                                <= app.comfort_by_hour else -1.0)
                               for s in starts]
                    add_row(entries,
                            0.0 if later_comfort else 1.0, np.inf)
            elif cycle_remaining[app.name] > 0:
                if (app.comfort_by_hour is not None
                        and app.comfort_min_kwh > 0
                        and t + cycle_remaining[app.name]
                        > app.comfort_by_hour):
                    raise SchedulerInfeasibleError(
                        f"{app.name} cycle cannot meet its comfort hour")
        else:
            # Never plan more than the remaining demand.
            add_row(planned_entries(app, e), -np.inf, remaining_demand)
            # Terminal energy: deliver at least what the window after
            # the planning horizon cannot still deliver.
            slots_after = max(0, hi_w - max(e, lo_w))
            deliverable_after = app.max_kw * slots_after
            add_row(planned_entries(app, e),
                    remaining_demand - deliverable_after, np.inf)
            # Comfort floor, with the same terminal carryover logic.
            if app.comfort_by_hour is not None and app.comfort_min_kwh > 0:
                upto = min(app.comfort_by_hour, e)
                slots_between = max(
                    0, min(app.comfort_by_hour, hi_w) - max(e, lo_w))
                deliverable_between = app.max_kw * slots_between
                add_row(planned_entries(app, upto),
                        app.comfort_min_kwh - delivered[app.name]
                        - deliverable_between, np.inf)

    if problem.flexible_cap_kw is not None:
        for h in range(t, e):
            add_row(flex_entries(h), -np.inf, problem.flexible_cap_kw)

    # Scenario bills and peaks. The peak already realized is sunk and
    # floors every scenario peak, so replanning prices carryover.
    for s in range(n_scen):
        inflex = scenarios[s]
        for h in range(t, e):
            entries = [(("peak", s), 1.0)]
            entries += [(key, -coeff) for key, coeff in flex_entries(h)]
            add_row(entries, inflex[h - t], np.inf)
        add_row([(("peak", s), 1.0)], realized_peak_kw, np.inf)
        const = float((price * inflex).sum())
        entries = [(("u", s), 1.0), (("eta",), 1.0),
                   (("peak", s), -problem.peak_charge_per_kw)]
        for h in range(t, e):
            entries += [(key, -price[h - t] * coeff)
                        for key, coeff in flex_entries(h)]
        add_row(entries, const, np.inf)

    res = milp(np.array(cost),
               constraints=LinearConstraint(
                   np.array(rows), np.array(row_lb), np.array(row_ub)),
               integrality=np.array(integrality),
               bounds=Bounds(np.array(lb), np.array(ub)))
    if not res.success:
        raise SchedulerInfeasibleError(
            f"model-predictive plan at hour {t} failed: {res.message}")
    plan = {}
    for app in problem.appliances:
        values = np.zeros(width)
        for h in range(t, e):
            if app.cycle_hours is not None:
                power = app.demand_kwh / app.cycle_hours
                values[h - t] = power * round(
                    res.x[index[("y", app.name, h)]])
            else:
                values[h - t] = res.x[index[("x", app.name, h)]]
        plan[app.name] = values
    return plan


def _run_rolling(problem, actual_inflexible, scenarios, cvar_weight):
    schedule = {a.name: np.zeros(problem.n_hours)
                for a in problem.appliances}
    delivered = {a.name: 0.0 for a in problem.appliances}
    cycle_remaining = {a.name: 0 for a in problem.appliances}
    for t in range(problem.n_hours):
        e = min(t + problem.planning_horizon, problem.n_hours)
        flex_so_far = sum(schedule[a.name][:t] for a in problem.appliances)
        realized_peak = (float((actual_inflexible[:t] + flex_so_far).max())
                         if t else 0.0)
        plan = _mpc_plan(problem, t, delivered, cycle_remaining,
                         scenarios[:, t:e], cvar_weight, realized_peak)
        for app in problem.appliances:
            value = float(plan[app.name][0])
            if app.cycle_hours is not None:
                power = app.demand_kwh / app.cycle_hours
                value = power if value > power / 2 else 0.0
                if value > 0 and cycle_remaining[app.name] == 0 \
                        and delivered[app.name] < app.demand_kwh - 1e-12:
                    cycle_remaining[app.name] = app.cycle_hours
                if cycle_remaining[app.name] > 0:
                    cycle_remaining[app.name] -= 1
            else:
                value = min(max(value, 0.0), app.max_kw)
                # Snap solver dust on the final delivery so energy
                # conservation is exact, never approximate.
                remaining = app.demand_kwh - delivered[app.name]
                if abs(value - remaining) < 1e-9:
                    value = remaining
                elif value < 1e-12:
                    value = 0.0
            schedule[app.name][t] = value
            delivered[app.name] += value
    return schedule


def _run_fixed_overnight(problem):
    schedule = {a.name: np.zeros(problem.n_hours)
                for a in problem.appliances}
    flex_total = np.zeros(problem.n_hours)
    overnight = [h for h in problem.overnight_slots
                 if 0 <= h < problem.n_hours]
    cap = problem.flexible_cap_kw

    def fits(hours, power):
        return cap is None or all(
            flex_total[h] + power <= cap + 1e-12 for h in hours)

    for app in problem.appliances:
        lo_w, hi_w = app.window
        if app.cycle_hours is not None:
            power = app.demand_kwh / app.cycle_hours
            starts = [s for s in overnight
                      if lo_w <= s and s + app.cycle_hours <= hi_w]
            starts += [s for s in range(lo_w, hi_w - app.cycle_hours + 1)
                       if s not in starts]
            placed = False
            for s in starts:
                hours = list(range(s, s + app.cycle_hours))
                if app.comfort_by_hour is not None \
                        and app.comfort_min_kwh > 0 \
                        and s + app.cycle_hours > app.comfort_by_hour:
                    continue
                if fits(hours, power):
                    for h in hours:
                        schedule[app.name][h] = power
                        flex_total[h] += power
                    placed = True
                    break
            if not placed:
                raise SchedulerInfeasibleError(
                    f"fixed overnight cannot place {app.name}")
        else:
            ordered = [h for h in overnight if lo_w <= h < hi_w]
            ordered += [h for h in range(lo_w, hi_w) if h not in ordered]
            # Comfort floor first, in the same overnight-first order,
            # then the rest of the demand.
            passes = []
            if app.comfort_by_hour is not None and app.comfort_min_kwh > 0:
                passes.append(([h for h in ordered
                                if h < app.comfort_by_hour],
                               app.comfort_min_kwh))
            passes.append((ordered, app.demand_kwh))
            delivered = 0.0
            for hours, target in passes:
                for h in hours:
                    if delivered >= target - 1e-12:
                        break
                    room = app.max_kw - schedule[app.name][h]
                    if cap is not None:
                        room = min(room, cap - flex_total[h])
                    take = min(room, target - delivered)
                    if take > 0:
                        schedule[app.name][h] += take
                        flex_total[h] += take
                        delivered += take
            if delivered < app.demand_kwh - 1e-9:
                raise SchedulerInfeasibleError(
                    f"fixed overnight cannot place {app.name}")
    return schedule


def evaluate_mpc_schedule(problem, schedule, actual_inflexible):
    """Out-of-sample bill and violations of one realized schedule."""
    actual = np.asarray(actual_inflexible, dtype=float)
    flex = sum(np.asarray(schedule[a.name], dtype=float)
               for a in problem.appliances)
    total = actual + flex
    residual = 0.0
    cycle_violations = comfort_violations = window_violations = 0
    cap_violations = 0
    for app in problem.appliances:
        x = np.asarray(schedule[app.name], dtype=float)
        residual = max(residual, abs(float(x.sum()) - app.demand_kwh))
        lo_w, hi_w = app.window
        window_violations += int((np.abs(x[:lo_w]) > 1e-9).sum()
                                 + (np.abs(x[hi_w:]) > 1e-9).sum())
        if app.comfort_by_hour is not None and app.comfort_min_kwh > 0:
            if x[:app.comfort_by_hour].sum() < app.comfort_min_kwh - 1e-9:
                comfort_violations += 1
        if app.cycle_hours is not None and app.demand_kwh > 0:
            on = np.flatnonzero(x > 1e-9)
            power = app.demand_kwh / app.cycle_hours
            if (len(on) != app.cycle_hours
                    or on[-1] - on[0] != app.cycle_hours - 1
                    or not np.allclose(x[on], power, atol=1e-9)):
                cycle_violations += 1
    if problem.flexible_cap_kw is not None:
        cap_violations = int(
            (flex > problem.flexible_cap_kw + 1e-9).sum())
    return {
        "bill_usd": float((problem.price_per_hour * total).sum()
                          + problem.peak_charge_per_kw * total.max()),
        "peak_kw": float(total.max()),
        "energy_residual_kwh": float(residual),
        "cycle_violations": cycle_violations,
        "comfort_violations": comfort_violations,
        "window_violations": window_violations,
        "cap_violations": cap_violations,
    }


def run_mpc_benchmark(problem, actual_inflexible):
    """Compare robust, deterministic and fixed overnight policies.

    Every policy faces the identical demand and service constraints
    and is scored out of sample on the same realized inflexible load.
    The deterministic policy replans on the forecast mean only; the
    robust policy replans on the full forecast-error scenario set
    with the declared CVaR blend; the fixed overnight policy never
    replans. Compute time is measured per policy.
    """
    actual = np.asarray(actual_inflexible, dtype=float)
    if len(actual) != problem.n_hours:
        raise ValueError("actual_inflexible length must match horizon")
    runners = {
        "robust_mpc": lambda: _run_rolling(
            problem, actual, problem.forecast_scenarios,
            problem.cvar_weight),
        "deterministic_mpc": lambda: _run_rolling(
            problem, actual, problem.forecast_mean[None, :], 0.0),
        "fixed_overnight": lambda: _run_fixed_overnight(problem),
    }
    results = {}
    for name, run in runners.items():
        start = _time.perf_counter()
        schedule = run()
        elapsed = _time.perf_counter() - start
        outcome = evaluate_mpc_schedule(problem, schedule, actual)
        outcome.update({
            "schedule": schedule,
            "compute_seconds": elapsed,
            "service_constraints": problem.service_constraints(),
        })
        results[name] = outcome
    return results


def seeded_mpc_demo(n_scenarios=20, seed=20261217):
    """Seeded simulation of the three policies under forecast error.

    Every number is a simulation on invented loads with a declared
    peak-charge parameter; the demo is labeled as such and supports
    no household claim. Actual inflexible loads are drawn
    independently of the forecast scenarios, so bills are genuinely
    out of sample.
    """
    rng = np.random.default_rng(seed)
    hours = np.arange(24)
    price = np.where((hours >= 15) & (hours < 19), 0.30,
                     np.where(hours < 6, 0.12, 0.18))
    base = (0.35
            + 0.55 * np.exp(-0.5 * ((hours - 7.5) / 1.6) ** 2)
            + 1.15 * np.exp(-0.5 * ((hours - 18.0) / 2.0) ** 2)
            + 0.25 * np.exp(-0.5 * ((hours - 13.0) / 2.5) ** 2))
    sigma = np.where((hours >= 15) & (hours < 20), 0.35,
                     np.where((hours >= 6) & (hours < 10), 0.25, 0.12))
    appliances = (
        MPCAppliance("dishwasher", demand_kwh=2.2, max_kw=1.1,
                     window=(0, 24), cycle_hours=2,
                     comfort_by_hour=23, comfort_min_kwh=2.2),
        MPCAppliance("laundry", demand_kwh=3.0, max_kw=1.5,
                     window=(0, 24), cycle_hours=2,
                     comfort_by_hour=23, comfort_min_kwh=3.0),
        MPCAppliance("water_heater", demand_kwh=4.0, max_kw=2.0,
                     window=(0, 24), comfort_by_hour=7,
                     comfort_min_kwh=2.0),
        MPCAppliance("ev", demand_kwh=6.0, max_kw=2.0,
                     window=(0, 24), comfort_by_hour=7,
                     comfort_min_kwh=6.0),
    )
    totals = {}
    forecast_errors = []
    fingerprints = set()
    for _ in range(n_scenarios):
        forecast = base * float(rng.uniform(0.85, 1.2))
        scenarios = forecast * np.exp(
            rng.normal(0.0, sigma, size=(8, 24)))
        actual = forecast * np.exp(rng.normal(0.0, sigma))
        forecast_errors.append(float(np.abs(actual - forecast).sum()))
        problem = MPCProblem(
            appliances=appliances,
            price_per_hour=price,
            forecast_scenarios=scenarios,
            peak_charge_per_kw=1.50,
            planning_horizon=10,
            overnight_slots=(0, 1, 2, 3, 4, 5),
            flexible_cap_kw=4.0,
            cvar_alpha=0.8,
            cvar_weight=0.5,
        )
        results = run_mpc_benchmark(problem, actual)
        for name, outcome in results.items():
            fingerprints.add(outcome["service_constraints"])
            agg = totals.setdefault(name, {
                "bills": [], "compute": [], "max_residual": 0.0,
                "cycle_violations": 0, "comfort_violations": 0,
                "window_violations": 0, "cap_violations": 0,
                "peaks": [],
            })
            agg["bills"].append(outcome["bill_usd"])
            agg["peaks"].append(outcome["peak_kw"])
            agg["compute"].append(outcome["compute_seconds"])
            agg["max_residual"] = max(
                agg["max_residual"], outcome["energy_residual_kwh"])
            for key in ("cycle_violations", "comfort_violations",
                        "window_violations", "cap_violations"):
                agg[key] += outcome[key]
    policies = {}
    for name, agg in totals.items():
        policies[name] = {
            "mean_bill_usd": float(np.mean(agg["bills"])),
            "max_bill_usd": float(np.max(agg["bills"])),
            "mean_peak_kw": float(np.mean(agg["peaks"])),
            "mean_compute_seconds": float(np.mean(agg["compute"])),
            "max_energy_residual_kwh": agg["max_residual"],
            "cycle_violations": agg["cycle_violations"],
            "comfort_violations": agg["comfort_violations"],
            "window_violations": agg["window_violations"],
            "cap_violations": agg["cap_violations"],
        }
    return {
        "label": "seeded simulation demo, invented loads, declared "
                 "peak-charge parameter, not household data",
        "n_scenarios": n_scenarios,
        "seed": seed,
        "mean_forecast_error_kwh": float(np.mean(forecast_errors)),
        "identical_service_constraints": len(fingerprints) == 1,
        "policies": policies,
        "provenance": provenance_block(
            "demo", "historical",
            "wattwise.optimize.seeded_mpc_demo"),
    }
