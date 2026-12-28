"""Tariff choice on a household's own meter history, with a guard.

`wattwise.tariff_sweep` replays one household's year under the PSEG
plans. This module generalizes the question every household asks,
"should I switch plans?", to any tariffs declared through the
`wattwise.household` interface (flat, time-of-use, PSEG Rate 194, or
any object with `name`, `marginal_price(timestamp)` and
`fixed_charge(days)`), priced on the household's own interval file.

Three rules keep the answer honest:

1. Exact reproduction guard. When billed amounts are supplied, the
   current tariff must first reproduce those bills on the periods
   the intervals fully cover, within a declared tolerance. A tariff
   that cannot reproduce the bills it supposedly produced is
   misdeclared (wrong rate, wrong peak window, missing charge), and
   a switch recommendation built on it would inherit the error, so
   the recommendation is withheld and the numbers are labeled
   untrusted. With no usable billed periods the comparison still
   runs, labeled unverified.
2. Coverage accounting. A billing period is scored only when the
   intervals cover every expected slot on the meter's own cadence
   (`wattwise.household.interval_coverage`). Partial periods are
   listed with their coverage and excluded, never priced as if the
   missing slots used no energy. With no bills at all, the observed
   span is priced and its coverage is reported alongside.
3. Regret, not just totals. Alongside each tariff's total, the
   report carries per-period regret against the cheapest tariff
   that period, the worst-period regret (the minimax view), win
   counts, leave-one-period-out winner stability, a seeded
   period-resampling distribution of the winner and of savings
   against the current tariff, exact break-even scales for the
   candidate's energy prices and for household usage, and totals
   under declared energy-price scales. Periods are resampled as
   whole blocks because months are the unit a household actually
   pays; the resampling is descriptive over the observed periods,
   not a forecast of future ones.

Nothing here invents usage: every dollar is the household's recorded
intervals priced at declared rates, plus each tariff's fixed charge
for the scored days. Taxes, adjustments and eligibility rules that
the tariff interface does not model sit outside the comparison, and
the guard residual is exactly where they would show up.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .household import (SchemaError, _price_series, _validate_bills_frame,
                        _validate_series, interval_coverage)

__all__ = ["TariffChoice", "compare_tariffs", "TARIFF_CHOICE_SCHEMA"]

TARIFF_CHOICE_SCHEMA = "wattwise-tariff-choice/1"

_PRICE_SCALES = (0.8, 0.9, 1.0, 1.1, 1.2)


def _checked_number(name, value, *, allow_zero=True):
    if isinstance(value, bool) or not isinstance(
            value, (int, float, np.integer, np.floating)):
        raise SchemaError(f"{name} must be a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value) or value < 0 \
            or (not allow_zero and value == 0):
        raise SchemaError(
            f"{name} must be finite and "
            f"{'positive' if not allow_zero else 'nonnegative'}")
    return value


def _validate_intervals(intervals) -> pd.DataFrame:
    if not isinstance(intervals, pd.DataFrame) \
            or list(intervals.columns) != ["kwh"] \
            or not isinstance(intervals.index, pd.DatetimeIndex) \
            or intervals.empty:
        raise SchemaError(
            "intervals must be a validated interval frame with "
            "exactly one kwh column; see load_household_intervals")
    if intervals.index.tz is not None:
        raise SchemaError(
            "interval timestamps must be local wall time with "
            "no UTC offset")
    dtype = intervals["kwh"].dtype
    if dtype == bool or not pd.api.types.is_numeric_dtype(dtype):
        raise SchemaError(
            f"interval kwh must be numeric, got dtype {dtype}; "
            "strings and booleans are not coerced")
    return _validate_series(intervals)


def _tariff_name(tariff) -> str:
    name = getattr(tariff, "name", None)
    if not isinstance(name, str) or not name.strip():
        raise SchemaError(
            "every tariff needs a nonempty name so the report can "
            "attribute each total to a plan")
    for method in ("marginal_price", "fixed_charge"):
        if not callable(getattr(tariff, method, None)):
            raise SchemaError(
                f"tariff {name!r} must provide {method}(); see the "
                "tariff interface in wattwise.household")
    return name.strip()


def _fixed_charge(tariff, days: int) -> float:
    value = tariff.fixed_charge(days)
    if isinstance(value, bool) or not isinstance(
            value, (int, float, np.integer, np.floating)) \
            or not math.isfinite(float(value)) or float(value) < 0:
        raise SchemaError(
            f"tariff {getattr(tariff, 'name', tariff)!r} fixed "
            f"charge for {days} days must be finite and "
            f"nonnegative, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class TariffChoice:
    """Result of `compare_tariffs`; `to_dict` is the report form."""

    report: dict

    @property
    def recommendation(self):
        return self.report["recommendation"]

    @property
    def guard_status(self) -> str:
        return self.report["guard"]["status"]

    def to_dict(self) -> dict:
        return self.report


def compare_tariffs(intervals, tariffs, *, current_index: int = 0,
                    bills=None, tolerance_usd: float = 0.01,
                    bootstrap_resamples: int = 2000,
                    seed: int = 20261228) -> TariffChoice:
    """Compare tariffs on one household's recorded intervals.

    `tariffs` holds at least two tariffs; `tariffs[current_index]`
    is the plan the household is on now and the one the
    reproduction guard checks against `bills` (a bill frame in the
    `load_household_bills` schema, or None). `tolerance_usd` is the
    largest per-period absolute reconstruction error the guard
    accepts; the default is one cent, and a household whose tariff
    model omits taxes should declare a tolerance that says so
    rather than read a withheld verdict as a defect.
    """
    iv = _validate_intervals(intervals)
    tariffs = list(tariffs)
    if len(tariffs) < 2:
        raise SchemaError(
            "tariff choice needs at least two tariffs: the current "
            "plan and one candidate")
    names = [_tariff_name(t) for t in tariffs]
    if len(set(names)) != len(names):
        raise SchemaError(
            f"tariff names must be unique so totals stay "
            f"attributed; got {names}")
    if isinstance(current_index, bool) \
            or not isinstance(current_index, (int, np.integer)) \
            or not 0 <= int(current_index) < len(tariffs):
        raise SchemaError(
            f"current_index must select one of the {len(tariffs)} "
            f"tariffs, got {current_index!r}")
    current_index = int(current_index)
    tolerance = _checked_number("tolerance_usd", tolerance_usd)
    if isinstance(bootstrap_resamples, bool) \
            or not isinstance(bootstrap_resamples, (int, np.integer)) \
            or not 0 <= int(bootstrap_resamples) <= 100_000:
        raise SchemaError(
            "bootstrap_resamples must be a whole number in "
            "0..100000")
    bootstrap_resamples = int(bootstrap_resamples)
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) \
            or int(seed) < 0:
        raise SchemaError("seed must be a nonnegative whole number")
    if bills is not None:
        _validate_bills_frame(bills)
        bills = bills.sort_values("period_start").reset_index(drop=True)

    prices = [_price_series(iv, t) for t in tariffs]
    kwh = iv["kwh"].to_numpy(dtype=float)

    # Scored windows: fully covered bill periods when bills are
    # supplied, otherwise the single observed span.
    windows = []
    excluded = []
    if bills is not None:
        for row in bills.itertuples():
            coverage = interval_coverage(iv, row.period_start,
                                         row.period_end)
            window = {
                "period_start": str(row.period_start.date()),
                "period_end": str(row.period_end.date()),
                "days": int((row.period_end - row.period_start).days),
                "billed_kwh": (None if pd.isna(row.kwh)
                               else float(row.kwh)),
                "billed_usd": (None if pd.isna(row.bill_usd)
                               else float(row.bill_usd)),
                "coverage": coverage,
                "_mask": np.asarray(
                    (iv.index >= row.period_start)
                    & (iv.index < row.period_end)),
            }
            if coverage["complete"] is True:
                windows.append(window)
            else:
                excluded.append(window)
        basis = "fully covered billed periods"
    else:
        first, last = iv.index.min(), iv.index.max()
        windows.append({
            "period_start": str(first.date()),
            "period_end": str(last.date()),
            "days": int((last.date() - first.date()).days + 1),
            "billed_kwh": None, "billed_usd": None,
            "coverage": interval_coverage(iv),
            "_mask": np.ones(len(iv), dtype=bool),
        })
        basis = "observed interval span (no bills supplied)"
    if not windows:
        raise SchemaError(
            "no billed period is fully covered by the intervals, "
            "so there is nothing honest to score; check that the "
            "interval export spans the billed periods")

    # Per-window energy and fixed charges per tariff. Totals are
    # sums over scored windows only; excluded periods contribute
    # nothing rather than a partial price.
    n_tariffs = len(tariffs)
    energy = np.zeros((len(windows), n_tariffs))
    fixed = np.zeros((len(windows), n_tariffs))
    for w, window in enumerate(windows):
        mask = window["_mask"]
        for t, tariff in enumerate(tariffs):
            energy[w, t] = float(
                (kwh[mask] * prices[t].to_numpy()[mask]).sum())
            fixed[w, t] = _fixed_charge(tariff, window["days"])
    cost = energy + fixed
    totals = cost.sum(axis=0)
    scored_days = int(sum(w["days"] for w in windows))
    scored_kwh = float(sum(kwh[w["_mask"]].sum() for w in windows))

    # Reproduction guard on the current tariff.
    guard_errors = []
    for w, window in enumerate(windows):
        if window["billed_usd"] is not None:
            guard_errors.append({
                "period_start": window["period_start"],
                "period_end": window["period_end"],
                "billed_usd": window["billed_usd"],
                "reconstructed_usd": float(cost[w, current_index]),
                "error_usd": float(cost[w, current_index]
                                   - window["billed_usd"]),
            })
    if guard_errors:
        max_abs = max(abs(e["error_usd"]) for e in guard_errors)
        guard_status = "passed" if max_abs <= tolerance else "failed"
    else:
        max_abs = None
        guard_status = "unverified"
    guard = {
        "status": guard_status,
        "current_tariff": names[current_index],
        "tolerance_usd": tolerance,
        "periods_checked": len(guard_errors),
        "max_abs_error_usd": max_abs,
        "mean_signed_error_usd": (
            None if not guard_errors else float(np.mean(
                [e["error_usd"] for e in guard_errors]))),
        "periods": guard_errors,
        "note": (
            "The current tariff must reproduce the household's own "
            "bills on fully covered periods before a switch "
            "recommendation is trusted. A failed guard usually "
            "means a misdeclared rate or peak window, or charges "
            "the tariff interface does not model, such as taxes; "
            "declare a tolerance that covers those, or fix the "
            "tariff, rather than acting on the comparison."),
    }

    # Regret against the cheapest tariff each window.
    best_each = cost.min(axis=1, keepdims=True)
    regret = cost - best_each
    winner = int(np.argmin(totals))
    current_total = float(totals[current_index])

    tariff_rows = []
    for t, name in enumerate(names):
        worst = int(np.argmax(regret[:, t]))
        tariff_rows.append({
            "name": name,
            "is_current": t == current_index,
            "total_usd": float(totals[t]),
            "energy_usd": float(energy[:, t].sum()),
            "fixed_usd": float(fixed[:, t].sum()),
            "usd_per_day": float(totals[t] / scored_days),
            "savings_vs_current_usd": float(current_total - totals[t]),
            "savings_vs_current_pct": (
                None if current_total == 0 else float(
                    100.0 * (current_total - totals[t]) / current_total)),
            "period_wins": int((cost[:, t] == best_each[:, 0]).sum()),
            "mean_period_regret_usd": float(regret[:, t].mean()),
            "worst_period_regret_usd": float(regret[worst, t]),
            "worst_period": {
                "period_start": windows[worst]["period_start"],
                "period_end": windows[worst]["period_end"],
            },
            "break_even_energy_price_scale_vs_current":
                _price_break_even(current_total, energy[:, t].sum(),
                                  fixed[:, t].sum())
                if t != current_index else None,
            "break_even_usage_scale_vs_current": _usage_break_even(
                energy[:, current_index].sum(), fixed[:, current_index].sum(),
                energy[:, t].sum(), fixed[:, t].sum())
            if t != current_index else None,
            "total_usd_at_energy_price_scales": {
                f"{scale:.1f}": float(scale * energy[:, t].sum()
                                       + fixed[:, t].sum())
                for scale in _PRICE_SCALES
            },
        })
    minimax = int(np.argmin(regret.max(axis=0)))

    # Leave-one-window-out winner stability.
    loo = None
    if len(windows) >= 2:
        stable = 0
        for w in range(len(windows)):
            rest = np.delete(cost, w, axis=0).sum(axis=0)
            stable += int(int(np.argmin(rest)) == winner)
        loo = {"windows": len(windows), "winner_unchanged": stable}

    # Seeded resampling of whole windows.
    bootstrap = None
    if len(windows) >= 3 and bootstrap_resamples > 0:
        rng = np.random.default_rng(int(seed))
        draws = rng.integers(0, len(windows),
                             size=(bootstrap_resamples, len(windows)))
        sampled = cost[draws].sum(axis=1)
        win_counts = np.bincount(np.argmin(sampled, axis=1),
                                 minlength=n_tariffs)
        savings = sampled[:, current_index] - sampled[:, winner]
        bootstrap = {
            "resamples": bootstrap_resamples,
            "seed": int(seed),
            "winner_frequency": {
                names[t]: float(win_counts[t] / bootstrap_resamples)
                for t in range(n_tariffs)
            },
            "winner_savings_vs_current_usd_percentiles": {
                "p5": float(np.percentile(savings, 5)),
                "p50": float(np.percentile(savings, 50)),
                "p95": float(np.percentile(savings, 95)),
            },
            "note": (
                "Whole scored periods are resampled with "
                "replacement. This describes how much the verdict "
                "depends on which observed periods happened to be "
                "in the file; it is not a forecast, and seasonal "
                "periods are not independent draws."),
        }

    if guard_status == "failed":
        recommendation = None
        verdict = (
            "Withheld: the current tariff does not reproduce the "
            "household's bills within the declared tolerance, so "
            "the comparison below is labeled untrusted and no "
            "switch is recommended from it.")
    elif winner == current_index:
        recommendation = names[winner]
        verdict = (
            f"Stay on {names[winner]}: it is the cheapest of the "
            f"compared tariffs on the scored history"
            + (" and reproduces the bills within tolerance."
               if guard_status == "passed" else
               ", though no billed period verified it."))
    else:
        recommendation = names[winner]
        verdict = (
            f"Switching to {names[winner]} would have cost "
            f"${current_total - totals[winner]:.2f} less over the "
            f"scored history"
            + ("; the current tariff reproduces the bills within "
               "tolerance, so the comparison is anchored."
               if guard_status == "passed" else
               "; no billed period verified the current tariff, "
               "so treat the saving as unverified."))

    report = {
        "schema": TARIFF_CHOICE_SCHEMA,
        "basis": basis,
        "scored_periods": len(windows),
        "excluded_periods": [
            {k: v for k, v in w.items() if not k.startswith("_")}
            for w in excluded
        ],
        "scored_days": scored_days,
        "span_coverage": (interval_coverage(iv)
                          if bills is None else None),
        "scored_kwh": scored_kwh,
        "current_tariff": names[current_index],
        "guard": guard,
        "tariffs": tariff_rows,
        "periods": [
            {
                "period_start": w["period_start"],
                "period_end": w["period_end"],
                "days": w["days"],
                "kwh": float(kwh[w["_mask"]].sum()),
                "billed_usd": w["billed_usd"],
                "cost_usd_by_tariff": {
                    names[t]: float(cost[i, t])
                    for t in range(n_tariffs)
                },
                "cheapest": names[int(np.argmin(cost[i]))],
            }
            for i, w in enumerate(windows)
        ],
        "cheapest_total": names[winner],
        "minimax_regret_tariff": names[minimax],
        "leave_one_period_out": loo,
        "period_bootstrap": bootstrap,
        "recommendation": recommendation,
        "verdict": verdict,
        "scope": (
            "Every dollar is recorded intervals priced at declared "
            "rates plus fixed charges for scored days. Taxes, "
            "adjustments, eligibility and future rate changes sit "
            "outside the tariff interface; the guard residual is "
            "where unmodeled charges appear. Past periods price "
            "the switch that would have paid, not a guarantee "
            "about future usage or weather."),
    }
    return TariffChoice(report=report)


def _price_break_even(current_total, candidate_energy, candidate_fixed):
    """Energy-price scale where candidate and current totals tie.

    Returns None when even free candidate energy cannot tie the
    current total (the candidate fixed charge alone exceeds it),
    so a negative scale never masquerades as a price.
    """
    if float(candidate_energy) == 0:
        return None
    scale = (float(current_total) - float(candidate_fixed)) \
        / float(candidate_energy)
    return float(scale) if scale >= 0 else None


def _usage_break_even(current_energy, current_fixed,
                      candidate_energy, candidate_fixed):
    """Usage scale where candidate and current totals tie.

    Scaling usage scales energy charges only; fixed charges stay.
    Returns None when the totals never tie at a nonnegative scale
    (one tariff dominates at every usage level, or the energy
    charges are identical so usage cannot separate them).
    """
    denominator = float(current_energy) - float(candidate_energy)
    if denominator == 0:
        return None
    scale = (float(candidate_fixed) - float(current_fixed)) / denominator
    return float(scale) if scale >= 0 else None
