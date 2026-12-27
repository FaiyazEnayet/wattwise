"""Explain a bill change between two periods, exactly.

``explain_bill_change`` takes interval usage for a baseline period and
a current period, plus the tariff that priced each period (the same
tariff object, or two tariff configs when rates changed), and splits
the modeled bill change into five additive components:

- ``period_length``: the current period has more or fewer billed days.
- ``daily_usage_intensity``: mean kWh per billed day changed.
- ``peak_timing``: the share of energy inside the peak window changed.
- ``energy_rates``: the effective peak and off-peak prices changed
  (a new tariff config, a supply-rate move, or a seasonal price
  schedule all land here, because bucket prices are the kWh-weighted
  prices the period actually faced).
- ``fixed_charge``: the daily service charge changed (or, for a
  tariff whose fixed charge is not linear in days, the total fixed
  charge changed; the output says which).

The split is an exact Shapley attribution over those five factors:
every ordering of switching factors from baseline to current is
averaged, so the components sum to the modeled change to floating
point precision and no factor is privileged by the order it is
applied in. This is the reusable, any-household version of the
attribution the dashboard applies to one household's stored bills.

When the actual billed amounts are supplied for both periods, a sixth
component, ``unexplained_residual``, carries the change in
(billed minus modeled): taxes, adjustments and anything else the
tariff interface does not model. The components then sum to the
actual billed change instead of pretending the tariff model is the
whole bill.

Weather is reported as a sub-decomposition of the usage change, never
as a sixth additive dollar component (that would double count the
volume effect). With daily mean temperatures for both periods, a
degree-day model is fit on the baseline period only, with
nonnegative heating and cooling slopes, and used to estimate how
much of the daily-usage change the temperature difference predicts.
Fitting on the baseline only keeps the current period out of its own
explanation. When the baseline is too short or has no temperature
variation to identify a slope, the weather section falls back to
descriptive degree-day normalization and says so. Either way the
weather figures are associations from supplied temperatures, not
causal claims about any appliance.

Validation is strict and fails loudly: timezone-aware timestamps,
duplicate or out-of-order intervals, negative or non-finite energy,
boolean or string numbers, negative prices, a peak flag that is not
a boolean, temperatures that do not cover exactly the interval
dates, and billed amounts for only one period all raise
``ValueError`` instead of being coerced into a plausible-looking
explanation. Consumption tariffs only: negative marginal prices
(net-metering export) are outside this module's scope and rejected.

Limits, stated in every output: the rates component is the change in
effective bucket prices, so a shift of usage within the peak bucket
from a cheap season to an expensive one appears under rates, not
timing; the timing component is the between-bucket peak share shift
only. Period length and daily intensity use the billed day counts
the caller declares (or the inclusive interval date span, labeled
as derived), so a partial first or last interval day is the
caller's to account for through the declared day count.
"""

from __future__ import annotations

import datetime as _dt
import math
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "BillExplanation",
    "explain_bill_change",
    "load_daily_temperatures",
    "EXPLANATION_SCHEMA",
]

EXPLANATION_SCHEMA = "wattwise-bill-explanation/1"

_COMPONENT_LABELS = {
    "period_length": "Period length",
    "daily_usage_intensity": "Daily usage intensity",
    "peak_timing": "Peak-window timing",
    "energy_rates": "Energy rates",
    "fixed_charge": "Fixed charge",
    "unexplained_residual": "Unexplained residual (billed minus modeled)",
}

# A baseline shorter than this cannot identify a degree-day slope
# with any credibility; below it the weather section is descriptive.
_MIN_WEATHER_FIT_DAYS = 14


def _real_number(name, value):
    if isinstance(value, bool) or not isinstance(
            value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _nonnegative_number(name, value):
    number = _real_number(name, value)
    if number < 0:
        raise ValueError(f"{name} must be nonnegative, got {value!r}")
    return number


def _day_count(name, value):
    if isinstance(value, bool) or not isinstance(
            value, (int, np.integer)):
        raise ValueError(f"{name} must be a whole number of days, "
                         f"got {value!r}")
    if int(value) < 1:
        raise ValueError(f"{name} must be at least 1, got {value!r}")
    return int(value)


def _validate_intervals(name, intervals):
    """Return (timestamps, kwh array) or raise ValueError."""
    if isinstance(intervals, pd.Series):
        if intervals.name not in (None, "kwh"):
            raise ValueError(
                f"{name} series must be named 'kwh', got {intervals.name!r}")
        frame = intervals.to_frame(name="kwh")
    elif isinstance(intervals, pd.DataFrame):
        if list(intervals.columns) != ["kwh"]:
            raise ValueError(
                f"{name} frame must have exactly one column, 'kwh'; "
                f"got {list(intervals.columns)}")
        frame = intervals
    else:
        raise ValueError(
            f"{name} must be a DataFrame or Series of interval kwh, "
            f"got {type(intervals).__name__}")
    if frame.empty:
        raise ValueError(f"{name} has no intervals")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError(f"{name} index must be timestamps")
    if frame.index.tz is not None:
        raise ValueError(
            f"{name} timestamps must be household local wall time "
            "with no UTC offset; convert explicitly before explaining")
    if frame.index.has_duplicates:
        raise ValueError(f"{name} has duplicate interval timestamps")
    if not frame.index.is_monotonic_increasing:
        raise ValueError(f"{name} timestamps are not strictly increasing")
    dtype = frame["kwh"].dtype
    if dtype == bool or not pd.api.types.is_numeric_dtype(dtype):
        raise ValueError(
            f"{name} kwh must be numeric, got dtype {dtype}; "
            "strings and booleans are not coerced")
    values = frame["kwh"].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} kwh contains non-finite values")
    if (values < 0).any():
        raise ValueError(f"{name} kwh contains negative values")
    return frame.index, values


def _validate_tariff(name, tariff):
    for method in ("marginal_price", "fixed_charge"):
        if not callable(getattr(tariff, method, None)):
            raise ValueError(
                f"{name} tariff must provide {method}(); "
                "see wattwise.household for the tariff interface")
    return tariff


def _prices(name, tariff, timestamps):
    prices = np.empty(len(timestamps), dtype=float)
    for i, ts in enumerate(timestamps):
        prices[i] = _nonnegative_number(
            f"{name} tariff marginal price at {ts}",
            tariff.marginal_price(ts))
    return prices


def _peak_mask(name, tariff, timestamps):
    """Peak flags from a tariff, or None when it has no peak window."""
    is_peak = getattr(tariff, "is_peak", None)
    if not callable(is_peak):
        return None
    mask = np.empty(len(timestamps), dtype=bool)
    for i, ts in enumerate(timestamps):
        flag = is_peak(ts)
        if not isinstance(flag, (bool, np.bool_)):
            raise ValueError(
                f"{name} tariff is_peak({ts}) must return a boolean, "
                f"got {flag!r}")
        mask[i] = bool(flag)
    return mask


def _fixed_total(name, tariff, days):
    return _nonnegative_number(
        f"{name} tariff fixed charge for {days} days",
        tariff.fixed_charge(days))


def _period_summary(name, timestamps, kwh, prices, peak_mask,
                    peak_definition, tariff, days, days_source):
    total_kwh = float(kwh.sum())
    energy_usd = float((kwh * prices).sum())
    fixed_usd = _fixed_total(name, tariff, days)
    dates = sorted({ts.date() for ts in timestamps})
    summary = {
        "tariff": str(getattr(tariff, "name", type(tariff).__name__)),
        "first_interval": str(timestamps.min()),
        "last_interval": str(timestamps.max()),
        "intervals": int(len(timestamps)),
        "interval_dates": len(dates),
        "weekend_interval_dates": sum(
            1 for d in dates if d.weekday() >= 5),
        "billed_days": days,
        "billed_days_source": days_source,
        "total_kwh": total_kwh,
        "kwh_per_billed_day": total_kwh / days,
        "energy_usd": energy_usd,
        "fixed_usd": fixed_usd,
        "modeled_bill_usd": energy_usd + fixed_usd,
        "blended_price_per_kwh": (
            energy_usd / total_kwh if total_kwh > 0 else None),
    }
    if peak_mask is None:
        summary.update({
            "peak_definition": None,
            "peak_kwh": None,
            "offpeak_kwh": None,
            "peak_share": None,
            "peak_price_per_kwh": None,
            "offpeak_price_per_kwh": summary["blended_price_per_kwh"],
            "peak_price_basis": None,
            "offpeak_price_basis": "kwh_weighted" if total_kwh > 0
            else "undefined_zero_usage",
        })
        return summary

    peak_kwh = float(kwh[peak_mask].sum())
    offpeak_kwh = total_kwh - peak_kwh

    def bucket(mask, want_peak):
        bucket_kwh = float(kwh[mask].sum())
        if bucket_kwh > 0:
            return (float((kwh[mask] * prices[mask]).sum()) / bucket_kwh,
                    "kwh_weighted")
        if mask.any():
            stamps = timestamps.to_numpy(dtype="datetime64[ns]")
            if len(stamps) > 1:
                diffs = np.diff(stamps).astype(
                    "timedelta64[s]").astype(float)
                durations = np.append(diffs, np.median(diffs))
            else:
                durations = np.ones(1)
            weights = durations[mask]
            return (float((prices[mask] * weights).sum()
                          / weights.sum()),
                    "interval_weighted_zero_usage")
        # No interval in this bucket: probe the tariff hourly across
        # the period's own dates so a seasonal schedule is priced in
        # season. The peak definition is the decomposition's chosen
        # definition, which may come from the other period's tariff.
        first = timestamps.min().normalize()
        last = timestamps.max().normalize() + pd.Timedelta(days=1)
        probe = pd.date_range(first, last, freq="h", inclusive="left")
        probe_mask = _peak_mask(name, peak_definition, probe)
        hits = probe[probe_mask] if want_peak else probe[~probe_mask]
        if len(hits):
            probed = _prices(name, tariff, hits)
            return float(probed.mean()), "probed_timestamp"
        return None, "assumed_equal_to_other_bucket"

    peak_price, peak_basis = bucket(peak_mask, True)
    offpeak_price, offpeak_basis = bucket(~peak_mask, False)
    if peak_price is None and offpeak_price is None:
        raise ValueError(f"{name} period has no priceable intervals")
    if peak_price is None:
        peak_price = offpeak_price
    if offpeak_price is None:
        offpeak_price = peak_price
    summary.update({
        "peak_definition": str(getattr(
            peak_definition, "name", type(peak_definition).__name__)),
        "peak_kwh": peak_kwh,
        "offpeak_kwh": offpeak_kwh,
        "peak_share": (peak_kwh / total_kwh if total_kwh > 0 else None),
        "peak_price_per_kwh": peak_price,
        "offpeak_price_per_kwh": offpeak_price,
        "peak_price_basis": peak_basis,
        "offpeak_price_basis": offpeak_basis,
    })
    return summary


def _validate_temps(name, temps, interval_dates):
    if temps is None:
        return None
    if not isinstance(temps, pd.Series):
        raise ValueError(
            f"{name} daily temperatures must be a Series indexed by "
            f"date, got {type(temps).__name__}")
    if temps.empty:
        raise ValueError(f"{name} daily temperatures are empty")
    if not isinstance(temps.index, pd.DatetimeIndex):
        raise ValueError(f"{name} temperature index must be dates")
    if temps.index.tz is not None:
        raise ValueError(f"{name} temperature dates must carry no "
                         "UTC offset")
    if (temps.index != temps.index.normalize()).any():
        raise ValueError(
            f"{name} temperatures must be daily means indexed by "
            "calendar date (midnight), not intraday readings")
    dates = [ts.date() for ts in temps.index]
    if len(set(dates)) != len(dates):
        raise ValueError(f"{name} temperatures repeat a date")
    if set(dates) != set(interval_dates):
        missing = sorted(set(interval_dates) - set(dates))
        extra = sorted(set(dates) - set(interval_dates))
        raise ValueError(
            f"{name} temperatures must cover exactly the interval "
            f"dates; missing {missing}, extra {extra}. Missing "
            "weather is never filled in as a neutral day")
    dtype = temps.dtype
    if dtype == bool or not pd.api.types.is_numeric_dtype(dtype):
        raise ValueError(
            f"{name} temperatures must be numeric degrees Fahrenheit, "
            f"got dtype {dtype}")
    values = temps.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} temperatures contain non-finite values")
    if (values < -100).any() or (values > 140).any():
        raise ValueError(
            f"{name} temperatures outside -100..140 F; check the unit "
            "is Fahrenheit, not Celsius")
    return {d: float(v) for d, v in zip(dates, values)}


def load_daily_temperatures(path):
    """Load a strict ``date,temp_f`` CSV of daily mean temperatures.

    One row per calendar date, ISO dates, numeric Fahrenheit values.
    Blank, boolean or string values, repeated dates and extra
    columns raise ``ValueError`` naming the file.
    """
    file_path = Path(path)
    try:
        frame = pd.read_csv(file_path, dtype=str, keep_default_na=False)
    except OSError as exc:
        raise ValueError(
            f"cannot read temperatures {file_path}: {exc}") from exc
    if list(frame.columns) != ["date", "temp_f"]:
        raise ValueError(
            f"temperatures {file_path} columns must be exactly "
            f"['date', 'temp_f']; got {list(frame.columns)}")
    if frame.empty:
        raise ValueError(f"temperatures {file_path} has no rows")
    dates = []
    for raw in frame["date"]:
        try:
            dates.append(_dt.date.fromisoformat(raw.strip()))
        except (ValueError, AttributeError) as exc:
            raise ValueError(
                f"temperatures {file_path}: date {raw!r} is not an "
                "ISO calendar date") from exc
    if len(set(dates)) != len(dates):
        raise ValueError(f"temperatures {file_path} repeats a date")
    values = []
    for raw in frame["temp_f"]:
        text = raw.strip()
        if text.lower() in ("true", "false", ""):
            raise ValueError(
                f"temperatures {file_path}: temp_f {raw!r} is not a "
                "number")
        try:
            value = float(text)
        except ValueError as exc:
            raise ValueError(
                f"temperatures {file_path}: temp_f {raw!r} is not a "
                "number") from exc
        if not math.isfinite(value) or not -100 <= value <= 140:
            raise ValueError(
                f"temperatures {file_path}: temp_f {raw!r} outside "
                "-100..140 F; check the unit is Fahrenheit")
        values.append(value)
    series = pd.Series(
        values, index=pd.DatetimeIndex([pd.Timestamp(d) for d in dates]),
        name="temp_f")
    return series.sort_index()


def _daily_kwh(timestamps, kwh):
    daily = {}
    counts = {}
    for ts, value in zip(timestamps, kwh):
        day = ts.date()
        daily[day] = daily.get(day, 0.0) + float(value)
        counts[day] = counts.get(day, 0) + 1
    return daily, counts


def _weather_section(baseline, current, base_f):
    """Sub-decomposition of the daily usage change by temperature.

    ``baseline``/``current`` carry daily kwh, interval counts per
    date and validated temperature dicts. Returns a dict whose
    ``status`` is ``baseline_fit``, ``descriptive_only`` or
    ``unavailable`` with the reason; it never invents a slope.
    """
    def degree_days(temps):
        cdd = {d: max(t - base_f, 0.0) for d, t in temps.items()}
        hdd = {d: max(base_f - t, 0.0) for d, t in temps.items()}
        return cdd, hdd

    b_cdd, b_hdd = degree_days(baseline["temps"])
    c_cdd, c_hdd = degree_days(current["temps"])
    section = {
        "degree_day_base_f": base_f,
        "baseline_mean_temp_f": float(np.mean(
            list(baseline["temps"].values()))),
        "current_mean_temp_f": float(np.mean(
            list(current["temps"].values()))),
        "baseline_cdd_per_day": float(np.mean(list(b_cdd.values()))),
        "current_cdd_per_day": float(np.mean(list(c_cdd.values()))),
        "baseline_hdd_per_day": float(np.mean(list(b_hdd.values()))),
        "current_hdd_per_day": float(np.mean(list(c_hdd.values()))),
        "note": ("Weather figures are associations from the supplied "
                 "daily mean temperatures. The degree-day model is "
                 "fit on the baseline period only, so the current "
                 "period never explains itself."),
    }
    for label, period in (("baseline", baseline), ("current", current)):
        if period["billed_days"] != len(period["temps"]):
            section.update({
                "status": "unavailable",
                "reason": (f"{label} billed days "
                           f"({period['billed_days']}) differ from "
                           f"interval dates ({len(period['temps'])}), "
                           "so daily usage per billed day and daily "
                           "usage per interval date are different "
                           "quantities and the weather split would "
                           "mix them"),
            })
            return section
        counts = set(period["counts"].values())
        if len(counts) != 1:
            section.update({
                "status": "unavailable",
                "reason": (f"{label} interval dates carry unequal "
                           "interval counts "
                           f"({sorted(counts)}), so at least one "
                           "date is a partial day and daily kwh is "
                           "not comparable across dates"),
            })
            return section

    b_dates = sorted(baseline["temps"])
    y = np.array([baseline["daily_kwh"][d] for d in b_dates])
    cdd = np.array([b_cdd[d] for d in b_dates])
    hdd = np.array([b_hdd[d] for d in b_dates])
    terms = []
    columns = [np.ones(len(b_dates))]
    if np.ptp(cdd) > 0:
        terms.append("cooling")
        columns.append(cdd)
    if np.ptp(hdd) > 0:
        terms.append("heating")
        columns.append(hdd)
    if len(b_dates) < _MIN_WEATHER_FIT_DAYS or not terms:
        reason = (
            f"baseline has {len(b_dates)} complete days; a degree-day "
            f"slope needs at least {_MIN_WEATHER_FIT_DAYS}"
            if len(b_dates) < _MIN_WEATHER_FIT_DAYS else
            "baseline temperatures show no degree-day variation, so "
            "no slope is identifiable")
        section.update({"status": "descriptive_only", "reason": reason})
        for label, period, cdd_map, hdd_map in (
                ("baseline", baseline, b_cdd, b_hdd),
                ("current", current, c_cdd, c_hdd)):
            per_day = period["kwh_per_billed_day"]
            degree_per_day = (np.mean(list(cdd_map.values()))
                              + np.mean(list(hdd_map.values())))
            section[f"{label}_kwh_per_degree_day"] = (
                float(per_day / degree_per_day)
                if degree_per_day > 0 else None)
        return section

    design = np.column_stack(columns)
    if np.linalg.matrix_rank(design) < design.shape[1]:
        section.update({
            "status": "descriptive_only",
            "reason": ("baseline degree-day columns are collinear, "
                       "so separate heating and cooling slopes are "
                       "not identifiable"),
        })
        return section
    from scipy.optimize import lsq_linear
    lower = np.array([-np.inf] + [0.0] * len(terms))
    fit = lsq_linear(design, y, bounds=(lower, np.full(len(terms) + 1,
                                                       np.inf)))
    intercept = float(fit.x[0])
    slopes = dict(zip(terms, (float(v) for v in fit.x[1:])))
    fitted = design @ fit.x
    ss_res = float(np.sum((y - fitted) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    def expected(cdd_per_day, hdd_per_day):
        return (intercept
                + slopes.get("cooling", 0.0) * cdd_per_day
                + slopes.get("heating", 0.0) * hdd_per_day)

    weather_delta_per_day = (
        expected(section["current_cdd_per_day"],
                 section["current_hdd_per_day"])
        - expected(section["baseline_cdd_per_day"],
                   section["baseline_hdd_per_day"]))
    intensity_delta = (current["kwh_per_billed_day"]
                       - baseline["kwh_per_billed_day"])
    extrapolation = (
        section["current_cdd_per_day"] > float(cdd.max())
        or section["current_hdd_per_day"] > float(hdd.max()))
    section.update({
        "status": "baseline_fit",
        "fit_days": len(b_dates),
        "fit_terms": terms,
        "base_kwh_per_day": intercept,
        "cooling_kwh_per_cdd": slopes.get("cooling"),
        "heating_kwh_per_hdd": slopes.get("heating"),
        "r_squared": float(r_squared),
        "weather_expected_delta_kwh_per_day": float(
            weather_delta_per_day),
        "weather_expected_delta_kwh_current_period": float(
            weather_delta_per_day * current["billed_days"]),
        "actual_intensity_delta_kwh_per_day": float(intensity_delta),
        "residual_delta_kwh_per_day": float(
            intensity_delta - weather_delta_per_day),
        "weather_share_of_intensity_delta": (
            float(weather_delta_per_day / intensity_delta)
            if intensity_delta != 0 else None),
        "extrapolation_beyond_baseline_weather": bool(extrapolation),
    })
    if extrapolation:
        section["extrapolation_note"] = (
            "Current degree-days per day sit outside the baseline "
            "range the slope was fit on; the weather estimate is an "
            "extrapolation, not an interpolation.")
    return section


@dataclass(frozen=True)
class BillExplanation:
    """Structured result of ``explain_bill_change``.

    ``components_usd`` sums to ``total_change_usd`` (the billed
    change when billed amounts were supplied, else the modeled
    change). ``to_dict`` is the JSON-ready form the CLI prints.
    """

    baseline: dict
    current: dict
    components_usd: dict
    modeled_change_usd: float
    total_change_usd: float
    total_change_basis: str
    counterfactuals_usd: dict
    peak_share_views: dict
    weather: dict | None
    summary: list
    notes: list

    def to_dict(self) -> dict:
        total = self.total_change_usd
        gross = sum(abs(v) for v in self.components_usd.values())
        drivers = [
            {
                "component": key,
                "label": _COMPONENT_LABELS[key],
                "usd": value,
                "share_of_total_change_pct": (
                    100.0 * value / total if abs(total) > 1e-9 else None),
                "share_of_gross_movement_pct": (
                    100.0 * abs(value) / gross if gross > 0 else None),
            }
            for key, value in sorted(
                self.components_usd.items(),
                key=lambda item: -abs(item[1]))
        ]
        return {
            "schema": EXPLANATION_SCHEMA,
            "baseline": self.baseline,
            "current": self.current,
            "modeled_change_usd": self.modeled_change_usd,
            "total_change_usd": self.total_change_usd,
            "total_change_basis": self.total_change_basis,
            "components_usd": dict(self.components_usd),
            "components_sum_usd": float(sum(self.components_usd.values())),
            "drivers_ranked": drivers,
            "counterfactuals_usd": self.counterfactuals_usd,
            "peak_share_views": self.peak_share_views,
            "weather": self.weather,
            "summary": list(self.summary),
            "notes": list(self.notes),
        }


def explain_bill_change(baseline_intervals, current_intervals,
                        baseline_tariff, current_tariff=None, *,
                        baseline_days=None, current_days=None,
                        baseline_daily_temps_f=None,
                        current_daily_temps_f=None,
                        baseline_billed_usd=None,
                        current_billed_usd=None,
                        degree_day_base_f=65.0,
                        spike_threshold_pct=10.0) -> BillExplanation:
    """Decompose a bill change between two periods exactly.

    ``baseline_intervals``/``current_intervals`` are interval frames
    in the ``wattwise.household`` schema (DatetimeIndex, one ``kwh``
    column) or a Series named ``kwh``. ``current_tariff`` defaults
    to ``baseline_tariff``; pass a second tariff (for example a
    ``load_tariff_config`` result) when rates changed between the
    periods. ``baseline_days``/``current_days`` are the billed day
    counts; when omitted they are the inclusive interval date span
    and labeled derived. Daily mean temperatures, when supplied for
    both periods, must cover exactly each period's interval dates.
    Billed amounts, when supplied for both periods, add the
    unexplained-residual component described in the module docstring.
    """
    if current_tariff is None:
        current_tariff = baseline_tariff
    _validate_tariff("baseline", baseline_tariff)
    _validate_tariff("current", current_tariff)
    base_f = _real_number("degree_day_base_f", degree_day_base_f)
    threshold = _nonnegative_number(
        "spike_threshold_pct", spike_threshold_pct)
    if (baseline_billed_usd is None) != (current_billed_usd is None):
        raise ValueError(
            "billed amounts must be supplied for both periods or "
            "neither; one-sided billed data cannot split the change")
    if (baseline_daily_temps_f is None) != (
            current_daily_temps_f is None):
        raise ValueError(
            "daily temperatures must be supplied for both periods "
            "or neither")

    periods = {}
    for label, intervals, tariff, days in (
            ("baseline", baseline_intervals, baseline_tariff,
             baseline_days),
            ("current", current_intervals, current_tariff,
             current_days)):
        timestamps, kwh = _validate_intervals(label, intervals)
        if days is None:
            span = (timestamps.max().date()
                    - timestamps.min().date()).days + 1
            days, source = span, "derived_inclusive_interval_span"
        else:
            days, source = _day_count(f"{label}_days", days), "declared"
        periods[label] = {
            "timestamps": timestamps, "kwh": kwh, "tariff": tariff,
            "days": days, "days_source": source,
            "prices": _prices(label, tariff, timestamps),
        }

    # One peak definition for the decomposition: the current
    # tariff's when it has one, else the baseline's. Shares under
    # each tariff's own definition are reported separately so a
    # redefined peak window cannot masquerade as a behavior change.
    definition_tariff = None
    for label in ("current", "baseline"):
        if callable(getattr(periods[label]["tariff"], "is_peak", None)):
            definition_tariff = periods[label]["tariff"]
            definition_label = label
            break
    peak_views = {}
    summaries = {}
    for label in ("baseline", "current"):
        period = periods[label]
        own_mask = _peak_mask(label, period["tariff"],
                              period["timestamps"])
        total = float(period["kwh"].sum())
        peak_views[label] = {
            "own_tariff_peak_share": (
                float(period["kwh"][own_mask].sum()) / total
                if own_mask is not None and total > 0 else None),
        }
        if definition_tariff is None:
            mask = None
        else:
            mask = _peak_mask(label, definition_tariff,
                              period["timestamps"])
            peak_views[label]["decomposition_peak_share"] = (
                float(period["kwh"][mask].sum()) / total
                if total > 0 else None)
        summaries[label] = _period_summary(
            label, period["timestamps"], period["kwh"],
            period["prices"], mask, definition_tariff,
            period["tariff"], period["days"], period["days_source"])
        period["summary"] = summaries[label]

    # Fixed charge factor: daily rate when both tariffs charge
    # linearly in days (the household interface), else the total.
    linear_fixed = True
    for label in ("baseline", "current"):
        period = periods[label]
        daily = _fixed_total(label, period["tariff"], 1)
        if not math.isclose(daily * period["days"],
                            summaries[label]["fixed_usd"],
                            rel_tol=1e-9, abs_tol=1e-9):
            linear_fixed = False
        period["fixed_daily"] = daily

    def factor_values(label):
        summary = summaries[label]
        share = summary["peak_share"]
        return {
            "period_length": float(summary["billed_days"]),
            "daily_usage_intensity": summary["kwh_per_billed_day"],
            "peak_timing": 0.0 if share is None else share,
            "energy_rates": (
                summary["peak_price_per_kwh"]
                if summary["peak_price_per_kwh"] is not None
                else summary["offpeak_price_per_kwh"],
                summary["offpeak_price_per_kwh"]),
            "fixed_charge": (periods[label]["fixed_daily"]
                             if linear_fixed
                             else summary["fixed_usd"]),
        }

    base_values = factor_values("baseline")
    current_values = factor_values("current")
    factors = list(base_values)

    def value(state):
        chosen = {
            factor: (current_values[factor] if state[factor]
                     else base_values[factor])
            for factor in factors
        }
        peak_price, offpeak_price = chosen["energy_rates"]
        blended = (chosen["peak_timing"] * peak_price
                   + (1.0 - chosen["peak_timing"]) * offpeak_price)
        energy = (chosen["period_length"]
                  * chosen["daily_usage_intensity"] * blended)
        fixed = (chosen["period_length"] * chosen["fixed_charge"]
                 if linear_fixed else chosen["fixed_charge"])
        return energy + fixed

    components = {factor: 0.0 for factor in factors}
    orders = list(permutations(factors))
    for order in orders:
        state = {factor: False for factor in factors}
        previous = value(state)
        for factor in order:
            state[factor] = True
            current_value = value(state)
            components[factor] += (
                (current_value - previous) / len(orders))
            previous = current_value

    modeled_change = (summaries["current"]["modeled_bill_usd"]
                      - summaries["baseline"]["modeled_bill_usd"])
    notes = [
        "Components are an exact Shapley attribution over period "
        "length, daily usage intensity, peak share, effective bucket "
        "prices and the fixed charge; they sum to the total change.",
        "The energy rates component is the change in effective "
        "peak and off-peak prices the periods actually faced, so a "
        "seasonal schedule or a shift of usage within a bucket "
        "toward a pricier season lands under rates. Peak timing is "
        "the between-bucket peak share shift only.",
    ]
    if definition_tariff is None:
        notes.append(
            "Neither tariff declares a peak window, so peak timing "
            "is not separable and is reported as zero; any timing "
            "effect sits inside the effective price change.")
    else:
        notes.append(
            f"Peak shares in the decomposition use the {definition_label} "
            "tariff's peak definition for both periods; shares under "
            "each tariff's own definition are in peak_share_views.")
    if not linear_fixed:
        notes.append(
            "At least one tariff's fixed charge is not linear in "
            "days, so the fixed charge component is the change in "
            "total fixed charge and period length carries usage "
            "only.")
    for label in ("baseline", "current"):
        for bucket in ("peak", "offpeak"):
            basis = summaries[label][f"{bucket}_price_basis"]
            if basis in ("probed_timestamp",
                         "assumed_equal_to_other_bucket",
                         "interval_weighted_zero_usage"):
                notes.append(
                    f"{label} {bucket} price basis is {basis}: the "
                    "bucket carried no energy, so its price is not "
                    "kWh-weighted from usage.")

    total_change = modeled_change
    basis = "modeled"
    if baseline_billed_usd is not None:
        billed = {}
        for label, amount in (("baseline", baseline_billed_usd),
                              ("current", current_billed_usd)):
            billed[label] = _nonnegative_number(
                f"{label}_billed_usd", amount)
            summaries[label]["billed_usd"] = billed[label]
            summaries[label]["residual_usd"] = (
                billed[label] - summaries[label]["modeled_bill_usd"])
        components["unexplained_residual"] = (
            summaries["current"]["residual_usd"]
            - summaries["baseline"]["residual_usd"])
        total_change = billed["current"] - billed["baseline"]
        basis = "billed"
        notes.append(
            "The unexplained residual is the change in billed minus "
            "modeled: taxes, adjustments and anything the tariff "
            "interface does not model. It is reported, not hidden "
            "inside the other components.")

    def repriced(usage_label, price_label):
        usage = summaries[usage_label]
        prices = summaries[price_label]
        share = usage["peak_share"] or 0.0
        peak_price = prices["peak_price_per_kwh"]
        if peak_price is None:
            peak_price = prices["offpeak_price_per_kwh"]
        return usage["total_kwh"] * (
            share * peak_price
            + (1.0 - share) * prices["offpeak_price_per_kwh"])

    counterfactuals = {
        "energy_usd_by_usage_and_prices": {
            "baseline_usage_at_baseline_prices": repriced(
                "baseline", "baseline"),
            "baseline_usage_at_current_prices": repriced(
                "baseline", "current"),
            "current_usage_at_baseline_prices": repriced(
                "current", "baseline"),
            "current_usage_at_current_prices": repriced(
                "current", "current"),
        },
        "current_bill_at_baseline_peak_share_usd": (
            summaries["current"]["total_kwh"] * (
                (summaries["baseline"]["peak_share"] or 0.0)
                * (summaries["current"]["peak_price_per_kwh"]
                   if summaries["current"]["peak_price_per_kwh"]
                   is not None
                   else summaries["current"]["offpeak_price_per_kwh"])
                + (1.0 - (summaries["baseline"]["peak_share"] or 0.0))
                * summaries["current"]["offpeak_price_per_kwh"])
            + summaries["current"]["fixed_usd"]),
    }

    weather = None
    if baseline_daily_temps_f is not None:
        weather_periods = {}
        for label, temps in (("baseline", baseline_daily_temps_f),
                             ("current", current_daily_temps_f)):
            period = periods[label]
            daily_kwh, counts = _daily_kwh(period["timestamps"],
                                           period["kwh"])
            weather_periods[label] = {
                "temps": _validate_temps(label, temps, daily_kwh.keys()),
                "daily_kwh": daily_kwh,
                "counts": counts,
                "kwh_per_billed_day":
                    summaries[label]["kwh_per_billed_day"],
                "billed_days": summaries[label]["billed_days"],
            }
        weather = _weather_section(weather_periods["baseline"],
                                   weather_periods["current"], base_f)

    baseline_bill = summaries["baseline"]["modeled_bill_usd"]
    current_bill = summaries["current"]["modeled_bill_usd"]
    pct = (100.0 * modeled_change / baseline_bill
           if baseline_bill > 0 else None)
    summaries["current"]["modeled_change_pct_vs_baseline"] = pct
    summaries["current"]["is_spike"] = bool(
        pct is not None and pct >= threshold)
    summaries["current"]["spike_threshold_pct"] = threshold

    direction = ("rose" if modeled_change > 0
                 else "fell" if modeled_change < 0 else "was unchanged")
    headline = (
        f"Modeled bill {direction} by ${abs(modeled_change):,.2f}"
        + (f" ({pct:+.1f}%)" if pct is not None else "")
        + f", from ${baseline_bill:,.2f} to ${current_bill:,.2f}.")
    ranked = sorted(components.items(), key=lambda item: -abs(item[1]))
    summary_lines = [headline]
    for key, amount in ranked:
        if amount == 0:
            continue
        summary_lines.append(
            f"{_COMPONENT_LABELS[key]}: {amount:+,.2f} dollars.")
    if weather is not None and weather["status"] == "baseline_fit":
        summary_lines.append(
            "Weather association: "
            f"{weather['weather_expected_delta_kwh_per_day']:+.2f} "
            "kWh/day of the "
            f"{weather['actual_intensity_delta_kwh_per_day']:+.2f} "
            "kWh/day intensity change is predicted by the "
            "temperature difference under the baseline degree-day "
            "fit; the rest is residual.")

    return BillExplanation(
        baseline=summaries["baseline"],
        current=summaries["current"],
        components_usd=components,
        modeled_change_usd=float(modeled_change),
        total_change_usd=float(total_change),
        total_change_basis=basis,
        counterfactuals_usd=counterfactuals,
        peak_share_views=peak_views,
        weather=weather,
        summary=summary_lines,
        notes=notes,
    )
