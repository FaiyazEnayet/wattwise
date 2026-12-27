"""Weather correlation: how much of the bill is the weather's fault.

Regresses daily energy on heating/cooling degree-days to split the load
into a weather-independent base plus temperature-driven heating and
cooling slopes (kWh per degree-day). The correlation it reports is the
share of day-to-day variance temperature explains.

Only complete days enter the fit. A day with no temperature data is
not a 65 F day, and a partial day is not a full day of load or a daily
mean temperature, so missing and incomplete days are excluded rather
than filled in.
"""

import math

import numpy as np
import pandas as pd


def _complete_daily(series: pd.Series, how: str) -> pd.Series:
    """Daily aggregate over complete days only.

    The expected number of readings per day is the modal daily count,
    so hourly, quarter-hourly, and daily series all work. A day counts
    as complete only when it carries that many finite readings at
    distinct timestamps. Days with gaps, duplicated timestamps, or
    non-finite readings are dropped instead of aggregated as if the
    readings that happen to be present covered the whole day.
    """
    if series.empty:
        return series.resample("D").sum() if how == "sum" \
            else series.resample("D").mean()
    finite = series[np.isfinite(series.to_numpy(dtype=float))]
    if finite.empty:
        return finite.resample("D").sum() if how == "sum" \
            else finite.resample("D").mean()
    grouped = finite.resample("D")
    counts = grouped.size()
    distinct = grouped.apply(lambda day: day.index.nunique())
    observed = counts[counts > 0]
    expected = int(observed.mode().max())
    complete = counts[(counts == expected)
                      & (distinct == expected)].index
    daily = grouped.sum() if how == "sum" else grouped.mean()
    return daily.reindex(complete)


def degree_days(temp_f: pd.Series, base: float = 65.0) -> pd.DataFrame:
    """Cooling/heating degree-days for each complete temperature day.

    Incomplete or missing days have no row: their absence is visible
    in the index instead of reading as a neutral base-temperature day.
    """
    if not math.isfinite(base):
        raise ValueError(f"base must be finite, got {base!r}")
    daily = _complete_daily(temp_f, "mean")
    return pd.DataFrame({
        "cdd": np.clip(daily - base, 0, None),
        "hdd": np.clip(base - daily, 0, None),
        "temp_mean": daily,
    })


def temperature_sensitivity(hourly_kwh: pd.Series,
                            temp_f: pd.Series) -> dict:
    """Fit kwh/day = base + cool_slope * CDD + heat_slope * HDD.

    Returns slopes, R^2, the weather-driven share of total energy, and
    ``days_used``. The fit uses only days that are complete in both
    series; it raises ``ValueError`` when fewer than four such days
    overlap, rather than pricing missing weather as a neutral day.
    """
    daily = _complete_daily(hourly_kwh, "sum")
    daily = daily[daily > 0]
    dd = degree_days(temp_f)
    common = daily.index.intersection(dd.index)
    if len(common) < 4:
        raise ValueError(
            "temperature_sensitivity needs at least 4 complete days "
            "with both load and temperature data, "
            f"got {len(common)}")
    daily = daily.reindex(common)
    dd = dd.reindex(common)
    X = np.column_stack([np.ones(len(daily)), dd["cdd"], dd["hdd"]])
    y = daily.to_numpy()
    # Bounded fit: slopes are constrained nonnegative in the fit
    # itself. Clipping an unconstrained slope to zero only in the
    # report (the previous behavior) left the fitted values, R^2
    # and weather share describing a different model than the
    # reported slopes whenever the unconstrained slope was negative.
    from scipy.optimize import lsq_linear
    # A degree-day column with no variation (a cooling-only summer
    # has HDD identically zero) cannot identify its slope; leaving
    # it in the bounded fit returns an arbitrary value for it.
    # Fit only varying columns and report the rest as zero.
    varying = [0] + [j for j in (1, 2) if np.ptp(X[:, j]) > 0]
    coef = np.zeros(3)
    if len(varying) > 1:
        coef[varying] = lsq_linear(
            X[:, varying], y,
            bounds=(np.array([-np.inf] + [0.0] * (len(varying) - 1)),
                    np.full(len(varying), np.inf))).x
    else:
        coef[0] = float(y.mean())
    yhat = X @ coef
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    base, cool, heat = (float(c) for c in coef)
    weather_kwh = float(np.sum(np.clip(yhat - base, 0, None)))
    return {
        "base_kwh_per_day": base,
        "cooling_kwh_per_cdd": cool,
        "heating_kwh_per_hdd": heat,
        "r_squared": float(r2),
        "weather_share": float(weather_kwh / max(y.sum(), 1e-9)),
        "days_used": int(len(daily)),
        "daily": pd.DataFrame({"kwh": y, "cdd": dd["cdd"].to_numpy(),
                               "hdd": dd["hdd"].to_numpy(),
                               "fitted": yhat}, index=daily.index),
    }
