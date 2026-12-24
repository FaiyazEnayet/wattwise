"""Anomaly detection with plain-English explanations.

Flags days whose usage is far from the household's own same-weekday
baseline (z-score), then explains each flag: which hours drove the
excess and which appliances they look like, via the disaggregator.
Output reads like: "Tuesday Oct 6 ran 40% hot — an extra 5.1 kWh,
mostly 6-9 PM, looks like water heater + dryer."
"""

import datetime as dt

import numpy as np
import pandas as pd

from .disagg import clock_hour_vector, disaggregate_day


def _complete_days(hourly: pd.Series) -> set:
    """Dates covering at least 23 distinct clock hours.

    A 23-hour spring-forward day is complete; a partial first or
    last day of an export is not, and its truncated total must
    never enter a baseline or be flagged as a low-usage day.
    """
    hours = pd.DataFrame({"date": hourly.index.date,
                          "hour": hourly.index.hour})
    distinct = hours.groupby("date")["hour"].nunique()
    return set(distinct[distinct >= 23].index)


def daily_anomalies(hourly: pd.Series, z_thresh: float = 2.5,
                    min_history: int = 14) -> pd.DataFrame:
    """Flag anomalous days. Returns date, kwh, baseline, z, pct_over.

    Only complete days (at least 23 distinct clock hours) enter:
    a partial export day sums to a fraction of a day and would
    otherwise flag as a low-usage anomaly and drag the baseline.
    """
    daily = hourly.resample("D").sum()
    complete = _complete_days(hourly)
    daily = daily[[d.date() in complete for d in daily.index]]
    daily = daily[daily > 0]
    rows = []
    for date, kwh in daily.items():
        same_wd = daily[daily.index.weekday == date.weekday()]
        same_wd = same_wd[same_wd.index != date]
        if len(same_wd) < min_history:
            continue
        mu, sd = same_wd.mean(), same_wd.std()
        if sd < 1e-9:
            continue
        z = (kwh - mu) / sd
        if abs(z) >= z_thresh:
            rows.append({"date": date.date(), "kwh": float(kwh),
                         "baseline_kwh": float(mu), "z": float(z),
                         "pct_over": float(100 * (kwh - mu) / mu)})
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("z", ascending=False).reset_index(drop=True)
    return out


def explain_anomaly(hourly: pd.Series, date: dt.date, shapes: dict,
                    baseline_profile: np.ndarray) -> dict:
    """Explain one flagged day: excess hours + likely appliances.

    Compares the day's disaggregation against the baseline's: the
    appliances whose attributed energy grew most are the likely drivers.
    """
    # Align by clock hour: a spring-forward day has 23 values and
    # a fall-back day 25, so positional indexing would shift the
    # evening into the wrong slot or drop the last hour outright.
    day = clock_hour_vector(hourly.loc[hourly.index.date == date])
    excess = day - baseline_profile
    excess_kwh = float(np.clip(excess, 0, None).sum())

    attr_day, _ = disaggregate_day(day, shapes)
    attr_base, _ = disaggregate_day(np.clip(baseline_profile, 0, None), shapes)
    growth = {n: attr_day[n] - attr_base[n] for n in attr_day
              if n != "baseload"}  # baseload is the residual catcher, never a driver
    drivers = sorted(growth.items(), key=lambda kv: kv[1], reverse=True)[:3]
    drivers = [(n, round(v, 2)) for n, v in drivers if v > 0.05]

    # Describe the peak excess as a clock range around the top hour.
    ex = np.clip(excess, 0, None)
    top = int(np.argmax(ex))

    def fmt(h):
        h = h % 24
        suffix = "AM" if h < 12 else "PM"
        h12 = h % 12 or 12
        return f"{h12} {suffix}"

    span = f"{fmt(top)}-{fmt(top + 1)}"
    names = ", ".join(n.replace("_", " ") for n, _ in drivers) or "no single appliance"
    pct = 100 * excess_kwh / max(baseline_profile.sum(), 1e-9)
    text = (f"{date:%A %b %d} ran {pct:.0f}% hot: an extra {excess_kwh:.1f} kWh, "
            f"peaking {span} — looks like {names}.")
    # Top contributing hours for charts.
    top_hours = np.argsort(ex)[-4:][::-1]
    top_hours = [int(h) for h in top_hours if ex[h] > 0.05]
    return {"date": date, "excess_kwh": round(excess_kwh, 2),
            "pct_over": round(pct, 1), "peak_hours": top_hours,
            "likely_appliances": drivers, "text": text}


def typical_weekday_profile(hourly: pd.Series, weekday: int) -> np.ndarray:
    """Mean 24-h profile for a weekday, excluding anomalous days.

    Hours are averaged by clock hour over the selected days. The
    previous positional reshape into (-1, 24) rows crashed when a
    selected day was partial (the shipped export ends on a
    15-hour Saturday) and silently shifted every later day into
    the wrong hours after any gap or daylight-saving day. Only
    complete days set the anomaly band and enter the profile, so
    a truncated export day cannot distort either.
    """
    daily = hourly.resample("D").sum()
    complete = _complete_days(hourly)
    daily = daily[[d.date() in complete for d in daily.index]]
    if daily.empty:
        return np.zeros(24)
    mu, sd = daily.mean(), daily.std()
    if not np.isfinite(sd) or sd == 0:
        ok_days = {d.date() for d in daily.index}
    else:
        ok_days = {d.date() for d, v in daily.items()
                   if abs(v - mu) < 2.5 * sd}
    sel = hourly[[ts.date() in ok_days and ts.weekday() == weekday
                  for ts in hourly.index]]
    if len(sel) == 0:
        return np.zeros(24)
    profile = sel.groupby(sel.index.hour).mean()
    return profile.reindex(range(24), fill_value=0.0).to_numpy()
