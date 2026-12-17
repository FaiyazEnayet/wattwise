"""Prequential calibration of cumulative forecast intervals (P8).

The many-origin study in ``wattwise.horizon_origins`` scores point
forecasts at the 7/14/28-day cumulative horizons and reports one
expanding-residual coverage number per cell. This module hardens the
uncertainty side of that protocol: every interval is evaluated
prequentially, meaning the band scored at an origin is built only
from earlier calibration origins whose whole target window ends
before that origin, and the residuals behind a band are cumulative
errors at exactly the horizon being scored. A 7-day band never
borrows daily residuals, and a 28-day band is never a scaled 7-day
band.

Four residual band constructions are compared on identical scored
origins, for each of the three transparent point methods:

- ``expanding_quantile``: the 10th and 90th percentiles of every
  admissible earlier residual (actual minus predicted).
- ``rolling_quantile``: the same percentiles over only the most
  recent ``ROLLING_CALIBRATION_ORIGINS`` admissible residuals, so a
  calmer earlier regime ages out of the band.
- ``expanding_conformal_absolute``: a symmetric band whose half
  width is the finite-sample conformal quantile of the absolute
  residuals, at level ``ceil((n + 1) * 0.8) / n`` capped at the
  largest absolute residual.
- ``rolling_conformal_absolute``: the same symmetric construction
  over only the most recent admissible residuals.

These are conformal-like constructions, not conformal guarantees.
Weekly origins with overlapping 14- and 28-day windows, seasonal
drift and one household over one seasonal cycle break the
exchangeability that split-conformal coverage proofs assume, so no
band here is certified at its nominal 80 percent level and coverage
is reported only as a measured numerator over a measured
denominator. One 28-day held-out origin cannot certify monthly
coverage, and neither can 20 overlapping ones; they can only
measure what happened on those origins.

The final ``FINAL_BLOCK_DAYS`` usable days stay untouched exactly as
in the many-origin study: no training, calibration or scoring reads
them. No candidate reads weather, because the committed weather
file is realized reanalysis rather than a forecast issued at each
origin, so the issued-weather arm stays not_measured. The open-bill
band sums daily bounds and remains a conservative envelope, not a
calibrated monthly interval, and the weather slope interval is a
descriptive bootstrap band, not a forecast interval; neither is
scored as coverage here.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from wattwise.decision_analysis import predict_daily
from wattwise.horizon_origins import (
    FINAL_BLOCK_DAYS,
    HORIZONS,
    ISSUED_WEATHER_SPEC,
    METHODS,
    MIN_CALIBRATION_ORIGINS,
    MIN_HISTORY_DAYS,
    ORIGIN_STRIDE_DAYS,
    SEASONS,
    TRAIN_WINDOW_DAYS,
    _eligible_origins,
    season_of,
)

NOMINAL_COVERAGE = 0.8
ALPHA = 1.0 - NOMINAL_COVERAGE
ROLLING_CALIBRATION_ORIGINS = 12
CALIBRATION_METHODS = (
    "expanding_quantile",
    "rolling_quantile",
    "expanding_conformal_absolute",
    "rolling_conformal_absolute",
)


def interval_score(actual, lower, upper, alpha=ALPHA):
    """Interval (Winkler) score for a central ``1 - alpha`` band.

    Width plus a ``2 / alpha`` penalty per unit the actual falls
    outside the band. Lower is better; a covered actual scores
    exactly the width.
    """
    actual = float(actual)
    lower = float(lower)
    upper = float(upper)
    score = upper - lower
    if actual < lower:
        score += (2.0 / alpha) * (lower - actual)
    elif actual > upper:
        score += (2.0 / alpha) * (actual - upper)
    return float(score)


def _pinball(actual, quantile_value, tau):
    error = float(actual) - float(quantile_value)
    return float(max(tau * error, (tau - 1.0) * error))


def _band(calibration_method, residuals, predicted):
    """One band from admissible earlier residuals at this horizon."""
    residuals = np.asarray(residuals, dtype=float)
    if calibration_method.startswith("rolling"):
        residuals = residuals[-ROLLING_CALIBRATION_ORIGINS:]
    if calibration_method.endswith("quantile"):
        low, high = np.quantile(
            residuals, [ALPHA / 2.0, 1.0 - ALPHA / 2.0])
        return float(predicted + low), float(predicted + high)
    # Symmetric conformal-like band: finite-sample corrected level,
    # capped at the largest absolute residual.
    n = len(residuals)
    level = min(math.ceil((n + 1) * NOMINAL_COVERAGE) / n, 1.0)
    half = float(np.quantile(np.abs(residuals), level))
    return float(predicted - half), float(predicted + half)


def _summarize(rows):
    """Coverage, width and proper scores over scored interval rows."""
    if not rows:
        return {"coverage_numerator": 0, "coverage_denominator": 0,
                "coverage": None, "mean_width_kwh": None,
                "median_width_kwh": None,
                "mean_width_pct_of_actual": None,
                "mean_pinball_loss_kwh": None,
                "mean_interval_score_kwh": None,
                "misses_below": 0, "misses_above": 0}
    numerator = sum(1 for r in rows if r["covered"])
    return {
        "coverage_numerator": numerator,
        "coverage_denominator": len(rows),
        "coverage": numerator / len(rows),
        "mean_width_kwh": float(np.mean(
            [r["upper_kwh"] - r["lower_kwh"] for r in rows])),
        "median_width_kwh": float(np.median(
            [r["upper_kwh"] - r["lower_kwh"] for r in rows])),
        "mean_width_pct_of_actual": float(np.mean(
            [(r["upper_kwh"] - r["lower_kwh"]) / r["actual_kwh"]
             for r in rows]) * 100.0),
        "mean_pinball_loss_kwh": float(np.mean(
            [r["pinball_loss_kwh"] for r in rows])),
        "mean_interval_score_kwh": float(np.mean(
            [r["interval_score_kwh"] for r in rows])),
        "misses_below": sum(1 for r in rows if r["miss"] == "below"),
        "misses_above": sum(1 for r in rows if r["miss"] == "above"),
    }


def _conditional(rows, key, values, label):
    """Miss table for one conditioning variable over scored rows."""
    table = []
    for value in values:
        cell = [r for r in rows if r[key] == value]
        summary = _summarize(cell)
        table.append({label: value, **summary})
    return table


def evaluate_calibration(daily, issued_weather_records=None):
    """Run the prequential calibration study on a daily frame.

    ``daily`` carries ``sum`` (kWh) and ``usable`` columns indexed by
    day, as produced by ``decision_analysis.interval_quality``.
    Origins, training windows and the untouched final block match
    ``wattwise.horizon_origins`` exactly, so the two studies score
    the same forecasts.
    """
    history = daily.loc[daily.usable, "sum"].astype(float)
    needed = MIN_HISTORY_DAYS + max(HORIZONS) + FINAL_BLOCK_DAYS
    if len(history) < needed:
        return {"available": False,
                "reason": (f"At least {needed} usable days are required "
                           f"for {MIN_HISTORY_DAYS} history days, a "
                           f"{max(HORIZONS)}-day window and the final "
                           f"{FINAL_BLOCK_DAYS}-day untouched block; "
                           f"got {len(history)}")}
    origins, final_start = _eligible_origins(history)
    if not origins:
        return {"available": False,
                "reason": "No eligible chronological origin before the "
                          "final untouched block"}

    # Point forecasts per origin and method, identical to the
    # many-origin study: one recursive 28-day path, cumulative sums
    # at each horizon.
    point_rows = {method: {horizon: [] for horizon in HORIZONS}
                  for method in METHODS}
    for origin in origins:
        train = history[history.index < origin].tail(TRAIN_WINDOW_DAYS)
        window = pd.date_range(origin, periods=max(HORIZONS), freq="D")
        actual_path = history.reindex(window).to_numpy()
        trailing = history[history.index < origin].tail(28)
        for method in METHODS:
            path = predict_daily(train, window, method)
            for horizon in HORIZONS:
                point_rows[method][horizon].append({
                    "origin": origin,
                    "season": season_of(origin),
                    "origin_weekday": origin.day_name(),
                    "trailing_28d_mean_kwh": float(trailing.mean()),
                    "actual_kwh": float(actual_path[:horizon].sum()),
                    "predicted_kwh": float(path[:horizon].sum()),
                })

    # Prequential scoring: a band at an origin uses only residuals
    # from earlier origins whose whole target window ends before it,
    # at the same horizon and for the same point method.
    scored = []
    look_ahead_violations = 0
    for method in METHODS:
        for horizon in HORIZONS:
            cell = point_rows[method][horizon]
            for i, row in enumerate(cell):
                prior = [r for r in cell[:i]
                         if r["origin"] + pd.Timedelta(days=horizon)
                         <= row["origin"]]
                if len(prior) < MIN_CALIBRATION_ORIGINS:
                    continue
                latest_end = max(
                    r["origin"] + pd.Timedelta(days=horizon - 1)
                    for r in prior)
                if latest_end >= row["origin"]:
                    look_ahead_violations += 1
                residuals = [r["actual_kwh"] - r["predicted_kwh"]
                             for r in prior]
                for calibration_method in CALIBRATION_METHODS:
                    lower, upper = _band(
                        calibration_method, residuals,
                        row["predicted_kwh"])
                    actual = row["actual_kwh"]
                    scored.append({
                        "origin": str(row["origin"].date()),
                        "season": row["season"],
                        "origin_weekday": row["origin_weekday"],
                        "trailing_28d_mean_kwh":
                            row["trailing_28d_mean_kwh"],
                        "horizon_days": horizon,
                        "method": method,
                        "calibration_method": calibration_method,
                        "actual_kwh": actual,
                        "predicted_kwh": row["predicted_kwh"],
                        "lower_kwh": lower,
                        "upper_kwh": upper,
                        "covered": bool(lower <= actual <= upper),
                        "miss": ("below" if actual < lower else
                                 "above" if actual > upper else None),
                        "pinball_loss_kwh": (
                            _pinball(actual, lower, ALPHA / 2.0)
                            + _pinball(actual, upper,
                                       1.0 - ALPHA / 2.0)) / 2.0,
                        "interval_score_kwh": interval_score(
                            actual, lower, upper),
                        "calibration_origins": len(prior),
                        "latest_calibration_target_end":
                            str(latest_end.date()),
                    })

    # Trailing-usage conditioning uses only usage known at each
    # origin; the median split over scored origins is descriptive.
    for method in METHODS:
        for horizon in HORIZONS:
            for calibration_method in CALIBRATION_METHODS:
                cell = [r for r in scored
                        if r["method"] == method
                        and r["horizon_days"] == horizon
                        and r["calibration_method"] == calibration_method]
                if not cell:
                    continue
                median = float(np.median(
                    [r["trailing_28d_mean_kwh"] for r in cell]))
                for row in cell:
                    row["usage_level"] = (
                        "lower_half"
                        if row["trailing_28d_mean_kwh"] <= median
                        else "upper_half")

    by_horizon = []
    for horizon in HORIZONS:
        for method in METHODS:
            for calibration_method in CALIBRATION_METHODS:
                cell = [r for r in scored
                        if r["horizon_days"] == horizon
                        and r["method"] == method
                        and r["calibration_method"] == calibration_method]
                by_horizon.append({
                    "horizon_days": horizon,
                    "method": method,
                    "calibration_method": calibration_method,
                    **_summarize(cell),
                })

    # Conditional misses and drift are reported for the persistence
    # control under every calibration method, so the tables stay
    # readable beside the full by-horizon grid.
    control = [r for r in scored if r["method"] == "weekly_naive"]
    by_season = []
    by_usage = []
    weekday_rows = []
    drift = []
    for horizon in HORIZONS:
        for calibration_method in CALIBRATION_METHODS:
            cell = [r for r in control
                    if r["horizon_days"] == horizon
                    and r["calibration_method"] == calibration_method]
            for row in _conditional(cell, "season", SEASONS, "season"):
                by_season.append({"horizon_days": horizon,
                                  "calibration_method":
                                      calibration_method, **row})
            for row in _conditional(cell, "usage_level",
                                    ("lower_half", "upper_half"),
                                    "usage_level"):
                by_usage.append({"horizon_days": horizon,
                                 "calibration_method":
                                     calibration_method, **row})
            half = len(cell) // 2
            first = _summarize(cell[:half])
            second = _summarize(cell[half:])
            drift.append({
                "horizon_days": horizon,
                "calibration_method": calibration_method,
                "first_half": {
                    "origins": [cell[0]["origin"],
                                cell[half - 1]["origin"]] if half else [],
                    "numerator": first["coverage_numerator"],
                    "denominator": first["coverage_denominator"],
                    "coverage": first["coverage"],
                    "mean_width_kwh": first["mean_width_kwh"],
                    "mean_interval_score_kwh":
                        first["mean_interval_score_kwh"],
                },
                "second_half": {
                    "origins": [cell[half]["origin"],
                                cell[-1]["origin"]] if cell else [],
                    "numerator": second["coverage_numerator"],
                    "denominator": second["coverage_denominator"],
                    "coverage": second["coverage"],
                    "mean_width_kwh": second["mean_width_kwh"],
                    "mean_interval_score_kwh":
                        second["mean_interval_score_kwh"],
                },
                "coverage_change": (
                    second["coverage"] - first["coverage"]
                    if first["coverage"] is not None
                    and second["coverage"] is not None else None),
            })
    weekdays = sorted({r["origin_weekday"] for r in control})
    for weekday in weekdays:
        cell = [r for r in control if r["origin_weekday"] == weekday]
        weekday_rows.append({"origin_weekday": weekday,
                             **_summarize(cell)})

    if issued_weather_records:
        from wattwise.horizon_origins import assess_issued_weather
        weather = assess_issued_weather(
            issued_weather_records, origins, max(HORIZONS))
    else:
        weather = {"status": "not_measured",
                   "reason": ("No forecast archive issued at each origin "
                              "is committed; the committed weather file "
                              "is realized ERA5 reanalysis and never "
                              "stands in for an issued forecast, so no "
                              "candidate reads weather."),
                   "unblocking_spec": ISSUED_WEATHER_SPEC}

    return {
        "available": True,
        "protocol": {
            "horizons_days": list(HORIZONS),
            "methods": list(METHODS),
            "calibration_methods": list(CALIBRATION_METHODS),
            "nominal_coverage": NOMINAL_COVERAGE,
            "min_history_days": MIN_HISTORY_DAYS,
            "origin_stride_days": ORIGIN_STRIDE_DAYS,
            "train_window_days": TRAIN_WINDOW_DAYS,
            "min_calibration_origins": MIN_CALIBRATION_ORIGINS,
            "rolling_calibration_origins": ROLLING_CALIBRATION_ORIGINS,
            "prequential": True,
            "direct_at_target_horizon": True,
            "season_definition": "meteorological season of the origin",
            "usage_definition": ("trailing 28-day mean daily kWh "
                                 "before the origin, median split "
                                 "over scored origins, descriptive"),
        },
        "series": {
            "usable_days": int(len(history)),
            "first_usable_day": str(history.index[0].date()),
            "last_usable_day": str(history.index[-1].date()),
        },
        "origins": {
            "count": len(origins),
            "first": str(origins[0].date()),
            "last": str(origins[-1].date()),
            "last_target_end": str(
                (origins[-1]
                 + pd.Timedelta(days=max(HORIZONS) - 1)).date()),
            "dates": [str(o.date()) for o in origins],
        },
        "final_untouched_block": {
            "start": str(final_start.date()),
            "end": str(history.index[-1].date()),
            "days": FINAL_BLOCK_DAYS,
            "used_for": [],
            "note": ("Reserved: no training, calibration or scoring "
                     "reads this block. It rolls forward as new "
                     "observations accumulate."),
        },
        "look_ahead_audit": {
            "intervals_evaluated": len(scored),
            "look_ahead_violations": look_ahead_violations,
            "direct_at_target_horizon": True,
            "rule": ("Every band uses only earlier calibration "
                     "origins whose whole target window ends before "
                     "the scored origin, with residuals measured at "
                     "the scored horizon."),
        },
        "by_horizon": by_horizon,
        "conditional_misses": {
            "method": "weekly_naive",
            "by_season": by_season,
            "by_origin_weekday": {
                "status": ("single_weekday_origins"
                           if len(weekdays) == 1 else "measured"),
                "rows": weekday_rows,
                "note": ("Origins stride by seven days, so every "
                         "scored origin falls on the same weekday "
                         "and weekday-conditional coverage for other "
                         "weekdays is not measured by this design."
                         if len(weekdays) == 1 else
                         "Coverage by the weekday of the origin."),
            },
            "by_trailing_usage": by_usage,
        },
        "temporal_drift": drift,
        "scored_intervals": scored,
        "coverage_verdict": {
            "certified": False,
            "nominal_coverage": NOMINAL_COVERAGE,
            "note": ("Coverage is measured on overlapping weekly "
                     "origins from one household over one seasonal "
                     "cycle. Temporal dependence and seasonal drift "
                     "break the exchangeability behind naive "
                     "conformal guarantees, so no band is certified "
                     "at the nominal level and no 80 percent claim "
                     "is made beyond the measured numerators and "
                     "denominators. One 28-day held-out origin "
                     "cannot certify monthly coverage."),
        },
        "issued_weather": weather,
        "open_bill_band": {
            "status": "not_a_calibrated_monthly_interval",
            "note": ("The open-bill band sums daily bounds and is a "
                     "conservative envelope. It is not scored as "
                     "monthly coverage here, and the weather slope "
                     "interval is a descriptive bootstrap band, not "
                     "a forecast interval."),
        },
        "promotion": {
            "promoted": False,
            "rule": ("No band construction is promoted from this "
                     "study. Choosing one on the same origins that "
                     "measured it would reuse the evaluation set; a "
                     "choice needs fresh origins under a predeclared "
                     "rule."),
        },
    }
