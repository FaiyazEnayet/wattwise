"""Cumulative-horizon forecast evaluation over many chronological origins.

The frozen forecast protocol in ``decision_analysis.forecast_analysis``
calibrates 7/14/28-day cumulative errors on the origins inside one
84-day span, and its final 28-day holdout admits at most one complete
28-day window. This module extends the same three transparent
candidates (weekly persistence, weekday median, regularized
autoregression) over every eligible chronological origin the committed
series supports, so usefulness at the actual horizon rests on many
origins in every season the data covers instead of one window.

Protocol, fixed before evaluation:

- Origins are weekly (every seventh eligible usable day), identical
  for all three horizons, and each origin needs at least
  ``MIN_HISTORY_DAYS`` earlier usable days and a complete 28-day
  target window of usable days.
- Training reads only days before the origin (at most the last
  ``TRAIN_WINDOW_DAYS``). Calibration bounds for an origin come only
  from earlier origins whose whole target window ends before it.
- The final ``FINAL_BLOCK_DAYS`` usable days are a reserved untouched
  block: no training, calibration or scoring reads them, so mutating
  them cannot move any published table. As new observations
  accumulate the block rolls forward and earlier origins enter the
  evaluation only after a newer block exists.
- No weather enters any candidate. The committed weather file is
  realized reanalysis, not a forecast issued at each origin, so the
  issued-weather arm is recorded as not_measured with the exact
  archive that would unblock it. Realized weather never stands in
  for an issued forecast.
- Nothing is promoted from this study. Seasonal persistence and the
  transparent regression are compared first; a neural architecture
  is considered only after that comparison, under its own protocol.

Bias is mean(predicted - actual) in kWh over the cumulative window.
Coverage is the share of origins whose actual cumulative total falls
inside the 80 percent calibration bounds built from earlier origins.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wattwise.decision_analysis import predict_daily

HORIZONS = (7, 14, 28)
METHODS = ("weekly_naive", "weekday_median", "ridge_ar")
MIN_HISTORY_DAYS = 120
ORIGIN_STRIDE_DAYS = 7
FINAL_BLOCK_DAYS = 28
TRAIN_WINDOW_DAYS = 240
MIN_CALIBRATION_ORIGINS = 8
SEASONS = ("winter", "spring", "summer", "autumn")

ISSUED_WEATHER_SPEC = (
    "A committed forecast archive with one record per origin carrying "
    "issued_at (a timestamp at or before the origin), valid_start and "
    "valid_end covering the full horizon window, provider and model "
    "run identity, and hourly temperature_f (and relative_humidity_pct "
    "if used) values for the household area under the same private "
    "location policy as the reanalysis file. Records issued after "
    "their origin, or valid windows shorter than the horizon, do not "
    "count."
)


def season_of(day) -> str:
    """Meteorological season of a date-like value."""
    month = pd.Timestamp(day).month
    if month in (12, 1, 2):
        return "winter"
    if month in (3, 4, 5):
        return "spring"
    if month in (6, 7, 8):
        return "summer"
    return "autumn"


def assess_issued_weather(records, origins, horizon_days):
    """Whether an issued-forecast archive covers every origin.

    A record counts for an origin only when it was issued at or
    before the origin and its valid window covers the whole horizon.
    Anything else leaves the arm not_measured; realized weather is
    never substituted.
    """
    origins = [pd.Timestamp(o) for o in origins]
    missing = []
    for origin in origins:
        target_end = origin + pd.Timedelta(days=horizon_days - 1)
        covered = False
        for record in records or []:
            issued = pd.Timestamp(record["issued_at"])
            valid_start = pd.Timestamp(record["valid_start"])
            valid_end = pd.Timestamp(record["valid_end"])
            if (issued <= origin and valid_start <= origin
                    and valid_end >= target_end):
                covered = True
                break
        if not covered:
            missing.append(str(origin.date()))
    if missing:
        return {"status": "not_measured",
                "horizon_days": horizon_days,
                "missing_origins": missing,
                "unblocking_spec": ISSUED_WEATHER_SPEC}
    return {"status": "measured", "horizon_days": horizon_days,
            "origins": len(origins)}


def _eligible_origins(history):
    """Weekly origins with history, a complete window, before the block."""
    final_start = history.index[-FINAL_BLOCK_DAYS]
    origins = []
    for position, day in enumerate(history.index):
        if position < MIN_HISTORY_DAYS:
            continue
        if (position - MIN_HISTORY_DAYS) % ORIGIN_STRIDE_DAYS:
            continue
        window = pd.date_range(day, periods=max(HORIZONS), freq="D")
        if window[-1] >= final_start:
            continue
        if not window.isin(history.index).all():
            continue
        origins.append(day)
    return origins, final_start


def _summarize(rows):
    """Aggregate origin rows into one error-table cell."""
    if not rows:
        return {"origins": 0, "status": "no_origins", "mae_kwh": None,
                "rmse_kwh": None, "bias_kwh": None,
                "mae_pct_of_actual": None, "mean_actual_kwh": None,
                "coverage_80": None, "coverage_origins": 0,
                "mean_interval_width_kwh": None}
    errors = np.array([r["predicted_kwh"] - r["actual_kwh"] for r in rows])
    covered = [r for r in rows if r["covered"] is not None]
    return {
        "origins": len(rows),
        "status": "measured",
        "mae_kwh": float(np.mean(np.abs(errors))),
        "rmse_kwh": float(np.sqrt(np.mean(errors ** 2))),
        "bias_kwh": float(np.mean(errors)),
        "mae_pct_of_actual": float(np.mean(
            [abs(r["predicted_kwh"] - r["actual_kwh"]) / r["actual_kwh"]
             for r in rows]) * 100.0),
        "mean_actual_kwh": float(np.mean([r["actual_kwh"] for r in rows])),
        "coverage_80": (float(np.mean([r["covered"] for r in covered]))
                        if covered else None),
        "coverage_origins": len(covered),
        "mean_interval_width_kwh": (
            float(np.mean([r["interval_width_kwh"] for r in covered]))
            if covered else None),
    }


def evaluate_horizon_origins(daily, issued_weather_records=None):
    """Run the many-origin cumulative evaluation on a daily frame.

    ``daily`` carries ``sum`` (kWh) and ``usable`` columns indexed by
    day, as produced by ``decision_analysis.interval_quality``.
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

    # One recursive 28-day path per origin and method; cumulative
    # totals at each horizon come from the same issued forecast.
    rows = {method: {horizon: [] for horizon in HORIZONS}
            for method in METHODS}
    for origin in origins:
        train = history[history.index < origin].tail(TRAIN_WINDOW_DAYS)
        window = pd.date_range(origin, periods=max(HORIZONS), freq="D")
        actual_path = history.reindex(window).to_numpy()
        for method in METHODS:
            path = predict_daily(train, window, method)
            for horizon in HORIZONS:
                rows[method][horizon].append({
                    "origin": origin,
                    "season": season_of(origin),
                    "actual_kwh": float(actual_path[:horizon].sum()),
                    "predicted_kwh": float(path[:horizon].sum()),
                    "covered": None,
                    "interval_width_kwh": None,
                })

    # Calibration bounds use only earlier origins whose whole target
    # window ends before the origin being scored.
    for method in METHODS:
        for horizon in HORIZONS:
            cell = rows[method][horizon]
            for i, row in enumerate(cell):
                prior = [r["actual_kwh"] - r["predicted_kwh"]
                         for r in cell[:i]
                         if r["origin"] + pd.Timedelta(days=horizon)
                         <= row["origin"]]
                if len(prior) < MIN_CALIBRATION_ORIGINS:
                    continue
                low, high = np.quantile(prior, [0.1, 0.9])
                row["covered"] = bool(
                    row["predicted_kwh"] + low <= row["actual_kwh"]
                    <= row["predicted_kwh"] + high)
                row["interval_width_kwh"] = float(high - low)

    by_horizon = []
    by_season_horizon = []
    for horizon in HORIZONS:
        for method in METHODS:
            cell = rows[method][horizon]
            by_horizon.append({"horizon_days": horizon, "method": method,
                               **_summarize(cell)})
            for season in SEASONS:
                by_season_horizon.append({
                    "season": season, "horizon_days": horizon,
                    "method": method,
                    **_summarize([r for r in cell
                                  if r["season"] == season])})

    worst_origins = []
    for horizon in HORIZONS:
        for method in METHODS:
            cell = rows[method][horizon]
            worst = max(cell, key=lambda r: abs(
                r["predicted_kwh"] - r["actual_kwh"]))
            worst_origins.append({
                "horizon_days": horizon, "method": method,
                "origin": str(worst["origin"].date()),
                "season": worst["season"],
                "actual_kwh": worst["actual_kwh"],
                "predicted_kwh": worst["predicted_kwh"],
                "abs_error_kwh": abs(worst["predicted_kwh"]
                                     - worst["actual_kwh"]),
                "abs_error_pct_of_actual": abs(
                    worst["predicted_kwh"] - worst["actual_kwh"])
                / worst["actual_kwh"] * 100.0,
            })

    comparison = []
    for horizon in HORIZONS:
        persistence = rows["weekly_naive"][horizon]
        regression = rows["ridge_ar"][horizon]
        wins = losses = ties = 0
        for base, challenger in zip(persistence, regression):
            base_err = abs(base["predicted_kwh"] - base["actual_kwh"])
            challenger_err = abs(challenger["predicted_kwh"]
                                 - challenger["actual_kwh"])
            if challenger_err < base_err - 1e-9:
                wins += 1
            elif base_err < challenger_err - 1e-9:
                losses += 1
            else:
                ties += 1
        comparison.append({"horizon_days": horizon,
                           "origins": len(persistence),
                           "regression_wins": wins,
                           "persistence_wins": losses, "ties": ties})

    thin_cells = [
        {"season": r["season"], "horizon_days": r["horizon_days"],
         "method": r["method"], "origins": r["origins"]}
        for r in by_season_horizon
        if r["method"] == "weekly_naive" and r["origins"] < 5]
    coverage_shortfalls = [
        {"horizon_days": r["horizon_days"], "method": r["method"],
         "coverage_80": r["coverage_80"],
         "coverage_origins": r["coverage_origins"]}
        for r in by_horizon
        if r["coverage_80"] is not None and r["coverage_80"] < 0.8]

    if issued_weather_records:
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
            "min_history_days": MIN_HISTORY_DAYS,
            "origin_stride_days": ORIGIN_STRIDE_DAYS,
            "train_window_days": TRAIN_WINDOW_DAYS,
            "min_calibration_origins": MIN_CALIBRATION_ORIGINS,
            "identical_origins_across_horizons": True,
            "bias_definition": "mean(predicted - actual) kWh",
            "season_definition": "meteorological season of the origin",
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
        "by_horizon": by_horizon,
        "by_season_horizon": by_season_horizon,
        "failure_regimes": {
            "worst_origins": worst_origins,
            "regression_vs_persistence": comparison,
            "thin_season_cells": thin_cells,
            "coverage_below_80": coverage_shortfalls,
            "note": ("Worst origins, head-to-head losses, thin season "
                     "cells and coverage shortfalls are published "
                     "beside the headline tables. Weekly origins with "
                     "28-day windows overlap, so origin counts are "
                     "not independent samples."),
        },
        "issued_weather": weather,
        "promotion": {
            "promoted": False,
            "rule": ("No promotion from this study. Seasonal "
                     "persistence and transparent regression are "
                     "compared first; any neural architecture or "
                     "issued-weather candidate needs its own "
                     "predeclared protocol and fresh origins."),
        },
    }
