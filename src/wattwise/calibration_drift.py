"""Calibration drift benchmark for forecast intervals (E6).

The prequential calibration study in ``wattwise.calibration``
measures whether 80 percent bands cover chronological held-out
origins at the 7/14/28-day cumulative horizons. This benchmark asks
the follow-on planning question: how does that calibration drift as
origins move through the year, and is any band construction steady
enough to support risk-aware planning?

Five constructions are scored on identical origins, for each of the
three transparent point methods, at daily (1-day) and cumulative
7/14/28-day horizons directly:

- ``expanding_quantile``: the current empirical residual band, the
  10th and 90th percentiles of every admissible earlier residual.
- ``rolling_quantile``: rolling historical quantiles over only the
  most recent admissible residuals.
- ``expanding_conformal_absolute`` and
  ``rolling_conformal_absolute``: the symmetric conformal-like
  absolute-residual bands from the calibration study.
- ``adapted_conformal_absolute``: the candidate. A symmetric
  conformal-like band whose miscoverage level adapts online in the
  style of adaptive conformal inference: after a miss the level
  falls, so the next band widens, and after a covered origin it
  relaxes slightly. The step size is fixed before scoring, feedback
  from a scored origin is applied only once its whole target window
  ends before the origin being scored, and no coefficient is fitted
  on the scored origins.

Drift is reported three ways for every available group: coverage
with its numerator and denominator plus interval width over the
full scored span, the same quantities inside early, middle and
late chronological blocks of scored origins, and a rolling
trailing-origin coverage trajectory. Season groups are reported on
the same terms.

These remain conformal-like constructions, not conformal
guarantees. Weekly origins with overlapping windows, seasonal
drift and one household over one seasonal cycle break the
exchangeability that split-conformal coverage proofs assume, so
coverage is measured against the existing nominal 80 percent level
and never certified, no coverage target beyond that nominal level
is invented, and no construction is promoted from the origins that
measured it. The final ``FINAL_BLOCK_DAYS`` usable days stay
untouched exactly as in the many-origin study.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from wattwise.calibration import (
    ALPHA,
    CALIBRATION_METHODS,
    NOMINAL_COVERAGE,
    ROLLING_CALIBRATION_ORIGINS,
    _band,
    _summarize,
    interval_score,
)
from wattwise.decision_analysis import predict_daily
from wattwise.horizon_origins import (
    FINAL_BLOCK_DAYS,
    HORIZONS,
    METHODS,
    MIN_CALIBRATION_ORIGINS,
    MIN_HISTORY_DAYS,
    ORIGIN_STRIDE_DAYS,
    SEASONS,
    TRAIN_WINDOW_DAYS,
    _eligible_origins,
    season_of,
)

DRIFT_HORIZONS = (1,) + HORIZONS
BAND_CONSTRUCTIONS = CALIBRATION_METHODS + ("adapted_conformal_absolute",)
# Predeclared before scoring and never tuned on the scored origins.
ADAPTATION_STEP = 0.05
ALPHA_MIN = 0.01
ALPHA_MAX = 0.99
ROLLING_COVERAGE_ORIGINS = 8
BLOCKS = ("early", "middle", "late")


def adapt_alpha(alpha_t, covered, step=ADAPTATION_STEP):
    """One adaptive-conformal update of the miscoverage level.

    A miss (``covered`` false) lowers the level by
    ``step * (1 - ALPHA)`` so the next band widens; a covered origin
    raises it by ``step * ALPHA``. The level is clipped to the
    predeclared ``[ALPHA_MIN, ALPHA_MAX]`` bounds.
    """
    error = 0.0 if covered else 1.0
    updated = float(alpha_t) + step * (ALPHA - error)
    return float(min(max(updated, ALPHA_MIN), ALPHA_MAX))


def _adapted_band(residuals, predicted, alpha_t):
    """Symmetric conformal-like band at the adapted level."""
    residuals = np.asarray(residuals, dtype=float)
    n = len(residuals)
    level = min(math.ceil((n + 1) * (1.0 - alpha_t)) / n, 1.0)
    half = float(np.quantile(np.abs(residuals), level))
    return float(predicted - half), float(predicted + half)


def _group_rows(scored, key, values, label):
    rows = []
    for horizon in DRIFT_HORIZONS:
        for method in METHODS:
            for construction in BAND_CONSTRUCTIONS:
                cell = [r for r in scored
                        if r["horizon_days"] == horizon
                        and r["method"] == method
                        and r["calibration_method"] == construction]
                for value in values:
                    group = [r for r in cell if r[key] == value]
                    rows.append({
                        "horizon_days": horizon,
                        "horizon_kind": ("daily" if horizon == 1
                                         else "cumulative"),
                        "method": method,
                        "calibration_method": construction,
                        label: value,
                        **_summarize(group),
                    })
    return rows


def evaluate_calibration_drift(daily):
    """Run the calibration drift benchmark on a daily frame.

    ``daily`` carries ``sum`` (kWh) and ``usable`` columns indexed by
    day, as produced by ``decision_analysis.interval_quality``.
    Origins, training windows and the untouched final block match
    ``wattwise.horizon_origins`` exactly, so this benchmark scores
    the same forecasts as the many-origin and calibration studies,
    plus the daily horizon from the same recursive paths.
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

    point_rows = {method: {horizon: [] for horizon in DRIFT_HORIZONS}
                  for method in METHODS}
    for origin in origins:
        train = history[history.index < origin].tail(TRAIN_WINDOW_DAYS)
        window = pd.date_range(origin, periods=max(HORIZONS), freq="D")
        actual_path = history.reindex(window).to_numpy()
        for method in METHODS:
            path = predict_daily(train, window, method)
            for horizon in DRIFT_HORIZONS:
                point_rows[method][horizon].append({
                    "origin": origin,
                    "season": season_of(origin),
                    "actual_kwh": float(actual_path[:horizon].sum()),
                    "predicted_kwh": float(path[:horizon].sum()),
                })

    # Prequential scoring. Every band, and every adaptation update,
    # uses only earlier origins whose whole target window ends
    # before the scored origin, at the scored horizon.
    scored = []
    look_ahead_violations = 0
    for method in METHODS:
        for horizon in DRIFT_HORIZONS:
            cell = point_rows[method][horizon]
            alpha_t = ALPHA
            adapted_history = []  # (origin, covered), scored order
            feedback_applied = 0
            feedback_latest_end = None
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
                # Delayed feedback: apply updates only from adapted
                # origins whose window has fully ended by now.
                while feedback_applied < len(adapted_history):
                    fb_origin, fb_covered = adapted_history[
                        feedback_applied]
                    if (fb_origin + pd.Timedelta(days=horizon)
                            > row["origin"]):
                        break
                    alpha_t = adapt_alpha(alpha_t, fb_covered)
                    feedback_latest_end = (
                        fb_origin + pd.Timedelta(days=horizon - 1))
                    feedback_applied += 1
                if (feedback_latest_end is not None
                        and feedback_latest_end >= row["origin"]):
                    look_ahead_violations += 1
                for construction in BAND_CONSTRUCTIONS:
                    if construction == "adapted_conformal_absolute":
                        lower, upper = _adapted_band(
                            residuals, row["predicted_kwh"], alpha_t)
                        row_alpha = alpha_t
                        row_feedback = feedback_applied
                        row_feedback_end = (
                            str(feedback_latest_end.date())
                            if feedback_latest_end is not None else None)
                    else:
                        lower, upper = _band(
                            construction, residuals,
                            row["predicted_kwh"])
                        row_alpha = ALPHA
                        row_feedback = None
                        row_feedback_end = None
                    actual = row["actual_kwh"]
                    covered = bool(lower <= actual <= upper)
                    scored.append({
                        "origin": str(row["origin"].date()),
                        "season": row["season"],
                        "horizon_days": horizon,
                        "horizon_kind": ("daily" if horizon == 1
                                         else "cumulative"),
                        "method": method,
                        "calibration_method": construction,
                        "actual_kwh": actual,
                        "predicted_kwh": row["predicted_kwh"],
                        "lower_kwh": lower,
                        "upper_kwh": upper,
                        "width_kwh": upper - lower,
                        "covered": covered,
                        "miss": ("below" if actual < lower else
                                 "above" if actual > upper else None),
                        "pinball_loss_kwh": (
                            max(ALPHA / 2.0 * (actual - lower),
                                (ALPHA / 2.0 - 1.0) * (actual - lower))
                            + max((1.0 - ALPHA / 2.0) * (actual - upper),
                                  (-ALPHA / 2.0) * (actual - upper))
                        ) / 2.0,
                        "interval_score_kwh": interval_score(
                            actual, lower, upper),
                        "alpha_t": row_alpha,
                        "calibration_origins": len(prior),
                        "latest_calibration_target_end":
                            str(latest_end.date()),
                        "feedback_origins_used": row_feedback,
                        "feedback_latest_target_end": row_feedback_end,
                    })
                    if construction == "adapted_conformal_absolute":
                        adapted_history.append((row["origin"], covered))

    # Chronological blocks: early, middle and late thirds of the
    # scored origins inside each cell, assigned by scored order.
    for method in METHODS:
        for horizon in DRIFT_HORIZONS:
            for construction in BAND_CONSTRUCTIONS:
                cell = [r for r in scored
                        if r["method"] == method
                        and r["horizon_days"] == horizon
                        and r["calibration_method"] == construction]
                n = len(cell)
                for position, row in enumerate(cell):
                    row["block"] = BLOCKS[min(2, (3 * position) // n)] \
                        if n else BLOCKS[0]

    by_horizon = []
    for horizon in DRIFT_HORIZONS:
        for method in METHODS:
            for construction in BAND_CONSTRUCTIONS:
                cell = [r for r in scored
                        if r["horizon_days"] == horizon
                        and r["method"] == method
                        and r["calibration_method"] == construction]
                summary = _summarize(cell)
                by_horizon.append({
                    "horizon_days": horizon,
                    "horizon_kind": ("daily" if horizon == 1
                                     else "cumulative"),
                    "method": method,
                    "calibration_method": construction,
                    **summary,
                    "coverage_minus_nominal": (
                        summary["coverage"] - NOMINAL_COVERAGE
                        if summary["coverage"] is not None else None),
                })

    by_block = _group_rows(scored, "block", BLOCKS, "block")
    by_season = _group_rows(scored, "season", SEASONS, "season")

    drift_summary = []
    for horizon in DRIFT_HORIZONS:
        for method in METHODS:
            for construction in BAND_CONSTRUCTIONS:
                blocks = {r["block"]: r for r in by_block
                          if r["horizon_days"] == horizon
                          and r["method"] == method
                          and r["calibration_method"] == construction}
                cell = [r for r in scored
                        if r["horizon_days"] == horizon
                        and r["method"] == method
                        and r["calibration_method"] == construction]
                early = blocks["early"]
                late = blocks["late"]
                coverages = [blocks[b]["coverage"] for b in BLOCKS
                             if blocks[b]["coverage"] is not None]
                drift_summary.append({
                    "horizon_days": horizon,
                    "horizon_kind": ("daily" if horizon == 1
                                     else "cumulative"),
                    "method": method,
                    "calibration_method": construction,
                    "first_scored_origin": (cell[0]["origin"]
                                            if cell else None),
                    "last_scored_origin": (cell[-1]["origin"]
                                           if cell else None),
                    "early_coverage_numerator":
                        early["coverage_numerator"],
                    "early_coverage_denominator":
                        early["coverage_denominator"],
                    "early_coverage": early["coverage"],
                    "early_mean_width_kwh": early["mean_width_kwh"],
                    "late_coverage_numerator":
                        late["coverage_numerator"],
                    "late_coverage_denominator":
                        late["coverage_denominator"],
                    "late_coverage": late["coverage"],
                    "late_mean_width_kwh": late["mean_width_kwh"],
                    "coverage_change_late_minus_early": (
                        late["coverage"] - early["coverage"]
                        if early["coverage"] is not None
                        and late["coverage"] is not None else None),
                    "block_coverage_range": (
                        max(coverages) - min(coverages)
                        if coverages else None),
                    "mean_width_change_late_minus_early_kwh": (
                        late["mean_width_kwh"] - early["mean_width_kwh"]
                        if early["mean_width_kwh"] is not None
                        and late["mean_width_kwh"] is not None
                        else None),
                })

    rolling = []
    for horizon in DRIFT_HORIZONS:
        for method in METHODS:
            for construction in BAND_CONSTRUCTIONS:
                cell = [r for r in scored
                        if r["horizon_days"] == horizon
                        and r["method"] == method
                        and r["calibration_method"] == construction]
                for end in range(ROLLING_COVERAGE_ORIGINS - 1, len(cell)):
                    window_rows = cell[
                        end - ROLLING_COVERAGE_ORIGINS + 1:end + 1]
                    summary = _summarize(window_rows)
                    rolling.append({
                        "horizon_days": horizon,
                        "horizon_kind": ("daily" if horizon == 1
                                         else "cumulative"),
                        "method": method,
                        "calibration_method": construction,
                        "window_first_origin": window_rows[0]["origin"],
                        "window_last_origin": window_rows[-1]["origin"],
                        "coverage_numerator":
                            summary["coverage_numerator"],
                        "coverage_denominator":
                            summary["coverage_denominator"],
                        "coverage": summary["coverage"],
                        "mean_width_kwh": summary["mean_width_kwh"],
                    })

    control_gaps = [
        {"horizon_days": r["horizon_days"],
         "calibration_method": r["calibration_method"],
         "coverage_numerator": r["coverage_numerator"],
         "coverage_denominator": r["coverage_denominator"],
         "coverage": r["coverage"],
         "coverage_minus_nominal": r["coverage_minus_nominal"],
         "mean_width_kwh": r["mean_width_kwh"]}
        for r in by_horizon if r["method"] == "weekly_naive"
    ]

    return {
        "available": True,
        "protocol": {
            "horizons_days": list(DRIFT_HORIZONS),
            "daily_horizon_days": 1,
            "cumulative_horizons_days": list(HORIZONS),
            "methods": list(METHODS),
            "band_constructions": list(BAND_CONSTRUCTIONS),
            "baselines": ["expanding_quantile", "rolling_quantile"],
            "candidate": "adapted_conformal_absolute",
            "nominal_coverage": NOMINAL_COVERAGE,
            "coverage_target_invented": False,
            "adaptation_step": ADAPTATION_STEP,
            "adaptation_step_predeclared": True,
            "alpha_bounds": [ALPHA_MIN, ALPHA_MAX],
            "feedback_rule": ("Adaptation updates use only scored "
                              "origins whose whole target window "
                              "ends before the origin being scored."),
            "min_history_days": MIN_HISTORY_DAYS,
            "origin_stride_days": ORIGIN_STRIDE_DAYS,
            "train_window_days": TRAIN_WINDOW_DAYS,
            "min_calibration_origins": MIN_CALIBRATION_ORIGINS,
            "rolling_calibration_origins": ROLLING_CALIBRATION_ORIGINS,
            "rolling_coverage_origins": ROLLING_COVERAGE_ORIGINS,
            "chronological_blocks": list(BLOCKS),
            "prequential": True,
            "direct_at_target_horizon": True,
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
            "note": ("Reserved: no training, calibration, adaptation "
                     "or scoring reads this block."),
        },
        "look_ahead_audit": {
            "intervals_evaluated": len(scored),
            "look_ahead_violations": look_ahead_violations,
            "test_fitted_calibration_coefficients": 0,
            "direct_at_target_horizon": True,
            "rule": ("Every band and every adaptation update uses "
                     "only earlier origins whose whole target "
                     "window ends before the scored origin, with "
                     "residuals measured at the scored horizon. The "
                     "adaptation step is fixed before scoring and "
                     "no coefficient is fitted on scored origins."),
        },
        "by_horizon": by_horizon,
        "by_chronological_block": by_block,
        "drift_summary": drift_summary,
        "rolling_coverage": rolling,
        "by_season": by_season,
        "scored_intervals": scored,
        "reliability_decision": {
            "certified": False,
            "nominal_coverage": NOMINAL_COVERAGE,
            "control_method": "weekly_naive",
            "control_coverage_gaps": control_gaps,
            "note": ("Coverage and drift are measured on overlapping "
                     "weekly origins from one household over one "
                     "seasonal cycle, so no band is certified at "
                     "the nominal level for risk-aware planning "
                     "from this benchmark alone. The measured "
                     "numerators, denominators, widths and block "
                     "drift show where each construction holds or "
                     "slips, and a planning choice needs fresh "
                     "origins under a predeclared rule."),
        },
        "promotion": {
            "promoted": False,
            "rule": ("No band construction is promoted from this "
                     "benchmark. Choosing one on the same origins "
                     "that measured it would reuse the evaluation "
                     "set; a choice needs fresh origins under a "
                     "predeclared rule."),
        },
    }
