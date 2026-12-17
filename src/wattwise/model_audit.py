"""Model audit suite: ablations, sweeps and shift tests (P9).

The many-origin study compares three transparent candidates on 31
identical weekly origins. This module audits the regularized
autoregression itself on exactly those origins and evaluation
targets, so every delta is measured against the shipped candidate
on the same days:

- Feature-drop ablations remove one feature group at a time
  (calendar weekday indicators, load lags at 7/14/28 days, the
  recent 7-day average) and also fit each group alone. The
  full-feature ridge at the incumbent penalty reproduces
  ``decision_analysis.predict_daily(..., "ridge_ar")`` exactly.
- A regularization sweep and a weather cooling-threshold sweep use
  grids declared here, before evaluation. Threshold and penalty
  selection read only the first half of the origins (the selection
  origins, whose 7-day targets end before the first evaluation
  origin); the selected values are then reported on the remaining
  evaluation origins. Nothing is promoted: the incumbent penalty
  and threshold stay in place whatever the sweep says.
- Weather enters in two labelled regimes. Realized conditional
  weather reads the target day's reanalysis temperature, which is
  not available at issuance and can only measure conditional
  association. Available weather is a persistence forecast, the
  last observed daily mean before the origin, which is what an
  issued forecast would have to beat. No forecast archive issued
  at each origin is committed, so the issued-weather arm is
  not_measured and realized weather never stands in for it.
- Season shift tests train on summer days only and winter days
  only and score the opposite season, with an all-history control
  on the identical origin subset. Where a season-restricted
  training set cannot exist yet in the committed series, the arm
  is recorded not_measured with the reason instead of a number.
- Test-day exclusions (dropping summer origins, dropping thin
  seasons, leave-one-origin-out, dropping the highest-usage
  quartile) and missing-data stress tests (masked training days,
  targets never masked) measure how much the headline ranking
  depends on particular origins or on complete history.

Every arm records its failures, feature count, training rows and a
deterministic fit-and-predict operation count as its prediction
cost; wall-clock time depends on the machine and is not published
as a finding. No coefficient is converted to money. The final
``FINAL_BLOCK_DAYS`` usable days are the same reserved untouched
block as the many-origin study: no training, selection or scoring
reads them, so mutating them cannot move any table here.

This is an exploratory audit with many comparisons on overlapping
origins from one household and one seasonal cycle. Differences are
published with their origin counts and worst origins, labelled
exploratory, and no arm is promoted from them.
"""

from __future__ import annotations

import bisect

import numpy as np
import pandas as pd

from wattwise.horizon_origins import (
    FINAL_BLOCK_DAYS,
    HORIZONS,
    ISSUED_WEATHER_SPEC,
    MIN_HISTORY_DAYS,
    ORIGIN_STRIDE_DAYS,
    TRAIN_WINDOW_DAYS,
    _eligible_origins,
    assess_issued_weather,
    season_of,
)

INCUMBENT_PENALTY = 10.0
INCUMBENT_THRESHOLD_F = 65.0
REGULARIZATION_GRID = (0.1, 1.0, 10.0, 100.0, 1000.0)
WEATHER_THRESHOLDS_F = (55.0, 60.0, 65.0, 70.0, 75.0)
MIN_SEASON_TRAIN_ROWS = 40
STRESS_SEED = 20261217

FEATURE_GROUPS = {
    "load_lags": 3,
    "recent_average": 1,
    "calendar": 6,
    "weather": 1,
}

# Feature groups per ablation variant. The intercept is always fit.
ABLATIONS = {
    "full": ("load_lags", "recent_average", "calendar"),
    "drop_calendar": ("load_lags", "recent_average"),
    "drop_load_lags": ("recent_average", "calendar"),
    "drop_recent_average": ("load_lags", "calendar"),
    "lags_only": ("load_lags",),
    "recent_average_only": ("recent_average",),
    "calendar_only": ("calendar",),
    "intercept_only": (),
}

STRESS_PATTERNS = (
    "drop_every_7th_day",
    "drop_contiguous_14_day_block",
    "drop_recent_7_days",
    "drop_random_25pct",
)


def _n_features(groups):
    return 1 + sum(FEATURE_GROUPS[g] for g in groups)


def ridge_path(history, dates, groups=ABLATIONS["full"],
               penalty=INCUMBENT_PENALTY, weather_feature=None,
               train_season=None):
    """Recursive ridge forecast path with a chosen feature set.

    ``history`` is a daily kWh series ending before the first
    forecast date. ``weather_feature`` is an optional series of
    cooling-degree values indexed by day, already transformed for
    the regime being audited; the caller decides what was knowable
    when. ``train_season`` restricts training rows to days in that
    meteorological season while lag features still read the full
    past, exactly as they would at issuance.

    With the full feature set, the incumbent penalty, no weather
    and no season restriction this reproduces
    ``predict_daily(history, dates, "ridge_ar")`` exactly.
    """
    groups = tuple(groups)
    ordinals = [day.toordinal() for day in history.index]
    values = [float(v) for v in history.to_numpy()]
    prefix = [0.0]
    for value in values:
        prefix.append(prefix[-1] + value)
    by_ordinal = dict(zip(ordinals, values))
    weather = {}
    if weather_feature is not None:
        if isinstance(weather_feature, dict):
            weather = {int(day): float(v)
                       for day, v in weather_feature.items()}
        else:
            weather = {day.toordinal(): float(v)
                       for day, v in weather_feature.items()}
    failures = []

    def features(day_ordinal, weekday):
        # Entries strictly before the target day, as in predict_daily.
        stop = bisect.bisect_left(ordinals, day_ordinal)

        def lag(n):
            target = day_ordinal - n
            if target in by_ordinal and target < day_ordinal:
                return by_ordinal[target]
            if stop:
                return float(np.median(values[max(0, stop - 28):stop]))
            return 0.0

        row = [1.0]
        if "load_lags" in groups:
            row += [lag(7), lag(14), lag(28)]
        if "recent_average" in groups:
            count = min(7, stop)
            row.append((prefix[stop] - prefix[stop - count]) / count
                       if count else 0.0)
        if "calendar" in groups:
            row += [1.0 if weekday == d else 0.0 for d in range(1, 7)]
        if "weather" in groups:
            if day_ordinal in weather:
                row.append(weather[day_ordinal])
            else:
                failures.append({
                    "day": str(pd.Timestamp.fromordinal(
                        day_ordinal).date()),
                    "reason": "weather feature missing; recorded as 0 "
                              "cooling degrees for this row"})
                row.append(0.0)
        return row

    weekdays = list(history.index.weekday)
    months = list(history.index.month)
    rows, target = [], []
    for position in range(28, len(ordinals)):
        if train_season is not None:
            month = months[position]
            season = ("winter" if month in (12, 1, 2) else
                      "spring" if month in (3, 4, 5) else
                      "summer" if month in (6, 7, 8) else "autumn")
            if season != train_season:
                continue
        rows.append(features(ordinals[position], weekdays[position]))
        target.append(values[position])
    p = _n_features(groups)
    if rows:
        X = np.asarray(rows)
        y = np.asarray(target)
        penalty_matrix = np.eye(p) * penalty
        penalty_matrix[0, 0] = 0.001
        try:
            coefficients = np.linalg.solve(
                X.T @ X + penalty_matrix, X.T @ y)
        except np.linalg.LinAlgError:
            coefficients = np.linalg.lstsq(
                X.T @ X + penalty_matrix, X.T @ y, rcond=None)[0]
            failures.append({"day": None,
                             "reason": "singular system; least-squares "
                                       "fallback used"})
        if not np.all(np.isfinite(coefficients)):
            failures.append({"day": None,
                             "reason": "non-finite coefficients; "
                                       "training median used"})
            coefficients = None
    else:
        coefficients = None
        failures.append({"day": None,
                         "reason": "no training rows; training median "
                                   "used"})
    fallback = float(np.median(values[-28:])) if values else 0.0

    path = []
    for day in pd.DatetimeIndex(dates):
        if coefficients is None:
            value = fallback
        else:
            value = float(np.asarray(
                features(day.toordinal(), day.weekday())) @ coefficients)
        value = max(value, 0.0)
        if not np.isfinite(value):
            failures.append({"day": str(day.date()),
                             "reason": "non-finite prediction; "
                                       "training median used"})
            value = fallback
        path.append(value)
        ordinals.append(day.toordinal())
        values.append(value)
        prefix.append(prefix[-1] + value)
        by_ordinal[day.toordinal()] = value
    info = {
        "n_features": p,
        "train_rows": len(rows),
        "failures": failures,
        # Deterministic cost proxy: forming and solving the normal
        # equations plus scoring the recursive path, in approximate
        # multiply-add operations. Wall-clock time is machine
        # dependent and is not published as a finding.
        "fit_predict_ops": int(len(rows) * p * p + p ** 3
                               + len(path) * p),
    }
    return np.asarray(path), info


def _naive_path(history, dates):
    """Weekly persistence path, identical to predict_daily weekly_naive."""
    by_ordinal = {day.toordinal(): float(v)
                  for day, v in zip(history.index, history.to_numpy())}
    values = [float(v) for v in history.to_numpy()]
    path = []
    for day in pd.DatetimeIndex(dates):
        target = day.toordinal() - 7
        if target in by_ordinal:
            value = by_ordinal[target]
        else:
            value = float(np.median(values[-28:]))
        value = max(float(value), 0.0)
        path.append(value)
        by_ordinal[day.toordinal()] = value
        values.append(value)
    info = {"n_features": 1, "train_rows": len(history), "failures": [],
            "fit_predict_ops": int(len(path))}
    return np.asarray(path), info


def _summarize(errors_by_origin):
    """MAE/RMSE/bias over (origin, predicted, actual) triples."""
    errors = np.array([pred - actual
                       for _origin, pred, actual in errors_by_origin])
    worst = max(errors_by_origin,
                key=lambda r: abs(r[1] - r[2]))
    return {
        "origins": len(errors_by_origin),
        "mae_kwh": float(np.mean(np.abs(errors))),
        "rmse_kwh": float(np.sqrt(np.mean(errors ** 2))),
        "bias_kwh": float(np.mean(errors)),
        "worst_origin": str(worst[0].date()),
        "worst_abs_error_kwh": float(abs(worst[1] - worst[2])),
    }


def evaluate_model_audit(daily, daily_temp_f=None,
                         issued_weather_records=None):
    """Run the audit on a daily frame and optional daily mean temp.

    ``daily`` carries ``sum`` (kWh) and ``usable`` columns indexed
    by day, as produced by ``decision_analysis.interval_quality``.
    ``daily_temp_f`` is realized reanalysis daily mean temperature
    in Fahrenheit indexed by day, or None.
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
    last_target_end = origins[-1] + pd.Timedelta(days=max(HORIZONS) - 1)

    actual = {}
    for origin in origins:
        window = pd.date_range(origin, periods=max(HORIZONS), freq="D")
        path = history.reindex(window).to_numpy()
        for horizon in HORIZONS:
            actual[(origin, horizon)] = float(path[:horizon].sum())

    # Each arm records its scored (origin, horizon, actual) triples
    # so the comparison audit can prove identical targets, not
    # merely identical origin counts.
    scored = {}

    def run_arm(arm_id, predict):
        """Score one arm on every origin; return per-horizon triples."""
        triples = {horizon: [] for horizon in HORIZONS}
        infos = []
        for origin in origins:
            train = history[history.index < origin].tail(
                TRAIN_WINDOW_DAYS)
            window = pd.date_range(origin, periods=max(HORIZONS),
                                   freq="D")
            path, info = predict(origin, train, window)
            infos.append((origin, info))
            for horizon in HORIZONS:
                triples[horizon].append(
                    (origin, float(path[:horizon].sum()),
                     actual[(origin, horizon)]))
        scored[arm_id] = {(origin, horizon, act)
                          for horizon in HORIZONS
                          for origin, _pred, act in triples[horizon]}
        return triples, infos

    def arm_rows(arm_id, triples, infos, extra, reference=None):
        rows = []
        failures = [{"origin": str(origin.date()), **failure}
                    for origin, info in infos
                    for failure in info["failures"]]
        for horizon in HORIZONS:
            row = {**extra, "horizon_days": horizon,
                   "status": "measured",
                   **_summarize(triples[horizon]),
                   "mean_train_rows": float(np.mean(
                       [info["train_rows"] for _o, info in infos])),
                   "fit_predict_ops_per_origin": float(np.mean(
                       [info["fit_predict_ops"] for _o, info in infos])),
                   "failures": failures}
            if reference is not None:
                ref = {origin: (pred, act) for origin, pred, act
                       in reference[horizon]}
                row["mae_delta_vs_reference_kwh"] = (
                    row["mae_kwh"]
                    - float(np.mean([abs(pred - act)
                                     for _o, pred, act
                                     in reference[horizon]])))
                row["wins_vs_reference"] = int(sum(
                    1 for origin, pred, act in triples[horizon]
                    if abs(pred - act)
                    < abs(ref[origin][0] - act) - 1e-9))
            rows.append(row)
        return rows

    # Reference arms: weekly persistence and the full ridge.
    naive_triples, naive_infos = run_arm(
        "weekly_naive",
        lambda origin, train, window: _naive_path(train, window))
    full_triples, full_infos = run_arm(
        "full",
        lambda origin, train, window: ridge_path(
            train, window, groups=ABLATIONS["full"]))

    ablations = arm_rows(
        "weekly_naive", naive_triples, naive_infos,
        {"variant": "weekly_naive", "feature_groups": [],
         "n_features": 1}, reference=full_triples)
    for name, groups in ABLATIONS.items():
        if name == "full":
            triples, infos = full_triples, full_infos
        else:
            triples, infos = run_arm(
                name,
                lambda origin, train, window, groups=groups:
                ridge_path(train, window, groups=groups))
        ablations += arm_rows(
            name, triples, infos,
            {"variant": name, "feature_groups": list(groups),
             "n_features": _n_features(groups)},
            reference=full_triples)

    regularization = []
    penalty_triples = {INCUMBENT_PENALTY: full_triples}
    for penalty in REGULARIZATION_GRID:
        if penalty == INCUMBENT_PENALTY:
            triples, infos = full_triples, full_infos
            scored[f"penalty_{penalty:g}"] = scored["full"]
        else:
            triples, infos = run_arm(
                f"penalty_{penalty:g}",
                lambda origin, train, window, penalty=penalty:
                ridge_path(train, window, penalty=penalty))
            penalty_triples[penalty] = triples
        regularization += arm_rows(
            f"penalty_{penalty:g}", triples, infos,
            {"variant": f"ridge_penalty_{penalty:g}",
             "penalty": penalty,
             "feature_groups": list(ABLATIONS["full"]),
             "n_features": _n_features(ABLATIONS["full"])},
            reference=full_triples)

    # Weather arms. Coverage must span every training and target
    # day the arms read; a gap refuses the arm instead of filling
    # zeros, and the final untouched block is never read.
    weather_reason = None
    temp = None
    if daily_temp_f is None:
        weather_reason = ("No daily temperature series was supplied; "
                          "weather arms are not measured rather than "
                          "filled with zeros.")
    else:
        temp = daily_temp_f.astype(float)
        # The earliest weather value read is the day before the
        # first training row of the first origin.
        required = pd.date_range(
            history.index[27], last_target_end, freq="D")
        missing = [day for day in required
                   if day not in temp.index or pd.isna(temp.get(day))]
        if missing:
            weather_reason = (
                f"Temperature coverage is missing {len(missing)} of "
                f"{len(required)} required days (first missing "
                f"{missing[0].date()}); weather arms are not measured "
                "rather than filled with zeros.")
            temp = None

    temp_by_ordinal = {}
    if temp is not None:
        temp_by_ordinal = {day.toordinal(): float(v)
                           for day, v in temp.items()
                           if not pd.isna(v)}

    def weather_feature(origin, train, window, regime, threshold):
        """Cooling degrees per day under one availability regime."""
        origin_ordinal = origin.toordinal()
        days = [day.toordinal() for day in train.index[28:]]
        days += [day.toordinal() for day in window]
        values = {}
        for day in days:
            if regime == "realized_conditional":
                source = day
            elif day < origin_ordinal:
                # Training rows use the previous day's temperature,
                # the latest value knowable at that day's issuance.
                source = day - 1
            else:
                # Persistence forecast: last observed daily mean
                # before the origin, held over the horizon.
                source = origin_ordinal - 1
            values[day] = max(temp_by_ordinal[source] - threshold, 0.0)
        return values

    weather_groups = ABLATIONS["full"] + ("weather",)
    weather_arms = []
    threshold_sweep = []
    threshold_triples = {}
    regimes = (
        ("realized_conditional_weather", "realized_conditional",
         "conditional_on_realized_weather_not_available_at_issuance"),
        ("available_persistence_weather", "available_persistence",
         "available_at_issuance"),
    )
    if temp is None:
        for variant, _regime, availability in regimes:
            for horizon in HORIZONS:
                weather_arms.append({
                    "variant": variant, "horizon_days": horizon,
                    "status": "not_measured", "reason": weather_reason,
                    "availability": availability, "origins": 0,
                    "mae_kwh": None})
        for _variant, regime, availability in regimes:
            for threshold in WEATHER_THRESHOLDS_F:
                for horizon in HORIZONS:
                    threshold_sweep.append({
                        "variant": f"{regime}_threshold_{threshold:g}f",
                        "regime": regime, "threshold_f": threshold,
                        "availability": availability,
                        "horizon_days": horizon,
                        "status": "not_measured",
                        "reason": weather_reason, "origins": 0,
                        "mae_kwh": None})
    else:
        for variant, regime, availability in regimes:
            triples, infos = run_arm(
                variant,
                lambda origin, train, window, regime=regime:
                ridge_path(
                    train, window, groups=weather_groups,
                    weather_feature=weather_feature(
                        origin, train, window, regime,
                        INCUMBENT_THRESHOLD_F)))
            weather_arms += arm_rows(
                variant, triples, infos,
                {"variant": variant, "availability": availability,
                 "threshold_f": INCUMBENT_THRESHOLD_F,
                 "feature_groups": list(weather_groups),
                 "n_features": _n_features(weather_groups)},
                reference=full_triples)
        for _variant, regime, availability in regimes:
            for threshold in WEATHER_THRESHOLDS_F:
                arm_id = f"{regime}_threshold_{threshold:g}f"
                triples, infos = run_arm(
                    arm_id,
                    lambda origin, train, window, regime=regime,
                    threshold=threshold: ridge_path(
                        train, window, groups=weather_groups,
                        weather_feature=weather_feature(
                            origin, train, window, regime, threshold)))
                threshold_triples[(regime, threshold)] = triples
                threshold_sweep += arm_rows(
                    arm_id, triples, infos,
                    {"variant": arm_id, "regime": regime,
                     "threshold_f": threshold,
                     "availability": availability,
                     "feature_groups": list(weather_groups),
                     "n_features": _n_features(weather_groups)},
                    reference=full_triples)

    # Selection reads only the first half of the origins; their
    # 7-day targets end before the first evaluation origin, and the
    # final untouched block is never a selection input.
    split = len(origins) // 2
    selection_origins = origins[:split]
    evaluation_origins = origins[split:]

    def subset_mae(triples, subset, horizon=7):
        chosen = [abs(pred - act) for origin, pred, act
                  in triples[horizon] if origin in subset]
        return float(np.mean(chosen))

    selection = {
        "metric": "7-day cumulative MAE in kWh",
        "selection_origins": [str(o.date()) for o in selection_origins],
        "evaluation_origins": [str(o.date())
                               for o in evaluation_origins],
        "selection_targets_end_before_evaluation": bool(
            selection_origins[-1] + pd.Timedelta(days=7)
            <= evaluation_origins[0]),
        "final_block_selection_uses": 0,
        "selected_penalty": None,
        "selected_threshold_f": None,
        "evaluation": [],
        "note": ("Selection values are reported for audit only. The "
                 "incumbent penalty and threshold stay in place; "
                 "choosing on these origins and then promoting the "
                 "winner would reuse the evaluation set."),
    }
    if selection_origins and evaluation_origins:
        selection["selected_penalty"] = min(
            REGULARIZATION_GRID,
            key=lambda p: subset_mae(penalty_triples[p],
                                     set(selection_origins)))
        for label, triples in (
                ("incumbent_penalty", full_triples),
                ("selected_penalty",
                 penalty_triples[selection["selected_penalty"]])):
            for horizon in HORIZONS:
                selection["evaluation"].append({
                    "arm": label, "horizon_days": horizon,
                    "origins": len(evaluation_origins),
                    "mae_kwh": subset_mae(
                        triples, set(evaluation_origins), horizon)})
        if temp is not None:
            selection["selected_threshold_f"] = min(
                WEATHER_THRESHOLDS_F,
                key=lambda t: subset_mae(
                    threshold_triples[("available_persistence", t)],
                    set(selection_origins)))
            for label, threshold in (
                    ("incumbent_threshold_available_weather",
                     INCUMBENT_THRESHOLD_F),
                    ("selected_threshold_available_weather",
                     selection["selected_threshold_f"])):
                triples = threshold_triples[
                    ("available_persistence", threshold)]
                for horizon in HORIZONS:
                    selection["evaluation"].append({
                        "arm": label, "horizon_days": horizon,
                        "origins": len(evaluation_origins),
                        "mae_kwh": subset_mae(
                            triples, set(evaluation_origins), horizon)})

    # Season shift: restricted training, opposite-season scoring,
    # all-history control on the identical feasible subset.
    season_shift = []
    for eval_season in ("summer", "winter"):
        eval_origins = [o for o in origins
                        if season_of(o) == eval_season]
        feasible = {}
        for train_season in ("summer", "winter"):
            counts = {}
            for origin in eval_origins:
                train = history[history.index < origin].tail(
                    TRAIN_WINDOW_DAYS)
                counts[origin] = sum(
                    1 for day in train.index[28:]
                    if season_of(day) == train_season)
            ok = [o for o in eval_origins
                  if counts[o] >= MIN_SEASON_TRAIN_ROWS]
            feasible[train_season] = (ok, counts)
        common = [o for o in eval_origins
                  if all(o in feasible[s][0]
                         for s in ("summer", "winter")
                         if feasible[s][0])]
        for train_season in ("summer", "winter", "all_history"):
            if train_season != "all_history" and not feasible[
                    train_season][0]:
                max_rows = max(feasible[train_season][1].values(),
                               default=0)
                for horizon in HORIZONS:
                    season_shift.append({
                        "variant": f"train_{train_season}_eval_"
                                   f"{eval_season}",
                        "train_season": train_season,
                        "eval_season": eval_season,
                        "horizon_days": horizon,
                        "status": "not_measured",
                        "reason": (
                            f"No {eval_season} origin has at least "
                            f"{MIN_SEASON_TRAIN_ROWS} {train_season} "
                            f"training rows in the committed series "
                            f"(maximum available {max_rows}); one "
                            "seasonal cycle cannot supply this arm "
                            "yet."),
                        "origins": 0, "mae_kwh": None,
                        "max_train_rows_available": int(max_rows)})
                continue
            if not common:
                for horizon in HORIZONS:
                    season_shift.append({
                        "variant": f"train_{train_season}_eval_"
                                   f"{eval_season}",
                        "train_season": train_season,
                        "eval_season": eval_season,
                        "horizon_days": horizon,
                        "status": "not_measured",
                        "reason": ("No origin is feasible for every "
                                   "season-restricted arm, so no "
                                   "identical-subset comparison "
                                   "exists."),
                        "origins": 0, "mae_kwh": None})
                continue
            triples = {horizon: [] for horizon in HORIZONS}
            infos = []
            for origin in common:
                train = history[history.index < origin].tail(
                    TRAIN_WINDOW_DAYS)
                window = pd.date_range(origin, periods=max(HORIZONS),
                                       freq="D")
                if train_season == "all_history":
                    path, info = ridge_path(train, window)
                else:
                    path, info = ridge_path(
                        train, window, train_season=train_season)
                infos.append((origin, info))
                for horizon in HORIZONS:
                    triples[horizon].append(
                        (origin, float(path[:horizon].sum()),
                         actual[(origin, horizon)]))
            scored[f"season_{train_season}_{eval_season}"] = {
                (origin, horizon, act) for horizon in HORIZONS
                for origin, _pred, act in triples[horizon]}
            season_shift += arm_rows(
                f"season_{train_season}_{eval_season}", triples, infos,
                {"variant": f"train_{train_season}_eval_{eval_season}",
                 "train_season": train_season,
                 "eval_season": eval_season,
                 "feature_groups": list(ABLATIONS["full"]),
                 "n_features": _n_features(ABLATIONS["full"])})

    # Test-day exclusions: sensitivity of the headline comparison
    # to particular origins. Each subset compares both methods on
    # exactly the same origins within that subset.
    exclusion_sensitivity = []
    method_triples = {"weekly_naive": naive_triples,
                      "full_ridge": full_triples}
    ranked = sorted(origins, key=lambda o: (-actual[(o, 28)], o))
    top_quartile = set(ranked[:int(np.ceil(len(origins) / 4))])
    subsets = {
        "all_origins": list(origins),
        "drop_summer_origins": [o for o in origins
                                if season_of(o) != "summer"],
        "drop_thin_seasons": [o for o in origins
                              if season_of(o) in ("spring", "summer")],
        "drop_top_quartile_actual_28d": [o for o in origins
                                         if o not in top_quartile],
    }
    for name, subset in subsets.items():
        for method, triples in method_triples.items():
            for horizon in HORIZONS:
                chosen = [t for t in triples[horizon]
                          if t[0] in set(subset)]
                exclusion_sensitivity.append({
                    "exclusion": name, "method": method,
                    "horizon_days": horizon, "status": "measured",
                    "exploratory": name
                    == "drop_top_quartile_actual_28d",
                    **_summarize(chosen)})
    for method, triples in method_triples.items():
        for horizon in HORIZONS:
            loo = []
            for dropped in origins:
                chosen = [abs(pred - act) for origin, pred, act
                          in triples[horizon] if origin != dropped]
                loo.append((float(np.mean(chosen)), dropped))
            exclusion_sensitivity.append({
                "exclusion": "leave_one_origin_out", "method": method,
                "horizon_days": horizon, "status": "measured",
                "exploratory": False,
                "origins": len(origins) - 1,
                "mae_kwh": None,
                "mae_min_kwh": min(v for v, _o in loo),
                "mae_max_kwh": max(v for v, _o in loo),
                "most_influential_origin": str(
                    max(loo, key=lambda r: abs(
                        r[0] - subset_mae(triples, set(origins),
                                          horizon)))[1].date())})

    # Missing-data stress: mask training history only, never the
    # evaluation targets, identically for both methods.
    def masked_train(origin, train, pattern):
        keep = np.ones(len(train), dtype=bool)
        if pattern == "drop_every_7th_day":
            keep[np.arange(len(train)) % 7 == 3] = False
        elif pattern == "drop_contiguous_14_day_block":
            block = pd.date_range(origin - pd.Timedelta(days=21),
                                  periods=14, freq="D")
            keep = ~train.index.isin(block)
        elif pattern == "drop_recent_7_days":
            keep = train.index < origin - pd.Timedelta(days=7)
        elif pattern == "drop_random_25pct":
            rng = np.random.default_rng(
                STRESS_SEED + origin.toordinal())
            keep = rng.random(len(train)) >= 0.25
        return train[keep], float(1.0 - keep.mean())

    stress = []
    for pattern in STRESS_PATTERNS:
        for method in ("full_ridge", "weekly_naive"):
            shares = []

            def predict(origin, train, window, pattern=pattern,
                        method=method, shares=shares):
                masked, share = masked_train(origin, train, pattern)
                shares.append(share)
                if method == "full_ridge":
                    return ridge_path(masked, window)
                return _naive_path(masked, window)

            triples, infos = run_arm(f"stress_{method}_{pattern}",
                                     predict)
            reference = (full_triples if method == "full_ridge"
                         else naive_triples)
            rows = arm_rows(
                f"stress_{method}_{pattern}", triples, infos,
                {"variant": f"{method}__{pattern}", "method": method,
                 "pattern": pattern,
                 "masked_share": float(np.mean(shares)),
                 "n_features": (_n_features(ABLATIONS["full"])
                                if method == "full_ridge" else 1)},
                reference=reference)
            stress += rows

    # Comparison audit: every full-origin arm must have scored the
    # identical (origin, horizon, actual) set as the full ridge.
    reference_set = scored["full"]
    unequal = 0
    for arm_id, triples_set in scored.items():
        if arm_id.startswith("season_"):
            continue  # identical within its feasible subset, below
        unequal += len(triples_set.symmetric_difference(reference_set))
    season_sets = {}
    for arm_id, triples_set in scored.items():
        if arm_id.startswith("season_"):
            eval_season = arm_id.rsplit("_", 1)[-1]
            season_sets.setdefault(eval_season, []).append(triples_set)
    for sets in season_sets.values():
        for other in sets[1:]:
            unequal += len(other.symmetric_difference(sets[0]))

    if issued_weather_records:
        issued = assess_issued_weather(
            issued_weather_records, origins, max(HORIZONS))
        if issued["status"] == "measured":
            issued = {
                "status": "archive_present_not_run",
                "reason": ("An issued-forecast archive covering every "
                           "origin was supplied; running it as a "
                           "candidate needs its own predeclared "
                           "protocol, so this audit does not score "
                           "it."),
                "origins": len(origins)}
    else:
        issued = {
            "status": "not_measured",
            "reason": ("No forecast archive issued at each origin is "
                       "committed; the committed weather file is "
                       "realized ERA5 reanalysis and never stands in "
                       "for an issued forecast."),
            "unblocking_spec": ISSUED_WEATHER_SPEC}

    measured_rows = sum(
        1 for section in (ablations, regularization, weather_arms,
                          threshold_sweep, season_shift, stress,
                          exclusion_sensitivity)
        for row in section if row["status"] == "measured")
    all_failures = [failure for section in (ablations, regularization,
                                            weather_arms,
                                            threshold_sweep,
                                            season_shift, stress)
                    for row in section
                    for failure in row.get("failures", [])]

    return {
        "available": True,
        "exploratory": True,
        "comparisons_made": measured_rows,
        "protocol": {
            "horizons_days": list(HORIZONS),
            "min_history_days": MIN_HISTORY_DAYS,
            "origin_stride_days": ORIGIN_STRIDE_DAYS,
            "train_window_days": TRAIN_WINDOW_DAYS,
            "incumbent_penalty": INCUMBENT_PENALTY,
            "regularization_grid": list(REGULARIZATION_GRID),
            "weather_thresholds_f": list(WEATHER_THRESHOLDS_F),
            "incumbent_threshold_f": INCUMBENT_THRESHOLD_F,
            "min_season_train_rows": MIN_SEASON_TRAIN_ROWS,
            "stress_patterns": list(STRESS_PATTERNS),
            "stress_seed": STRESS_SEED,
            "bias_definition": "mean(predicted - actual) kWh",
            "prediction_cost_definition": (
                "deterministic approximate multiply-add operations "
                "to fit and score one origin; wall-clock time is "
                "machine dependent and not published"),
            "coefficient_to_money": "never computed",
            "multiple_comparisons": (
                "exploratory audit; many arms on overlapping weekly "
                "origins from one household and one seasonal cycle, "
                "so differences are reported with origin counts and "
                "worst origins and no significance claim is made"),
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
            "last_target_end": str(last_target_end.date()),
            "dates": [str(o.date()) for o in origins],
        },
        "final_untouched_block": {
            "start": str(final_start.date()),
            "end": str(history.index[-1].date()),
            "days": FINAL_BLOCK_DAYS,
            "used_for": [],
            "note": ("Reserved: no training, selection or scoring "
                     "reads this block. It rolls forward as new "
                     "observations accumulate."),
        },
        "comparison_audit": {
            "origins": len(origins),
            "unequal_comparisons": int(unequal),
            "final_block_selection_uses": 0,
            "note": ("Every full-origin arm scored the identical "
                     "(origin, horizon, actual) set as the full "
                     "ridge; season arms scored identical sets "
                     "within each feasible eval-season subset; "
                     "exclusion subsets compare both methods on "
                     "the same origins within the subset."),
        },
        "ablations": ablations,
        "regularization_sweep": regularization,
        "weather_arms": weather_arms,
        "weather_threshold_sweep": threshold_sweep,
        "selection": selection,
        "season_shift": season_shift,
        "exclusion_sensitivity": exclusion_sensitivity,
        "missing_data_stress": stress,
        "failures": {
            "total": len(all_failures),
            "note": ("Per-arm failures are recorded on each row; "
                     "this total counts row-level records across "
                     "horizons."),
        },
        "issued_weather": issued,
        "promotion": {
            "promoted": False,
            "rule": ("No promotion from this audit. The incumbent "
                     "penalty, threshold and feature set stay in "
                     "place; any change needs fresh origins under "
                     "its own predeclared protocol."),
        },
    }
