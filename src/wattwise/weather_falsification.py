"""Weather association falsification (E4): does weather improve prediction?

Question: does weather improve next-day daily prediction beyond the
earlier weekday baseline (median of recent same weekdays)?

The descriptive cooling fit shows a temperature association (slope 0.724
kWh per cooling degree-day), but its conditional holdout loses to the
weekday baseline (1.990 vs 1.544 kWh/day), and that evaluation uses
realized weather, not a forecast available at issuance time. This module
runs the falsification properly.

Protocol (frozen, mirroring ``forecast_analysis`` and ``tournament``):
the last 84 usable days are walk-forward origins. The first 56 origins
select: the CDD threshold is tuned here, and only here. The final 28
origins are a locked evaluation window, evaluated once after selection
is frozen. The 56-day conditional holdout of the descriptive cooling
analysis (``decision_analysis.weather_analysis``) is never used for
selection. One-step-ahead daily predictions. Training window: the 240
usable days before each origin.

Attribution guard: candidates fit weekday indicators plus weather on
the load, so on data with a strong weekday pattern they can beat the
56-day median baseline by estimating weekday means from a longer
window, without any weather signal. A weekday-only regression fit on
the same 240-day window is therefore reported alongside the baseline,
and the decision requires the best operational candidate to beat BOTH
by the margin. A win over the median alone is weekday estimation, not
weather. (A residual-correction design was tried and dropped: the
trailing-median baseline already tracks the temperature level, so the
residual regression is confounded by the baseline's own temperature
tracking and its correction hurts in the season where weather matters
most.)

Regimes, reported separately:
- realized: target-day ERA5 temperature and humidity. This measures
  conditional association only; a win here never counts as a pass.
- operational: a persistence forecast available at issuance (the
  previous day's mean temperature and humidity). No forecast archive
  exists in this repository, so persistence is the honest operational
  proxy. The result says whether weather as available through
  persistence improves prediction, not whether any conceivable forecast
  could.

Candidates: linear CDD with tuned threshold, lagged temperature,
humidity interaction, shrinkage (ridge), constrained tree. Control:
weekday median. A weekly-persistence row and a weekday-only fit are
reported as references.

Decision rule (fixed before evaluation, module constants): weather
improves prediction only if the best operational-regime candidate beats
the weekday baseline AND the weekday-only fit by at least WIN_MARGIN
(5 percent) one-step MAE on the locked 28-origin window. Otherwise the
answer is NO.

No fitted AC saving attribution is produced anywhere in this module.
"""

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from .decision_analysis import predict_daily
from .tournament import ConstrainedTreeRegressor

N_ORIGINS = 84
N_SELECTION = 56
TRAIN_WINDOW_DAYS = 240
WIN_MARGIN = 0.05
THRESHOLD_GRID = (60.0, 62.0, 65.0, 68.0, 70.0, 72.0)
RIDGE_PENALTY = 10.0
MIN_TRAIN_SAMPLES = 28

CANDIDATES = ("cdd_threshold", "cdd_lagtemp", "cdd_humidity",
              "ridge_weather", "tree_weather")
REGIMES = ("realized", "operational")

# Weather columns in the feature table, in fixed order.
# lag_temp: previous-day mean temperature (known at issuance in both
# regimes). temp/humidity: regime temperature and humidity (target day
# in the realized regime, previous day in the operational regime).
# cdd65: cooling degree-days at base 65 F from the regime temperature.
WEATHER_COLUMNS = ("lag_temp", "temp", "humidity", "cdd65", "cdd65_x_hum")

# Which weather columns each candidate uses. The first column is always
# a cooling degree-day, whose fitted slope is constrained nonnegative.
CANDIDATE_COLUMNS = {
    "cdd_threshold": ("cdd_thresh",),
    "cdd_lagtemp": ("cdd65", "lag_temp"),
    "cdd_humidity": ("cdd65", "cdd65_x_hum"),
    "ridge_weather": ("cdd65", "lag_temp", "humidity", "cdd65_x_hum"),
    "tree_weather": ("cdd65", "lag_temp", "humidity", "cdd65_x_hum"),
}


def load_daily_weather(weather_path):
    """Daily mean temperature and humidity from an hourly ERA5 file.

    Days with fewer than 20 valid hours are dropped, the same quality
    bar as ``weather_analysis`` and ``build_cdd_series``: missing weather
    is never treated as 0 F, it is absent. Timestamps are the file's
    fixed UTC-4 labels; daily means follow the label dates, the same
    convention as the existing weather code. Returns a DataFrame indexed
    by date with ``temp_f`` and ``humidity_pct``, or None when the file
    does not exist.
    """
    import pathlib
    path = pathlib.Path(weather_path)
    if not path.exists():
        return None
    frame = pd.read_csv(path, parse_dates=["timestamp"]).set_index("timestamp")
    daily = frame.resample("D").agg({"temperature_f": ["mean", "count"],
                                     "relative_humidity_pct": "mean"})
    daily.columns = ["temp_f", "hours", "humidity_pct"]
    daily = daily[daily["hours"] >= 20]
    return daily[["temp_f", "humidity_pct"]]


def _weekday_one_hot(day):
    """One-hot weekday indicators for Monday..Saturday (Sunday reference)."""
    return np.array([1.0 if day.weekday() == d else 0.0 for d in range(1, 7)])


def _weather_for_day(weather, day, regime):
    """Regime temperature and humidity for one target day.

    Realized: the target day's means. Operational: the previous day's
    means, the persistence forecast available at issuance. Returns
    (temp, humidity) or None when the needed day has no qualifying
    weather.
    """
    source = day if regime == "realized" else day - pd.Timedelta(days=1)
    if source not in weather.index:
        return None
    row = weather.loc[source]
    if pd.isna(row["temp_f"]) or pd.isna(row["humidity_pct"]):
        return None
    return float(row["temp_f"]), float(row["humidity_pct"])


def _features_for_day(history, weather, day, regime, threshold):
    """Full weather feature row for one target day, or None if incomplete.

    ``history`` is the usable daily kWh series; only values strictly
    before ``day`` are read for lags. The row holds lagged temperature,
    regime temperature and humidity, CDD at base 65 F, the CDD-humidity
    interaction, and CDD at the tuned threshold. Weekday indicators are
    added by the caller from the calendar day.
    """
    lag = weather.loc[day - pd.Timedelta(days=1)] \
        if (day - pd.Timedelta(days=1)) in weather.index else None
    if lag is None or pd.isna(lag["temp_f"]):
        return None
    regime_weather = _weather_for_day(weather, day, regime)
    if regime_weather is None:
        return None
    temp, humidity = regime_weather
    lag_temp = float(lag["temp_f"])
    humidity_frac = humidity / 100.0
    cdd65 = max(temp - 65.0, 0.0)
    return {
        "lag_temp": lag_temp,
        "temp": temp,
        "humidity": humidity_frac,
        "cdd65": cdd65,
        "cdd65_x_hum": cdd65 * humidity_frac,
        "cdd_thresh": max(temp - threshold, 0.0),
    }


def _training_table(history, weather, origin, regime, threshold):
    """Training rows and targets for one origin and regime.

    Training days are the 240 usable days before the origin. A training
    day contributes only when every feature it needs is present; missing
    weather skips the sample instead of inventing a value. Returns
    (features, targets) where features is a DataFrame with the weather
    columns plus weekday indicators, or (None, None) when too few
    samples survive.
    """
    train = history[history.index < origin].tail(TRAIN_WINDOW_DAYS)
    rows, targets, days = [], [], []
    for day in train.index:
        features = _features_for_day(history, weather, day, regime, threshold)
        if features is None:
            continue
        row = dict(features)
        row.update({f"wd{d}": v for d, v in zip(
            range(1, 7), _weekday_one_hot(day))})
        rows.append(row)
        targets.append(float(history.loc[day]))
        days.append(day)
    if len(rows) < MIN_TRAIN_SAMPLES:
        return None, None
    frame = pd.DataFrame(rows, index=pd.DatetimeIndex(days))
    return frame, np.asarray(targets, dtype=float)


def _design(frame, columns):
    """Design matrix: intercept, weekday indicators, selected columns."""
    weekday = np.column_stack([frame[f"wd{d}"].to_numpy() for d in range(1, 7)])
    base = np.column_stack([np.ones(len(frame)), weekday])
    if not columns:
        return base
    weather = np.column_stack([frame[c].to_numpy() for c in columns])
    return np.column_stack([base, weather])


def _fit_linear(frame, targets, columns):
    """Bounded least squares with the CDD slope constrained nonnegative.

    The first weather column is always a cooling degree-day, so its
    coefficient sits at index 7 and is bounded below by zero, mirroring
    the descriptive cooling fit. Returns the coefficient vector.
    """
    matrix = _design(frame, columns)
    lower = np.full(matrix.shape[1], -np.inf)
    lower[7] = 0.0
    fit = lsq_linear(matrix, targets,
                     bounds=(lower, np.full(matrix.shape[1], np.inf)))
    return fit.x


def _predict_linear(coef, day_features, columns):
    row = np.concatenate([[1.0], _weekday_one_hot(day_features["day"]),
                          [day_features[c] for c in columns]])
    return float(row @ coef)


def _fit_ridge(frame, targets, columns):
    """Closed-form ridge on standardized features, centered target.

    Same math as ``tournament._fit_ridge``: training-window-only mean
    and standard deviation, penalty on the standardized coefficients.
    """
    matrix = _design(frame, columns)[:, 1:]  # no intercept column
    x_mean, x_std = matrix.mean(axis=0), matrix.std(axis=0)
    x_std = np.where(x_std < 1e-8, 1.0, x_std)
    y_mean, y_std = float(targets.mean()), float(targets.std())
    y_std = y_std if y_std > 1e-8 else 1.0
    scaled = (matrix - x_mean) / x_std
    centered = (targets - y_mean) / y_std
    coef = np.linalg.solve(scaled.T @ scaled
                           + RIDGE_PENALTY * np.eye(scaled.shape[1]),
                           scaled.T @ centered)
    return (coef, x_mean, x_std, y_mean, y_std)


def _predict_ridge(fitted, day_features, columns):
    coef, x_mean, x_std, y_mean, y_std = fitted
    row = np.concatenate([_weekday_one_hot(day_features["day"]),
                          [day_features[c] for c in columns]])
    return float(((row - x_mean) / x_std) @ coef * y_std + y_mean)


def _predict_candidate(model, candidate, day, history, weather, regime,
                       threshold):
    """One-step prediction for one origin day, or None if not possible."""
    features = _features_for_day(history, weather, day, regime, threshold)
    if features is None:
        return None
    features["day"] = day
    if candidate in ("cdd_threshold", "cdd_lagtemp", "cdd_humidity"):
        coef = model
        value = _predict_linear(coef, features, CANDIDATE_COLUMNS[candidate])
    elif candidate == "ridge_weather":
        value = _predict_ridge(model, features,
                               CANDIDATE_COLUMNS[candidate])
    elif candidate == "tree_weather":
        row = np.concatenate([_weekday_one_hot(day),
                              [features[c]
                               for c in CANDIDATE_COLUMNS[candidate]]])
        value = float(model.predict(row[None, :])[0])
    else:  # pragma: no cover - guarded by CANDIDATES
        raise ValueError(f"unknown candidate {candidate!r}")
    return max(value, 0.0)


def _fit_candidate(candidate, frame, targets):
    """Fit one candidate on one training table. Returns the fitted model."""
    columns = CANDIDATE_COLUMNS[candidate]
    if candidate in ("cdd_threshold", "cdd_lagtemp", "cdd_humidity"):
        return _fit_linear(frame, targets, columns)
    if candidate == "ridge_weather":
        return _fit_ridge(frame, targets, columns)
    if candidate == "tree_weather":
        matrix = _design(frame, columns)[:, 1:]
        return ConstrainedTreeRegressor().fit(matrix, targets)
    raise ValueError(f"unknown candidate {candidate!r}")  # pragma: no cover


def _fit_weekday_only(frame, targets):
    """Least squares on intercept plus weekday indicators, no weather.

    The attribution guard: the same 240-day training window and the
    same weekday machinery as the candidates, with weather removed.
    """
    matrix = _design(frame, ())[:, :7]
    coef, _residuals, _rank, _sv = np.linalg.lstsq(matrix, targets,
                                                   rcond=None)
    return coef


def _predict_weekday_only(coef, day):
    row = np.concatenate([[1.0], _weekday_one_hot(day)])
    return max(float(row @ coef), 0.0)


def _tune_threshold(history, weather, origins, actual, regime):
    """Choose the CDD threshold on the given origins only.

    Each selection origin's training table is built once; the threshold
    only changes the ``cdd_thresh`` column, so the six trial fits reuse
    it. Returns (chosen threshold, per-threshold selection MAEs). The
    choice is the lowest selection MAE, ties broken toward the lowest
    threshold, so it is deterministic. Holdout origins never enter.
    """
    per_threshold = {t: [] for t in THRESHOLD_GRID}
    for day in origins:
        frame, targets = _training_table(history, weather, day, regime,
                                         THRESHOLD_GRID[2])
        for threshold in THRESHOLD_GRID:
            if frame is None:
                per_threshold[threshold].append(None)
                continue
            trial = frame.copy()
            trial["cdd_thresh"] = np.clip(
                frame["temp"].to_numpy() - threshold, 0, None)
            model = _fit_candidate("cdd_threshold", trial, targets)
            per_threshold[threshold].append(_predict_candidate(
                model, "cdd_threshold", day, history, weather, regime,
                threshold))
    scores = [{"threshold": t,
               "selection_mae": _summarize(per_threshold[t], actual)["mae"]}
              for t in THRESHOLD_GRID]
    usable = [s for s in scores if s["selection_mae"] is not None]
    chosen = (min(usable, key=lambda s: (s["selection_mae"],
                                         s["threshold"]))["threshold"]
            if usable else None)
    return chosen, scores


def _summarize(predictions, actual):
    """MAE, bias and WAPE over the origins that produced a prediction."""
    pairs = [(p, a) for p, a in zip(predictions, actual) if p is not None]
    if not pairs:
        return {"origins": 0, "mae": None, "bias": None, "wape": None}
    predicted = np.asarray([p for p, _ in pairs])
    observed = np.asarray([a for _, a in pairs])
    errors = observed - predicted
    return {
        "origins": len(pairs),
        "mae": float(np.mean(np.abs(errors))),
        "bias": float(np.mean(-errors)),
        "wape": float(np.abs(errors).sum() / max(observed.sum(), 1e-9)),
    }


def _paired_improvement(candidate_predictions, control_predictions, actual):
    """Improvement of a candidate over the control on shared origins.

    Only origins where both produced a prediction are compared, so a
    candidate is never credited for skipping hard days. Returns
    (improvement fraction, paired control MAE, paired origin count).
    """
    pairs = [(c, b, a) for c, b, a in zip(candidate_predictions,
                                         control_predictions, actual)
             if c is not None and b is not None]
    if not pairs:
        return None, None, 0
    candidate_mae = float(np.mean([abs(a - c) for c, _, a in pairs]))
    control_mae = float(np.mean([abs(a - b) for _, b, a in pairs]))
    if control_mae <= 0:
        return None, control_mae, len(pairs)
    return (control_mae - candidate_mae) / control_mae, control_mae, len(pairs)


def run_weather_falsification(daily, weather_path,
                              n_origins=N_ORIGINS,
                              n_selection=N_SELECTION):
    """Run the frozen falsification protocol. Returns a JSON-ready dict."""
    history = daily.loc[daily.usable, "sum"]
    if len(history) < 180:
        return {"available": False,
                "reason": "At least 180 complete days are required"}
    weather = load_daily_weather(weather_path)
    if weather is None:
        return {"available": False, "reason": "No matched weather file"}
    origins = history.index[-n_origins:]
    actual = history.reindex(origins).to_numpy(dtype=float)

    control = []
    reference = []
    weekday_only = []
    for day in origins:
        train = history[history.index < day].tail(TRAIN_WINDOW_DAYS)
        control.append(float(predict_daily(
            train, pd.date_range(day, periods=1, freq="D"),
            "weekday_median")[0]))
        reference.append(float(predict_daily(
            train, pd.date_range(day, periods=1, freq="D"),
            "weekly_naive")[0]))
        frame, targets = _training_table(history, weather, day, "realized",
                                         THRESHOLD_GRID[2])
        if frame is None:
            weekday_only.append(None)
        else:
            weekday_only.append(_predict_weekday_only(
                _fit_weekday_only(frame, targets), day))

    def row_for(predictions, control_predictions, weekday_predictions):
        selection = _summarize(predictions[:n_selection],
                               actual[:n_selection])
        holdout = _summarize(predictions[n_selection:],
                             actual[n_selection:])
        improvement, _, _ = _paired_improvement(
            predictions, control_predictions, actual)
        holdout_improvement, holdout_paired, holdout_n = _paired_improvement(
            predictions[n_selection:], control_predictions[n_selection:],
            actual[n_selection:])
        weekday_improvement, weekday_paired, weekday_n = _paired_improvement(
            predictions[n_selection:], weekday_predictions[n_selection:],
            actual[n_selection:])
        return {
            "selection_mae": selection["mae"],
            "selection_origins": selection["origins"],
            "holdout_mae": holdout["mae"],
            "holdout_bias": holdout["bias"],
            "holdout_wape": holdout["wape"],
            "holdout_origins": holdout["origins"],
            "holdout_paired_control_mae": holdout_paired,
            "holdout_paired_origins": holdout_n,
            "improvement_vs_control": holdout_improvement,
            "selection_improvement_vs_control": improvement,
            "holdout_paired_weekday_only_mae": weekday_paired,
            "holdout_paired_weekday_only_origins": weekday_n,
            "improvement_vs_weekday_only": weekday_improvement,
        }

    control_selection = _summarize(control[:n_selection],
                                   actual[:n_selection])
    control_holdout = _summarize(control[n_selection:],
                                 actual[n_selection:])
    control_row = {
        "model": "weekday_median",
        "selection_mae": control_selection["mae"],
        "holdout_mae": control_holdout["mae"],
        "holdout_bias": control_holdout["bias"],
        "holdout_wape": control_holdout["wape"],
        "holdout_origins": control_holdout["origins"],
    }
    reference_selection = _summarize(reference[:n_selection],
                                     actual[:n_selection])
    reference_holdout = _summarize(reference[n_selection:],
                                   actual[n_selection:])
    reference_row = {
        "model": "weekly_naive",
        "selection_mae": reference_selection["mae"],
        "holdout_mae": reference_holdout["mae"],
        "holdout_origins": reference_holdout["origins"],
    }
    weekday_selection = _summarize(weekday_only[:n_selection],
                                   actual[:n_selection])
    weekday_holdout = _summarize(weekday_only[n_selection:],
                                 actual[n_selection:])
    weekday_row = {
        "model": "weekday_only",
        "selection_mae": weekday_selection["mae"],
        "holdout_mae": weekday_holdout["mae"],
        "holdout_bias": weekday_holdout["bias"],
        "holdout_wape": weekday_holdout["wape"],
        "holdout_origins": weekday_holdout["origins"],
    }

    candidates = []
    for regime in REGIMES:
        # Tune the threshold on selection origins only; the holdout
        # never moves the choice.
        chosen_threshold, threshold_scores = _tune_threshold(
            history, weather, origins[:n_selection], actual[:n_selection],
            regime)
        per_candidate = {candidate: [] for candidate in CANDIDATES}
        for day in origins:
            frame, targets = _training_table(
                history, weather, day, regime, THRESHOLD_GRID[2])
            for candidate in CANDIDATES:
                if frame is None:
                    per_candidate[candidate].append(None)
                    continue
                threshold = THRESHOLD_GRID[2]  # 65 F, the repo convention
                use_frame = frame
                if candidate == "cdd_threshold":
                    threshold = chosen_threshold
                    if threshold is None:
                        per_candidate[candidate].append(None)
                        continue
                    use_frame = frame.copy()
                    use_frame["cdd_thresh"] = np.clip(
                        frame["temp"].to_numpy() - threshold, 0, None)
                model = _fit_candidate(candidate, use_frame, targets)
                per_candidate[candidate].append(_predict_candidate(
                    model, candidate, day, history, weather, regime,
                    threshold))
        for candidate in CANDIDATES:
            entry = next((e for e in candidates
                          if e["model"] == candidate), None)
            if entry is None:
                entry = {"model": candidate}
                candidates.append(entry)
            if candidate == "cdd_threshold":
                entry["threshold_selection"] = threshold_scores
                entry["threshold"] = chosen_threshold
            entry[regime] = row_for(per_candidate[candidate], control,
                                    weekday_only)

    operational = [(c["operational"]["improvement_vs_control"],
                    c["operational"]["improvement_vs_weekday_only"],
                    c["model"], c["operational"]["holdout_mae"],
                    c["operational"]["holdout_origins"])
                   for c in candidates]
    operational = [row for row in operational
                   if row[0] is not None and row[1] is not None]
    best_operational = (max(operational, key=lambda r: r[0])
                        if operational else (None, None, None, None, 0))
    realized = [(c["realized"]["improvement_vs_control"], c["model"],
                 c["realized"]["holdout_mae"],
                 c["realized"]["holdout_origins"])
                for c in candidates]
    realized = [row for row in realized if row[0] is not None]
    best_realized = (max(realized, key=lambda r: r[0])
                     if realized else (None, None, None, 0))
    decision = ("YES" if (best_operational[0] is not None
                          and best_operational[0] >= WIN_MARGIN
                          and best_operational[1] is not None
                          and best_operational[1] >= WIN_MARGIN)
                else "NO")
    winner = best_operational[2] if decision == "YES" else None

    return {
        "available": True,
        "protocol": {
            "origins": len(origins),
            "selection_origins": n_selection,
            "holdout_origins": len(origins) - n_selection,
            "train_window_days": TRAIN_WINDOW_DAYS,
            "origin_dates": [str(d.date()) for d in origins],
            "selection_dates": [str(d.date())
                                for d in origins[:n_selection]],
            "holdout_dates": [str(d.date())
                              for d in origins[n_selection:]],
            "threshold_grid_f": list(THRESHOLD_GRID),
            "ridge_penalty": RIDGE_PENALTY,
            "feature_rule": "Lagged temperature uses the previous day in "
                            "both regimes. The realized regime uses the "
                            "target day's reanalysis temperature and "
                            "humidity; the operational regime uses the "
                            "previous day's means as the persistence "
                            "forecast available at issuance. No future "
                            "weather is invented or assumed.",
            "selection_rule": "The CDD threshold is tuned on selection "
                              "origins only; the locked holdout is "
                              "evaluated once after the threshold is "
                              "frozen. The descriptive 56-day conditional "
                              "holdout is never used for selection.",
            "decision_rule": {
                "question": "Does weather improve next-day prediction "
                            "beyond the earlier weekday baseline?",
                "win_margin": WIN_MARGIN,
                "rule": "Weather improves prediction only if the best "
                        "operational-regime candidate beats the weekday "
                        "baseline AND a weekday-only regression fit on "
                        "the same 240-day window by at least 5 percent "
                        "one-step MAE on the locked holdout window. The "
                        "second comparison is the attribution guard: a "
                        "win over the median alone can come from "
                        "re-estimating the weekday pattern, not weather. "
                        "A realized-regime win alone does not count.",
            },
            "weather_source": "Open-Meteo ERA5 reanalysis, matched "
                              "hourly file; daily means from days with at "
                              "least 20 valid hours; timestamps are the "
                              "file's fixed UTC-4 labels.",
        },
        "control": control_row,
        "reference": reference_row,
        "weekday_only": weekday_row,
        "candidates": candidates,
        "decision": {
            "decision": decision,
            "winner": winner,
            "control_holdout_mae": control_row["holdout_mae"],
            "control_holdout_origins": control_row["holdout_origins"],
            "weekday_only_holdout_mae": weekday_row["holdout_mae"],
            "weekday_only_holdout_origins": weekday_row["holdout_origins"],
            "best_operational_model": best_operational[2],
            "best_operational_holdout_mae": best_operational[3],
            "best_operational_improvement": best_operational[0],
            "best_operational_improvement_vs_weekday_only":
                best_operational[1],
            "best_operational_origins": best_operational[4],
            "best_realized_model": best_realized[1],
            "best_realized_holdout_mae": best_realized[2],
            "best_realized_improvement": best_realized[0],
            "best_realized_origins": best_realized[3],
        },
        "notes": [
            "One-step-ahead daily predictions; origins overlap and are "
            "not independent.",
            "Selection origins are summer and holdout origins are fall "
            "in the full protocol; the comparison is fair because every "
            "candidate shares identical origins, while absolute MAE "
            "levels are season-mixed.",
            "Realized-regime results are conditional association, not "
            "forecast skill: the target day's weather is not known at "
            "issuance.",
            "The operational regime uses a persistence forecast because "
            "no forecast archive exists in this repository. A better "
            "forecast could only help if it beats persistence.",
            "The weekday-only reference guards attribution: candidates "
            "fit weekday indicators plus weather, so beating the 56-day "
            "median baseline alone does not prove weather helps.",
            "No fitted AC saving attribution is produced here; the "
            "cooling slope stays a descriptive association.",
        ],
    }
