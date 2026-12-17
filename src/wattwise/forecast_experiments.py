"""Horizon-aware forecasting benchmark (P2, parts 1 and 2).

The frozen forecast protocol in ``decision_analysis`` selects among weekly
persistence, weekday median and ridge autoregression on daily MAE. Daily MAE
alone may not rank models for weekly bill totals, interval uncertainty or
rate-change decisions, so this module builds the benchmark that can: explicit
issue-time datasets at day and quarter-hour scales, a frozen candidate set,
direct and recursive variants, and decision estimands beside the usual error
metrics.

Part 1 is the foundation half. The candidate set, hyperparameters, learning
window, baseline and selection metric are preregistered here and in
``reproducibility/experiment_manifest.json`` before any evaluation, the search
budget is zero, and nothing is promoted in part 1. Part 2 runs rolling outer
windows end to end and makes the promotion call under the preregistered rule:
at least 5 percent improvement in 7-day total MAE against the frozen baseline
on fresh data, without coverage, bill-error or regret guardrails degrading.
Synthetic or historical data can validate the harness but can never promote,
so without a fresh post-preregistration series the verdict is recorded as
not_measured with the exact export that would unblock a measured call. The
existing frozen result stays the historical baseline and its final holdout is
not reused for tuning or promotion.

Temporal integrity is enforced, not assumed. Every feature declares the
latest source day it may read; an observed feature with no lag is refused at
construction. A training or calibration row is admissible for an origin only
when its whole target window ends before that origin (target-end embargo).
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
import tracemalloc
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SEED = 20261217
HORIZONS = (1, 7, 14, 28)
MAX_HORIZON = 28
LEARNING_WINDOW_DAYS = 240
MIN_HISTORY_DAYS = 56
EVAL_DAYS = 84
ORIGIN_STEP_DAYS = 7
CALIBRATION_MAX_ORIGINS = 12
BOOTSTRAP_BLOCK_LENGTH = 4
BOOTSTRAP_RESAMPLES = 2000
BASELINE_CANDIDATE = "seasonal_naive"
ENSEMBLE_MEMBERS = ("seasonal_naive", "weekday_median", "ridge_recursive")
ENSEMBLE_WEIGHTS = {name: 1.0 / len(ENSEMBLE_MEMBERS)
                    for name in ENSEMBLE_MEMBERS}
# Declared prices for the bill and regret estimands. These are benchmark
# assumptions recorded in the preregistration, not a tariff claim.
DECLARED_PEAK_PRICE = 0.30
DECLARED_OFFPEAK_PRICE = 0.15
DECLARED_FLAT_PRICE = 0.20
RIDGE_ALPHA = 1.0
ELASTIC_NET_ALPHA = 0.05
ELASTIC_NET_L1_RATIO = 0.5
# Part 2 outer-window design and the preregistered promotion rule, executed
# exactly as recorded in part 1: three sequential outer windows partition the
# weekly origins of the 84-day evaluation span, and promotion needs a 5
# percent primary-metric win on fresh data with guardrails intact.
OUTER_WINDOW_COUNT = 3
PROMOTION_PRIMARY_HORIZON_DAYS = 7
PROMOTION_MIN_RELATIVE_IMPROVEMENT = 0.05
PROMOTION_MAX_COVERAGE_DROP = 0.05

FEATURE_ORDER = (
    "lag_1", "lag_2", "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_28",
    "weekday_0", "weekday_1", "weekday_2", "weekday_3", "weekday_4",
    "weekday_5",
)

CANDIDATES = {
    "seasonal_naive": {
        "family": "seasonal_naive", "variant": "recursive",
        "features": ["lag_7"], "hyperparameters": {},
        "interval_method": "calibration_error_quantiles", "promoted": False,
    },
    "weekday_median": {
        "family": "moving_weekday_median", "variant": "direct",
        "features": ["weekday_median_56"],
        "hyperparameters": {"window_days": 56},
        "interval_method": "calibration_error_quantiles", "promoted": False,
    },
    "ridge_recursive": {
        "family": "ridge_autoregression", "variant": "recursive",
        "features": list(FEATURE_ORDER),
        "hyperparameters": {"alpha": RIDGE_ALPHA},
        "interval_method": "calibration_error_quantiles", "promoted": False,
    },
    "elastic_net_recursive": {
        "family": "elastic_net_autoregression", "variant": "recursive",
        "features": list(FEATURE_ORDER),
        "hyperparameters": {"alpha": ELASTIC_NET_ALPHA,
                            "l1_ratio": ELASTIC_NET_L1_RATIO},
        "interval_method": "calibration_error_quantiles", "promoted": False,
    },
    "ridge_direct": {
        "family": "ridge_autoregression", "variant": "direct",
        "features": list(FEATURE_ORDER),
        "hyperparameters": {"alpha": RIDGE_ALPHA},
        "interval_method": "calibration_error_quantiles", "promoted": False,
    },
    "elastic_net_direct": {
        "family": "elastic_net_autoregression", "variant": "direct",
        "features": list(FEATURE_ORDER),
        "hyperparameters": {"alpha": ELASTIC_NET_ALPHA,
                            "l1_ratio": ELASTIC_NET_L1_RATIO},
        "interval_method": "calibration_error_quantiles", "promoted": False,
    },
    "quantile_weekday": {
        "family": "quantile_baseline", "variant": "direct",
        "features": ["weekday_quantiles_56"],
        "hyperparameters": {"window_days": 56, "quantiles": [0.1, 0.5, 0.9]},
        "interval_method": "native_weekday_quantiles", "promoted": False,
    },
    "convex_ensemble_equal": {
        "family": "convex_ensemble", "variant": "recursive",
        "features": ["ensemble_of:" + ",".join(ENSEMBLE_MEMBERS)],
        "hyperparameters": {"weights": dict(ENSEMBLE_WEIGHTS)},
        "interval_method": "calibration_error_quantiles", "promoted": False,
    },
}


class TemporalIntegrityError(ValueError):
    """A feature or row would read data not known at issuance."""


@dataclass(frozen=True)
class FeatureSpec:
    """One feature and when its source data becomes known.

    ``lag_days`` is the distance from the target day to the most recent
    source day the feature may read. Observed usage needs a lag of at least
    one day; only calendar facts may be known in advance with no lag.
    ``window_days`` is how many consecutive source days ending at that most
    recent day the feature averages.
    """

    name: str
    lag_days: int = 1
    window_days: int = 1
    known_in_advance: bool = False

    def __post_init__(self):
        if self.lag_days < 0:
            raise TemporalIntegrityError(
                f"feature {self.name!r} has a negative lag")
        if self.lag_days == 0 and not self.known_in_advance:
            raise TemporalIntegrityError(
                f"observed feature {self.name!r} must lag the target day; "
                "only calendar facts are known in advance")
        if self.window_days < 1:
            raise TemporalIntegrityError(
                f"feature {self.name!r} needs a window of at least one day")

    def metadata(self):
        return {"name": self.name, "lag_days": self.lag_days,
                "window_days": self.window_days,
                "known_in_advance": self.known_in_advance}


def daily_feature_specs():
    """The frozen daily feature set, in ``FEATURE_ORDER``."""
    return [
        FeatureSpec("lag_1", lag_days=1),
        FeatureSpec("lag_2", lag_days=2),
        FeatureSpec("lag_7", lag_days=7),
        FeatureSpec("lag_14", lag_days=14),
        FeatureSpec("lag_28", lag_days=28),
        FeatureSpec("rolling_mean_7", lag_days=1, window_days=7),
        FeatureSpec("rolling_mean_28", lag_days=1, window_days=28),
        *[FeatureSpec(f"weekday_{day}", lag_days=0, known_in_advance=True)
          for day in range(6)],
    ]


@dataclass
class FeatureRow:
    values: dict
    provenance: dict

    def vector(self, order=FEATURE_ORDER):
        return np.array([self.values[name] for name in order], dtype=float)


def build_feature_row(series, origin, target_day, specs, predicted=None):
    """Feature values for ``target_day`` as known at ``origin``.

    Observed source days must fall before ``origin``. A source day at or
    after the origin is admissible only as an explicit recursive prediction
    supplied in ``predicted``; anything else raises
    :class:`TemporalIntegrityError`. Values in ``series`` at or after the
    origin are never read.
    """
    origin = pd.Timestamp(origin)
    target_day = pd.Timestamp(target_day)
    predicted = predicted or {}

    def value_on(day):
        if day < origin:
            if day not in series.index:
                raise TemporalIntegrityError(
                    f"missing observed day {day.date()} before origin "
                    f"{origin.date()}")
            return float(series.loc[day]), "observed"
        if day in predicted:
            return float(predicted[day]), "recursive_prediction"
        raise TemporalIntegrityError(
            f"source day {day.date()} is not known at origin "
            f"{origin.date()} and no recursive prediction was supplied")

    values, provenance = {}, {}
    for spec in specs:
        if spec.known_in_advance:
            if spec.name.startswith("weekday_"):
                values[spec.name] = float(
                    target_day.weekday() == int(spec.name.split("_")[1]))
            elif spec.name == "is_weekend":
                values[spec.name] = float(target_day.weekday() >= 5)
            else:
                raise TemporalIntegrityError(
                    f"unknown calendar feature {spec.name!r}")
            provenance[spec.name] = {
                "source": "calendar", "latest_source_timestamp": None,
                "known_at_issuance": True}
            continue
        latest = target_day - pd.Timedelta(days=spec.lag_days)
        days = [latest - pd.Timedelta(days=offset)
                for offset in range(spec.window_days - 1, -1, -1)]
        readings = [value_on(day) for day in days]
        values[spec.name] = float(np.mean([value for value, _ in readings]))
        sources = {source for _, source in readings}
        provenance[spec.name] = {
            "source": ("observed" if sources == {"observed"}
                       else "recursive_prediction"),
            "latest_source_timestamp": str(latest),
            "known_at_issuance": sources == {"observed"},
        }
    return FeatureRow(values=values, provenance=provenance)


@dataclass
class IssueTimeDataset:
    """History strictly before an origin, with the frozen feature specs."""

    history: pd.Series
    origin: pd.Timestamp
    feature_specs: list = field(default_factory=daily_feature_specs)


def issue_time_dataset(series, origin, strict=False):
    """Slice ``series`` to what is known at ``origin``.

    With ``strict=True`` any observation at or after the origin is refused
    instead of sliced away, which is how a caller proves it already holds
    only admissible data.
    """
    origin = pd.Timestamp(origin)
    if strict and (series.index >= origin).any():
        raise TemporalIntegrityError(
            f"series contains observations at or after origin {origin.date()}")
    history = series[series.index < origin].astype(float)
    if history.index.has_duplicates or not history.index.is_monotonic_increasing:
        raise TemporalIntegrityError("history must be sorted and unique")
    return IssueTimeDataset(history=history, origin=origin)


@dataclass
class QuarterHourDataset:
    history: pd.Series
    origin: pd.Timestamp
    target_index: pd.DatetimeIndex
    features: dict
    feature_provenance: dict
    peak_mask: list


def _is_peak_slot(timestamp, holidays=()):
    return (timestamp.weekday() < 5 and 15 <= timestamp.hour < 19
            and timestamp.date() not in set(holidays))


def quarter_hour_issue_time_dataset(intervals, origin, horizon_steps=96,
                                    holidays=()):
    """Issue-time features at quarter-hour scale for one origin.

    Lag features read the same slot one, two and seven days earlier; rolling
    means end at the slot before the origin. Calendar features (slot of day,
    weekend) are known in advance. The peak mask marks the declared weekday
    15:00 to 19:00 window over the target slots.
    """
    origin = pd.Timestamp(origin)
    history = intervals[intervals.index < origin].astype(float)
    if len(history) < 672:
        raise TemporalIntegrityError(
            "quarter-hour dataset needs at least seven days of history")
    features, provenance = {}, {}
    for name, steps in (("lag_96", 96), ("lag_192", 192), ("lag_672", 672)):
        source = origin - pd.Timedelta(minutes=15 * steps)
        if source not in history.index:
            raise TemporalIntegrityError(f"missing source slot {source}")
        features[name] = float(history.loc[source])
        provenance[name] = {"source": "observed",
                            "latest_source_timestamp": str(source),
                            "known_at_issuance": True}
    for name, steps in (("rolling_mean_96", 96), ("rolling_mean_672", 672)):
        window = history.tail(steps)
        features[name] = float(window.mean())
        provenance[name] = {
            "source": "observed",
            "latest_source_timestamp": str(window.index.max()),
            "known_at_issuance": True}
    features["slot_of_day"] = (origin.hour * 4 + origin.minute // 15) / 96.0
    features["is_weekend"] = float(origin.weekday() >= 5)
    for name in ("slot_of_day", "is_weekend"):
        provenance[name] = {"source": "calendar",
                            "latest_source_timestamp": None,
                            "known_at_issuance": True}
    target_index = pd.date_range(origin, periods=horizon_steps, freq="15min")
    peak_mask = [_is_peak_slot(ts, holidays) for ts in target_index]
    return QuarterHourDataset(history=history, origin=origin,
                              target_index=target_index, features=features,
                              feature_provenance=provenance,
                              peak_mask=peak_mask)


def admissible_rows(rows, origin):
    """Rows whose whole target window ends at or before ``origin``.

    ``target_end`` is exclusive, so a row ending exactly at the origin is
    admissible and one ending a day later is not: its target overlaps the
    forecast window.
    """
    origin = pd.Timestamp(origin)
    return [row for row in rows if pd.Timestamp(row["target_end"]) <= origin]


def assert_target_end_embargo(rows, origin):
    origin = pd.Timestamp(origin)
    violations = [row for row in rows
                  if pd.Timestamp(row["target_end"]) > origin]
    if violations:
        raise TemporalIntegrityError(
            f"{len(violations)} row(s) have targets ending after origin "
            f"{origin.date()}")


def rolling_origins(series, min_history_days=MIN_HISTORY_DAYS,
                    horizon_days=MAX_HORIZON, step_days=ORIGIN_STEP_DAYS,
                    require_complete_target=True):
    """Origins with enough history and, optionally, a complete target."""
    positions = []
    last = len(series) - horizon_days if require_complete_target \
        else len(series) - 1
    for position in range(min_history_days, last + 1, step_days):
        positions.append(series.index[position])
    return positions


def benchmark_origins(series, eval_days=EVAL_DAYS,
                      step_days=ORIGIN_STEP_DAYS):
    """Weekly origins in the final evaluation window with complete targets."""
    first = len(series) - eval_days
    last = len(series) - MAX_HORIZON
    if first < MIN_HISTORY_DAYS:
        raise ValueError("series is too short for the declared evaluation "
                         "window and minimum history")
    return [series.index[position]
            for position in range(first, last + 1, step_days)]


def direct_training_origins(series, origin, horizon_days,
                            learning_window_days=LEARNING_WINDOW_DAYS):
    """Past origins whose horizon target ends before ``origin``.

    This is the embargo that separates direct multi-horizon training from
    fitting on rows whose targets overlap the forecast window.
    """
    origin = pd.Timestamp(origin)
    earliest = origin - pd.Timedelta(days=learning_window_days)
    origins = []
    for candidate in series.index:
        if candidate < earliest:
            continue
        if candidate + pd.Timedelta(days=horizon_days) > origin:
            continue
        if candidate - pd.Timedelta(days=MIN_HISTORY_DAYS) < series.index[0]:
            continue
        target = candidate + pd.Timedelta(days=horizon_days - 1)
        if target not in series.index:
            continue
        origins.append(candidate)
    return origins


def calibration_origins(series, origin, horizon_days,
                        max_origins=CALIBRATION_MAX_ORIGINS):
    """Weekly origins before ``origin`` usable for interval calibration."""
    origin = pd.Timestamp(origin)
    origins = []
    candidate = origin - pd.Timedelta(days=ORIGIN_STEP_DAYS)
    while len(origins) < max_origins and candidate >= series.index[0]:
        if (candidate + pd.Timedelta(days=horizon_days) <= origin
                and candidate - pd.Timedelta(days=MIN_HISTORY_DAYS)
                >= series.index[0]):
            origins.append(candidate)
        candidate -= pd.Timedelta(days=ORIGIN_STEP_DAYS)
    return list(reversed(origins))


# Metrics and decision estimands. These are the canonical implementations;
# evaluation/metrics.py and evaluation/regret.py re-export them.

def mae(actual, predicted):
    return float(np.mean(np.abs(np.asarray(actual, float)
                                - np.asarray(predicted, float))))


def rmse(actual, predicted):
    return float(np.sqrt(np.mean((np.asarray(actual, float)
                                  - np.asarray(predicted, float)) ** 2)))


def bias(actual, predicted):
    """Mean signed error, predicted minus actual."""
    return float(np.mean(np.asarray(predicted, float)
                         - np.asarray(actual, float)))


def pinball_loss(actual, predicted, tau):
    error = float(actual) - float(predicted)
    return float(max(tau * error, (tau - 1.0) * error))


def bill_subtotal(total_kwh, peak_kwh, peak_price, offpeak_price):
    """Energy subtotal under declared peak and off-peak prices."""
    return float(peak_price * peak_kwh
                 + offpeak_price * (total_kwh - peak_kwh))


def decision_regret(predicted_total, predicted_peak, actual_total,
                    actual_peak, flat_price, peak_price, offpeak_price):
    """Regret of choosing flat versus time-of-use from a forecast.

    The choice is made on predicted bills (ties choose flat, as declared);
    regret is the realized bill of the chosen rate minus the cheaper
    realized bill, so an oracle choice has regret exactly zero.
    """
    predicted = {
        "flat": flat_price * predicted_total,
        "time_of_use": bill_subtotal(predicted_total, predicted_peak,
                                     peak_price, offpeak_price),
    }
    actual = {
        "flat": flat_price * actual_total,
        "time_of_use": bill_subtotal(actual_total, actual_peak,
                                     peak_price, offpeak_price),
    }
    chosen = "flat" if predicted["flat"] <= predicted["time_of_use"] \
        else "time_of_use"
    return {"chosen": chosen,
            "regret_usd": float(actual[chosen] - min(actual.values())),
            "actual_bills_usd": {k: float(v) for k, v in actual.items()},
            "predicted_bills_usd": {k: float(v)
                                    for k, v in predicted.items()}}


def paired_block_bootstrap(differences, seed=SEED,
                           block_length=BOOTSTRAP_BLOCK_LENGTH,
                           resamples=BOOTSTRAP_RESAMPLES):
    """Moving-block bootstrap interval for a mean paired difference.

    Origins overlap, so single-origin resampling would understate the
    uncertainty; blocks of consecutive origins keep local dependence.
    """
    values = np.asarray(differences, dtype=float)
    if len(values) == 0:
        raise ValueError("no differences to bootstrap")
    block = min(block_length, len(values))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(values) - block + 1,
                          size=(resamples, int(np.ceil(len(values) / block))))
    means = np.array([
        np.concatenate([values[s:s + block] for s in row])[:len(values)].mean()
        for row in starts])
    return (float(np.quantile(means, 0.025)),
            float(np.quantile(means, 0.975)),
            float(values.mean()))


# Candidate models. Hyperparameters are frozen in CANDIDATES above.

def _fit_linear(features, target, family):
    x_mean = features.mean(axis=0)
    x_std = np.where(features.std(axis=0) > 0, features.std(axis=0), 1.0)
    y_mean = float(target.mean())
    scaled = (features - x_mean) / x_std
    centered = target - y_mean
    if family == "ridge":
        penalty = np.eye(scaled.shape[1]) * RIDGE_ALPHA
        coefficients = np.linalg.solve(scaled.T @ scaled + penalty,
                                       scaled.T @ centered)
    else:
        coefficients = np.zeros(scaled.shape[1])
        n = len(centered)
        gram = scaled.T @ scaled / n
        cross = scaled.T @ centered / n
        gram_beta = np.zeros(scaled.shape[1])
        threshold = ELASTIC_NET_ALPHA * ELASTIC_NET_L1_RATIO
        for _ in range(500):
            previous = coefficients.copy()
            for j in range(scaled.shape[1]):
                rho = cross[j] - gram_beta[j] + gram[j, j] * coefficients[j]
                denominator = gram[j, j] \
                    + ELASTIC_NET_ALPHA * (1.0 - ELASTIC_NET_L1_RATIO)
                updated = (np.sign(rho)
                           * max(abs(rho) - threshold, 0.0) / denominator)
                gram_beta += gram[:, j] * (updated - coefficients[j])
                coefficients[j] = updated
            if np.max(np.abs(coefficients - previous)) < 1e-8:
                break
    return {"coefficients": coefficients, "x_mean": x_mean, "x_std": x_std,
            "y_mean": y_mean}


def _predict_linear(model, vector):
    scaled = (np.asarray(vector, float) - model["x_mean"]) / model["x_std"]
    return float(model["y_mean"] + scaled @ model["coefficients"])


def _weekday_pool(history, target_day, window_days=56):
    recent = history.tail(window_days)
    pool = recent[recent.index.weekday == target_day.weekday()]
    return pool if len(pool) else recent


def quantile_weekday_path(history, origin, horizon=MAX_HORIZON):
    """Weekday empirical 10/50/90 percent paths from the last 56 days."""
    origin = pd.Timestamp(origin)
    low, point, high = [], [], []
    for step in range(horizon):
        pool = _weekday_pool(history, origin + pd.Timedelta(days=step))
        q_low, q_point, q_high = np.quantile(pool.to_numpy(float),
                                             [0.1, 0.5, 0.9])
        low.append(float(q_low))
        point.append(float(q_point))
        high.append(float(q_high))
    return np.array(low), np.array(point), np.array(high)


def _direct_feature_vector(series, train_origin, target_day):
    """Features anchored at the training origin, known at issuance.

    Lags and rolling means read only days before ``train_origin`` whatever
    the horizon step; the target weekday is a calendar fact.
    """
    mapping = series.to_dict()

    def value_on(day):
        if day >= train_origin or day not in mapping:
            raise TemporalIntegrityError(
                f"direct feature source {day.date()} is not before origin "
                f"{train_origin.date()}")
        return float(mapping[day])

    values = {
        "lag_1": value_on(train_origin - pd.Timedelta(days=1)),
        "lag_2": value_on(train_origin - pd.Timedelta(days=2)),
        "lag_7": value_on(train_origin - pd.Timedelta(days=7)),
        "lag_14": value_on(train_origin - pd.Timedelta(days=14)),
        "lag_28": value_on(train_origin - pd.Timedelta(days=28)),
        "rolling_mean_7": float(np.mean([
            value_on(train_origin - pd.Timedelta(days=d))
            for d in range(7, 0, -1)])),
        "rolling_mean_28": float(np.mean([
            value_on(train_origin - pd.Timedelta(days=d))
            for d in range(28, 0, -1)])),
    }
    for day in range(6):
        values[f"weekday_{day}"] = float(target_day.weekday() == day)
    return np.array([values[name] for name in FEATURE_ORDER], dtype=float)


def _training_matrix(history):
    """Recursive training rows; identical definitions to build_feature_row.

    Row ``i`` predicts day ``i`` from lags and rolling means ending the day
    before it, so no row reads its own target or later.
    """
    values = history.to_numpy(float)
    rows = []
    for i in range(28, len(values)):
        weekday = history.index[i].weekday()
        rows.append([
            values[i - 1], values[i - 2], values[i - 7], values[i - 14],
            values[i - 28], values[i - 7:i].mean(), values[i - 28:i].mean(),
            *[float(weekday == day) for day in range(6)],
        ])
    return np.array(rows), values[28:]


def _direct_matrix(history, origin, step):
    """Direct training rows for one horizon step, embargoed by construction.

    A training origin at position ``p`` targets position ``p + step - 1``;
    only origins whose target position is before the forecast origin are
    included, which is the target-end embargo in positional form.
    """
    values = history.to_numpy(float)
    origin_position = len(values)  # history ends the day before the origin
    rows, targets = [], []
    first = max(MIN_HISTORY_DAYS,
                origin_position - LEARNING_WINDOW_DAYS)
    for position in range(first, origin_position - step + 1):
        target_position = position + step - 1
        weekday = history.index[target_position].weekday()
        rows.append([
            values[position - 1], values[position - 2],
            values[position - 7], values[position - 14],
            values[position - 28], values[position - 7:position].mean(),
            values[position - 28:position].mean(),
            *[float(weekday == day) for day in range(6)],
        ])
        targets.append(values[target_position])
    return np.array(rows), np.array(targets)


def _direct_prediction_vector(history, origin, target_day):
    values = history.to_numpy(float)
    return np.array([
        values[-1], values[-2], values[-7], values[-14], values[-28],
        values[-7:].mean(), values[-28:].mean(),
        *[float(target_day.weekday() == day) for day in range(6)],
    ], dtype=float)


def predict_candidate(name, history, origin, horizon=MAX_HORIZON):
    """Daily forecast path for one frozen candidate from one origin."""
    if name not in CANDIDATES:
        raise ValueError(f"unknown candidate {name!r}")
    origin = pd.Timestamp(origin)
    history = history[history.index < origin].tail(LEARNING_WINDOW_DAYS)
    if len(history) < MIN_HISTORY_DAYS:
        raise ValueError("candidate needs at least "
                         f"{MIN_HISTORY_DAYS} days of history")
    if not (history.index.to_series().diff().dropna()
            == pd.Timedelta(days=1)).all():
        raise ValueError("benchmark candidates need a complete daily "
                         "series; gaps must be resolved before issuance")
    targets = [origin + pd.Timedelta(days=step) for step in range(horizon)]

    if name == "seasonal_naive":
        predicted = {}
        path = []
        for target in targets:
            source = target - pd.Timedelta(days=7)
            if source < origin and source in history.index:
                value = float(history.loc[source])
            elif source in predicted:
                value = predicted[source]
            else:
                value = float(_weekday_pool(history, target).median())
            value = max(value, 0.0)
            predicted[target] = value
            path.append(value)
        return np.array(path)

    if name == "weekday_median":
        return np.array([max(float(_weekday_pool(history, target).median()),
                             0.0) for target in targets])

    if name == "quantile_weekday":
        return np.maximum(quantile_weekday_path(history, origin, horizon)[1],
                          0.0)

    if name == "convex_ensemble_equal":
        paths = [predict_candidate(member, history, origin, horizon)
                 for member in ENSEMBLE_MEMBERS]
        return sum(ENSEMBLE_WEIGHTS[member] * path
                   for member, path in zip(ENSEMBLE_MEMBERS, paths))

    family = "ridge" if name.startswith("ridge") else "elastic_net"
    specs = daily_feature_specs()
    if name.endswith("_recursive"):
        rows, target_values = _training_matrix(history)
        model = _fit_linear(rows, target_values, family)
        predicted, path = {}, []
        for target in targets:
            row = build_feature_row(history, origin, target, specs,
                                    predicted=predicted)
            value = max(_predict_linear(model, row.vector()), 0.0)
            predicted[target] = value
            path.append(value)
        return np.array(path)

    # Direct multi-horizon: one model per step, trained only on origins
    # whose target for that step ends before this origin.
    path = []
    for step, target in enumerate(targets, start=1):
        rows, target_values = _direct_matrix(history, origin, step)
        model = _fit_linear(rows, target_values, family)
        vector = _direct_prediction_vector(history, origin, target)
        path.append(max(_predict_linear(model, vector), 0.0))
    return np.array(path)


def synthetic_fixture(seed=SEED, days=420):
    """Deterministic synthetic daily fixture, labelled as such.

    Weekly pattern plus a slow trend, an annual cycle and AR(1) noise; the
    peak-window share is higher on weekdays. This is invented data for
    harness validation only. It is not measured household usage and no
    result on it is a claim about any home.
    """
    rng = np.random.default_rng(seed)
    index = pd.date_range("2025-01-01", periods=days, freq="D")
    weekday_base = np.array([9.0, 9.5, 10.0, 10.5, 11.0, 13.0, 12.0])
    noise = np.zeros(days)
    for i in range(1, days):
        noise[i] = 0.5 * noise[i - 1] + rng.normal(0, 0.6)
    values = (weekday_base[index.weekday] + 0.004 * np.arange(days)
              + 1.2 * np.sin(2 * np.pi * np.arange(days) / 365.0) + noise)
    daily = pd.Series(np.maximum(values, 2.0), index=index)
    share = np.where(index.weekday < 5, 0.22, 0.08) \
        + rng.normal(0, 0.02, days)
    peak_daily = daily * np.clip(share, 0.02, 0.4)
    return {"daily": daily, "peak_daily": peak_daily,
            "provenance": "synthetic_fixture",
            "description": "Deterministic synthetic fixture generated in "
                           "code; not measured household usage.",
            "seed": seed, "days": days}


def fixture_digest(seed=SEED, days=420):
    fixture = synthetic_fixture(seed=seed, days=days)
    payload = pd.DataFrame({"daily": fixture["daily"],
                            "peak_daily": fixture["peak_daily"]}) \
        .to_csv(float_format="%.10f")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def preregistration():
    """The frozen benchmark design, recorded before evaluation."""
    return {
        "schema": "wattwise-forecast-benchmark/1",
        "part": "1 of 2",
        "candidates": {name: {**spec, "features": list(spec["features"])}
                       for name, spec in CANDIDATES.items()},
        "baseline_candidate": BASELINE_CANDIDATE,
        "baseline_selection": "frozen before evaluation: seasonal naive "
                              "leads the historical final holdout on daily "
                              "MAE, so it is the reference baseline",
        "feature_specs": [spec.metadata() for spec in daily_feature_specs()],
        "horizons_days": list(HORIZONS),
        "estimands": ["next_day_kwh", "total_7d_kwh", "total_14d_kwh",
                      "total_28d_kwh", "peak_window_exposure",
                      "bill_subtotal_error_usd", "decision_regret_usd"],
        "learning_window_days": LEARNING_WINDOW_DAYS,
        "min_history_days": MIN_HISTORY_DAYS,
        "origin_step_days": ORIGIN_STEP_DAYS,
        "eval_days": EVAL_DAYS,
        "calibration_max_origins": CALIBRATION_MAX_ORIGINS,
        "bootstrap": {"block_length_origins": BOOTSTRAP_BLOCK_LENGTH,
                      "resamples": BOOTSTRAP_RESAMPLES, "seed": SEED},
        "declared_prices_usd_per_kwh": {
            "peak": DECLARED_PEAK_PRICE, "offpeak": DECLARED_OFFPEAK_PRICE,
            "flat": DECLARED_FLAT_PRICE},
        "search_budget": 0,
        "seed": SEED,
        "selection_metric": "mae_7d_total_kwh",
        "guardrails": ["coverage_80", "bill_subtotal_error_usd",
                       "decision_regret_usd"],
        "promotion": {
            "part_1": "none",
            "part_2_rule": "a candidate is promoted only if it improves "
                           "the primary metric by at least 5 percent "
                           "relative to the frozen baseline on fresh "
                           "rolling outer windows, without coverage_80 "
                           "falling more than 5 percentage points below "
                           "the baseline or bill error and regret rising",
        },
        "gradient_boosting": "deferred: no gradient-boosting dependency "
                             "exists in the repository and the part 1 "
                             "fixture does not justify adding one; part 2 "
                             "may revisit with a declared compute budget",
        "data_provenance_part_1": "labelled synthetic fixture only; the "
                                  "historical final holdout is not reused "
                                  "for tuning",
    }


def preregistration_digest():
    payload = json.dumps(preregistration(), sort_keys=True,
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def experiment_manifest():
    """Preregistration plus fixture identity, for the committed manifest."""
    return {
        "schema": "wattwise-experiment-manifest/1",
        "preregistration": preregistration(),
        "preregistration_digest": preregistration_digest(),
        "fixture": {"provenance": "synthetic_fixture", "seed": SEED,
                    "days": 420, "sha256": fixture_digest(),
                    "description": synthetic_fixture()["description"]},
        "historical_baseline": {
            "protocol": "first 56 origins select, final 28-day holdout "
                        "reports; weekly persistence about 1.749 versus "
                        "ridge autoregression about 1.753 kWh/day MAE",
            "promoted_in_part_1": False,
            "reuse": "historical baseline only; not reused for tuning",
        },
        "part_2": part_2_record(),
    }


def _environment():
    return {"python": platform.python_version(),
            "numpy": np.__version__, "pandas": pd.__version__,
            "platform": platform.platform()}


def _aggregate_rows(origin_records, latency_ms, peak_memory, environment):
    """Benchmark log rows from per-origin records, pooled over the records."""
    rows = []
    for name in CANDIDATES:
        for horizon in HORIZONS:
            horizon_records = [r for r in origin_records
                               if r["model"] == name
                               and r["horizon_days"] == horizon]
            actual = [r["actual"] for r in horizon_records]
            predicted = [r["predicted"] for r in horizon_records]
            covered = [r for r in horizon_records if r["low"] is not None]

            def mean_or_none(key):
                values = [r[key] for r in horizon_records
                          if r[key] is not None]
                return float(np.mean(values)) if values else None

            rows.append({
                "model": name,
                "variant": CANDIDATES[name]["variant"],
                "features": list(CANDIDATES[name]["features"]),
                "seed": SEED,
                "environment": environment,
                "horizon_days": horizon,
                "origins": len(horizon_records),
                "interval_method": CANDIDATES[name]["interval_method"],
                "coverage_80": (float(np.mean(
                    [r["low"] <= r["actual"] <= r["high"]
                     for r in covered])) if covered else None),
                "mae_kwh": mae(actual, predicted),
                "rmse_kwh": rmse(actual, predicted),
                "bias_kwh": bias(actual, predicted),
                "quantile_loss_kwh": (float(np.mean([
                    (pinball_loss(r["actual"], r["low"], 0.1)
                     + pinball_loss(r["actual"], r["high"], 0.9)) / 2.0
                    for r in covered])) if covered else None),
                "interval_width_kwh": (float(np.mean(
                    [r["high"] - r["low"] for r in covered]))
                    if covered else None),
                "bill_error_usd": mean_or_none("bill_error_usd"),
                "decision_regret_usd": mean_or_none("decision_regret_usd"),
                "peak_exposure_error": mean_or_none("peak_exposure_error"),
                "latency_ms_per_origin": float(latency_ms[name]),
                "peak_memory_bytes": int(peak_memory[name]),
            })
    return rows


def _comparisons(origin_records):
    """Paired block-bootstrap MAE differences against the frozen baseline."""
    comparisons = []
    for name in CANDIDATES:
        if name == BASELINE_CANDIDATE:
            continue
        for horizon in HORIZONS:
            candidate_errors = np.array([
                abs(r["actual"] - r["predicted"]) for r in origin_records
                if r["model"] == name and r["horizon_days"] == horizon])
            baseline_errors = np.array([
                abs(r["actual"] - r["predicted"]) for r in origin_records
                if r["model"] == BASELINE_CANDIDATE
                and r["horizon_days"] == horizon])
            differences = candidate_errors - baseline_errors
            low, high, mean_difference = paired_block_bootstrap(differences)
            comparisons.append({
                "model": name, "baseline": BASELINE_CANDIDATE,
                "horizon_days": horizon, "origins": len(differences),
                "mae_difference_kwh": mean_difference,
                "mae_difference_ci_95": [low, high],
                "wins": int(np.sum(differences < -1e-12)),
                "losses": int(np.sum(differences > 1e-12)),
                "ties": int(np.sum(np.abs(differences) <= 1e-12)),
            })
    return comparisons


def outer_window_origins(origins, window_count=OUTER_WINDOW_COUNT):
    """Partition weekly origins into sequential rolling outer windows.

    Windows advance through the evaluation span in order and never share an
    origin, so each window is scored only on origins after the previous
    window starts, with the same per-origin embargo inside every window.
    """
    origins = list(origins)
    if window_count < 1 or len(origins) < window_count:
        raise ValueError("outer windows need at least one origin each")
    base, extra = divmod(len(origins), window_count)
    windows, start = [], 0
    for index in range(window_count):
        size = base + (1 if index < extra else 0)
        windows.append(origins[start:start + size])
        start += size
    return windows


def fresh_data_requirement():
    """Exact export that unblocks a measured promotion call."""
    return {
        "series": "quarter-hour interval export with timestamp and kWh "
                  "per slot, complete days only, peak-window kWh "
                  "derivable for the bill and regret guardrails",
        "fresh_span_days": EVAL_DAYS,
        "fresh_span": "84 consecutive complete days collected after the "
                      "part 1 preregistration, giving 9 weekly origins "
                      "across 3 rolling outer windows with complete "
                      "28-day targets",
        "history_before_first_origin_days": MIN_HISTORY_DAYS,
        "history_note": "history before the first fresh origin may come "
                        "from the committed series; training and "
                        "calibration targets still end before each origin",
        "rule": "promote only on at least 5 percent improvement in "
                "7-day total MAE against seasonal_naive, with "
                "coverage_80 no more than 5 percentage points below "
                "the baseline and bill error and decision regret not "
                "rising",
    }


def evaluate_promotion(rows, provenance, fresh_data):
    """Promotion call under the preregistered part 1 rule.

    Only fresh data can promote. Synthetic fixtures and the historical
    holdout validate the harness and are recorded as not_measured, as is a
    fresh run whose guardrails were not measured. On fresh data with
    complete guardrails the verdict is promoted or no_promotion, decided
    candidate by candidate against the frozen baseline at the 7-day
    horizon; the largest qualifying improvement wins.
    """
    primary = {r["model"]: r for r in rows
               if r["horizon_days"] == PROMOTION_PRIMARY_HORIZON_DAYS}
    baseline = primary[BASELINE_CANDIDATE]
    candidates = {}
    for name, row in primary.items():
        if name == BASELINE_CANDIDATE:
            continue
        improvement = ((baseline["mae_kwh"] - row["mae_kwh"])
                       / baseline["mae_kwh"])
        failures = []
        if row["coverage_80"] is None or baseline["coverage_80"] is None:
            failures.append("coverage_80_unmeasured")
        elif row["coverage_80"] < (baseline["coverage_80"]
                                   - PROMOTION_MAX_COVERAGE_DROP):
            failures.append("coverage_80")
        for key in ("bill_error_usd", "decision_regret_usd"):
            if row[key] is None or baseline[key] is None:
                failures.append(f"{key}_unmeasured")
            elif row[key] > baseline[key]:
                failures.append(key)
        candidates[name] = {
            "mae_7d_total_kwh": row["mae_kwh"],
            "baseline_mae_7d_total_kwh": baseline["mae_kwh"],
            "relative_improvement": float(improvement),
            "coverage_80": row["coverage_80"],
            "baseline_coverage_80": baseline["coverage_80"],
            "bill_error_usd": row["bill_error_usd"],
            "baseline_bill_error_usd": baseline["bill_error_usd"],
            "decision_regret_usd": row["decision_regret_usd"],
            "baseline_decision_regret_usd":
                baseline["decision_regret_usd"],
            "guardrail_failures": failures,
            "qualifies": bool(
                improvement >= PROMOTION_MIN_RELATIVE_IMPROVEMENT
                and not failures),
        }
    verdict = {
        "primary_metric": "mae_7d_total_kwh",
        "baseline_candidate": BASELINE_CANDIDATE,
        "required_relative_improvement":
            PROMOTION_MIN_RELATIVE_IMPROVEMENT,
        "max_coverage_drop": PROMOTION_MAX_COVERAGE_DROP,
        "provenance": provenance,
        "fresh_data": bool(fresh_data),
        "candidates": candidates,
        "promoted": False,
        "promoted_candidate": None,
    }
    if not fresh_data or provenance == "synthetic_fixture":
        verdict["decision"] = "not_measured"
        verdict["reason"] = (
            "promotion requires fresh post-preregistration data; this "
            "run validates the harness on labelled synthetic or "
            "historical data only")
        verdict["unblocking_spec"] = fresh_data_requirement()
        return verdict
    if any(any(f.endswith("_unmeasured")
               for f in c["guardrail_failures"])
           for c in candidates.values()):
        verdict["decision"] = "not_measured"
        verdict["reason"] = ("a guardrail was not measured, so the "
                             "preregistered rule cannot be applied")
        verdict["unblocking_spec"] = fresh_data_requirement()
        return verdict
    qualifying = [name for name, c in candidates.items() if c["qualifies"]]
    if qualifying:
        winner = max(qualifying,
                     key=lambda name: candidates[name]
                     ["relative_improvement"])
        verdict["decision"] = "promoted"
        verdict["promoted"] = True
        verdict["promoted_candidate"] = winner
        verdict["reason"] = (
            f"{winner} improves 7-day total MAE by at least 5 percent "
            "against the frozen baseline on fresh data with guardrails "
            "intact")
    else:
        verdict["decision"] = "no_promotion"
        verdict["reason"] = (
            "no candidate clears the preregistered 5 percent bar with "
            "guardrails intact on fresh data; the frozen baseline stays")
    return verdict


def run_rolling_outer_windows(daily, peak_daily=None,
                              provenance="declared_series",
                              fresh_data=False, baseline=None):
    """Run the benchmark across rolling outer windows and call promotion.

    One pass over the weekly origins of the 84-day evaluation span is
    partitioned into three sequential outer windows; pooled rows and
    paired comparisons cover every origin exactly once. The promotion
    verdict follows the preregistered rule and is not_measured unless the
    caller declares fresh post-preregistration data.
    """
    result = run_benchmark(daily, peak_daily, provenance=provenance,
                           baseline=baseline)
    windows = []
    for index, window_origins in enumerate(
            outer_window_origins(result["origins"])):
        window_records = [r for r in result["origin_records"]
                          if r["origin"] in set(window_origins)]
        windows.append({
            "window": index + 1,
            "origins": window_origins,
            "rows": _aggregate_rows(
                window_records, result["latency_ms_per_origin"],
                result["peak_memory_bytes"], result["environment"]),
            "comparisons": _comparisons(window_records),
        })
    return {
        "schema": "wattwise-forecast-outer-windows/1",
        "provenance": provenance,
        "fresh_data": bool(fresh_data),
        "preregistration_digest": preregistration_digest(),
        "baseline_candidate": BASELINE_CANDIDATE,
        "origins": result["origins"],
        "outer_windows": windows,
        "rows": result["rows"],
        "comparisons": result["comparisons"],
        "promotion": evaluate_promotion(result["rows"], provenance,
                                        fresh_data),
    }


def part_2_record():
    """Part 2 design, committed-data audit and promotion verdict.

    The committed interval export ends 2026-11-07 (partial day) and the
    monthly history ends 2026-11-03, both before the part 1
    preregistration, so no fresh series is committed and the measured
    promotion call is not_measured. The synthetic validation rows are
    recorded beside this record in the committed manifest.
    """
    return {
        "outer_windows": OUTER_WINDOW_COUNT,
        "design": "three sequential rolling outer windows partition the "
                  "9 weekly origins of the 84-day evaluation span; "
                  "pooled rows and paired block-bootstrap comparisons "
                  "cover every origin exactly once",
        "committed_data_audit": {
            "interval_export_ends": "2026-11-07 (partial day)",
            "monthly_history_ends": "2026-11-03",
            "fresh_series_committed": False,
            "note": "committed series predate the preregistration and "
                    "the historical final holdout is not reused for "
                    "tuning or promotion",
        },
        "promotion": {
            "decision": "not_measured",
            "promoted": False,
            "promoted_candidate": None,
            "primary_metric": "mae_7d_total_kwh",
            "required_relative_improvement":
                PROMOTION_MIN_RELATIVE_IMPROVEMENT,
            "unblocking_spec": fresh_data_requirement(),
        },
    }


def run_benchmark(daily, peak_daily=None, provenance="declared_series",
                  baseline=None, origins=None):
    """Run every frozen candidate on identical origins and log all metrics.

    The baseline is frozen in the preregistration; passing a different one
    is refused so baseline selection cannot drift after seeing results.
    Nothing is promoted: the result records the decision as deferred.
    """
    if baseline is not None and baseline != BASELINE_CANDIDATE:
        raise ValueError(
            f"baseline is frozen as {BASELINE_CANDIDATE!r} before "
            "evaluation and cannot be reselected")
    daily = daily.astype(float)
    if origins is None:
        origins = benchmark_origins(daily)
    origins = [pd.Timestamp(origin) for origin in origins]
    cache = {}
    latency_ms = {name: [] for name in CANDIDATES}
    peak_memory = {name: 0 for name in CANDIDATES}

    def get_path(name, origin):
        key = (name, origin)
        if key not in cache:
            history = daily[daily.index < origin].tail(LEARNING_WINDOW_DAYS)
            # Memory is traced on one call per candidate: tracing every
            # call would distort the latency it is reported beside. The
            # traced call is excluded from the latency mean.
            trace_memory = peak_memory[name] == 0 \
                and not tracemalloc.is_tracing()
            if trace_memory:
                tracemalloc.start()
            start = time.perf_counter()
            cache[key] = predict_candidate(name, history, origin)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            if trace_memory:
                _, peak = tracemalloc.get_traced_memory()
                peak_memory[name] = int(peak)
                tracemalloc.stop()
            else:
                latency_ms[name].append(elapsed_ms)
        return cache[key]

    def interval_total(name, origin, horizon, predicted_total):
        if name == "quantile_weekday":
            history = daily[daily.index < origin].tail(LEARNING_WINDOW_DAYS)
            low, _, high = quantile_weekday_path(history, origin)
            return float(low[:horizon].sum()), float(high[:horizon].sum())
        errors = []
        for cal_origin in calibration_origins(daily, origin, horizon):
            cal_path = get_path(name, cal_origin)
            actual = float(daily.loc[cal_origin:cal_origin
                                     + pd.Timedelta(days=horizon - 1)].sum())
            errors.append(actual - float(cal_path[:horizon].sum()))
        if len(errors) < 4:
            return None, None
        low_error, high_error = np.quantile(errors, [0.1, 0.9])
        return (predicted_total + float(low_error),
                predicted_total + float(high_error))

    records = {name: {horizon: [] for horizon in HORIZONS}
               for name in CANDIDATES}
    for origin in origins:
        if peak_daily is not None:
            recent_daily = daily[daily.index < origin].tail(56)
            recent_peak = peak_daily[peak_daily.index < origin].tail(56)
            peak_share = float(recent_peak.sum() / recent_daily.sum())
        else:
            peak_share = None
        for name in CANDIDATES:
            path = get_path(name, origin)
            for horizon in HORIZONS:
                window = daily.loc[origin:origin
                                   + pd.Timedelta(days=horizon - 1)]
                actual_total = float(window.sum())
                predicted_total = float(path[:horizon].sum())
                low, high = interval_total(name, origin, horizon,
                                           predicted_total)
                record = {
                    "origin": str(origin.date()),
                    "actual": actual_total, "predicted": predicted_total,
                    "low": low, "high": high,
                    "bill_error_usd": None, "decision_regret_usd": None,
                    "peak_exposure_error": None,
                }
                if peak_daily is not None:
                    actual_peak = float(peak_daily.loc[window.index].sum())
                    predicted_peak = predicted_total * peak_share
                    record["bill_error_usd"] = abs(
                        bill_subtotal(predicted_total, predicted_peak,
                                      DECLARED_PEAK_PRICE,
                                      DECLARED_OFFPEAK_PRICE)
                        - bill_subtotal(actual_total, actual_peak,
                                        DECLARED_PEAK_PRICE,
                                        DECLARED_OFFPEAK_PRICE))
                    record["decision_regret_usd"] = decision_regret(
                        predicted_total, predicted_peak, actual_total,
                        actual_peak, DECLARED_FLAT_PRICE,
                        DECLARED_PEAK_PRICE,
                        DECLARED_OFFPEAK_PRICE)["regret_usd"]
                    record["peak_exposure_error"] = abs(
                        predicted_peak / predicted_total
                        - actual_peak / actual_total)
                records[name][horizon].append(record)

    environment = _environment()
    origin_records = [
        {"model": name, "horizon_days": horizon, **record}
        for name in CANDIDATES for horizon in HORIZONS
        for record in records[name][horizon]]
    latency = {name: float(np.mean(latency_ms[name])) for name in CANDIDATES}
    return {
        "schema": "wattwise-forecast-benchmark-result/1",
        "provenance": provenance,
        "preregistration_digest": preregistration_digest(),
        "baseline_candidate": BASELINE_CANDIDATE,
        "origins": [str(origin.date()) for origin in origins],
        "rows": _aggregate_rows(origin_records, latency, peak_memory,
                                environment),
        "comparisons": _comparisons(origin_records),
        "origin_records": origin_records,
        "latency_ms_per_origin": latency,
        "peak_memory_bytes": peak_memory,
        "environment": environment,
        "promotion": {"promoted": None, "decision": "deferred_to_part_2"},
    }
