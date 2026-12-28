"""Generalized household pipeline: run the analysis on any home's files.

The measured-household loaders in `wattwise.measured` and the frozen
report in `wattwise.decision_analysis` are specific to one household's
exports. This module is the reusable interface: documented schemas for
the files another household keeps privately on its own machine, a
uniform tariff interface, and summaries that keep every home's results
attributed to that home.

Schemas
-------
Interval CSV, canonical format (one row per interval):

    timestamp,kwh
    2026-01-05T00:00:00,0.1234

- `timestamp`: ISO-like local timestamp, parseable by pandas; rows are
  strictly increasing with no duplicates. The file carries no UTC
  offset; timestamps are read as the household's local wall time and
  are never silently converted.
- `kwh`: energy in that interval, finite and nonnegative.

Interval CSV, utility-export format (`input_format="pseg"`): the
`Start,kWh,kW` export shape parsed by `decision_analysis.read_intervals`
(`%m/%d/%Y %I:%M:%S %p` timestamps); the same ordering and sign rules
apply and the kW column is checked numeric, then dropped.

Bill CSV (one row per billed period, boundaries [start, end)):

    period_start,period_end,kwh,bill_usd

- dates are local calendar dates with `period_end` after
  `period_start`; periods do not overlap;
- `kwh` and `bill_usd` may be blank for a period the utility has not
  quantified yet; when present they are finite and nonnegative.

Any other columns, unparseable values or ordering violations raise
`SchemaError`: a file that does not match the documented schema fails
loudly instead of being priced as if it did.

Tariff interface
----------------
A tariff is any object with `name`, `marginal_price(timestamp)`
(all-in $/kWh for one more kWh at that time), `energy_charge(kwh,
timestamp)` and `fixed_charge(days)`. `FlatTariff` and
`TimeOfUseTariff` are declared-parameter implementations another
household can instantiate from its own rate sheet (or a JSON spec via
`tariff_from_spec`); `rate194_tariff` adapts the existing PSEG
`Rate194`. Tiered block pricing that needs a monthly total (Rate 180's
summer tier) keeps its own path in `wattwise.analyze`; it is not
forced into this per-interval interface.

Reporting rule
--------------
`build_household_report` reports `within_home` (one summary per
household, computed only from that household's files and tariff) and
`cross_home` (labeled aggregates over the per-home summaries: count,
attributed per-home totals, and min/median/max of mean daily use)
separately. Intervals are never pooled across homes, and cross-home
aggregates over a handful of homes are descriptive labels, not
population estimates. The household id is an anonymous label chosen by
the household (lowercase slug); it must not be a name or address.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import re
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = [
    "SchemaError", "FlatTariff", "TimeOfUseTariff", "rate194_tariff",
    "tariff_from_spec", "load_tariff_config", "TARIFF_CONFIG_SCHEMA", "load_household_intervals", "load_household_bills",
    "HouseholdDataset", "summarize_household", "build_household_report",
    "report_bytes", "REPORT_SCHEMA", "interval_coverage",
]

REPORT_SCHEMA = "wattwise-household-report/1"
TARIFF_CONFIG_SCHEMA = "wattwise-tariff-config/1"

_INTERVAL_COLUMNS = {"timestamp", "kwh"}
_PSEG_COLUMNS = {"Start", "kWh", "kW"}
_BILL_COLUMNS = {"period_start", "period_end", "kwh", "bill_usd"}
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


class SchemaError(ValueError):
    """A household file does not match its documented schema."""


def _check_columns(frame: pd.DataFrame, expected: set, what: str) -> None:
    got = set(frame.columns)
    if got != expected:
        raise SchemaError(
            f"{what} columns must be exactly {sorted(expected)}; "
            f"got {sorted(got)}")


def _validate_series(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        raise SchemaError("interval file has no rows")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise SchemaError("interval timestamps did not parse as timestamps")
    if frame.index.has_duplicates:
        raise SchemaError("duplicate interval timestamps")
    if not frame.index.is_monotonic_increasing:
        raise SchemaError("interval timestamps are not strictly increasing")
    values = frame["kwh"].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise SchemaError("interval kwh contains non-finite values")
    if (values < 0).any():
        raise SchemaError("interval kwh contains negative values")
    return frame


def load_household_intervals(path, input_format: str = "canonical") -> pd.DataFrame:
    """Load and validate an interval CSV (see module docstring).

    Returns a DataFrame indexed by timestamp with one column, `kwh`.
    """
    if input_format == "canonical":
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        _check_columns(frame, _INTERVAL_COLUMNS, "interval")
        # The schema is local wall time with no UTC offset. An
        # offset-bearing timestamp must fail here rather than be
        # silently converted or kept timezone-aware, either of
        # which would price peak hours against the wrong clock.
        if frame["timestamp"].str.contains(
                r"[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?\s*"
                r"(?:[Zz]|[+-]\d{2}(?::?\d{2})?)$",
                regex=True).any():
            raise SchemaError(
                "interval timestamps must be local wall time with "
                "no UTC offset")
        if frame["kwh"].str.strip().str.lower().isin(
                ["true", "false"]).any():
            raise SchemaError("interval kwh must be numeric, not boolean")
        # Canonical timestamps are ISO local wall time. A locale
        # format such as 01/02/2026 is ambiguous between January 2
        # and February 1; pandas would silently pick one reading
        # and price peak hours against the wrong day, so anything
        # that is not ISO-shaped fails here instead.
        iso = frame["timestamp"].str.strip().str.fullmatch(
            r"\d{4}-\d{2}-\d{2}"
            r"(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?")
        if not iso.all():
            bad = frame.loc[~iso, "timestamp"].iloc[0]
            raise SchemaError(
                f"interval timestamp {bad!r} is not ISO local wall "
                "time (YYYY-MM-DDTHH:MM:SS); locale formats are "
                "ambiguous and are not guessed")
        try:
            stamps = pd.to_datetime(frame["timestamp"].str.strip(),
                                    format="ISO8601")
        except (ValueError, TypeError) as exc:
            raise SchemaError(f"unparseable interval timestamp: {exc}") from exc
        if stamps.isna().any():
            raise SchemaError("interval file has a blank timestamp")
        try:
            kwh = pd.to_numeric(frame["kwh"], errors="raise")
        except (ValueError, TypeError) as exc:
            raise SchemaError(f"non-numeric interval kwh: {exc}") from exc
        out = pd.DataFrame({"kwh": kwh.to_numpy(dtype=float)},
                           index=pd.DatetimeIndex(stamps))
        out.index.name = "timestamp"
        return _validate_series(out)
    if input_format == "pseg":
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        _check_columns(frame, _PSEG_COLUMNS, "pseg interval")
        for col in ("kWh", "kW"):
            if frame[col].str.strip().str.lower().isin(
                    ["true", "false"]).any():
                raise SchemaError(
                    f"pseg interval {col} must be numeric, not boolean")
        try:
            stamps = pd.to_datetime(frame["Start"],
                                    format="%m/%d/%Y %I:%M:%S %p")
            kwh = pd.to_numeric(frame["kWh"], errors="raise")
            pd.to_numeric(frame["kW"], errors="raise")
        except (ValueError, TypeError) as exc:
            raise SchemaError(f"invalid pseg interval export: {exc}") from exc
        out = pd.DataFrame({"kwh": kwh.to_numpy(dtype=float)},
                           index=pd.DatetimeIndex(stamps))
        out.index.name = "timestamp"
        return _validate_series(out)
    raise SchemaError(f"unknown interval format {input_format!r}")


def load_household_bills(path) -> pd.DataFrame:
    """Load and validate a bill CSV (see module docstring)."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    _check_columns(frame, _BILL_COLUMNS, "bill")
    if frame.empty:
        raise SchemaError("bill file has no rows")
    for col in ("kwh", "bill_usd"):
        if frame[col].str.strip().str.lower().isin(
                ["true", "false"]).any():
            raise SchemaError(f"bill {col} must be numeric, not boolean")
    # Period boundaries are calendar dates, [start, end). A
    # timestamp with a time of day would silently truncate the
    # fixed-charge day count downstream, so it fails here.
    for col in ("period_start", "period_end"):
        for raw in frame[col]:
            try:
                _dt.date.fromisoformat(raw.strip())
            except (ValueError, AttributeError) as exc:
                raise SchemaError(
                    f"bill {col} {raw!r} is not an ISO calendar "
                    "date") from exc
    try:
        starts = pd.to_datetime(frame["period_start"])
        ends = pd.to_datetime(frame["period_end"])
        kwh = pd.to_numeric(
            frame["kwh"].replace("", None), errors="raise")
        usd = pd.to_numeric(
            frame["bill_usd"].replace("", None), errors="raise")
    except (ValueError, TypeError) as exc:
        raise SchemaError(f"invalid bill file: {exc}") from exc
    if starts.isna().any() or ends.isna().any():
        raise SchemaError("bill file has a blank period date")
    out = pd.DataFrame({
        "period_start": starts, "period_end": ends,
        "kwh": kwh.astype(float), "bill_usd": usd.astype(float),
    }).sort_values("period_start").reset_index(drop=True)
    for _, row in out.iterrows():
        if not row["period_end"] > row["period_start"]:
            raise SchemaError("bill period_end must be after period_start")
        for col in ("kwh", "bill_usd"):
            value = row[col]
            if pd.notna(value) and (not math.isfinite(value) or value < 0):
                raise SchemaError(f"bill {col} must be finite and nonnegative")
    for prev, cur in zip(out.itertuples(), out.iloc[1:].itertuples()):
        if cur.period_start < prev.period_end:
            raise SchemaError("bill periods overlap")
    return out


def _nonnegative(name: str, value: float) -> float:
    # No silent coercion: a string or boolean rate is a typo in a
    # rate sheet, not a number. Direct construction gets the same
    # strictness tariff_from_spec already applied to JSON configs.
    if isinstance(value, bool) or not isinstance(
            value, (int, float, np.integer, np.floating)):
        raise ValueError(
            f"{name} must be a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def _tariff_name(name) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("tariff name must be a nonempty string")
    return name.strip()


def _charge_days(days) -> int:
    if isinstance(days, bool) or not isinstance(
            days, (int, np.integer)) or int(days) < 0:
        raise ValueError(
            f"days must be a nonnegative whole number, got {days!r}")
    return int(days)


@dataclass(frozen=True)
class FlatTariff:
    """One all-in flat rate plus a daily service charge."""

    name: str
    delivery_per_kwh: float
    supply_per_kwh: float
    daily_service_charge: float

    def __post_init__(self):
        object.__setattr__(self, "name", _tariff_name(self.name))
        for f in ("delivery_per_kwh", "supply_per_kwh",
                  "daily_service_charge"):
            object.__setattr__(self, f, _nonnegative(f, getattr(self, f)))

    def marginal_price(self, timestamp=None) -> float:
        return self.delivery_per_kwh + self.supply_per_kwh

    def energy_charge(self, kwh: float, timestamp=None) -> float:
        return _nonnegative("kwh", kwh) * self.marginal_price(timestamp)

    def fixed_charge(self, days: int) -> float:
        return _charge_days(days) * self.daily_service_charge


@dataclass(frozen=True)
class TimeOfUseTariff:
    """Weekday peak-window time-of-use tariff from declared parameters.

    Peak is `peak_start_hour <= hour < peak_end_hour` on
    `peak_weekdays` (Mon=0), excluding any date in `holidays`.
    Prices are all-in $/kWh (delivery + supply kept separate so a rate
    sheet maps onto the fields directly).
    """

    name: str
    peak_delivery_per_kwh: float
    offpeak_delivery_per_kwh: float
    peak_supply_per_kwh: float
    offpeak_supply_per_kwh: float
    daily_service_charge: float
    peak_start_hour: int = 15
    peak_end_hour: int = 19
    peak_weekdays: tuple = (0, 1, 2, 3, 4)
    holidays: frozenset = field(default_factory=frozenset)

    def __post_init__(self):
        object.__setattr__(self, "name", _tariff_name(self.name))
        for f in ("peak_delivery_per_kwh", "offpeak_delivery_per_kwh",
                  "peak_supply_per_kwh", "offpeak_supply_per_kwh",
                  "daily_service_charge"):
            object.__setattr__(self, f, _nonnegative(f, getattr(self, f)))
        for f in ("peak_start_hour", "peak_end_hour"):
            hour = getattr(self, f)
            if isinstance(hour, bool) or not isinstance(
                    hour, (int, np.integer)):
                raise ValueError(
                    f"{f} must be a whole hour, got {hour!r}")
            object.__setattr__(self, f, int(hour))
        if not (0 <= self.peak_start_hour < self.peak_end_hour <= 24):
            raise ValueError("peak window must satisfy 0 <= start < end <= 24")
        if isinstance(self.peak_weekdays, (str, bytes)):
            raise ValueError(
                "peak_weekdays must be distinct integers in 0..6 (Mon=0)")
        weekdays = tuple(self.peak_weekdays)
        if (not weekdays or len(set(weekdays)) != len(weekdays)
                or any(isinstance(d, bool) or not isinstance(d, int)
                       or not 0 <= d <= 6 for d in weekdays)):
            raise ValueError(
                "peak_weekdays must be distinct integers in 0..6 (Mon=0)")
        object.__setattr__(self, "peak_weekdays", weekdays)
        if isinstance(self.holidays, (str, bytes)):
            raise ValueError("holidays must be datetime.date values")
        holidays = frozenset(self.holidays)
        if any(not isinstance(d, _dt.date) or isinstance(d, _dt.datetime)
               for d in holidays):
            raise ValueError("holidays must be datetime.date values")
        object.__setattr__(self, "holidays", holidays)

    def is_peak(self, timestamp) -> bool:
        ts = pd.Timestamp(timestamp)
        if pd.isna(ts):
            raise ValueError(
                "timestamp must be a real local time, not NaT; a "
                "missing timestamp has no peak status to price")
        if ts.weekday() not in self.peak_weekdays:
            return False
        if ts.date() in self.holidays:
            return False
        return self.peak_start_hour <= ts.hour < self.peak_end_hour

    def marginal_price(self, timestamp) -> float:
        if self.is_peak(timestamp):
            return self.peak_delivery_per_kwh + self.peak_supply_per_kwh
        return self.offpeak_delivery_per_kwh + self.offpeak_supply_per_kwh

    def energy_charge(self, kwh: float, timestamp) -> float:
        return _nonnegative("kwh", kwh) * self.marginal_price(timestamp)

    def fixed_charge(self, days: int) -> float:
        return _charge_days(days) * self.daily_service_charge


class Rate194Tariff:
    """Adapter exposing PSEG Rate 194 through the uniform interface."""

    def __init__(self, supply_rate=None, holidays=None):
        from .rates import DEFAULT_SUPPLY_RATE, Rate194
        self._rate = Rate194(
            supply_rate=DEFAULT_SUPPLY_RATE if supply_rate is None else supply_rate,
            holidays=holidays)
        self.name = self._rate.name

    def _checked(self, timestamp):
        ts = pd.Timestamp(timestamp)
        if pd.isna(ts):
            raise ValueError(
                "timestamp must be a real local time, not NaT; a "
                "missing timestamp has no peak status to price")
        return ts.to_pydatetime()

    def is_peak(self, timestamp) -> bool:
        from .rates import is_peak_hour
        return is_peak_hour(self._checked(timestamp),
                            self._rate.holidays)

    def marginal_price(self, timestamp) -> float:
        return self._rate.marginal_price(self._checked(timestamp))

    def energy_charge(self, kwh: float, timestamp) -> float:
        return self._rate.energy_charge(
            _nonnegative("kwh", kwh), self._checked(timestamp))

    def fixed_charge(self, days: int) -> float:
        return self._rate.fixed_charge(_charge_days(days))


def rate194_tariff(supply_rate=None, holidays=None) -> Rate194Tariff:
    """The existing PSEG Rate 194 as a uniform-interface tariff."""
    return Rate194Tariff(supply_rate=supply_rate, holidays=holidays)


def _config_number(spec, field_name):
    value = spec[field_name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SchemaError(f"tariff field {field_name} must be a number")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise SchemaError(
            f"tariff field {field_name} must be finite and nonnegative")
    return value


def _config_int(spec, field_name, lo, hi):
    value = spec[field_name]
    if isinstance(value, bool) or not isinstance(value, int) \
            or not lo <= value <= hi:
        raise SchemaError(
            f"tariff field {field_name} must be an integer in {lo}..{hi}")
    return value


def tariff_from_spec(spec: dict):
    """Build a tariff from a validated tariff-config dict.

    Kinds: ``flat`` and ``tou`` take declared rate fields (tou also
    accepts ``peak_start_hour``, ``peak_end_hour``, ``peak_weekdays``
    as distinct integers Mon=0..Sun=6, and ``holidays`` as ISO dates
    excluded from peak). ``pseg-194`` is the built-in PSEG Rate 194,
    with optional ``supply_rate``; it is the exact default the measured
    household path already uses. An optional ``schema`` field, when
    present, must equal ``TARIFF_CONFIG_SCHEMA``.

    Validation is strict and fails loudly: unknown or missing fields,
    booleans or strings where numbers belong, negative or non-finite
    rates, an empty name, an inverted peak window, duplicate or
    out-of-range weekdays, and unparseable holidays all raise
    SchemaError. Nothing is coerced silently, so a typo in a rate
    sheet cannot quietly price a household at the wrong rate.
    """
    if not isinstance(spec, dict):
        raise SchemaError("tariff config must be a JSON object")
    if "schema" in spec and spec["schema"] != TARIFF_CONFIG_SCHEMA:
        raise SchemaError(
            f"tariff config schema must be {TARIFF_CONFIG_SCHEMA!r}")
    kind = spec.get("kind")
    fields_by_kind = {
        "flat": ({"name", "delivery_per_kwh", "supply_per_kwh",
                  "daily_service_charge"}, set()),
        "tou": ({"name", "peak_delivery_per_kwh",
                 "offpeak_delivery_per_kwh", "peak_supply_per_kwh",
                 "offpeak_supply_per_kwh", "daily_service_charge"},
                {"peak_start_hour", "peak_end_hour", "peak_weekdays",
                 "holidays"}),
        "pseg-194": (set(), {"name", "supply_rate"}),
    }
    if kind not in fields_by_kind:
        raise SchemaError(f"unknown tariff kind {kind!r}")
    required, optional = fields_by_kind[kind]
    present = set(spec) - {"kind", "schema"}
    missing = sorted(required - present)
    if missing:
        raise SchemaError(f"tariff config is missing field(s) {missing}")
    unknown = sorted(present - required - optional)
    if unknown:
        raise SchemaError(f"tariff config has unknown field(s) {unknown}")
    if "name" in present:
        name = spec["name"]
        if not isinstance(name, str) or not name.strip():
            raise SchemaError("tariff name must be a nonempty string")
    if kind == "pseg-194":
        supply = (_config_number(spec, "supply_rate")
                  if "supply_rate" in present else None)
        tariff = rate194_tariff(supply_rate=supply)
        if "name" in present:
            tariff.name = spec["name"].strip()
        return tariff
    kwargs = {"name": spec["name"].strip()}
    for field_name in sorted(required - {"name"}):
        kwargs[field_name] = _config_number(spec, field_name)
    if kind == "flat":
        return FlatTariff(**kwargs)
    if "peak_start_hour" in present:
        kwargs["peak_start_hour"] = _config_int(
            spec, "peak_start_hour", 0, 23)
    if "peak_end_hour" in present:
        kwargs["peak_end_hour"] = _config_int(spec, "peak_end_hour", 1, 24)
    if "peak_weekdays" in present:
        days = spec["peak_weekdays"]
        if not isinstance(days, list) or not days:
            raise SchemaError(
                "peak_weekdays must be a nonempty list of integers 0..6")
        checked = []
        for day in days:
            if isinstance(day, bool) or not isinstance(day, int) \
                    or not 0 <= day <= 6:
                raise SchemaError(
                    "peak_weekdays must be integers in 0..6 (Mon=0)")
            checked.append(day)
        if len(set(checked)) != len(checked):
            raise SchemaError("peak_weekdays must not repeat a day")
        kwargs["peak_weekdays"] = tuple(checked)
    if "holidays" in present:
        raw = spec["holidays"]
        if not isinstance(raw, list):
            raise SchemaError("holidays must be a list of ISO dates")
        holidays = set()
        for item in raw:
            if not isinstance(item, str):
                raise SchemaError("holidays must be ISO date strings")
            try:
                holidays.add(_dt.date.fromisoformat(item))
            except ValueError as exc:
                raise SchemaError(
                    f"holiday {item!r} is not an ISO date") from exc
        if len(holidays) != len(raw):
            raise SchemaError("holidays must not repeat a date")
        kwargs["holidays"] = frozenset(holidays)
    try:
        return TimeOfUseTariff(**kwargs)
    except ValueError as exc:
        raise SchemaError(f"invalid tariff config: {exc}") from exc


def load_tariff_config(path):
    """Load and validate a bring-your-own tariff config JSON file.

    The file holds one tariff-config object as documented in
    ``tariff_from_spec``. A missing file, invalid JSON, a non-object
    document, or any schema violation raises SchemaError naming the
    file, so the CLI reports one clear line instead of a traceback.
    """
    config_path = Path(path)
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SchemaError(
            f"cannot read tariff config {config_path}: {exc}") from exc
    try:
        spec = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SchemaError(
            f"tariff config {config_path} is not valid JSON: {exc}"
        ) from exc
    try:
        return tariff_from_spec(spec)
    except SchemaError as exc:
        raise SchemaError(f"tariff config {config_path}: {exc}") from exc


def _validate_bills_frame(frame) -> None:
    """Validate an in-memory bill frame to the load_household_bills schema."""
    if not isinstance(frame, pd.DataFrame) \
            or set(frame.columns) != _BILL_COLUMNS or frame.empty:
        raise SchemaError(
            "bills must be a nonempty frame with columns "
            f"{sorted(_BILL_COLUMNS)}")
    for col in ("period_start", "period_end"):
        values = frame[col]
        if not pd.api.types.is_datetime64_any_dtype(values) \
                or values.isna().any() \
                or (values != values.dt.normalize()).any():
            raise SchemaError(
                f"bill {col} must be calendar dates at midnight")
    ordered = frame.sort_values("period_start")
    for row in ordered.itertuples():
        if not row.period_end > row.period_start:
            raise SchemaError("bill period_end must be after period_start")
        for col in ("kwh", "bill_usd"):
            value = getattr(row, col)
            if pd.notna(value) and (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float, np.integer,
                                              np.floating))
                    or not math.isfinite(float(value))
                    or float(value) < 0):
                raise SchemaError(
                    f"bill {col} must be finite and nonnegative")
    rows = list(ordered.itertuples())
    for prev, cur in zip(rows, rows[1:]):
        if cur.period_start < prev.period_end:
            raise SchemaError("bill periods overlap")


@dataclass
class HouseholdDataset:
    """One household's private files, loaded and validated.

    `household_id` is an anonymous label (lowercase slug) chosen by the
    household; it is the only identifier the report carries.
    """

    household_id: str
    intervals: pd.DataFrame
    tariff: object
    bills: pd.DataFrame = None

    def __post_init__(self):
        if not _ID_RE.match(self.household_id or ""):
            raise SchemaError(
                "household_id must be an anonymous lowercase slug "
                "(letters, digits, '-' or '_'), not a name or address")
        if not isinstance(self.intervals, pd.DataFrame) \
                or list(self.intervals.columns) != ["kwh"] \
                or not isinstance(self.intervals.index, pd.DatetimeIndex) \
                or self.intervals.empty:
            raise SchemaError(
                "intervals must be a validated interval frame with "
                "exactly one kwh column")
        if self.intervals.index.tz is not None:
            raise SchemaError(
                "interval timestamps must be local wall time with "
                "no UTC offset")
        dtype = self.intervals["kwh"].dtype
        if dtype == bool or not pd.api.types.is_numeric_dtype(dtype):
            raise SchemaError(
                f"interval kwh must be numeric, got dtype {dtype}; "
                "strings and booleans are not coerced")
        _validate_series(self.intervals)
        for method in ("marginal_price", "fixed_charge"):
            if not callable(getattr(self.tariff, method, None)):
                raise SchemaError(
                    f"tariff must provide {method}(); see the tariff "
                    "interface in this module")
        if self.bills is not None:
            _validate_bills_frame(self.bills)


def _price_series(intervals: pd.DataFrame, tariff) -> pd.Series:
    prices = []
    for ts in intervals.index:
        price = tariff.marginal_price(ts)
        if isinstance(price, bool) or not isinstance(
                price, (int, float, np.integer, np.floating)) \
                or not math.isfinite(float(price)) or float(price) < 0:
            raise SchemaError(
                f"tariff marginal price at {ts} must be finite and "
                f"nonnegative, got {price!r}")
        prices.append(float(price))
    return pd.Series(prices, index=intervals.index, dtype=float)


def _cadence(intervals: pd.DataFrame):
    """Modal spacing between consecutive intervals, or None."""
    if len(intervals) < 2:
        return None
    diffs = intervals.index.to_series().diff().dropna()
    return diffs.mode().iloc[0]


def interval_coverage(intervals: pd.DataFrame, start=None, end=None) -> dict:
    """How completely intervals cover a window, on their own cadence.

    The window is [start, end); with no window it is the observed
    span [first, last + cadence). Cadence is the modal spacing of
    the whole frame, so a billing period is judged against the
    meter's own rhythm rather than an assumed one. `complete` is
    True only when every expected slot is present exactly on the
    cadence grid; it is False when slots are missing or off-grid,
    and None when completeness cannot be determined (fewer than
    two intervals, or a window the cadence does not divide).
    Nothing is interpolated: a gap is reported, never filled.
    """
    cadence = _cadence(intervals)
    if start is None:
        start = intervals.index.min()
    start = pd.Timestamp(start)
    if end is None:
        if cadence is None:
            end = start
        else:
            end = intervals.index.max() + cadence
    end = pd.Timestamp(end)
    seg = intervals[(intervals.index >= start) & (intervals.index < end)]
    present = int(len(seg))
    cadence_minutes = None
    expected = None
    complete = None
    gap_count = 0
    irregular = False
    if cadence is not None:
        cadence_minutes = cadence.total_seconds() / 60.0
        cadence_minutes = (int(cadence_minutes)
                           if cadence_minutes == int(cadence_minutes)
                           else cadence_minutes)
        span = end - start
        if span > pd.Timedelta(0) and span % cadence == pd.Timedelta(0):
            expected = int(span / cadence)
        if present >= 2:
            diffs = seg.index.to_series().diff().dropna()
            gap_count = int((diffs > cadence).sum())
            irregular = bool((diffs % cadence != pd.Timedelta(0)).any()
                             or (diffs < cadence).any())
        if expected is not None:
            complete = bool(
                present == expected and not irregular
                and gap_count == 0
                and (present == 0 or seg.index.min() == start))
    return {
        "window_start": str(start), "window_end": str(end),
        "cadence_minutes": cadence_minutes,
        "expected_intervals": expected,
        "present_intervals": present,
        "missing_intervals": (None if expected is None
                              else max(expected - present, 0)),
        "coverage_pct": (None if not expected
                         else round(100.0 * present / expected, 2)),
        "gap_count": gap_count,
        "irregular_spacing": irregular,
        "complete": complete,
    }


def summarize_household(dataset: HouseholdDataset) -> dict:
    """Deterministic within-home summary of one household's files."""
    iv = dataset.intervals
    tariff = dataset.tariff
    first, last = iv.index.min(), iv.index.max()
    days = (last.date() - first.date()).days + 1
    total = float(iv["kwh"].sum())
    prices = _price_series(iv, tariff)
    energy = float((iv["kwh"] * prices).sum())
    fixed = float(tariff.fixed_charge(days))

    diffs = iv.index.to_series().diff().dropna()
    cadence = None
    if len(diffs):
        cadence = float(diffs.mode().iloc[0].total_seconds() / 60.0)
        cadence = int(cadence) if cadence == int(cadence) else cadence

    peak = None
    is_peak = getattr(tariff, "is_peak", None)
    if callable(is_peak):
        flags = []
        for ts in iv.index:
            flag = is_peak(ts)
            if not isinstance(flag, (bool, np.bool_)):
                raise SchemaError(
                    f"tariff is_peak({ts}) must return a boolean, "
                    f"got {flag!r}")
            flags.append(bool(flag))
        mask = np.array(flags)
        peak_kwh = float(iv["kwh"].to_numpy()[mask].sum())
        peak = {"peak_kwh": round(peak_kwh, 4),
                "peak_kwh_pct": round(100 * peak_kwh / total, 2) if total else 0.0}

    reconciliation = None
    if dataset.bills is not None:
        reconciliation = []
        for row in dataset.bills.itertuples():
            a, b = row.period_start, row.period_end
            seg = iv[(iv.index >= a) & (iv.index < b)]
            interval_kwh = float(seg["kwh"].sum())
            coverage = interval_coverage(iv, a, b)
            entry = {
                "period_start": str(a.date()), "period_end": str(b.date()),
                "interval_kwh": round(interval_kwh, 4),
                "billed_kwh": None if pd.isna(row.kwh) else float(row.kwh),
                "difference_pct": None,
                "reconstructed_usd": None,
                "billed_usd": None if pd.isna(row.bill_usd) else float(row.bill_usd),
                "reconstruction_difference_usd": None,
                "coverage_complete": coverage["complete"],
                "coverage_pct": coverage["coverage_pct"],
                "missing_intervals": coverage["missing_intervals"],
            }
            # A period the intervals do not fully cover cannot be
            # reconciled: pricing the slots that happen to be
            # present (or only the fixed charge, when none are)
            # and calling the gap a reconstruction error blames
            # the tariff for missing data. The entry keeps its
            # coverage accounting and leaves the comparison null.
            if coverage["complete"] is True:
                if pd.notna(row.kwh) and row.kwh:
                    entry["difference_pct"] = float(
                        100 * (interval_kwh / float(row.kwh) - 1))
            if coverage["complete"] is True and pd.notna(row.bill_usd):
                seg_prices = _price_series(seg, tariff) if len(seg) else prices.iloc[0:0]
                reconstructed = float((seg["kwh"] * seg_prices).sum()) \
                    + float(tariff.fixed_charge((b - a).days))
                entry["reconstructed_usd"] = reconstructed
                entry["reconstruction_difference_usd"] = float(
                    reconstructed - float(row.bill_usd))
            reconciliation.append(entry)

    return {
        "household_id": dataset.household_id,
        "tariff": str(getattr(tariff, "name", type(tariff).__name__)),
        "first": str(first), "last": str(last), "days": int(days),
        "intervals": int(len(iv)), "cadence_minutes": cadence,
        "coverage": interval_coverage(iv),
        "total_kwh": round(total, 4),
        "mean_daily_kwh": round(total / days, 4),
        "peak": peak,
        "bill_estimate": {
            "energy_usd": round(energy, 2), "fixed_usd": round(fixed, 2),
            "total_usd": round(energy + fixed, 2),
        },
        "bill_reconciliation": reconciliation,
    }


def build_household_report(datasets) -> dict:
    """Within-home and cross-home results, reported separately.

    `within_home` maps each household id to its own summary.
    `cross_home` carries only labeled aggregates over those summaries;
    intervals are never pooled across homes.
    """
    datasets = list(datasets)
    if not datasets:
        raise SchemaError("at least one household is required")
    ids = [d.household_id for d in datasets]
    if len(set(ids)) != len(ids):
        raise SchemaError("household ids must be unique")
    within = {d.household_id: summarize_household(d)
              for d in sorted(datasets, key=lambda d: d.household_id)}
    daily = sorted(s["mean_daily_kwh"] for s in within.values())
    n = len(daily)
    median = daily[n // 2] if n % 2 else (daily[n // 2 - 1] + daily[n // 2]) / 2
    cross = {
        "household_count": len(within),
        "household_ids": sorted(within),
        "total_kwh_by_home": {h: within[h]["total_kwh"] for h in sorted(within)},
        "mean_daily_kwh": {"min": daily[0], "median": float(median),
                           "max": daily[-1]},
        "note": ("Aggregates are computed over the per-home summaries "
                 "above. Homes are never pooled into one series, and "
                 "these figures describe only the homes listed."),
    }
    return {
        "schema": REPORT_SCHEMA,
        "scope": ("Each home is summarized on its own files and its own "
                  "tariff. Cross-home figures are labeled aggregates "
                  "over the per-home summaries, reported separately "
                  "from the within-home results."),
        "within_home": within,
        "cross_home": cross,
    }


def _canonicalize(value):
    if isinstance(value, dict):
        return {str(k): _canonicalize(value[k]) for k in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_canonicalize(v) for v in value]
    if isinstance(value, (bool, str)) or value is None:
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not np.isfinite(number):
            raise ValueError("non-finite value cannot enter a household report")
        number = float(f"{number:.9g}")
        return 0.0 if number == 0 else number
    raise TypeError(f"unserializable value in report: {type(value)!r}")


def report_bytes(report: dict) -> bytes:
    """Canonical JSON bytes for a household report.

    Sorted keys and 9-significant-digit float rendering, the same
    convention as `decision_analysis.canonical_json_bytes`, so repeated
    runs over the same inputs produce identical bytes.
    """
    return json.dumps(_canonicalize(report), sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")
