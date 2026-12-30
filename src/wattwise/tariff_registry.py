"""Strict validator and CLI entrypoint for WattWise tariff schemas.

Validates both the legacy versioned PSEG schedule
(``src/wattwise/tariff_schedule.json``) and generalized Open Tariff
Registry entries (``open-tariff-registry/1``) against their Draft
2020-12 JSON Schemas plus fail-closed semantic invariants:

- Valid ISO effective dates with ``effective_to >= effective_from``
- Valid IANA timezone identifiers (for registry entries)
- Complete, non-overlapping seasonal month coverage (months 1..12)
- Non-overlapping TOU windows per ``(season, weekday, hour)``,
  supporting midnight wrap-around windows such as ``21 -> 16``
- Strictly increasing energy tier thresholds with at most one
  trailing unbounded (``null``) tier per season
- Validated demand riders with finite rates and complete hour pairs
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from jsonschema import Draft202012Validator

__all__ = [
    "REGISTRY_SCHEMA_ID",
    "SCHEDULE_SCHEMA_PATH",
    "OPEN_TARIFF_SCHEMA_PATH",
    "TariffRegistryError",
    "load_schema",
    "load_tariff_json",
    "expand_hours",
    "validate_tariff_schedule",
    "validate_open_tariff",
    "validate_tariff_payload",
    "validate_tariff_file",
    "main",
]

REGISTRY_SCHEMA_ID = "open-tariff-registry/1"
_PKG_DIR = Path(__file__).resolve().parent
SCHEDULE_SCHEMA_PATH = _PKG_DIR / "tariff_schedule.schema.json"
OPEN_TARIFF_SCHEMA_PATH = _PKG_DIR / "open_tariff.schema.json"


class TariffRegistryError(ValueError):
    """Raised when a tariff document fails schema or semantic checks."""

    def __init__(self, errors: list[str]):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


def _reject_non_finite(token: str) -> None:
    raise ValueError(f"non-finite JSON constant not allowed: {token}")


def load_schema(path: Path) -> dict[str, Any]:
    """Load a Draft 2020-12 JSON Schema file."""
    return json.loads(path.read_text(encoding="utf-8"))


def load_tariff_json(path: str | Path) -> dict[str, Any]:
    """Read a JSON tariff document, rejecting NaN/Infinity tokens."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(text, parse_constant=_reject_non_finite)
    except (json.JSONDecodeError, ValueError) as exc:
        raise TariffRegistryError([f"invalid JSON: {exc}"]) from exc
    if not isinstance(data, dict):
        raise TariffRegistryError(["tariff document must be a JSON object"])
    return data


def _parse_iso_date(value: str, field: str, errors: list[str]) -> dt.date | None:
    try:
        return dt.date.fromisoformat(value)
    except ValueError:
        errors.append(f"{field}: invalid ISO date {value!r}")
        return None


def _check_effective_dates(payload: dict[str, Any], errors: list[str]) -> None:
    start_raw = payload.get("effective_from")
    end_raw = payload.get("effective_to")
    start_dt = _parse_iso_date(start_raw, "effective_from", errors) if isinstance(start_raw, str) else None
    if isinstance(end_raw, str):
        end_dt = _parse_iso_date(end_raw, "effective_to", errors)
        if start_dt is not None and end_dt is not None and end_dt < start_dt:
            errors.append(
                f"effective_to ({end_raw}) precedes effective_from ({start_raw})"
            )


def expand_hours(start_hour: int, end_hour: int) -> set[int]:
    """Expand a half-open hour window ``[start, end)`` on a 24-hour clock.

    Supports midnight wrap-around when ``start_hour > end_hour`` (for
    example ``22 -> 6`` yields ``{22, 23, 0, 1, 2, 3, 4, 5}``).
    """
    if start_hour == end_hour:
        raise ValueError(f"hour window must be non-empty ({start_hour} -> {end_hour})")
    if start_hour < end_hour:
        return set(range(start_hour, min(end_hour, 24)))
    return set(range(start_hour, 24)) | set(range(0, end_hour))


def _schema_errors(payload: dict[str, Any], schema_path: Path) -> list[str]:
    schema = load_schema(schema_path)
    validator = Draft202012Validator(schema)
    found = sorted(validator.iter_errors(payload), key=lambda err: list(err.absolute_path))
    messages: list[str] = []
    for err in found:
        loc = ".".join(str(part) for part in err.absolute_path) or "<root>"
        messages.append(f"schema[{loc}]: {err.message}")
    return messages


def validate_tariff_schedule(payload: dict[str, Any]) -> None:
    """Validate a legacy versioned ``tariff_schedule.json`` payload."""
    errors = _schema_errors(payload, SCHEDULE_SCHEMA_PATH)
    if errors:
        raise TariffRegistryError(errors)

    _check_effective_dates(payload, errors)

    peak = payload["peak_hours"]
    night = payload["night_hours"]
    try:
        peak_set = expand_hours(peak["start"], peak["end"])
    except ValueError as exc:
        errors.append(f"peak_hours: {exc}")
        peak_set = set()
    try:
        night_set = expand_hours(night["start"], night["end"])
    except ValueError as exc:
        errors.append(f"night_hours: {exc}")
        night_set = set()

    overlap = sorted(peak_set & night_set)
    if overlap:
        errors.append(f"peak_hours and night_hours overlap on hour(s) {overlap}")

    if errors:
        raise TariffRegistryError(errors)


def _check_seasons(seasons: list[dict[str, Any]], errors: list[str]) -> set[str]:
    season_ids: set[str] = set()
    month_owner: dict[int, str] = {}
    for season in seasons:
        sid = season["season_id"]
        if sid in season_ids:
            errors.append(f"seasons: duplicate season_id {sid!r}")
        season_ids.add(sid)
        for month in season["months"]:
            if month in month_owner:
                errors.append(
                    f"seasons: month {month} assigned to both {month_owner[month]!r} and {sid!r}"
                )
            month_owner[month] = sid

    missing = sorted(set(range(1, 13)) - set(month_owner))
    if missing:
        errors.append(f"seasons: uncovered month(s) {missing}; months 1..12 must be covered")
    return season_ids


def _check_tou_windows(
    windows: list[dict[str, Any]], season_ids: set[str], errors: list[str]
) -> None:
    window_ids: set[str] = set()
    occupied: dict[tuple[str, int, int], str] = {}
    for win in windows:
        wid = win["window_id"]
        sid = win["season_id"]
        if wid in window_ids:
            errors.append(f"tou_windows: duplicate window_id {wid!r}")
        window_ids.add(wid)
        if sid not in season_ids:
            errors.append(f"tou_windows[{wid}]: unknown season_id {sid!r}")
            continue
        try:
            hours = expand_hours(win["start_hour"], win["end_hour"])
        except ValueError as exc:
            errors.append(f"tou_windows[{wid}]: {exc}")
            continue
        for day in win["weekdays"]:
            for hour in sorted(hours):
                key = (sid, day, hour)
                if key in occupied:
                    errors.append(
                        f"tou_windows: overlap on season={sid!r} weekday={day} hour={hour} "
                        f"between {occupied[key]!r} and {wid!r}"
                    )
                    break
                occupied[key] = wid


def _check_energy_tiers(
    tiers: list[dict[str, Any]], season_ids: set[str], errors: list[str]
) -> None:
    tier_ids: set[str] = set()
    by_season: dict[str, list[dict[str, Any]]] = {}
    for tier in tiers:
        tid = tier["tier_id"]
        sid = tier["season_id"]
        if tid in tier_ids:
            errors.append(f"energy_tiers: duplicate tier_id {tid!r}")
        tier_ids.add(tid)
        if sid not in season_ids:
            errors.append(f"energy_tiers[{tid}]: unknown season_id {sid!r}")
            continue
        by_season.setdefault(sid, []).append(tier)

    for sid, items in by_season.items():
        prev_bound: float | None = None
        saw_unbounded = False
        for tier in items:
            tid = tier["tier_id"]
            bound = tier["up_to_kwh"]
            if saw_unbounded:
                errors.append(
                    f"energy_tiers[{tid}]: tier declared after unbounded tier in season {sid!r}"
                )
            if bound is None:
                saw_unbounded = True
            else:
                if prev_bound is not None and bound <= prev_bound:
                    errors.append(
                        f"energy_tiers[{tid}]: up_to_kwh {bound} must exceed previous {prev_bound}"
                    )
                prev_bound = bound


def _check_demand_riders(
    riders: list[dict[str, Any]], season_ids: set[str], errors: list[str]
) -> None:
    rider_ids: set[str] = set()
    for rider in riders:
        rid = rider["rider_id"]
        sid = rider["season_id"]
        if rid in rider_ids:
            errors.append(f"demand_riders: duplicate rider_id {rid!r}")
        rider_ids.add(rid)
        if sid not in season_ids:
            errors.append(f"demand_riders[{rid}]: unknown season_id {sid!r}")
        has_start = "start_hour" in rider
        has_end = "end_hour" in rider
        if has_start != has_end:
            errors.append(f"demand_riders[{rid}]: start_hour and end_hour must be specified together")
        elif has_start and has_end:
            try:
                expand_hours(rider["start_hour"], rider["end_hour"])
            except ValueError as exc:
                errors.append(f"demand_riders[{rid}]: {exc}")


def validate_open_tariff(payload: dict[str, Any]) -> None:
    """Validate an ``open-tariff-registry/1`` tariff payload."""
    errors = _schema_errors(payload, OPEN_TARIFF_SCHEMA_PATH)
    if errors:
        raise TariffRegistryError(errors)

    _check_effective_dates(payload, errors)

    tz_name = payload["timezone"]
    try:
        ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        errors.append(f"timezone: unknown IANA timezone {tz_name!r}")

    prov_date = payload["provenance"].get("retrieved_date")
    if isinstance(prov_date, str):
        _parse_iso_date(prov_date, "provenance.retrieved_date", errors)

    season_ids = _check_seasons(payload["seasons"], errors)
    _check_tou_windows(payload["tou_windows"], season_ids, errors)
    _check_energy_tiers(payload.get("energy_tiers", []), season_ids, errors)
    _check_demand_riders(payload.get("demand_riders", []), season_ids, errors)

    if errors:
        raise TariffRegistryError(errors)


def validate_tariff_payload(payload: dict[str, Any], kind: str = "auto") -> str:
    """Validate a tariff payload and return the matched format kind."""
    if kind == "auto":
        kind = "registry" if payload.get("schema") == REGISTRY_SCHEMA_ID else "schedule"
    if kind == "registry":
        validate_open_tariff(payload)
        return "registry"
    if kind == "schedule":
        validate_tariff_schedule(payload)
        return "schedule"
    raise TariffRegistryError([f"unknown validation kind {kind!r}; use auto, schedule, or registry"])


def validate_tariff_file(path: str | Path, kind: str = "auto") -> dict[str, Any]:
    """Validate a tariff JSON file and return a structured summary dict."""
    file_path = Path(path)
    payload = load_tariff_json(file_path)
    matched = validate_tariff_payload(payload, kind=kind)
    identifier = (
        payload["tariff_id"] if matched == "registry" else f"tariff_schedule/{payload['version']}"
    )
    return {
        "path": str(file_path),
        "kind": matched,
        "id": identifier,
        "valid": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="wattwise-tariff-registry",
        description="Validate WattWise tariff_schedule.json and Open Tariff Registry files.",
    )
    parser.add_argument("paths", nargs="+", help="One or more tariff JSON files to validate")
    parser.add_argument(
        "--kind",
        default="auto",
        choices=["auto", "schedule", "registry"],
        help="Schema format to validate against (default: auto)",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    results: list[dict[str, Any]] = []
    failed = False
    for raw_path in args.paths:
        try:
            results.append(validate_tariff_file(raw_path, kind=args.kind))
        except (TariffRegistryError, OSError) as exc:
            failed = True
            err_list = exc.errors if isinstance(exc, TariffRegistryError) else [str(exc)]
            results.append({"path": raw_path, "valid": False, "errors": err_list})

    if args.json:
        print(json.dumps(results, indent=2, sort_keys=True))
    else:
        for item in results:
            if item["valid"]:
                print(f"OK   {item['path']} ({item['kind']}: {item['id']})")
            else:
                print(f"FAIL {item['path']}: {'; '.join(item['errors'])}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
