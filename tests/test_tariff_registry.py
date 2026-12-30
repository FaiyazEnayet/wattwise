"""Unit tests for the Open Tariff Registry schemas and validator."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from wattwise.cli import main as cli_main
from wattwise.tariff_registry import (
    TariffRegistryError,
    expand_hours,
    load_tariff_json,
    main as registry_main,
    validate_open_tariff,
    validate_tariff_file,
    validate_tariff_schedule,
)

ROOT = Path(__file__).resolve().parents[1]
PSEG_SCHEDULE = ROOT / "src" / "wattwise" / "tariff_schedule.json"
REGISTRY_DIR = ROOT / "examples" / "registry"
REFERENCE_TARIFFS = sorted(REGISTRY_DIR.glob("*.json"))


def _load_pseg() -> dict:
    return copy.deepcopy(load_tariff_json(PSEG_SCHEDULE))


def _load_ref(name: str) -> dict:
    return copy.deepcopy(load_tariff_json(REGISTRY_DIR / name))


def test_existing_pseg_schedule_is_valid():
    result = validate_tariff_file(PSEG_SCHEDULE, kind="auto")
    assert result["valid"] is True
    assert result["kind"] == "schedule"
    assert result["id"] == "tariff_schedule/2026.1"


def test_all_three_reference_tariffs_are_valid():
    assert len(REFERENCE_TARIFFS) == 3
    seen_statuses = set()
    has_tiers = False
    has_demand = False
    for path in REFERENCE_TARIFFS:
        result = validate_tariff_file(path, kind="auto")
        assert result["valid"] is True
        assert result["kind"] == "registry"
        payload = load_tariff_json(path)
        assert payload["provenance"]["measured_bills_included"] is False
        seen_statuses.add(payload["provenance"]["status"])
        if payload.get("energy_tiers"):
            has_tiers = True
        if payload.get("demand_riders"):
            has_demand = True
    assert "published_rate_reference" in seen_statuses
    assert "synthetic_reference" in seen_statuses
    assert has_tiers is True
    assert has_demand is True


def test_expand_hours_supports_midnight_wrap():
    assert expand_hours(22, 6) == {22, 23, 0, 1, 2, 3, 4, 5}
    assert expand_hours(15, 19) == {15, 16, 17, 18}
    assert expand_hours(0, 24) == set(range(24))
    with pytest.raises(ValueError):
        expand_hours(12, 12)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.update({"unexpected": True}),
        lambda d: d.pop("notes"),
        lambda d: d["plans"]["180"].update({"delivery": -0.01}),
        lambda d: d.update({"effective_to": "2025-12-31"}),
        lambda d: d["night_hours"].update({"start": 18, "end": 6}),
        lambda d: d["peak_hours"].update({"start": 15, "end": 15}),
    ],
)
def test_pseg_schedule_rejects_invalid_mutations(mutator):
    doc = _load_pseg()
    mutator(doc)
    with pytest.raises(TariffRegistryError):
        validate_tariff_schedule(doc)


def test_rejects_non_finite_json(tmp_path):
    bad = tmp_path / "nan_tariff.json"
    bad.write_text('{"rate": NaN}', encoding="utf-8")
    with pytest.raises(TariffRegistryError, match="non-finite"):
        load_tariff_json(bad)


@pytest.mark.parametrize(
    "mutator,match",
    [
        (lambda d: d.update({"schema": "open-tariff-registry/99"}), "schema"),
        (lambda d: d.update({"extra_field": 1}), "schema"),
        (lambda d: d.pop("provenance"), "provenance"),
        (lambda d: d["provenance"].update({"measured_bills_included": True}), "provenance"),
        (lambda d: d.update({"timezone": "Not/A_Zone"}), "timezone"),
        (lambda d: d.update({"effective_to": "2025-01-01"}), "precedes"),
        (lambda d: d["seasons"][0]["months"].remove(6), "uncovered"),
        (lambda d: d["seasons"][1]["months"].append(6), "both"),
        (
            lambda d: d["tou_windows"].append(
                {
                    "window_id": "bad_overlap",
                    "season_id": "summer",
                    "period": "super_peak",
                    "weekdays": [0],
                    "start_hour": 14,
                    "end_hour": 18,
                    "exclude_federal_holidays": False,
                    "rate_usd_per_kwh": 0.45,
                }
            ),
            "overlap",
        ),
        (lambda d: d["tou_windows"][0].update({"season_id": "spring"}), "unknown season_id"),
        (lambda d: d["tou_windows"][0].update({"start_hour": 8, "end_hour": 8}), "non-empty"),
    ],
)
def test_open_tariff_rejects_invalid_structure_and_windows(mutator, match):
    doc = _load_ref("coned-nyc-el1-tou.json")
    mutator(doc)
    with pytest.raises(TariffRegistryError, match=match):
        validate_open_tariff(doc)


def test_open_tariff_rejects_wraparound_window_overlap():
    doc = _load_ref("pge-ca-etou-c.json")
    # summer_off_peak wraps 21 -> 16; shifting start to 20 overlaps summer_peak (16..21) at hour 20
    doc["tou_windows"][1]["start_hour"] = 20
    with pytest.raises(TariffRegistryError, match="overlap"):
        validate_open_tariff(doc)


@pytest.mark.parametrize(
    "mutator,match",
    [
        (lambda d: d["energy_tiers"][1].update({"up_to_kwh": 250.0}), "must exceed"),
        (lambda d: d["energy_tiers"][0].update({"up_to_kwh": None}), "after unbounded"),
        (lambda d: d["energy_tiers"][0].update({"season_id": "autumn"}), "unknown season_id"),
    ],
)
def test_open_tariff_rejects_invalid_energy_tiers(mutator, match):
    doc = _load_ref("pge-ca-etou-c.json")
    mutator(doc)
    with pytest.raises(TariffRegistryError, match=match):
        validate_open_tariff(doc)


@pytest.mark.parametrize(
    "mutator,match",
    [
        (lambda d: d["demand_riders"][0].update({"ratchet_pct": 120.0}), "schema"),
        (lambda d: d["demand_riders"][0].update({"usd_per_kw": -1.0}), "schema"),
        (lambda d: d["demand_riders"][0].update({"measurement_minutes": 10}), "schema"),
        (lambda d: d["demand_riders"][0].pop("end_hour"), "specified together"),
        (lambda d: d["demand_riders"][0].update({"season_id": "monsoon"}), "unknown season_id"),
    ],
)
def test_open_tariff_rejects_invalid_demand_riders(mutator, match):
    doc = _load_ref("aps-az-tou-demand.json")
    mutator(doc)
    with pytest.raises(TariffRegistryError, match=match):
        validate_open_tariff(doc)


def test_cli_entrypoints_validate_and_fail_closed(capsys, tmp_path):
    rc = registry_main([str(PSEG_SCHEDULE), *(str(p) for p in REFERENCE_TARIFFS), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == 4
    assert all(row["valid"] for row in payload)

    rc_cli = cli_main(["validate-tariff", str(PSEG_SCHEDULE)])
    assert rc_cli == 0
    assert "OK" in capsys.readouterr().out

    bad = tmp_path / "invalid.json"
    bad.write_text('{"schema": "open-tariff-registry/1"}', encoding="utf-8")
    rc_bad = cli_main(["validate-tariff", str(bad)])
    assert rc_bad == 1
    assert "FAIL" in capsys.readouterr().err
