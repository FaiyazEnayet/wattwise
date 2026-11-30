"""P10: pure tariff kernel and cross-language contract tests.

The versioned 2026.1 tariff rule schema in
``src/wattwise/tariff_schedule.json`` is the single source for the
delivery and supply coefficients. The Python replay, the browser
pricing in ``dashboard_ui/decisions.js`` and the tariff sweep all
derive from it, and the pinned golden vectors in
``tests/fixtures/tariff_golden.json`` were computed from the same
table with Decimal arithmetic, independently of both implementations.

Fixtures are synthetic pinned timestamps, except for the one test
that counts the unresolved DST wall labels in the household's actual
interval export. No measured household data is repriced here except
through the existing frozen replay totals, which must not move.
"""

import datetime as dt
import json
import shutil
import subprocess
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from wattwise.decision_analysis import (
    TARIFF_SCHEDULES,
    find_unresolved_dst_labels,
    load_tariff_schedule,
    schedule_in_force,
    tariff_replay,
    tariff_version_on,
    validate_local_times,
)
from wattwise.tariff_sweep import _RATE_TABLE as SWEEP_RATE_TABLE

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = json.loads(
    (ROOT / "tests" / "fixtures" / "tariff_golden.json").read_text())
FIXTURES = GOLDEN["fixtures"]
SUPPLY = Decimal(GOLDEN["supply_usd_per_kwh"])
JS = ROOT / "dashboard_ui" / "decisions.js"
SCHEMA = load_tariff_schedule()


def _frame(timestamps, kwh):
    idx = pd.DatetimeIndex([pd.Timestamp(t) for t in timestamps])
    return pd.DataFrame({"kwh": kwh, "kw": [4.0 * v for v in kwh]},
                        index=idx)


def _schema_price(plan, summer, bucket):
    cell = SCHEMA["plans"][plan]["summer" if summer else "nonsummer"][bucket]
    return (Decimal(str(cell["delivery"]))
            + Decimal(str(cell["supply_multiplier"])) * SUPPLY)


def test_golden_file_has_at_least_24_fixtures():
    assert len(FIXTURES) >= 24


def test_pinned_golden_values_match_the_schema():
    """The pinned file and the schema agree; neither is read from code."""
    for fx in FIXTURES:
        assert fx["schedule_version"] == SCHEMA["version"]
        expected = _schema_price(fx["plan"], fx["summer"], fx["bucket"])
        assert Decimal(fx["expected_price_usd_per_kwh"]) == expected
        assert (Decimal(fx["expected_cost_usd"])
                == expected * Decimal(fx["kwh"]))


def test_python_replay_matches_golden_vectors():
    for fx in FIXTURES:
        frame = _frame([fx["timestamp"]], [float(fx["kwh"])])
        # The 2025 fixture predates schedule 2026.1, so it runs under
        # the declared standardized scenario unpinned; every 2026
        # fixture runs pinned to version 2026.1.
        pinned = fx["timestamp"] >= "2026-01-01"
        costs, prices = tariff_replay(
            frame, fx["plan"], supply=float(SUPPLY),
            schedule_version="2026.1" if pinned else None)
        assert abs(float(prices[0])
                   - float(fx["expected_price_usd_per_kwh"])) < 1e-9
        assert abs(float(costs.iloc[0])
                   - float(fx["expected_cost_usd"])) < 0.01
        if not pinned:
            with pytest.raises(ValueError):
                tariff_replay(frame, fx["plan"], supply=float(SUPPLY),
                              schedule_version="2026.1")


def test_python_replay_matches_golden_bill_total():
    """Whole-bill agreement within $0.01 across all golden fixtures."""
    total = 0.0
    for plan in ("194", "195"):
        rows = [fx for fx in FIXTURES if fx["plan"] == plan]
        sub = _frame([fx["timestamp"] for fx in rows],
                     [float(fx["kwh"]) for fx in rows])
        costs, _ = tariff_replay(sub, plan, supply=float(SUPPLY))
        total += float(costs.sum())
    expected = sum(float(fx["expected_cost_usd"]) for fx in FIXTURES)
    assert abs(total - expected) < 0.01


def test_tier_crossing_interval_is_split_not_reprice_all():
    bill = GOLDEN["tier_crossing_bill_180"]
    frame = _frame([r["timestamp"] for r in bill["intervals"]],
                   [float(r["kwh"]) for r in bill["intervals"]])
    costs, _ = tariff_replay(frame, "180", supply=float(SUPPLY),
                             schedule_version="2026.1")
    assert abs(float(costs.sum())
               - float(bill["expected_energy_usd"])) < 0.01
    # Only the 50 kWh above 250 pay the high summer delivery rate.
    assert float(costs.iloc[2]) == pytest.approx(
        50.0 * 0.1064 + 50.0 * 0.1348 + 100.0 * float(SUPPLY), abs=1e-9)


def test_sweep_table_is_the_schema_table_not_a_copy():
    """The tariff sweep reads the same versioned table as the replay."""
    for plan in ("194", "195"):
        for summer in (True, False):
            for bucket in (("peak", "offpeak")
                           if plan == "194"
                           else ("night", "peak", "offpeak")):
                cell = SCHEMA["plans"][plan][
                    "summer" if summer else "nonsummer"][bucket]
                assert SWEEP_RATE_TABLE[plan][(summer, bucket)] == (
                    cell["delivery"], cell["supply_multiplier"])
    from wattwise.tariff_sweep import (
        _RATE180_DELIVERY, _RATE180_SUMMER_HIGH, _RATE180_TIER_KWH)
    assert _RATE180_DELIVERY == SCHEMA["plans"]["180"]["delivery"]
    assert _RATE180_SUMMER_HIGH == SCHEMA["plans"]["180"][
        "summer_high_delivery"]
    assert _RATE180_TIER_KWH == SCHEMA["plans"]["180"]["tier_kwh"]


def test_schedule_version_is_pinned_from_the_schema():
    assert TARIFF_SCHEDULES[0].version == SCHEMA["version"]
    assert (TARIFF_SCHEDULES[0].effective_from
            == dt.date.fromisoformat(SCHEMA["effective_from"]))
    assert TARIFF_SCHEDULES[0].effective_to is None
    assert tariff_version_on(dt.date(2026, 1, 1)) == "2026.1"
    assert tariff_version_on(dt.date(2026, 12, 31)) == "2026.1"
    assert tariff_version_on(dt.date(2027, 6, 15)) == "2026.1"


@pytest.mark.parametrize("case", GOLDEN["unknown_history"])
def test_absent_tariff_history_is_explicitly_unknown(case):
    if "date" in case:
        with pytest.raises(LookupError):
            schedule_in_force(dt.date.fromisoformat(case["date"]))
        with pytest.raises(LookupError):
            tariff_version_on(dt.date.fromisoformat(case["date"]))
        frame = _frame([case["date"] + "T16:00"], [1.0])
        with pytest.raises(ValueError):
            tariff_replay(frame, "194", schedule_version="2026.1")
    else:
        frame = _frame(["2026-10-07T16:00"], [1.0])
        with pytest.raises(ValueError):
            tariff_replay(frame, "194",
                          schedule_version=case["version"])


def test_invalid_wall_times_raise_instead_of_mapping():
    """Nonexistent and ambiguous DST wall times are rejected."""
    frame = _frame(["2026-03-08T02:30"], [1.0])
    with pytest.raises(ValueError):
        tariff_replay(frame, "194")
    with pytest.raises(ValueError):
        validate_local_times(frame.index)
    frame = _frame(["2026-11-01T01:30"], [1.0])
    with pytest.raises(ValueError):
        tariff_replay(frame, "194")
    with pytest.raises(ValueError):
        validate_local_times(frame.index)


def test_negative_and_nonfinite_energy_raise():
    frame = _frame(["2026-10-07T16:00"], [-1.0])
    with pytest.raises(ValueError):
        tariff_replay(frame, "194")
    frame = _frame(["2026-10-07T16:00"], [float("nan")])
    with pytest.raises(ValueError):
        tariff_replay(frame, "194")
    frame = _frame(["2026-10-07T16:00"], [1.0])
    with pytest.raises(ValueError):
        tariff_replay(frame, "194", supply=-0.1)
    with pytest.raises(ValueError):
        tariff_replay(frame, "196")


def test_dst_labels_are_bucket_invariant_under_either_fold():
    """The measured export's DST labels price the same either way.

    Peak never falls in 01:00-02:59, so the nonexistent spring-forward
    label and the ambiguous fall-back labels sit in the night/off-peak
    bucket under every interpretation. The replay therefore accepts
    them only through the explicit opt-in, never silently.
    """
    frame = _frame(["2026-03-08T02:45", "2026-03-08T03:45"], [1.0, 1.0])
    _, prices = tariff_replay(frame, "195", supply=float(SUPPLY),
                              allow_unresolved_dst=True)
    assert prices[0] == prices[1]
    frame = _frame(["2026-11-01T01:30", "2026-11-01T02:30"], [1.0, 1.0])
    _, prices = tariff_replay(frame, "195", supply=float(SUPPLY),
                              allow_unresolved_dst=True)
    assert prices[0] == prices[1]
    _, prices = tariff_replay(frame, "194", supply=float(SUPPLY),
                              allow_unresolved_dst=True)
    assert prices[0] == prices[1]


def test_measured_export_dst_labels_are_exactly_the_known_ones():
    """The frozen export carries 1 nonexistent and 8 ambiguous labels."""
    report = json.loads((ROOT / "demo" / "analysis.json").read_text())
    idx = pd.DatetimeIndex(report["intervals"]["timestamps"])
    found = find_unresolved_dst_labels(idx)
    assert found["nonexistent"] == ["2026-03-08T02:45"]
    assert found["ambiguous"] == [
        "2025-11-02T01:00", "2025-11-02T01:15", "2025-11-02T01:30",
        "2025-11-02T01:45", "2026-11-01T01:00", "2026-11-01T01:15",
        "2026-11-01T01:30", "2026-11-01T01:45",
    ]


def test_browser_kernel_matches_golden_vectors():
    """Cross-language check: node prices every golden vector."""
    if shutil.which("node") is None:
        pytest.skip("node is not available")
    script = (
        "const W=require(process.argv[1]);"
        "const fs=require('fs');"
        "const g=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));"
        "const H=['2025-11-27','2026-01-01','2026-01-19','2026-02-16',"
        "'2026-05-25','2026-06-19','2026-07-03','2026-09-07','2026-10-12',"
        "'2026-11-11','2026-11-26','2026-12-25'];"
        "const out=g.fixtures.map(f=>({id:f.id,"
        "price:W.price(f.timestamp,f.plan,parseFloat(f.supply_usd_per_kwh),H),"
        "cost:W.price(f.timestamp,f.plan,parseFloat(f.supply_usd_per_kwh),H)"
        "*parseFloat(f.kwh)}));"
        "const b=g.tier_crossing_bill_180;"
        "const data={timestamps:b.intervals.map(r=>r.timestamp),"
        "kwh:b.intervals.map(r=>parseFloat(r.kwh))};"
        "const rep=W.reprice(data,parseFloat(g.supply_usd_per_kwh),H,"
        "{allowUnresolvedDst:false});"
        "out.push({id:'tier-180',"
        "cost:rep.find(r=>r.plan==='180').energy});"
        "console.log(JSON.stringify(out));"
    )
    proc = subprocess.run(
        ["node", "-e", script, str(JS),
         str(ROOT / "tests" / "fixtures" / "tariff_golden.json")],
        capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    rows = {r["id"]: r for r in json.loads(proc.stdout)}
    worst = 0.0
    for fx in FIXTURES:
        row = rows[fx["id"]]
        assert abs(row["price"]
                   - float(fx["expected_price_usd_per_kwh"])) < 1e-9
        assert abs(row["cost"] - float(fx["expected_cost_usd"])) < 0.01
        worst = max(worst, abs(row["cost"]
                               - float(fx["expected_cost_usd"])))
    bill = GOLDEN["tier_crossing_bill_180"]
    assert abs(rows["tier-180"]["cost"]
               - float(bill["expected_energy_usd"])) < 0.01
    assert worst < 0.01
