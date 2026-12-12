"""P7: legacy-path quarantine without losing history.

One explicit, read-only distinction among real observed history,
historical modeled experiments, and validated current reports. Every
generated output identifies observed, scenario, or demo provenance;
demo and outdated outputs cannot be marked current or used as a
source for household claims; labeling never replaces a number; and
the canonical pipelines import no modeled appliance splits as
observations.
"""

import copy
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from wattwise.provenance import (
    Provenance,
    ProvenanceError,
    attach_provenance,
    audit_corpus,
    canonical_import_violations,
    classify_entrypoint,
    classify_path,
    mark_current,
    numeric_fingerprint,
    require_current,
    require_household_claim_source,
    validate_provenance,
)

ROOT = Path(__file__).resolve().parents[1]


def _generated_corpus(tmp_path):
    """Fixed corpus of generated report outputs, one per generator."""
    from wattwise import (Rate180, Rate194, compare_plans, make_demo_profile,
                          monthly_bill, peak_share)
    from wattwise.forecast import forecast_month_bill
    from wattwise.insights import (cost_drivers, detect_anomalies,
                                   forecast_next_bill, peak_drift,
                                   seasonal_outlook, what_if)
    from wattwise.measured import load_intervals
    from wattwise.optimize import optimize_month
    from wattwise.whatif import ev_scenario, heat_pump_scenario, solar_scenario

    hourly, end_use, temp = make_demo_profile(seed=7)
    month = hourly.iloc[-30 * 24:]
    eu_month = end_use.iloc[-30 * 24:]
    rate = Rate194()

    iv = load_intervals().copy()
    spike_day = pd.Timestamp("2026-02-02")
    mask = iv.index.normalize() == spike_day
    iv.loc[mask, "kwh"] = iv.loc[mask, "kwh"] * 3.0

    corpus = {
        "solar_scenario": solar_scenario(month, rate),
        "ev_scenario": ev_scenario(month, rate),
        "heat_pump_scenario": heat_pump_scenario(
            month, temp.iloc[-30 * 24:], rate),
        "forecast_month_bill": forecast_month_bill(hourly, rate, temp),
        "insights_forecast": forecast_next_bill(),
        "insights_peak_drift": peak_drift(),
        "insights_what_if": what_if(peak_shift_pct=20.0),
        "monthly_bill": monthly_bill(month, Rate180()),
        "compare_plans": compare_plans(month),
        "peak_share": peak_share(month, rate),
        "optimizer": {"provenance": optimize_month(
            month, eu_month, rate).provenance},
        "demo_metrics": json.loads(
            (ROOT / "demo" / "metrics.json").read_text()),
        "real_metrics": json.loads(
            (ROOT / "demo" / "real_metrics.json").read_text()),
    }
    for i, row in enumerate(seasonal_outlook()):
        corpus[f"seasonal_outlook_{i}"] = row
    for i, row in enumerate(cost_drivers()):
        corpus[f"cost_drivers_{i}"] = row
    for i, row in enumerate(detect_anomalies(intervals=iv)):
        corpus[f"anomaly_{i}"] = row

    # The household CLI report, generated from the synthetic fixture
    # files through the public command path.
    from wattwise.cli import main as cli_main
    out = tmp_path / "household.json"
    fixture = ROOT / "tests" / "fixtures" / "synthetic"
    assert cli_main([
        "household", "--id", "synthetic-a",
        "--intervals", str(fixture / "synthetic-a_intervals.csv"),
        "--bills", str(fixture / "synthetic-a_bills.csv"),
        "--tariff", "pseg-194", "--out", str(out)]) == 0
    corpus["household_cli_report"] = json.loads(out.read_text())
    return corpus


def test_stage3_wattwise_7_corpus_fully_labeled(tmp_path):
    corpus = _generated_corpus(tmp_path)
    audit = audit_corpus(corpus)
    assert audit["total"] == len(corpus) >= 15
    assert audit["labeled"] == audit["total"]
    assert audit["coverage"] == 1.0
    assert audit["unlabeled"] == []
    kinds = {entry["provenance"]["kind"] for entry in corpus.values()}
    assert kinds <= {"observed", "scenario", "demo"}
    # The corpus really spans the distinction, not one label repeated.
    assert corpus["demo_metrics"]["provenance"]["kind"] == "demo"
    assert corpus["solar_scenario"]["provenance"]["kind"] == "scenario"
    assert corpus["household_cli_report"]["provenance"]["kind"] == "observed"
    # Mixed measured-anchor output takes the weakest label: its
    # appliance split and optimizer figures are modeled.
    assert corpus["real_metrics"]["provenance"]["kind"] == "scenario"
    assert corpus["real_metrics"]["provenance"]["status"] == "historical"


def test_stage3_wattwise_7_demo_never_current_or_household_source():
    with pytest.raises(ProvenanceError):
        Provenance(kind="demo", status="current", source="test")
    metrics = json.loads((ROOT / "demo" / "metrics.json").read_text())
    with pytest.raises(ProvenanceError):
        mark_current(metrics, expected_input_digest="anything")
    with pytest.raises(ProvenanceError):
        require_current(metrics)
    with pytest.raises(ProvenanceError):
        require_household_claim_source(metrics)


def test_stage3_wattwise_7_planted_outdated_cannot_be_marked_current():
    outdated = attach_provenance(
        {"kwh": 320.25, "bill_usd": 109.01},
        Provenance(kind="observed", status="historical",
                   source="planted outdated output",
                   input_digest="old-inputs"))
    # Input digest no longer matches the current inputs: 0 allowed.
    with pytest.raises(ProvenanceError):
        mark_current(outdated, expected_input_digest="current-inputs")
    with pytest.raises(ProvenanceError):
        require_current(outdated, expected_input_digest="current-inputs")
    # No recorded input digest at all: vintage unknown, also refused.
    undated = attach_provenance(
        {"kwh": 1.0},
        Provenance(kind="observed", status="historical", source="test"))
    with pytest.raises(ProvenanceError):
        mark_current(undated, expected_input_digest="current-inputs")
    # The same output with a matching digest may be marked current,
    # and marking changes no number.
    promoted = mark_current(outdated, expected_input_digest="old-inputs")
    assert promoted["provenance"]["status"] == "current"
    assert promoted["kwh"] == 320.25 and promoted["bill_usd"] == 109.01
    assert outdated["provenance"]["status"] == "historical"


def test_stage3_wattwise_7_labeling_never_replaces_a_number():
    payload = {"kwh": 320.25, "nested": {"peak_kwh": 39.0, "rows": [1, 2.5]}}
    before = numeric_fingerprint(payload)
    labeled = attach_provenance(
        payload,
        Provenance(kind="observed", status="current", source="test",
                   input_digest="inputs"))
    assert "provenance" not in payload  # original untouched
    stripped = {k: v for k, v in labeled.items() if k != "provenance"}
    assert stripped == payload
    assert numeric_fingerprint(stripped) == before
    assert validate_provenance(labeled)["kind"] == "observed"
    # A number silently replaced after labeling is caught.
    tampered = copy.deepcopy(labeled)
    tampered["kwh"] = 999.0
    with pytest.raises(ProvenanceError):
        validate_provenance(tampered)
    # Relabeling over an existing provenance is refused, not replaced.
    with pytest.raises(ProvenanceError):
        attach_provenance(
            labeled,
            Provenance(kind="demo", status="historical", source="test"))


def test_stage3_wattwise_7_committed_labels_match_committed_numbers():
    for name in ("metrics.json", "real_metrics.json"):
        payload = json.loads((ROOT / "demo" / name).read_text())
        block = validate_provenance(payload)
        assert block["status"] == "historical"


def test_stage3_wattwise_7_household_claim_gate():
    observed = attach_provenance(
        {"kwh": 10.0},
        Provenance(kind="observed", status="current", source="test"))
    assert require_household_claim_source(observed)["kind"] == "observed"
    scenario = attach_provenance(
        {"saving_usd": 3.0},
        Provenance(kind="scenario", status="current", source="test"))
    with pytest.raises(ProvenanceError):
        require_household_claim_source(scenario)
    historical = attach_provenance(
        {"kwh": 10.0},
        Provenance(kind="observed", status="historical", source="test"))
    # Historical observed history supports a historical claim only.
    assert require_household_claim_source(
        historical, current=False)["kind"] == "observed"
    with pytest.raises(ProvenanceError):
        require_household_claim_source(historical, current=True)


def test_stage3_wattwise_7_registry_classifies_legacy_surface():
    assert classify_path("demo/analysis.json").kind == "observed"
    assert classify_path("demo/analysis.json").status == "current"
    assert classify_path("demo/metrics.json").kind == "demo"
    assert classify_path("demo/real_metrics.json").kind == "scenario"
    assert classify_path("demo/profile.csv").kind == "demo"
    assert classify_path("demo/end_use.csv").kind == "demo"
    assert classify_path("demo/real_profile.csv").kind == "scenario"
    assert classify_entrypoint("wattwise.profile.make_demo_profile").kind \
        == "demo"
    assert classify_entrypoint(
        "wattwise.measured.make_measured_profile").kind == "scenario"
    assert classify_entrypoint("wattwise.whatif.solar_scenario").kind \
        == "scenario"
    assert classify_entrypoint("wattwise.optimize.optimize_month").kind \
        == "scenario"
    assert classify_entrypoint(
        "wattwise.forecast.forecast_month_bill").kind == "scenario"
    assert classify_entrypoint("wattwise.insights.report").kind == "scenario"
    assert classify_entrypoint(
        "scripts.make_dashboard.legacy_main").kind == "demo"
    assert classify_entrypoint(
        "wattwise.decision_analysis.build_report").kind == "observed"
    # Unknown outputs are refused, never silently defaulted.
    with pytest.raises(ProvenanceError):
        classify_path("demo/never_seen.json")
    with pytest.raises(ProvenanceError):
        classify_entrypoint("wattwise.never_seen")


def test_stage3_wattwise_7_canonical_pipelines_import_no_modeled_splits(
        tmp_path):
    assert canonical_import_violations(ROOT) == []
    # The checker itself catches a planted violation.
    pkg = tmp_path / "src" / "wattwise"
    pkg.mkdir(parents=True)
    (pkg / "decision_analysis.py").write_text(
        "from wattwise.profile import make_demo_profile\n")
    (pkg / "household.py").write_text("import wattwise.measured\n")
    violations = canonical_import_violations(tmp_path)
    assert any(v.startswith("decision_analysis.py") for v in violations)
    assert any(v.startswith("household.py") for v in violations)


def test_stage3_wattwise_7_profile_attrs_carry_provenance():
    from wattwise import make_demo_profile
    from wattwise.measured import make_measured_profile
    hourly, end_use, _temp = make_demo_profile(seed=7, days=3)
    assert hourly.attrs["provenance"]["kind"] == "demo"
    assert end_use.attrs["provenance"]["kind"] == "demo"
    total, split, _temp = make_measured_profile()
    assert total.attrs["provenance"]["kind"] == "scenario"
    assert split.attrs["provenance"]["kind"] == "scenario"


def test_stage3_wattwise_7_legacy_dashboard_requires_opt_in():
    spec = importlib.util.spec_from_file_location(
        "make_dashboard", ROOT / "scripts" / "make_dashboard.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(ProvenanceError):
        module.legacy_main()


def test_stage3_wattwise_7_legacy_namespace_and_back_compat():
    from wattwise import legacy, make_demo_profile, solar_scenario
    assert legacy.make_demo_profile is make_demo_profile
    assert legacy.solar_scenario is solar_scenario
    assert "migration" in legacy.__doc__.lower()


def test_stage3_wattwise_7_build_demo_labels_its_outputs():
    spec = importlib.util.spec_from_file_location(
        "build_demo", ROOT / "scripts" / "build_demo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    demo = module.label_demo_metrics({"kwh_30d": 370.9})
    assert demo["provenance"]["kind"] == "demo"
    assert demo["provenance"]["status"] == "historical"
    assert demo["kwh_30d"] == 370.9
    real = module.label_real_metrics({"measured_kwh": 320.25})
    assert real["provenance"]["kind"] == "scenario"
    assert real["measured_kwh"] == 320.25


def test_stage3_wattwise_7_insights_report_states_provenance():
    from wattwise.insights import report
    text = report()
    assert "Provenance: scenario" in text


def test_stage3_wattwise_7_validated_report_is_current_observed():
    from wattwise.decision_analysis import verify_reuse
    report = json.loads((ROOT / "demo" / "analysis.json").read_text())
    # The frozen report's manifest still matches the current inputs,
    # which is what makes it the validated current report.
    verify_reuse(ROOT, report)
    entry = classify_path("demo/analysis.json")
    assert (entry.kind, entry.status) == ("observed", "current")
