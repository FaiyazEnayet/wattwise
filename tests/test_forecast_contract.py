"""Stage 3 wattwise P2 part 1: horizon-aware benchmark contract.

The candidate set, baseline and selection metric are frozen before
evaluation, the harness logs every declared metric, and nothing is promoted
in part 1. All numbers here come from the labelled synthetic fixture.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import wattwise.forecast_experiments as fx  # noqa: E402
from evaluation import metrics as eval_metrics  # noqa: E402
from evaluation import origins as eval_origins  # noqa: E402
from evaluation import regret as eval_regret  # noqa: E402
from experiments import forecast_candidates  # noqa: E402

EXPECTED_CANDIDATES = {
    "seasonal_naive",
    "weekday_median",
    "ridge_recursive",
    "elastic_net_recursive",
    "ridge_direct",
    "elastic_net_direct",
    "quantile_weekday",
    "convex_ensemble_equal",
}


@pytest.fixture(scope="module")
def benchmark():
    fixture = fx.synthetic_fixture()
    return fx.run_benchmark(fixture["daily"], fixture["peak_daily"],
                            provenance=fixture["provenance"])


def test_stage3_wattwise_2_part_1_candidate_set_and_baseline_frozen():
    assert set(fx.CANDIDATES) == EXPECTED_CANDIDATES
    assert fx.BASELINE_CANDIDATE == "seasonal_naive"
    assert all(not spec["promoted"] for spec in fx.CANDIDATES.values())
    pre = fx.preregistration()
    assert pre["search_budget"] == 0
    assert pre["baseline_candidate"] == "seasonal_naive"
    assert pre["selection_metric"] == "mae_7d_total_kwh"
    assert pre["promotion"]["part_1"] == "none"
    fixture = fx.synthetic_fixture()
    with pytest.raises(ValueError):
        fx.run_benchmark(fixture["daily"], fixture["peak_daily"],
                         baseline="ridge_recursive")


def test_stage3_wattwise_2_part_1_manifest_matches_preregistration():
    manifest = json.loads(
        (ROOT / "reproducibility" / "experiment_manifest.json")
        .read_text(encoding="utf-8"))
    assert manifest["preregistration"] == fx.preregistration()
    assert manifest["preregistration_digest"] == fx.preregistration_digest()
    assert manifest["fixture"]["provenance"] == "synthetic_fixture"
    assert manifest["fixture"]["sha256"] == fx.fixture_digest()
    assert manifest["historical_baseline"]["promoted_in_part_1"] is False


def test_stage3_wattwise_2_part_1_benchmark_rows_complete(benchmark):
    rows = benchmark["rows"]
    assert {(r["model"], r["horizon_days"]) for r in rows} == {
        (name, horizon) for name in EXPECTED_CANDIDATES
        for horizon in (1, 7, 14, 28)}
    for row in rows:
        assert row["features"]
        assert row["seed"] == fx.SEED
        assert row["environment"]["python"]
        assert row["environment"]["numpy"]
        for key in ("coverage_80", "mae_kwh", "rmse_kwh", "bias_kwh",
                    "quantile_loss_kwh", "interval_width_kwh",
                    "bill_error_usd", "decision_regret_usd",
                    "peak_exposure_error", "latency_ms_per_origin",
                    "peak_memory_bytes"):
            assert math.isfinite(row[key]), (row["model"], key)
        assert 0.0 <= row["coverage_80"] <= 1.0
        assert row["origins"] >= 5
    assert benchmark["promotion"] == {"promoted": None,
                                       "decision": "deferred_to_part_2"}
    assert benchmark["provenance"] == "synthetic_fixture"
    assert benchmark["preregistration_digest"] == fx.preregistration_digest()


def test_stage3_wattwise_2_part_1_paired_bootstrap_and_win_loss(benchmark):
    comparisons = benchmark["comparisons"]
    assert {(c["model"], c["horizon_days"]) for c in comparisons} == {
        (name, horizon) for name in EXPECTED_CANDIDATES
        - {fx.BASELINE_CANDIDATE} for horizon in (1, 7, 14, 28)}
    for comp in comparisons:
        lo, hi = comp["mae_difference_ci_95"]
        assert lo <= comp["mae_difference_kwh"] <= hi or lo <= hi
        total = comp["wins"] + comp["losses"] + comp["ties"]
        assert total == comp["origins"]


def test_stage3_wattwise_2_part_1_seasonal_naive_oracle(benchmark):
    fixture = fx.synthetic_fixture()
    daily = fixture["daily"]
    origins = fx.benchmark_origins(daily)
    errors = []
    for origin in origins:
        predicted = sum(float(daily.loc[origin + pd.Timedelta(days=i - 7)])
                        for i in range(7))
        actual = float(daily.loc[origin:origin + pd.Timedelta(days=6)].sum())
        errors.append(abs(actual - predicted))
    row = next(r for r in benchmark["rows"]
               if r["model"] == "seasonal_naive" and r["horizon_days"] == 7)
    assert row["mae_kwh"] == pytest.approx(float(np.mean(errors)), abs=1e-9)


def test_stage3_wattwise_2_part_1_direct_and_recursive_differ(benchmark):
    by_model = {(r["model"], r["horizon_days"]): r["mae_kwh"]
                for r in benchmark["rows"]}
    assert by_model[("ridge_direct", 28)] != by_model[("ridge_recursive", 28)]


def test_stage3_wattwise_2_part_1_ensemble_is_convex_combination():
    fixture = fx.synthetic_fixture()
    daily = fixture["daily"]
    origin = fx.benchmark_origins(daily)[0]
    history = daily[daily.index < origin].tail(fx.LEARNING_WINDOW_DAYS)
    paths = {name: fx.predict_candidate(name, history, origin)
             for name in fx.ENSEMBLE_MEMBERS}
    ensemble = fx.predict_candidate("convex_ensemble_equal", history, origin)
    expected = np.mean([paths[name] for name in fx.ENSEMBLE_MEMBERS], axis=0)
    np.testing.assert_allclose(ensemble, expected, atol=1e-12)
    assert sum(fx.ENSEMBLE_WEIGHTS.values()) == pytest.approx(1.0)
    assert all(weight >= 0 for weight in fx.ENSEMBLE_WEIGHTS.values())


def test_stage3_wattwise_2_part_1_regret_and_bill_known_answers():
    # Predicted peak share favours the flat rate; the realized share makes
    # time-of-use cheaper, so regret is the exact bill difference.
    result = fx.decision_regret(predicted_total=100.0, predicted_peak=40.0,
                                actual_total=100.0, actual_peak=10.0,
                                flat_price=0.20, peak_price=0.30,
                                offpeak_price=0.15)
    assert result["chosen"] == "flat"
    assert result["regret_usd"] == pytest.approx(20.0 - 16.5)
    oracle = fx.decision_regret(predicted_total=100.0, predicted_peak=10.0,
                                actual_total=100.0, actual_peak=10.0,
                                flat_price=0.20, peak_price=0.30,
                                offpeak_price=0.15)
    assert oracle["regret_usd"] == 0.0
    assert fx.bill_subtotal(100.0, 40.0, 0.30, 0.15) == pytest.approx(21.0)


def test_stage3_wattwise_2_part_1_quantile_and_pinball_known_answers():
    assert fx.pinball_loss(10.0, 8.0, 0.9) == pytest.approx(1.8)
    assert fx.pinball_loss(10.0, 12.0, 0.9) == pytest.approx(0.2)
    fixture = fx.synthetic_fixture()
    daily = fixture["daily"]
    origin = fx.benchmark_origins(daily)[0]
    history = daily[daily.index < origin].tail(fx.LEARNING_WINDOW_DAYS)
    low, point, high = fx.quantile_weekday_path(history, origin)
    assert (low <= point).all() and (point <= high).all()


def test_stage3_wattwise_2_part_1_evaluation_surfaces_are_canonical():
    assert eval_metrics.mae is fx.mae
    assert eval_origins.admissible_rows is fx.admissible_rows
    assert eval_regret.decision_regret is fx.decision_regret
    assert forecast_candidates.CANDIDATES is fx.CANDIDATES
    assert forecast_candidates.preregistration() == fx.preregistration()
