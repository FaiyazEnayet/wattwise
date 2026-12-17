"""Stage 3 wattwise P2 part 2: rolling outer windows and promotion call.

The harness runs end to end on the labelled synthetic fixture. Promotion
is recorded as not_measured there: the preregistered rule can only promote
on fresh data, and no fresh post-preregistration series is committed.
"""

import json
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import wattwise.forecast_experiments as fx  # noqa: E402
from evaluation import origins as eval_origins  # noqa: E402
from experiments import forecast_candidates  # noqa: E402


@pytest.fixture(scope="module")
def outer():
    fixture = fx.synthetic_fixture()
    return fx.run_rolling_outer_windows(
        fixture["daily"], fixture["peak_daily"],
        provenance=fixture["provenance"], fresh_data=False)


def _row(rows, model, horizon=7):
    return next(r for r in rows
                if r["model"] == model and r["horizon_days"] == horizon)


def test_stage3_wattwise_2_part_2_outer_windows_partition_origins(outer):
    windows = outer["outer_windows"]
    assert len(windows) == fx.OUTER_WINDOW_COUNT == 3
    seen = [origin for window in windows for origin in window["origins"]]
    assert seen == outer["origins"]
    assert len(seen) == len(set(seen)) == 9
    for window in windows:
        assert len(window["origins"]) == 3
        assert {(r["model"], r["horizon_days"]) for r in window["rows"]} == {
            (name, horizon) for name in fx.CANDIDATES
            for horizon in (1, 7, 14, 28)}
    starts = [pd.Timestamp(w["origins"][0]) for w in windows]
    assert [(b - a).days for a, b in zip(starts, starts[1:])] == [21, 21]


def test_stage3_wattwise_2_part_2_pooled_logs_complete(outer):
    assert outer["provenance"] == "synthetic_fixture"
    assert outer["baseline_candidate"] == "seasonal_naive"
    assert outer["preregistration_digest"] == fx.preregistration_digest()
    for row in outer["rows"]:
        assert row["features"] and row["seed"] == fx.SEED
        assert row["environment"]["python"]
        for key in ("coverage_80", "mae_kwh", "rmse_kwh", "bias_kwh",
                    "quantile_loss_kwh", "interval_width_kwh",
                    "bill_error_usd", "decision_regret_usd",
                    "peak_exposure_error", "latency_ms_per_origin",
                    "peak_memory_bytes"):
            assert math.isfinite(row[key]), (row["model"], key)
        assert row["origins"] == 9
    # Pooled 7-day MAE is the origin-weighted mean of the window rows.
    for name in fx.CANDIDATES:
        pooled = _row(outer["rows"], name)["mae_kwh"]
        windows = [_row(w["rows"], name)["mae_kwh"]
                   for w in outer["outer_windows"]]
        assert pooled == pytest.approx(sum(windows) / 3.0, abs=1e-9)


def test_stage3_wattwise_2_part_2_paired_bootstrap_and_win_loss(outer):
    comparisons = outer["comparisons"]
    assert {(c["model"], c["horizon_days"]) for c in comparisons} == {
        (name, horizon) for name in set(fx.CANDIDATES)
        - {fx.BASELINE_CANDIDATE} for horizon in (1, 7, 14, 28)}
    for comp in comparisons:
        lo, hi = comp["mae_difference_ci_95"]
        assert lo <= hi
        assert comp["wins"] + comp["losses"] + comp["ties"] == 9
        assert comp["origins"] == 9


def test_stage3_wattwise_2_part_2_synthetic_never_promotes(outer):
    promotion = outer["promotion"]
    assert promotion["decision"] == "not_measured"
    assert promotion["promoted"] is False
    assert promotion["promoted_candidate"] is None
    assert promotion["fresh_data"] is False
    assert promotion["primary_metric"] == "mae_7d_total_kwh"
    assert promotion["required_relative_improvement"] == pytest.approx(0.05)
    assert promotion["unblocking_spec"] == fx.fresh_data_requirement()
    assert all(not spec["promoted"] for spec in fx.CANDIDATES.values())


def _fabricated_rows(candidate_mae, coverage=0.8, bill=0.5, regret=0.1):
    rows = []
    for name, mae, cov, bill_err, reg in (
            ("seasonal_naive", 10.0, 0.8, 0.5, 0.1),
            ("ridge_direct", candidate_mae, coverage, bill, regret)):
        rows.append({"model": name, "horizon_days": 7, "mae_kwh": mae,
                     "coverage_80": cov, "bill_error_usd": bill_err,
                     "decision_regret_usd": reg})
    return rows


def test_stage3_wattwise_2_part_2_promotion_rule_known_answers():
    # 10 percent better on fresh data with guardrails intact: promotes.
    verdict = fx.evaluate_promotion(_fabricated_rows(9.0),
                                    provenance="fresh_export",
                                    fresh_data=True)
    assert verdict["decision"] == "promoted"
    assert verdict["promoted"] is True
    assert verdict["promoted_candidate"] == "ridge_direct"
    assert verdict["candidates"]["ridge_direct"][
        "relative_improvement"] == pytest.approx(0.1)
    # Exactly 5 percent meets the preregistered bar.
    verdict = fx.evaluate_promotion(_fabricated_rows(9.5),
                                    provenance="fresh_export",
                                    fresh_data=True)
    assert verdict["decision"] == "promoted"
    # 4 percent does not, however clean the guardrails.
    verdict = fx.evaluate_promotion(_fabricated_rows(9.6),
                                    provenance="fresh_export",
                                    fresh_data=True)
    assert verdict["decision"] == "no_promotion"
    assert verdict["promoted"] is False
    # Coverage falling more than 5 points blocks promotion.
    verdict = fx.evaluate_promotion(_fabricated_rows(9.0, coverage=0.74),
                                    provenance="fresh_export",
                                    fresh_data=True)
    assert verdict["decision"] == "no_promotion"
    assert "coverage_80" in verdict["candidates"]["ridge_direct"][
        "guardrail_failures"]
    # Rising bill error or regret blocks promotion.
    for kwargs in ({"bill": 0.51}, {"regret": 0.11}):
        verdict = fx.evaluate_promotion(_fabricated_rows(9.0, **kwargs),
                                        provenance="fresh_export",
                                        fresh_data=True)
        assert verdict["decision"] == "no_promotion"
    # The same numbers on synthetic or historical data never promote.
    for provenance, fresh in (("synthetic_fixture", False),
                              ("synthetic_fixture", True),
                              ("historical_holdout", False)):
        verdict = fx.evaluate_promotion(_fabricated_rows(9.0),
                                        provenance=provenance,
                                        fresh_data=fresh)
        assert verdict["decision"] == "not_measured"
        assert verdict["promoted"] is False
    # A missing guardrail on fresh data is not a pass.
    rows = _fabricated_rows(9.0)
    rows[1]["bill_error_usd"] = None
    verdict = fx.evaluate_promotion(rows, provenance="fresh_export",
                                    fresh_data=True)
    assert verdict["decision"] == "not_measured"
    assert verdict["promoted"] is False


def test_stage3_wattwise_2_part_2_baseline_stays_frozen():
    fixture = fx.synthetic_fixture()
    with pytest.raises(ValueError):
        fx.run_rolling_outer_windows(fixture["daily"], fixture["peak_daily"],
                                     provenance="synthetic_fixture",
                                     baseline="ridge_direct")


def test_stage3_wattwise_2_part_2_future_injection_cannot_move_window():
    # Inflating every value after the first outer window's last target day
    # cannot move that window's features, training rows or predictions:
    # each origin reads history strictly before itself and calibration and
    # direct-training targets end before the origin.
    fixture = fx.synthetic_fixture()
    daily, peak = fixture["daily"], fixture["peak_daily"]
    origins = fx.benchmark_origins(daily)
    first_window = origins[:3]
    cutoff = first_window[-1] + pd.Timedelta(days=fx.MAX_HORIZON)
    poisoned = daily.copy()
    poisoned.loc[poisoned.index >= cutoff] *= 100.0
    clean = fx.run_benchmark(daily, peak, provenance="synthetic_fixture",
                             origins=first_window)
    dirty = fx.run_benchmark(poisoned, peak, provenance="synthetic_fixture",
                             origins=first_window)
    for clean_row, dirty_row in zip(clean["rows"], dirty["rows"]):
        for key in ("mae_kwh", "coverage_80", "bill_error_usd",
                    "decision_regret_usd"):
            assert clean_row[key] == pytest.approx(dirty_row[key],
                                                   abs=1e-12)


def test_stage3_wattwise_2_part_2_embargo_holds_at_outer_origins(outer):
    fixture = fx.synthetic_fixture()
    daily = fixture["daily"]
    for origin_text in outer["origins"]:
        origin = pd.Timestamp(origin_text)
        for horizon in fx.HORIZONS:
            for cal in fx.calibration_origins(daily, origin, horizon):
                assert cal + pd.Timedelta(days=horizon) <= origin
            for train in fx.direct_training_origins(daily, origin, horizon):
                assert train + pd.Timedelta(days=horizon) <= origin
        dataset = fx.issue_time_dataset(daily, origin)
        assert dataset.history.index.max() < origin


def test_stage3_wattwise_2_part_2_manifest_records_verdict(outer):
    manifest = json.loads(
        (ROOT / "reproducibility" / "experiment_manifest.json")
        .read_text(encoding="utf-8"))
    # The part 1 preregistration is byte-identical in content: part 2
    # executes it, it does not revise it.
    assert manifest["preregistration"] == fx.preregistration()
    assert manifest["preregistration_digest"] == fx.preregistration_digest()
    part_2 = manifest["part_2"]
    assert part_2["promotion"]["decision"] == "not_measured"
    assert part_2["promotion"]["promoted"] is False
    assert part_2["promotion"]["unblocking_spec"] == \
        fx.fresh_data_requirement()
    assert part_2["synthetic_validation"]["provenance"] == \
        "synthetic_fixture"
    assert part_2["synthetic_validation"]["outer_windows"] == 3
    assert part_2["synthetic_validation"]["origins"] == outer["origins"]
    recorded = {r["model"]: r for r in
                part_2["synthetic_validation"]["rows_7d"]}
    for name in fx.CANDIDATES:
        assert recorded[name]["mae_kwh"] == pytest.approx(
            _row(outer["rows"], name)["mae_kwh"], abs=1e-9)
    assert part_2["committed_data_audit"]["fresh_series_committed"] is False
    assert eval_origins.run_rolling_outer_windows is \
        fx.run_rolling_outer_windows
    assert forecast_candidates.evaluate_promotion is fx.evaluate_promotion
