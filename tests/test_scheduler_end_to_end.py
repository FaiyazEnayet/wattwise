"""P3 part 2: end-to-end feasibility-certified scheduling.

Part 1 landed the contract and oracle. Part 2 completes the bounded
remaining functionality: an independent schedule certificate,
multi-day horizons with per-slot weekday eligibility, declared power
uncertainty carried into cap headroom and the recommendation test,
price-sensitivity scenarios under their own tariff identities, a
data-only payload, and a larger declared-fixture runtime check.

Every task here is a declared fixture input. Nothing in this file is
a claim about any household's actual appliances, and every saving is
calculated, not measured.
"""

import dataclasses
import json

import pytest

from wattwise.scheduler import (HouseholdLimits, InfeasibleScheduleError,
                                SchedulingProblem, TaskSpec,
                                brute_force_objective, evaluate_end_to_end,
                                price_sensitivity_scenarios, recommend_action,
                                schedule_payload, solve_schedule,
                                verify_schedule)
from wattwise.tariff_engine import (TariffPolicy, TariffPolicyMismatchError,
                                    assert_same_policy)

PRICES = (0.30, 0.30, 0.10, 0.10, 0.10, 0.40, 0.40, 0.20)


def _problem(tasks, base=None, limits=None, prices=PRICES, weekday=2,
             slot_weekdays=None, robust=False, slot_hours=1.0):
    return SchedulingProblem(
        tasks=tuple(tasks),
        tariff=TariffPolicy(policy_id="toy-tou-v1",
                            prices_per_kwh=tuple(prices),
                            slot_hours=slot_hours),
        base_load_kw=tuple(base if base is not None else [0.2] * len(prices)),
        limits=limits or HouseholdLimits(),
        weekday=weekday,
        slot_weekdays=slot_weekdays,
        robust_to_power_uncertainty=robust,
    )


def _task(**kw):
    spec = dict(name="declared-cycle", power_kw=1.0, power_source="declared",
                duration_slots=2, release_slot=0, deadline_slot=8,
                baseline_start_slot=5)
    spec.update(kw)
    return TaskSpec(**spec)


def test_stage3_wattwise_3_part_2_certificate_recomputes_everything():
    problem = _problem([_task(),
                        _task(name="second", power_kw=0.5, duration_slots=3,
                              release_slot=1, deadline_slot=7,
                              baseline_start_slot=4)],
                       limits=HouseholdLimits(max_simultaneous_load_kw=1.7))
    result = solve_schedule(problem)
    cert = verify_schedule(problem, result)
    assert cert.valid is True
    assert cert.violations == ()
    assert cert.recomputed_incremental_cost_usd == pytest.approx(
        result.incremental_cost_usd, abs=1e-9)
    assert cert.recomputed_calculated_savings_usd == pytest.approx(
        result.calculated_savings_usd, abs=1e-9)
    assert cert.energy_kwh_by_task["declared-cycle"] == pytest.approx(2.0)
    assert cert.energy_kwh_by_task["second"] == pytest.approx(1.5)
    assert cert.peak_load_kw <= 1.7 + 1e-9
    assert cert.min_combined_headroom_kw >= -1e-9
    assert cert.tariff_fingerprint == problem.tariff.fingerprint

    # A tampered placement is caught, not trusted.
    broken = dataclasses.replace(
        result, placements={**result.placements,
                            "declared-cycle": (5, 7)})
    cert = verify_schedule(problem, broken)
    assert cert.valid is False
    assert any("contiguous" in v for v in cert.violations)

    # A tampered cost is caught by recomputation.
    broken = dataclasses.replace(
        result, incremental_cost_usd=result.incremental_cost_usd + 1.0)
    cert = verify_schedule(problem, broken)
    assert cert.valid is False
    assert any("incremental cost" in v for v in cert.violations)

    # A result priced under another policy cannot certify here.
    broken = dataclasses.replace(result, tariff_policy_id="other-policy")
    cert = verify_schedule(problem, broken)
    assert cert.valid is False
    assert any("tariff" in v for v in cert.violations)


def test_stage3_wattwise_3_part_2_multi_day_eligibility():
    # Two 8-slot days: weekday 2 then weekday 5. The cheap slots are on
    # day one, but the task is only eligible on weekday 5.
    prices = (0.10,) * 8 + (0.40, 0.40, 0.20, 0.20, 0.30, 0.30, 0.30, 0.30)
    problem = _problem(
        [_task(deadline_slot=16, baseline_start_slot=8,
               eligible_weekdays=frozenset({5}))],
        prices=prices, slot_weekdays=(2,) * 8 + (5,) * 8)
    result = solve_schedule(problem)
    assert result.placements["declared-cycle"] == (10, 11)
    assert verify_schedule(problem, result).valid is True
    assert result.objective_usd == pytest.approx(
        brute_force_objective(problem), abs=1e-9)

    # No eligible day anywhere in the window refuses.
    problem = _problem(
        [_task(deadline_slot=16, baseline_start_slot=None,
               eligible_weekdays=frozenset({6}))],
        prices=prices, slot_weekdays=(2,) * 8 + (5,) * 8)
    with pytest.raises(InfeasibleScheduleError):
        solve_schedule(problem)

    # A cycle may not straddle into an ineligible day: eligible slots
    # 6 and 7 only, so the 3-slot cycle has no legal block.
    problem = _problem(
        [_task(duration_slots=3, deadline_slot=16, baseline_start_slot=None,
               eligible_weekdays=frozenset({2}))],
        prices=prices, slot_weekdays=(5,) * 6 + (2, 2) + (5,) * 8)
    with pytest.raises(InfeasibleScheduleError):
        solve_schedule(problem)


def test_stage3_wattwise_3_part_2_power_uncertainty_headroom():
    limits = HouseholdLimits(max_simultaneous_load_kw=1.35)
    tasks = [_task(name="a", power_kw=0.5, power_uncertainty_kw=0.2),
             _task(name="b", power_kw=0.5, power_uncertainty_kw=0.2)]
    # Nominal draws stack under the cap (0.2 base + 0.5 + 0.5 = 1.2).
    nominal = solve_schedule(_problem(tasks, limits=limits))
    assert set(nominal.placements["a"]) & set(nominal.placements["b"])
    # At the declared upper draw they do not (0.2 + 0.7 + 0.7 = 1.6),
    # so the robust problem staggers them and the certificate proves
    # the upper-draw peak respects the cap.
    problem = _problem(tasks, limits=limits, robust=True)
    result = solve_schedule(problem)
    assert not (set(result.placements["a"]) & set(result.placements["b"]))
    cert = verify_schedule(problem, result)
    assert cert.valid is True
    assert cert.peak_load_upper_kw <= 1.35 + 1e-9
    assert result.objective_usd == pytest.approx(
        brute_force_objective(problem), abs=1e-9)

    # One task whose upper draw alone busts the cap refuses robustly
    # while its nominal draw would fit.
    tight = HouseholdLimits(max_simultaneous_load_kw=0.8)
    task = _task(power_kw=0.5, power_uncertainty_kw=0.2)
    assert solve_schedule(_problem([task], limits=tight)) is not None
    with pytest.raises(InfeasibleScheduleError):
        solve_schedule(_problem([task], limits=tight, robust=True))


def test_stage3_wattwise_3_part_2_recommendation_uses_power_uncertainty():
    # Saving is 0.60, declared inconvenience 0.10, price uncertainty 20%.
    modest = solve_schedule(_problem([_task(inconvenience_cost_usd=0.10,
                                            power_uncertainty_kw=0.5)]))
    rec = recommend_action(modest, price_uncertainty_fraction=0.2)
    assert rec.recommended is True
    assert rec.worst_case_benefit_usd == pytest.approx(
        0.60 * 0.8 * 0.5 - 0.10, abs=1e-9)
    # At 90% declared power uncertainty the same move no longer clears
    # the declared cost under the sensitivity test.
    shaky = solve_schedule(_problem([_task(inconvenience_cost_usd=0.10,
                                           power_uncertainty_kw=0.9)]))
    rec = recommend_action(shaky, price_uncertainty_fraction=0.2)
    assert rec.recommended is False


def test_stage3_wattwise_3_part_2_end_to_end_experiment():
    problem = _problem([_task(inconvenience_cost_usd=0.35)],
                       limits=HouseholdLimits(max_simultaneous_load_kw=1.5))
    experiment = evaluate_end_to_end(problem, price_scales=(0.5, 1.0, 1.2))
    assert experiment.certificate.valid is True
    assert experiment.baseline.legal is True
    assert experiment.result.optimality == "proven_optimal"
    # The bound stays a bound: separate type, no placements, and it
    # never understates the proven schedule's cost gap.
    assert experiment.bound.optimality == "bound_only_not_a_schedule"
    assert not hasattr(experiment.bound, "placements")
    assert experiment.bound_gap_usd >= -1e-9
    assert_same_policy(experiment.result, experiment.bound)
    # Scenarios reprice the same placements under scaled policies, each
    # with its own identity that must not mix with the base result.
    assert [s.price_scale for s in experiment.scenarios] == [0.5, 1.0, 1.2]
    savings = [s.calculated_savings_usd for s in experiment.scenarios]
    assert savings[0] == pytest.approx(0.30, abs=1e-9)
    assert savings[1] == pytest.approx(0.60, abs=1e-9)
    assert savings[2] == pytest.approx(0.72, abs=1e-9)
    assert len({s.tariff_fingerprint for s in experiment.scenarios}) == 3
    with pytest.raises(TariffPolicyMismatchError):
        assert_same_policy(experiment.result, experiment.scenarios[0])
    # At half price the saving no longer clears the declared 0.35
    # inconvenience, so the action is not recommended across scenarios.
    assert experiment.scenarios[0].recommended is False
    assert experiment.scenarios[1].recommended is True
    assert experiment.recommended_across_scenarios is False
    assert experiment.runtime_s >= experiment.result.solve_time_s

    payload = schedule_payload(problem, experiment)
    text = json.dumps(payload)
    assert "calculated_not_measured" in text
    assert "realized" not in text
    assert payload["schedule"]["placements"]["declared-cycle"] in ([2, 3], [3, 4])
    assert payload["bound_only"]["optimality"] == \
        "bound_only_not_a_schedule"
    assert "placements" not in payload["bound_only"]
    assert payload["tasks"][0]["power_source"] == "declared"
    assert payload["certificate"]["valid"] is True


def test_stage3_wattwise_3_part_2_scenarios_validate_and_zero_flex():
    problem = _problem([_task(release_slot=5, deadline_slot=7)])
    result = solve_schedule(problem)
    assert result.calculated_savings_usd == pytest.approx(0.0, abs=1e-12)
    scenarios = price_sensitivity_scenarios(problem, result, (0.8, 1.0))
    assert all(s.calculated_savings_usd == pytest.approx(0.0, abs=1e-12)
               for s in scenarios)
    assert all(s.recommended is False for s in scenarios)
    with pytest.raises(ValueError):
        price_sensitivity_scenarios(problem, result, (0.0,))
    with pytest.raises(ValueError):
        price_sensitivity_scenarios(problem, result, ())
    # An infeasible declaration refuses end to end, with no payload.
    with pytest.raises(InfeasibleScheduleError):
        evaluate_end_to_end(_problem([_task(release_slot=0,
                                            deadline_slot=1,
                                            baseline_start_slot=None)]))


def test_stage3_wattwise_3_part_2_larger_fixture_runtime_bounded():
    # A declared 15-minute day: 96 slots, 12 declared cycles with
    # staggered windows under a combined cap. Runtime is measured on
    # the result and bounded by the declared budgets.
    prices = tuple(0.35 if 60 <= s < 76 else 0.12 if s < 24 else 0.22
                   for s in range(96))
    tasks = []
    baseline_start = 24
    for i in range(12):
        duration = 4 + (i % 4)
        tasks.append(TaskSpec(
            name=f"declared-{i}", power_kw=0.4 + 0.1 * (i % 5),
            power_source="declared", duration_slots=duration,
            release_slot=(i * 3) % 24, deadline_slot=96,
            baseline_start_slot=baseline_start,
            circuit="shared" if i % 3 == 0 else None,
            inconvenience_cost_usd=0.02))
        baseline_start += duration
    problem = _problem(
        tasks, base=[0.3] * 96, prices=prices, slot_hours=0.25,
        limits=HouseholdLimits(max_simultaneous_load_kw=2.5,
                               circuit_caps_kw={"shared": 1.2}))
    experiment = evaluate_end_to_end(problem, price_scales=(0.8, 1.0, 1.2))
    result = experiment.result
    assert result.solve_time_s < 10.0
    assert experiment.certificate.valid is True
    assert experiment.bound_gap_usd >= -1e-9
    for task in tasks:
        slots = result.placements[task.name]
        assert slots == tuple(range(slots[0], slots[0] + len(slots)))
        assert experiment.certificate.energy_kwh_by_task[task.name] == \
            pytest.approx(task.power_kw * task.duration_slots * 0.25)
    for slot in range(96):
        load = 0.3 + sum(t.power_kw for t in tasks
                         if slot in result.placements[t.name])
        assert load <= 2.5 + 1e-9
    assert result.calculated_savings_usd > 0
    assert result.savings_status == "calculated_not_measured"
