"""P3 part 1: tariff engine identity and parity.

Every priced result carries the tariff policy it was priced under.
Comparing or combining results priced under different policies is
refused, so a tariff change can never silently mix pricing policies.
The Rate 194 adapter prices exactly like `wattwise.rates.Rate194`.
"""

import datetime as dt

import pytest

from wattwise.rates import Rate194
from wattwise.scheduler import (HouseholdLimits, SchedulingProblem, TaskSpec,
                                solve_schedule)
from wattwise.tariff_engine import (TariffPolicy, TariffPolicyMismatchError,
                                    assert_same_policy, flat_policy,
                                    rate194_policy)


def _result(policy_id, prices):
    problem = SchedulingProblem(
        tasks=(TaskSpec(name="dishwasher", power_kw=1.0,
                        power_source="declared", duration_slots=2,
                        release_slot=0, deadline_slot=len(prices),
                        baseline_start_slot=len(prices) - 2),),
        tariff=TariffPolicy(policy_id=policy_id,
                            prices_per_kwh=tuple(prices), slot_hours=1.0),
        base_load_kw=tuple([0.2] * len(prices)),
        limits=HouseholdLimits(), weekday=2)
    return solve_schedule(problem)


def test_stage3_wattwise_3_part_1_result_carries_tariff_identity():
    result = _result("toy-tou-v1", [0.1, 0.1, 0.4, 0.4])
    assert result.tariff_policy_id == "toy-tou-v1"
    assert result.tariff_fingerprint
    same = _result("toy-tou-v1", [0.1, 0.1, 0.4, 0.4])
    assert_same_policy(result, same)  # must not raise


def test_stage3_wattwise_3_part_1_mixing_policies_is_refused():
    a = _result("toy-tou-v1", [0.1, 0.1, 0.4, 0.4])
    b = _result("toy-tou-v2", [0.1, 0.1, 0.4, 0.4])
    with pytest.raises(TariffPolicyMismatchError):
        assert_same_policy(a, b)
    # Same id, different prices: the fingerprint still catches the mix.
    c = _result("toy-tou-v1", [0.2, 0.2, 0.4, 0.4])
    with pytest.raises(TariffPolicyMismatchError):
        assert_same_policy(a, c)


def test_stage3_wattwise_3_part_1_incremental_cost_preserves_base():
    policy = TariffPolicy(policy_id="toy", prices_per_kwh=(0.1, 0.4),
                          slot_hours=1.0)
    base = (1.0, 1.0)
    added = (0.0, 2.0)
    assert policy.cost_usd(base) == pytest.approx(0.5)
    assert policy.incremental_cost_usd(base, added) == pytest.approx(0.8)
    assert policy.cost_usd(tuple(b + a for b, a in zip(base, added))) \
        == pytest.approx(policy.cost_usd(base)
                         + policy.incremental_cost_usd(base, added))


def test_stage3_wattwise_3_part_1_flat_policy_zero_saving():
    policy = flat_policy(policy_id="flat", price_per_kwh=0.25, slots=4,
                         slot_hours=1.0)
    problem = SchedulingProblem(
        tasks=(TaskSpec(name="dishwasher", power_kw=1.0,
                        power_source="declared", duration_slots=2,
                        release_slot=0, deadline_slot=4,
                        baseline_start_slot=2),),
        tariff=policy, base_load_kw=(0.2,) * 4,
        limits=HouseholdLimits(), weekday=2)
    result = solve_schedule(problem)
    assert result.calculated_savings_usd == pytest.approx(0.0, abs=1e-12)


def test_stage3_wattwise_3_part_1_rate194_adapter_parity():
    start = dt.datetime(2026, 10, 7, 0, 0)  # a Wednesday
    stamps = [start + dt.timedelta(hours=h) for h in range(24)]
    policy = rate194_policy(stamps, supply_rate=0.1392)
    rate = Rate194(supply_rate=0.1392)
    for stamp, price in zip(stamps, policy.prices_per_kwh):
        assert price == pytest.approx(rate.marginal_price(stamp), abs=1e-12)
    # Weekday peak 15:00-19:00 costs more than the overnight slots.
    assert policy.prices_per_kwh[16] > policy.prices_per_kwh[3]
    assert policy.slot_hours == 1.0


def test_stage3_wattwise_3_part_1_policy_validation():
    with pytest.raises(ValueError):
        TariffPolicy(policy_id="", prices_per_kwh=(0.1,), slot_hours=1.0)
    with pytest.raises(ValueError):
        TariffPolicy(policy_id="x", prices_per_kwh=(), slot_hours=1.0)
    with pytest.raises(ValueError):
        TariffPolicy(policy_id="x", prices_per_kwh=(float("nan"),),
                     slot_hours=1.0)
    with pytest.raises(ValueError):
        TariffPolicy(policy_id="x", prices_per_kwh=(0.1,), slot_hours=0.0)
