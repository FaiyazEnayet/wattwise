"""Tariff policy identity for scheduling results.

A price vector alone is not a tariff: two results priced under
different policies must never be compared or combined as if they were
one calculation. `TariffPolicy` is the immutable identity a result
carries (a declared policy id plus a fingerprint of the exact prices
and slot length), and `assert_same_policy` refuses a mix instead of
letting a tariff change silently reprice half a comparison.

Costs are incremental over the base meter load: the base load is
preserved exactly, and a schedule is charged only for the load it adds
on top of it. Fixed charges are outside this module; they do not move
when a task moves.
"""

import datetime as dt
import hashlib
import json
import math
from dataclasses import dataclass


class TariffPolicyMismatchError(ValueError):
    """Two priced results were produced under different tariff policies."""


@dataclass(frozen=True)
class TariffPolicy:
    """One declared pricing policy over a fixed slot grid.

    policy_id names the policy (for example a rate name plus version);
    prices_per_kwh is the marginal price of each slot; slot_hours is
    the length of one slot. The fingerprint binds all three, so reusing
    an id with different prices is still caught as a different policy.
    """

    policy_id: str
    prices_per_kwh: tuple
    slot_hours: float

    def __post_init__(self):
        if not self.policy_id:
            raise ValueError("policy_id must be a non-empty declared name")
        prices = tuple(float(p) for p in self.prices_per_kwh)
        if not prices:
            raise ValueError("prices_per_kwh must cover at least one slot")
        if not all(math.isfinite(p) for p in prices):
            raise ValueError("prices_per_kwh must be finite")
        if not math.isfinite(self.slot_hours) or self.slot_hours <= 0:
            raise ValueError("slot_hours must be positive")
        object.__setattr__(self, "prices_per_kwh", prices)

    @property
    def slots(self) -> int:
        return len(self.prices_per_kwh)

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            {"policy_id": self.policy_id,
             "prices_per_kwh": list(self.prices_per_kwh),
             "slot_hours": self.slot_hours},
            sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()

    def cost_usd(self, load_kw) -> float:
        """Energy cost of a per-slot load profile under this policy."""
        load = tuple(float(v) for v in load_kw)
        if len(load) != self.slots:
            raise ValueError(
                f"load profile has {len(load)} slots, policy has {self.slots}")
        return sum(p * v for p, v in zip(self.prices_per_kwh, load)) \
            * self.slot_hours

    def incremental_cost_usd(self, base_load_kw, added_load_kw) -> float:
        """Cost of the added load alone, base meter load preserved.

        Equal to cost(base + added) - cost(base) for a marginal price
        policy, computed directly so the base load is never repriced
        or moved by the scheduling calculation.
        """
        base = tuple(float(v) for v in base_load_kw)
        added = tuple(float(v) for v in added_load_kw)
        if len(base) != self.slots or len(added) != self.slots:
            raise ValueError("base and added profiles must match the policy")
        return self.cost_usd(added)


def assert_same_policy(*priced) -> None:
    """Refuse to compare or combine results from different policies.

    Each argument is a result carrying tariff_policy_id and
    tariff_fingerprint, or a TariffPolicy itself.
    """
    identities = set()
    for item in priced:
        if isinstance(item, TariffPolicy):
            identities.add((item.policy_id, item.fingerprint))
        else:
            identities.add((item.tariff_policy_id, item.tariff_fingerprint))
    if len(identities) > 1:
        raise TariffPolicyMismatchError(
            "results were priced under different tariff policies: "
            + ", ".join(sorted(pid for pid, _ in identities)))


def flat_policy(policy_id: str, price_per_kwh: float, slots: int,
                slot_hours: float) -> TariffPolicy:
    """A declared flat price: load shifting cannot save under it."""
    return TariffPolicy(policy_id=policy_id,
                        prices_per_kwh=(float(price_per_kwh),) * slots,
                        slot_hours=slot_hours)


def rate194_policy(timestamps, supply_rate: float = None) -> TariffPolicy:
    """Price a slot grid with the published Rate 194 approximation.

    Each timestamp starts one slot; the slot length is inferred from
    the spacing (one hour for a single timestamp). This is the
    `wattwise.rates` published approximation, labelled as such in the
    policy id, not the versioned replay schedule.
    """
    from .rates import DEFAULT_SUPPLY_RATE, Rate194

    stamps = list(timestamps)
    if not stamps:
        raise ValueError("timestamps must cover at least one slot")
    if len(stamps) > 1:
        gaps = {(b - a) for a, b in zip(stamps, stamps[1:])}
        if len(gaps) != 1:
            raise ValueError("timestamps must be evenly spaced")
        slot_hours = gaps.pop() / dt.timedelta(hours=1)
    else:
        slot_hours = 1.0
    supply = DEFAULT_SUPPLY_RATE if supply_rate is None else supply_rate
    rate = Rate194(supply_rate=supply)
    return TariffPolicy(
        policy_id=f"pseg-rate194-published-approx-supply-{supply}",
        prices_per_kwh=tuple(rate.marginal_price(ts) for ts in stamps),
        slot_hours=slot_hours)
