import * as crypto from "node:crypto";
import { assertNonNegativeFinite, PublishedRate194 } from "./tariff";
import type { TimestampOptions } from "./types";

export class TariffPolicyMismatchError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "TariffPolicyMismatchError";
  }
}

export interface PricedResultIdentity {
  tariffPolicyId: string;
  tariffFingerprint: string;
}

/**
 * Immutable tariff policy identity over a fixed slot grid.
 * Mirrors src/wattwise/tariff_engine.py TariffPolicy.
 */
export class TariffPolicy {
  readonly policyId: string;
  readonly pricesPerKwh: readonly number[];
  readonly slotHours: number;
  readonly fingerprint: string;

  constructor(policyId: string, pricesPerKwh: readonly number[], slotHours: number) {
    if (typeof policyId !== "string" || policyId.trim().length === 0) {
      throw new Error("policyId must be a non-empty declared name");
    }
    if (!pricesPerKwh.length) {
      throw new Error("pricesPerKwh must cover at least one slot");
    }
    for (const p of pricesPerKwh) {
      if (typeof p !== "number" || !Number.isFinite(p)) {
        throw new Error(`pricesPerKwh must be finite, got ${String(p)}`);
      }
    }
    assertNonNegativeFinite("slotHours", slotHours);
    if (slotHours <= 0) {
      throw new RangeError("slotHours must be positive");
    }
    this.policyId = policyId;
    this.pricesPerKwh = Object.freeze([...pricesPerKwh]);
    this.slotHours = slotHours;

    const payload = JSON.stringify({
      policy_id: this.policyId,
      prices_per_kwh: this.pricesPerKwh,
      slot_hours: this.slotHours,
    });
    this.fingerprint = crypto.createHash("sha256").update(payload).digest("hex");
  }

  get slots(): number {
    return this.pricesPerKwh.length;
  }

  costUsd(loadKw: readonly number[]): number {
    if (loadKw.length !== this.slots) {
      throw new Error(`load profile has ${loadKw.length} slots, policy has ${this.slots}`);
    }
    let total = 0;
    for (let i = 0; i < this.slots; i++) {
      total += this.pricesPerKwh[i]! * loadKw[i]!;
    }
    return total * this.slotHours;
  }

  incrementalCostUsd(baseLoadKw: readonly number[], addedLoadKw: readonly number[]): number {
    if (baseLoadKw.length !== this.slots || addedLoadKw.length !== this.slots) {
      throw new Error("base and added profiles must match the policy slot count");
    }
    return this.costUsd(addedLoadKw);
  }

  identity(): PricedResultIdentity {
    return {
      tariffPolicyId: this.policyId,
      tariffFingerprint: this.fingerprint,
    };
  }
}

export function assertSamePolicy(...items: Array<TariffPolicy | PricedResultIdentity>): void {
  const seen = new Map<string, string>();
  for (const item of items) {
    if (item instanceof TariffPolicy) {
      seen.set(`${item.policyId}::${item.fingerprint}`, item.policyId);
    } else {
      seen.set(`${item.tariffPolicyId}::${item.tariffFingerprint}`, item.tariffPolicyId);
    }
  }
  if (seen.size > 1) {
    const names = Array.from(new Set(seen.values())).sort().join(", ");
    throw new TariffPolicyMismatchError(`results were priced under different tariff policies: ${names}`);
  }
}

export function flatPolicy(
  policyId: string,
  pricePerKwh: number,
  slots: number,
  slotHours: number,
): TariffPolicy {
  if (!Number.isInteger(slots) || slots <= 0) {
    throw new RangeError("slots must be a positive integer");
  }
  const prices = new Array<number>(slots).fill(pricePerKwh);
  return new TariffPolicy(policyId, prices, slotHours);
}

export function publishedRate194Policy(
  timestamps: readonly string[],
  supplyRate?: number,
  slotHours = 1.0,
  options?: TimestampOptions,
): TariffPolicy {
  if (!timestamps.length) {
    throw new Error("timestamps must cover at least one slot");
  }
  const rate = new PublishedRate194(supplyRate);
  const prices = timestamps.map((ts) => rate.marginalPrice(ts, options));
  return new TariffPolicy(
    `pseg-rate194-published-approx-supply-${rate.supplyRate}`,
    prices,
    slotHours,
  );
}
