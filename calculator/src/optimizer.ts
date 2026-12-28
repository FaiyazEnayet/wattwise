import { assertNonNegativeFinite, federalHolidays, replayPriceUsdPerKwh } from "./tariff";
import type { TodPlanId } from "./types";

export interface FlexibleApplianceSpec {
  id: string;
  name: string;
  powerKw: number;
  durationHours: number;
  earliestHour: number;
  deadlineHour: number;
  nonInterruptible?: boolean;
}

export interface PlannedApplianceRun {
  id: string;
  name: string;
  startHour: number;
  endHour: number;
  energyKwh: number;
  costUsd: number;
  earliestStartCostUsd: number;
  savingsUsd: number;
  slotHours: number[];
}

export interface MultiAppliancePlanResult {
  date: string;
  plan: TodPlanId;
  householdCapKw: number;
  runs: PlannedApplianceRun[];
  hourlyAddedKw: number[];
  totalEnergyKwh: number;
  totalCostUsd: number;
  totalEarliestCostUsd: number;
  totalSavingsUsd: number;
  peakKwAfter: number;
}

export const DEFAULT_HOUSEHOLD_APPLIANCES: readonly FlexibleApplianceSpec[] = [
  {
    id: "dishwasher",
    name: "Dishwasher",
    powerKw: 1.5,
    durationHours: 2,
    earliestHour: 15,
    deadlineHour: 24,
    nonInterruptible: true,
  },
  {
    id: "laundry",
    name: "Washer + Dryer",
    powerKw: 2.5,
    durationHours: 2,
    earliestHour: 14,
    deadlineHour: 23,
    nonInterruptible: true,
  },
  {
    id: "ev_l2",
    name: "EV Level 2 Top-Up",
    powerKw: 6.0,
    durationHours: 2,
    earliestHour: 17,
    deadlineHour: 24,
    nonInterruptible: false,
  },
];

/**
 * Coordinates multiple flexible appliances across a 24-hour day under a
 * household power cap, placing contiguous runs at the lowest feasible cost
 * (descending energy order for tight packing).
 */
export function planMultiApplianceDay(
  date: string,
  plan: TodPlanId,
  supplyUsdPerKwh: number,
  appliances: readonly FlexibleApplianceSpec[],
  baseLoadKw: readonly number[] = new Array<number>(24).fill(0),
  householdCapKw = 12.0,
): MultiAppliancePlanResult {
  if (baseLoadKw.length !== 24) {
    throw new Error("baseLoadKw must contain 24 hourly values");
  }
  assertNonNegativeFinite("householdCapKw", householdCapKw);
  if (householdCapKw <= 0) {
    throw new RangeError("householdCapKw must be positive");
  }
  const year = Number(date.slice(0, 4));
  const holidays = federalHolidays(year);
  const prices = Array.from({ length: 24 }, (_, h) =>
    replayPriceUsdPerKwh(`${date}T${String(h).padStart(2, "0")}:00`, plan, supplyUsdPerKwh, holidays),
  );

  const scheduledLoadKw = [...baseLoadKw];
  const addedLoadKw = new Array<number>(24).fill(0);
  const ordered = [...appliances].sort(
    (a, b) => b.powerKw * b.durationHours - a.powerKw * a.durationHours || a.id.localeCompare(b.id),
  );
  const runs: PlannedApplianceRun[] = [];

  for (const app of ordered) {
    assertNonNegativeFinite(`${app.id}.powerKw`, app.powerKw);
    const hours = Math.round(app.durationHours);
    if (hours <= 0 || Math.abs(hours - app.durationHours) > 1e-8) {
      throw new RangeError(`${app.id}.durationHours must be a positive whole hour for hourly planning`);
    }
    const startMin = Math.floor(app.earliestHour);
    const endMax = Math.ceil(app.deadlineHour);
    if (startMin < 0 || endMax > 24 || endMax - startMin < hours) {
      throw new RangeError(`${app.id} window [${app.earliestHour}, ${app.deadlineHour}] cannot fit ${hours}h`);
    }

    const earliestCost = Array.from({ length: hours }, (_, k) => app.powerKw * prices[startMin + k]!).reduce(
      (a, b) => a + b,
      0,
    );

    let chosenSlots: number[] | null = null;
    let chosenCost = Infinity;

    if (app.nonInterruptible !== false) {
      for (let s = startMin; s + hours <= endMax; s++) {
        let feasible = true;
        let cost = 0;
        for (let k = 0; k < hours; k++) {
          if (scheduledLoadKw[s + k]! + app.powerKw > householdCapKw + 1e-9) {
            feasible = false;
            break;
          }
          cost += app.powerKw * prices[s + k]!;
        }
        if (feasible && cost < chosenCost - 1e-12) {
          chosenCost = cost;
          chosenSlots = Array.from({ length: hours }, (_, k) => s + k);
        }
      }
    } else {
      const candidates: Array<{ h: number; p: number }> = [];
      for (let h = startMin; h < endMax; h++) {
        if (scheduledLoadKw[h]! + app.powerKw <= householdCapKw + 1e-9) {
          candidates.push({ h, p: prices[h]! });
        }
      }
      candidates.sort((a, b) => a.p - b.p || a.h - b.h);
      if (candidates.length >= hours) {
        chosenSlots = candidates
          .slice(0, hours)
          .map((c) => c.h)
          .sort((a, b) => a - b);
        chosenCost = chosenSlots.reduce((acc, h) => acc + app.powerKw * prices[h]!, 0);
      }
    }

    if (!chosenSlots) {
      throw new Error(`No feasible slot found for ${app.name} under ${householdCapKw} kW household cap`);
    }

    for (const h of chosenSlots) {
      scheduledLoadKw[h] = scheduledLoadKw[h]! + app.powerKw;
      addedLoadKw[h] = addedLoadKw[h]! + app.powerKw;
    }

    runs.push({
      id: app.id,
      name: app.name,
      startHour: chosenSlots[0]!,
      endHour: chosenSlots[chosenSlots.length - 1]! + 1,
      energyKwh: app.powerKw * hours,
      costUsd: chosenCost,
      earliestStartCostUsd: earliestCost,
      savingsUsd: earliestCost - chosenCost,
      slotHours: chosenSlots,
    });
  }

  const totalCostUsd = runs.reduce((acc, r) => acc + r.costUsd, 0);
  const totalEarliestCostUsd = runs.reduce((acc, r) => acc + r.earliestStartCostUsd, 0);
  return {
    date,
    plan,
    householdCapKw,
    runs,
    hourlyAddedKw: addedLoadKw,
    totalEnergyKwh: runs.reduce((acc, r) => acc + r.energyKwh, 0),
    totalCostUsd,
    totalEarliestCostUsd,
    totalSavingsUsd: totalEarliestCostUsd - totalCostUsd,
    peakKwAfter: Math.max(...scheduledLoadKw),
  };
}
