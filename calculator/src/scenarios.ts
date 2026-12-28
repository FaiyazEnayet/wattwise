import { assertNonNegativeFinite, federalHolidays, replayPriceUsdPerKwh } from "./tariff";
import { estimateBatterySchedule } from "./battery";
import type { BatteryConfig, TodPlanId } from "./types";

export interface SolarProfileOptions {
  systemKw: number;
  derate?: number;
  cloudFactor?: number;
  installCostPerWattUsd?: number;
}

export interface SolarBatteryPresetResult {
  date: string;
  plan: TodPlanId;
  supplyUsdPerKwh: number;
  baselineBillUsd: number;
  solarOnlyBillUsd: number;
  solarPlusBatteryBillUsd: number;
  solarGenKwh: number;
  selfConsumedKwh: number;
  selfConsumptionPct: number;
  batteryGrossSavingsUsd: number;
  batteryNetSavingsUsd: number;
  annualizedBatterySavingsUsd: number;
  estSolarInstallCostUsd: number;
  simpleSolarPaybackYears: number | null;
  assumptions: string;
}

/**
 * Simple clear-sky solar generation curve matching src/wattwise/whatif.py:
 * sine hump from 06:00 to 20:00 peaking at 13:00 with derate (default 0.82).
 */
export function clearSkySolarHourKwh(
  hour: number,
  systemKw: number,
  derate = 0.82,
  cloudFactor = 1.0,
): number {
  assertNonNegativeFinite("systemKw", systemKw);
  assertNonNegativeFinite("derate", derate);
  assertNonNegativeFinite("cloudFactor", cloudFactor);
  if (hour < 6 || hour >= 20) {
    return 0;
  }
  const hump = Math.max(0, Math.sin((Math.PI * (hour - 6)) / 14));
  return systemKw * derate * cloudFactor * hump;
}

export function runSolarBatteryPreset(
  date: string,
  plan: TodPlanId,
  supplyUsdPerKwh: number,
  hourlyBaseLoadKwh: readonly number[],
  solar: SolarProfileOptions,
  battery: BatteryConfig,
): SolarBatteryPresetResult {
  if (hourlyBaseLoadKwh.length !== 24) {
    throw new Error("hourlyBaseLoadKwh must contain 24 hourly values");
  }
  const derate = solar.derate ?? 0.82;
  const cloudFactor = solar.cloudFactor ?? 0.85;
  const costPerWatt = solar.installCostPerWattUsd ?? 2.8;
  const year = Number(date.slice(0, 4));
  const holidays = federalHolidays(year);

  const prices: number[] = [];
  const timestamps: string[] = [];
  const solarGen: number[] = [];
  const netLoadAfterSolar: number[] = [];

  let baselineBillUsd = 0;
  let solarOnlyBillUsd = 0;
  let solarGenKwh = 0;
  let selfConsumedKwh = 0;

  for (let h = 0; h < 24; h++) {
    const ts = `${date}T${String(h).padStart(2, "0")}:00`;
    timestamps.push(ts);
    const p = replayPriceUsdPerKwh(ts, plan, supplyUsdPerKwh, holidays);
    prices.push(p);
    const load = assertNonNegativeFinite("hourlyBaseLoadKwh", hourlyBaseLoadKwh[h]!);
    const gen = clearSkySolarHourKwh(h, solar.systemKw, derate, cloudFactor);
    const net = Math.max(0, load - gen);

    solarGen.push(gen);
    netLoadAfterSolar.push(net);
    baselineBillUsd += load * p;
    solarOnlyBillUsd += net * p;
    solarGenKwh += gen;
    selfConsumedKwh += Math.min(load, gen);
  }

  const batteryResult = estimateBatterySchedule(
    prices,
    battery,
    1.0,
    netLoadAfterSolar,
    timestamps,
  );
  const installCost = solar.systemKw * 1000 * costPerWatt;
  const dailySolarSaving = baselineBillUsd - solarOnlyBillUsd;
  const annualizedSolarSaving = dailySolarSaving * 365;
  const simpleSolarPaybackYears =
    annualizedSolarSaving > 1e-9 ? installCost / annualizedSolarSaving : null;

  return {
    date,
    plan,
    supplyUsdPerKwh,
    baselineBillUsd,
    solarOnlyBillUsd,
    solarPlusBatteryBillUsd: batteryResult.adjustedEnergyCostUsd,
    solarGenKwh,
    selfConsumedKwh,
    selfConsumptionPct: solarGenKwh > 0 ? (100 * selfConsumedKwh) / solarGenKwh : 0,
    batteryGrossSavingsUsd: batteryResult.grossSavingsUsd,
    batteryNetSavingsUsd: batteryResult.netSavingsUsd,
    annualizedBatterySavingsUsd: batteryResult.netSavingsUsd * 365,
    estSolarInstallCostUsd: installCost,
    simpleSolarPaybackYears,
    assumptions: `${solar.systemKw} kW solar, ${derate} derate, ${cloudFactor} cloud factor, $${costPerWatt.toFixed(2)}/W installed, no export credit, no incentives.`,
  };
}

export interface BatterySweepRow {
  capacityKwh: number;
  roundTripEfficiency: number;
  grossSavingsUsd: number;
  netSavingsUsd: number;
  annualizedNetUsd: number;
  equivalentCycles: number;
}

export function sweepBatterySizes(
  pricesUsdPerKwh: readonly number[],
  baseLoadKwh: readonly number[],
  capacitiesKwh: readonly number[],
  efficiencies: readonly number[],
  cRate = 0.4,
  degradationUsdPerKwh = 0.02,
): BatterySweepRow[] {
  assertNonNegativeFinite("cRate", cRate);
  const rows: BatterySweepRow[] = [];
  for (const capacityKwh of capacitiesKwh) {
    for (const roundTripEfficiency of efficiencies) {
      const powerKw = capacityKwh * cRate;
      const res = estimateBatterySchedule(
        pricesUsdPerKwh,
        {
          capacityKwh,
          maxChargeKw: powerKw,
          maxDischargeKw: powerKw,
          roundTripEfficiency,
          degradationUsdPerKwh,
          allowGridExport: false,
        },
        1.0,
        baseLoadKwh,
      );
      rows.push({
        capacityKwh,
        roundTripEfficiency,
        grossSavingsUsd: res.grossSavingsUsd,
        netSavingsUsd: res.netSavingsUsd,
        annualizedNetUsd: res.netSavingsUsd * 365,
        equivalentCycles: res.equivalentCycles,
      });
    }
  }
  return rows;
}
