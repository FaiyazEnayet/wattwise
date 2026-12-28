#!/usr/bin/env node
import * as path from "node:path";
import {
  loadDefaultTariffSchedule,
  replayPriceUsdPerKwh,
  federalHolidays,
} from "./tariff";
import {
  loadDetailedBills,
  reconcileCsvBillLines,
  reconcilePerKwhRates,
} from "./bills";
import { estimateBatterySchedule } from "./battery";
import { DEFAULT_HOUSEHOLD_APPLIANCES, planMultiApplianceDay } from "./optimizer";
import { runSolarBatteryPreset, sweepBatterySizes } from "./scenarios";
import { writeSummaryReportFile } from "./web/report";
import type { TodPlanId } from "./types";

function getFlag(args: string[], flag: string, fallback: string): string {
  const idx = args.indexOf(flag);
  if (idx !== -1 && args[idx + 1] !== undefined) {
    return args[idx + 1]!;
  }
  return fallback;
}

function defaultBaseLoad(): number[] {
  return Array.from({ length: 24 }, (_, h) => (h >= 15 && h < 21 ? 1.8 : 0.7));
}

function cmdBills(): void {
  const bills = loadDetailedBills();
  const csvSum = reconcileCsvBillLines(bills);
  const rateRecomp = reconcilePerKwhRates(bills);

  console.log(`Reconciled ${bills.length} detailed PSEG Long Island bills`);
  console.log(
    `  CSV rounded dollar lines (decision_analysis.py): max abs error $${csvSum.maxAbsErrorUsd.toFixed(6)} (${csvSum.worstBillDate})`,
  );
  console.log(
    `  Per-kWh rate recomputation (rates.py):          max abs error $${rateRecomp.maxAbsErrorUsd.toFixed(6)} (${rateRecomp.worstBillDate})`,
  );
}

function cmdPrice(args: string[]): void {
  const ts = getFlag(args, "--timestamp", "2026-07-15T16:00");
  const plan = getFlag(args, "--plan", "194") as TodPlanId;
  const supply = Number(getFlag(args, "--supply", "0.139822"));
  const schedule = loadDefaultTariffSchedule();
  const price = replayPriceUsdPerKwh(ts, plan, supply, undefined, undefined, schedule);
  console.log(`Schedule version: ${schedule.version}`);
  console.log(`Timestamp:        ${ts}`);
  console.log(`Plan:             Rate ${plan}`);
  console.log(`Supply rate:      $${supply.toFixed(6)}/kWh`);
  console.log(`Marginal price:   $${price.toFixed(6)}/kWh`);
}

function cmdBattery(args: string[]): void {
  const date = getFlag(args, "--date", "2026-07-15");
  const plan = getFlag(args, "--plan", "194") as TodPlanId;
  const supply = Number(getFlag(args, "--supply", "0.139822"));
  const capacityKwh = Number(getFlag(args, "--kwh", "13.5"));
  const powerKw = Number(getFlag(args, "--kw", "5.0"));
  const rte = Number(getFlag(args, "--rte", "0.90"));
  const deg = Number(getFlag(args, "--deg", "0.02"));
  const allowExport = args.includes("--allow-export");

  const holidays = federalHolidays(Number(date.slice(0, 4)));
  const timestamps = Array.from({ length: 24 }, (_, h) => `${date}T${String(h).padStart(2, "0")}:00`);
  const prices = timestamps.map((ts) => replayPriceUsdPerKwh(ts, plan, supply, holidays));
  const res = estimateBatterySchedule(
    prices,
    {
      capacityKwh,
      maxChargeKw: powerKw,
      maxDischargeKw: powerKw,
      roundTripEfficiency: rte,
      minSocFraction: 0.1,
      maxSocFraction: 1.0,
      initialSocFraction: 0.1,
      degradationUsdPerKwh: deg,
      allowGridExport: allowExport,
    },
    1.0,
    defaultBaseLoad(),
    timestamps,
  );

  console.log(`Battery estimate (${date}, Rate ${plan}, supply $${supply.toFixed(6)}/kWh)`);
  console.log(`  Capacity:        ${capacityKwh.toFixed(2)} kWh | Power: ${powerKw.toFixed(2)} kW | RTE: ${(rte * 100).toFixed(1)}%`);
  console.log(`  Charged:         ${res.totalChargedKwh.toFixed(3)} kWh | Discharged: ${res.totalDischargedKwh.toFixed(3)} kWh | Loss: ${res.efficiencyLossKwh.toFixed(3)} kWh`);
  console.log(`  Gross savings:   $${res.grossSavingsUsd.toFixed(4)}`);
  console.log(`  Degradation:     $${res.degradationCostUsd.toFixed(4)}`);
  console.log(`  Net savings:     $${res.netSavingsUsd.toFixed(4)}`);
}

function cmdSchedule(args: string[]): void {
  const date = getFlag(args, "--date", "2026-07-15");
  const plan = getFlag(args, "--plan", "194") as TodPlanId;
  const supply = Number(getFlag(args, "--supply", "0.139822"));
  const cap = Number(getFlag(args, "--cap", "12.0"));
  const res = planMultiApplianceDay(date, plan, supply, DEFAULT_HOUSEHOLD_APPLIANCES, defaultBaseLoad(), cap);
  console.log(`Appliance schedule (${date}, Rate ${plan}, ${cap} kW cap)`);
  for (const r of res.runs) {
    console.log(
      `  ${r.name.padEnd(20)} ${String(r.startHour).padStart(2, "0")}:00-${String(r.endHour).padStart(2, "0")}:00  cost $${r.costUsd.toFixed(2)}  saved $${r.savingsUsd.toFixed(2)}`,
    );
  }
  console.log(`  Total savings vs earliest start: $${res.totalSavingsUsd.toFixed(2)}`);
}

function cmdSweep(args: string[]): void {
  const date = getFlag(args, "--date", "2026-07-15");
  const plan = getFlag(args, "--plan", "194") as TodPlanId;
  const supply = Number(getFlag(args, "--supply", "0.139822"));
  const holidays = federalHolidays(Number(date.slice(0, 4)));
  const prices = Array.from({ length: 24 }, (_, h) =>
    replayPriceUsdPerKwh(`${date}T${String(h).padStart(2, "0")}:00`, plan, supply, holidays),
  );
  const rows = sweepBatterySizes(prices, defaultBaseLoad(), [5, 10, 13.5, 20], [0.85, 0.9, 0.95]);
  console.log(`Battery size sweep (${date}, Rate ${plan}, supply $${supply.toFixed(6)}/kWh)`);
  for (const r of rows) {
    console.log(
      `  ${r.capacityKwh.toFixed(1).padStart(4)} kWh  RTE ${(r.roundTripEfficiency * 100).toFixed(0)}%  gross $${r.grossSavingsUsd.toFixed(3)}  net $${r.netSavingsUsd.toFixed(3)}  annualized $${r.annualizedNetUsd.toFixed(2)}`,
    );
  }
}

function cmdSolar(args: string[]): void {
  const date = getFlag(args, "--date", "2026-07-15");
  const plan = getFlag(args, "--plan", "194") as TodPlanId;
  const supply = Number(getFlag(args, "--supply", "0.139822"));
  const solarKw = Number(getFlag(args, "--solar-kw", "6.0"));
  const capacityKwh = Number(getFlag(args, "--kwh", "13.5"));
  const res = runSolarBatteryPreset(
    date,
    plan,
    supply,
    defaultBaseLoad(),
    { systemKw: solarKw, cloudFactor: 0.85 },
    {
      capacityKwh,
      maxChargeKw: 5.0,
      maxDischargeKw: 5.0,
      roundTripEfficiency: 0.9,
      degradationUsdPerKwh: 0.02,
      allowGridExport: false,
    },
  );
  console.log(`Solar + Battery preset (${date}, Rate ${plan}, ${solarKw} kW solar, ${capacityKwh} kWh battery)`);
  console.log(`  Baseline daily energy: $${res.baselineBillUsd.toFixed(2)}`);
  console.log(`  Solar only:            $${res.solarOnlyBillUsd.toFixed(2)} (self-consumed ${res.selfConsumptionPct.toFixed(1)}%)`);
  console.log(`  Solar + Battery:       $${res.solarPlusBatteryBillUsd.toFixed(2)} (net battery saving $${res.batteryNetSavingsUsd.toFixed(3)}/day)`);
  console.log(`  Assumptions:           ${res.assumptions}`);
}

function cmdReport(args: string[]): void {
  const date = getFlag(args, "--date", "2026-07-15");
  const plan = getFlag(args, "--plan", "194") as TodPlanId;
  const supply = Number(getFlag(args, "--supply", "0.139822"));
  const out = path.resolve(getFlag(args, "--out", "report.html"));
  writeSummaryReportFile(out, {
    date,
    plan,
    supplyUsdPerKwh: supply,
    capacityKwh: Number(getFlag(args, "--kwh", "13.5")),
    powerKw: Number(getFlag(args, "--kw", "5.0")),
    roundTripEfficiency: Number(getFlag(args, "--rte", "0.90")),
    degradationUsdPerKwh: Number(getFlag(args, "--deg", "0.02")),
    solarKw: Number(getFlag(args, "--solar-kw", "6.0")),
  });
  console.log(`Wrote standalone summary report to ${out}`);
}

function main(): void {
  const args = process.argv.slice(2);
  const cmd = args[0] ?? "bills";
  const rest = args.slice(1);
  if (cmd === "bills") {
    cmdBills();
  } else if (cmd === "price") {
    cmdPrice(rest);
  } else if (cmd === "battery") {
    cmdBattery(rest);
  } else if (cmd === "schedule") {
    cmdSchedule(rest);
  } else if (cmd === "sweep") {
    cmdSweep(rest);
  } else if (cmd === "solar") {
    cmdSolar(rest);
  } else if (cmd === "report") {
    cmdReport(rest);
  } else {
    console.log("Usage: wattwise-calc <bills|price|battery|schedule|sweep|solar|report> [options]");
    process.exitCode = 1;
  }
}

main();
