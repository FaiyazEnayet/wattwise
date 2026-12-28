import {
  DEFAULT_HOUSEHOLD_APPLIANCES,
  planMultiApplianceDay,
  runSolarBatteryPreset,
  estimateBatterySchedule,
  federalHolidays,
  loadDefaultTariffSchedule,
  loadDetailedBills,
  reconcileCsvBillLines,
  reconcilePerKwhRates,
  replayPriceUsdPerKwh,
  renderBatteryDispatchSvg,
  renderHourlyPriceSvg,
  renderComparisonBarsSvg,
} from "../index";
import * as fs from "node:fs";
import * as path from "node:path";
import type { TodPlanId } from "../types";

export interface ReportBundleOptions {
  date: string;
  plan: TodPlanId;
  supplyUsdPerKwh: number;
  capacityKwh: number;
  powerKw: number;
  roundTripEfficiency: number;
  degradationUsdPerKwh: number;
  solarKw: number;
}

/**
 * Renders a self-contained static HTML summary report from the TypeScript engine
 * without touching docs/dashboard.html or dashboard_ui/.
 */
export function buildInteractiveSummaryHtml(opts: ReportBundleOptions): string {
  const year = Number(opts.date.slice(0, 4));
  const holidays = federalHolidays(year);
  const schedule = loadDefaultTariffSchedule();
  const prices = Array.from({ length: 24 }, (_, h) =>
    replayPriceUsdPerKwh(`${opts.date}T${String(h).padStart(2, "0")}:00`, opts.plan, opts.supplyUsdPerKwh, holidays, undefined, schedule),
  );
  const baseLoad = Array.from({ length: 24 }, (_, h) => (h >= 15 && h < 21 ? 1.8 : 0.7));

  const battery = estimateBatterySchedule(
    prices,
    {
      capacityKwh: opts.capacityKwh,
      maxChargeKw: opts.powerKw,
      maxDischargeKw: opts.powerKw,
      roundTripEfficiency: opts.roundTripEfficiency,
      minSocFraction: 0.1,
      maxSocFraction: 1.0,
      initialSocFraction: 0.1,
      degradationUsdPerKwh: opts.degradationUsdPerKwh,
      allowGridExport: false,
    },
    1.0,
    baseLoad,
  );

  const solarPreset = runSolarBatteryPreset(
    opts.date,
    opts.plan,
    opts.supplyUsdPerKwh,
    baseLoad,
    { systemKw: opts.solarKw, cloudFactor: 0.85 },
    {
      capacityKwh: opts.capacityKwh,
      maxChargeKw: opts.powerKw,
      maxDischargeKw: opts.powerKw,
      roundTripEfficiency: opts.roundTripEfficiency,
      degradationUsdPerKwh: opts.degradationUsdPerKwh,
      allowGridExport: false,
    },
  );

  const appPlan = planMultiApplianceDay(
    opts.date,
    opts.plan,
    opts.supplyUsdPerKwh,
    DEFAULT_HOUSEHOLD_APPLIANCES,
    baseLoad,
    12.0,
  );

  const bills = loadDetailedBills();
  const csvReconcile = reconcileCsvBillLines(bills);
  const rateReconcile = reconcilePerKwhRates(bills);

  const priceSvg = renderHourlyPriceSvg(prices, {
    title: `Rate ${opts.plan} Marginal Price on ${opts.date} (supply $${opts.supplyUsdPerKwh.toFixed(6)}/kWh)`,
  });
  const dispatchSvg = renderBatteryDispatchSvg(battery.slots, {
    title: `${opts.capacityKwh} kWh / ${opts.powerKw} kW Battery Dispatch (RTE ${(opts.roundTripEfficiency * 100).toFixed(0)}%)`,
  });
  const scenarioSvg = renderComparisonBarsSvg(
    [
      { label: "Baseline daily energy", valueUsd: solarPreset.baselineBillUsd },
      { label: `Solar only (${opts.solarKw} kW)`, valueUsd: solarPreset.solarOnlyBillUsd },
      { label: "Solar + Battery", valueUsd: solarPreset.solarPlusBatteryBillUsd, highlight: true },
    ],
    "Daily Energy Cost Comparison ($)",
  );

  const appRows = appPlan.runs
    .map(
      (r) =>
        `<tr><td>${r.name}</td><td>${String(r.startHour).padStart(2, "0")}:00-${String(r.endHour).padStart(2, "0")}:00</td><td>${r.energyKwh.toFixed(1)} kWh</td><td>$${r.costUsd.toFixed(2)}</td><td>$${r.savingsUsd.toFixed(2)}</td></tr>`,
    )
    .join("");

  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Wattwise TypeScript Tariff &amp; Battery Summary</title>
<style>
  body{font-family:system-ui,-apple-system,sans-serif;max-width:920px;margin:0 auto;padding:24px;background:#f7f9fb;color:#1f2933;line-height:1.5}
  .card{background:#fff;border:1px solid #d9e2ec;border-radius:10px;padding:18px 20px;margin-bottom:18px;box-shadow:0 1px 2px rgba(0,0,0,.04)}
  .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:12px 0}
  .stat{background:#f0f4f8;border-radius:8px;padding:12px}
  .stat .label{font-size:12px;color:#52606d}
  .stat .value{font-size:20px;font-weight:700;margin-top:4px}
  table{width:100%;border-collapse:collapse;font-size:14px}
  th,td{padding:8px 10px;border-bottom:1px solid #e3e8ee;text-align:left}
  th{color:#52606d;font-weight:600}
</style>
</head>
<body>
  <h1>Wattwise Tariff &amp; Battery Report</h1>
  <p>Schedule version <strong>${schedule.version}</strong> | Date <strong>${opts.date}</strong> | Plan <strong>Rate ${opts.plan}</strong> | Supply <strong>$${opts.supplyUsdPerKwh.toFixed(6)}/kWh</strong></p>

  <div class="card">
    <div class="grid">
      <div class="stat"><div class="label">13-bill max error (CSV lines)</div><div class="value">$${csvReconcile.maxAbsErrorUsd.toFixed(6)}</div></div>
      <div class="stat"><div class="label">13-bill max error (per-kWh rates)</div><div class="value">$${rateReconcile.maxAbsErrorUsd.toFixed(6)}</div></div>
      <div class="stat"><div class="label">Battery daily net savings</div><div class="value">$${battery.netSavingsUsd.toFixed(3)}</div></div>
      <div class="stat"><div class="label">Appliance shift savings</div><div class="value">$${appPlan.totalSavingsUsd.toFixed(3)}</div></div>
    </div>
    <p style="font-size:13px;color:#52606d;margin:8px 0 0">Bill reconciliation retains full six-decimal precision: CSV rounded dollar lines yield $${csvReconcile.maxAbsErrorUsd.toFixed(6)} max error (${csvReconcile.worstBillDate}), while per-kWh MFC/DER recomputation yields $${rateReconcile.maxAbsErrorUsd.toFixed(6)} (${rateReconcile.worstBillDate}, within half a cent).</p>
  </div>

  <div class="card">${priceSvg}</div>
  <div class="card">${dispatchSvg}</div>
  <div class="card">${scenarioSvg}</div>

  <div class="card">
    <h2 style="margin-top:0;font-size:17px">Coordinated Appliance Schedule (${appPlan.householdCapKw} kW cap)</h2>
    <table>
      <thead><tr><th>Appliance</th><th>Window</th><th>Energy</th><th>Cost</th><th>Saved vs Earliest</th></tr></thead>
      <tbody>${appRows}</tbody>
    </table>
  </div>
</body>
</html>`;
}

export function writeSummaryReportFile(outputPath: string, opts: ReportBundleOptions): void {
  fs.mkdirSync(path.dirname(outputPath), { recursive: true });
  fs.writeFileSync(outputPath, buildInteractiveSummaryHtml(opts), "utf8");
}
