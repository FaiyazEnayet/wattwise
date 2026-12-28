import type { BatterySlotResult } from "../types";

function esc(value: string): string {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

export interface PriceChartOptions {
  width?: number;
  height?: number;
  title?: string;
}

/**
 * Generates a standalone SVG chart of 24-hour marginal electricity prices
 * with peak (15:00-19:00) and night (22:00-06:00) window shading.
 */
export function renderHourlyPriceSvg(
  pricesUsdPerKwh: readonly number[],
  options?: PriceChartOptions,
): string {
  const width = options?.width ?? 680;
  const height = options?.height ?? 220;
  const padL = 52;
  const padR = 16;
  const padT = 26;
  const padB = 34;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;
  const n = Math.max(1, pricesUsdPerKwh.length);
  const maxP = Math.max(0.1, ...pricesUsdPerKwh) * 1.12;
  const stepX = plotW / n;

  const yOf = (p: number): number => padT + plotH - (p / maxP) * plotH;

  const bars = pricesUsdPerKwh
    .map((p, h) => {
      const x = padL + h * stepX + 1.5;
      const bw = Math.max(2, stepX - 3);
      const y = yOf(p);
      const bh = Math.max(0, padT + plotH - y);
      const fill =
        h >= 15 && h < 19 ? "#d9534f" : h >= 22 || h < 6 ? "#1b7a6e" : "#3a7ca5";
      return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="2" fill="${fill}"><title>${String(h).padStart(2, "0")}:00: $${p.toFixed(4)}/kWh</title></rect>`;
    })
    .join("");

  const xLabels = [0, 3, 6, 9, 12, 15, 18, 21, 23]
    .filter((h) => h < n)
    .map((h) => {
      const x = padL + (h + 0.5) * stepX;
      return `<text x="${x.toFixed(1)}" y="${(height - 10).toFixed(1)}" text-anchor="middle" font-size="11" fill="#5c6670">${String(h).padStart(2, "0")}:00</text>`;
    })
    .join("");

  const yTicks = [0, 0.5, 1]
    .map((frac) => {
      const val = maxP * frac;
      const y = yOf(val);
      return `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${width - padR}" y2="${y.toFixed(1)}" stroke="#e3e8ee" stroke-width="1"/><text x="${padL - 6}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="#5c6670">$${val.toFixed(2)}</text>`;
    })
    .join("");

  const title = esc(options?.title ?? "Hourly Marginal Price ($/kWh)");
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="${title}" style="width:100%;height:auto;font-family:system-ui,-apple-system,sans-serif">
  <text x="${padL}" y="17" font-size="13" font-weight="600" fill="#1f2933">${title}</text>
  ${yTicks}
  ${bars}
  ${xLabels}
</svg>`;
}

/**
 * Generates a standalone SVG chart showing battery state of charge (%) and
 * charge/discharge energy per slot.
 */
export function renderBatteryDispatchSvg(
  slots: readonly BatterySlotResult[],
  options?: PriceChartOptions,
): string {
  const width = options?.width ?? 680;
  const height = options?.height ?? 240;
  const padL = 52;
  const padR = 16;
  const padT = 26;
  const padB = 34;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;
  const n = Math.max(1, slots.length);
  const stepX = plotW / n;

  const ySoc = (frac: number): number => padT + plotH - Math.max(0, Math.min(1, frac)) * plotH;
  const maxFlow = Math.max(0.5, ...slots.map((s) => Math.max(s.chargeKwh, s.dischargeKwh)));

  const flowBars = slots
    .map((s, i) => {
      const x = padL + i * stepX + 2;
      const bw = Math.max(2, stepX - 4);
      const out: string[] = [];
      if (s.chargeKwh > 1e-6) {
        const h = (s.chargeKwh / maxFlow) * (plotH * 0.45);
        out.push(
          `<rect x="${x.toFixed(1)}" y="${(padT + plotH - h).toFixed(1)}" width="${bw.toFixed(1)}" height="${h.toFixed(1)}" fill="#2a9d8f" opacity="0.65"><title>Slot ${i}: charge ${s.chargeKwh.toFixed(2)} kWh</title></rect>`,
        );
      }
      if (s.dischargeKwh > 1e-6) {
        const h = (s.dischargeKwh / maxFlow) * (plotH * 0.45);
        out.push(
          `<rect x="${x.toFixed(1)}" y="${(padT + plotH - h).toFixed(1)}" width="${bw.toFixed(1)}" height="${h.toFixed(1)}" fill="#e76f51" opacity="0.72"><title>Slot ${i}: discharge ${s.dischargeKwh.toFixed(2)} kWh</title></rect>`,
        );
      }
      return out.join("");
    })
    .join("");

  const socPoints = slots
    .map((s, i) => `${(padL + (i + 0.5) * stepX).toFixed(1)},${ySoc(s.socFraction).toFixed(1)}`)
    .join(" ");

  const grid = [0, 0.5, 1]
    .map((f) => {
      const y = ySoc(f);
      return `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${width - padR}" y2="${y.toFixed(1)}" stroke="#e3e8ee" stroke-width="1"/><text x="${padL - 6}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="#5c6670">${Math.round(f * 100)}%</text>`;
    })
    .join("");

  const xLabels = [0, 3, 6, 9, 12, 15, 18, 21, 23]
    .filter((h) => h < n)
    .map((h) => {
      const x = padL + (h + 0.5) * stepX;
      return `<text x="${x.toFixed(1)}" y="${(height - 10).toFixed(1)}" text-anchor="middle" font-size="11" fill="#5c6670">${String(h).padStart(2, "0")}:00</text>`;
    })
    .join("");

  const title = esc(options?.title ?? "Battery SoC (%) and Charge/Discharge Flow");
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="${title}" style="width:100%;height:auto;font-family:system-ui,-apple-system,sans-serif">
  <text x="${padL}" y="17" font-size="13" font-weight="600" fill="#1f2933">${title}</text>
  ${grid}
  ${flowBars}
  <polyline fill="none" stroke="#1f2933" stroke-width="2.2" points="${socPoints}"/>
  ${xLabels}
</svg>`;
}

export interface ComparisonBarItem {
  label: string;
  valueUsd: number;
  highlight?: boolean;
}

/**
 * Generates a compact horizontal bar SVG comparing tariff totals or Shapley factors.
 */
export function renderComparisonBarsSvg(
  items: readonly ComparisonBarItem[],
  title = "Cost Comparison ($)",
): string {
  const width = 680;
  const rowH = 34;
  const padT = 32;
  const padB = 18;
  const padL = 175;
  const padR = 76;
  const height = padT + Math.max(1, items.length) * rowH + padB;
  const plotW = width - padL - padR;
  const maxAbs = Math.max(1, ...items.map((d) => Math.abs(d.valueUsd)));

  const rows = items
    .map((item, idx) => {
      const y = padT + idx * rowH;
      const bw = Math.max(2, (Math.abs(item.valueUsd) / maxAbs) * plotW);
      const fill = item.highlight ? "#1b7a6e" : item.valueUsd < 0 ? "#2a9d8f" : "#3a7ca5";
      return `<text x="${padL - 10}" y="${y + 18}" text-anchor="end" font-size="12" fill="#1f2933">${esc(item.label)}</text>
      <rect x="${padL}" y="${y + 6}" width="${bw.toFixed(1)}" height="18" rx="3" fill="${fill}"/>
      <text x="${(padL + bw + 8).toFixed(1)}" y="${y + 19}" font-size="12" font-weight="600" fill="#1f2933">$${item.valueUsd.toFixed(2)}</text>`;
    })
    .join("");

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(title)}" style="width:100%;height:auto;font-family:system-ui,-apple-system,sans-serif">
  <text x="16" y="20" font-size="13" font-weight="600" fill="#1f2933">${esc(title)}</text>
  ${rows}
</svg>`;
}
