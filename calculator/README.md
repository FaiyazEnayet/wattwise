# wattwise-calculator

Standalone strict TypeScript tariff, bill reconciliation, battery dispatch, and load-shifting calculator layered on top of `wattwise`'s verified PSEG Long Island rate math.

Zero runtime dependencies. Reads the repository's canonical `src/wattwise/tariff_schedule.json` and `demo/pseg_rates_detailed.csv` directly so rates and historical bills cannot drift from the Python implementation.

## Modules

- `src/tariff.ts`: Versioned `2026.1` replay pricing kernel (Rates 180, 194, 195), America/New_York DST validation, rule-based US federal holidays, summer 250 kWh tier splitting, supply-rate sensitivity with break-even crossing, and published-rate approximations (`PublishedRate180`, `PublishedRate194`).
- `src/bills.ts`: Detailed 13-bill reconstruction with both documented accounting paths preserved at full precision, plus tariff-choice guard, per-period regret, minimax regret, leave-one-period-out stability, and break-even scales.
- `src/battery.ts`: Battery dispatch estimator enforcing state-of-charge bounds, power limits, symmetric round-trip efficiency, degradation hurdle, and optional self-consumption limits. Also includes peak-to-offpeak load-shift simulation and contiguous task scheduling.
- `src/policy.ts`: Immutable `TariffPolicy` identity with SHA-256 fingerprint and `assertSamePolicy` guard matching `src/wattwise/tariff_engine.py`.
- `src/attribution.ts`: Exact 4-factor Shapley bill-change attribution and EVPI two-outcome decision value calculator.
- `src/parser.ts`: Strict interval CSV parser, period slicer, coverage checker, and daily aggregator.
- `src/optimizer.ts`: Multi-appliance daily planner under a household peak kW cap.
- `src/scenarios.ts`: Solar + battery planning preset (mirroring `src/wattwise/whatif.py` assumptions) and battery capacity/efficiency sweep.
- `src/web/charts.ts` & `src/web/report.ts`: Pure TypeScript SVG chart generators and standalone HTML summary report builder.
- `src/cli.ts`: Command-line runner for bills, pricing, battery dispatch, appliance scheduling, size sweeps, solar presets, and HTML report generation.

## Bill Reconstruction Rounding Reconciliation

Both documented reconstruction paths over the 13 detailed bills in `demo/pseg_rates_detailed.csv` are implemented and verified at six decimal places:

- CSV rounded dollar lines (`reconcileCsvBillLines`, matching `decision_analysis.py` `reconcile_bills`): maximum absolute error `$0.005136`.
- Per-kWh MFC and DER recomputation (`reconcilePerKwhRates`, matching `rates.py` `Rate194History.bill_for`): maximum absolute error `$0.004927` (`2026-04-06`, within half a cent).

## Setup and Verification

```bash
cd calculator
npm install
npm run typecheck
npm test
```

## CLI Usage

```bash
npm run cli -- bills
npm run cli -- price --timestamp 2026-07-15T16:00 --plan 194 --supply 0.139822
npm run cli -- battery --date 2026-07-15 --plan 194 --kwh 13.5 --kw 5 --rte 0.90 --deg 0.02
npm run cli -- schedule --date 2026-07-15 --plan 194 --cap 12
npm run cli -- sweep --date 2026-07-15 --plan 194
npm run cli -- solar --date 2026-07-15 --plan 194 --solar-kw 6 --kwh 13.5
npm run cli -- report --date 2026-07-15 --plan 194 --out summary.html
```

## Scope and Assumptions

- Battery dispatch and solar presets are planning estimates on declared inputs, not utility quotes or guarantees.
- The `2026.1` standardized replay schedule excludes taxes and adjustments and must not be substituted for the published-rate approximation in `src/wattwise/rates.py`.
- Dates before `2026-01-01` return `null` from `scheduleVersion`.

License: MIT
