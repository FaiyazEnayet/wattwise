export type ReplayPlanId = "180" | "194" | "195";
export type TodPlanId = "194" | "195";
export type Season = "summer" | "nonsummer";
export type TodBucket = "peak" | "offpeak" | "night";

export interface RateCell {
  delivery: number;
  supply_multiplier: number;
}

export interface Plan180Config {
  delivery: number;
  summer_high_delivery: number;
  tier_kwh: number;
}

export interface Plan194SeasonConfig {
  peak: RateCell;
  offpeak: RateCell;
}

export interface Plan195SeasonConfig extends Plan194SeasonConfig {
  night: RateCell;
}

export interface TariffSchedule {
  version: string;
  effective_from: string;
  effective_to: string | null;
  service_usd_per_day: number;
  base_supply_usd_per_kwh: number;
  summer_months: number[];
  peak_hours: {
    start: number;
    end: number;
    weekdays: number[];
    exclude_federal_holidays: boolean;
  };
  night_hours: {
    start: number;
    end: number;
  };
  plans: {
    "180": Plan180Config;
    "194": {
      summer: Plan194SeasonConfig;
      nonsummer: Plan194SeasonConfig;
    };
    "195": {
      summer: Plan195SeasonConfig;
      nonsummer: Plan195SeasonConfig;
    };
  };
  source: string;
  notes?: string[];
}

export interface TimestampOptions {
  allowUnresolvedDst?: boolean;
}

export interface IntervalSeries {
  timestamps: string[];
  kwh: number[];
}

export interface RepricePlanSummary {
  plan: ReplayPlanId;
  energyUsd: number;
  fixedUsd: number;
  totalUsd: number;
  monthlyEnergyUsd: number[];
}

export interface SensitivityPoint {
  supplyUsdPerKwh: number;
  annualControlUsd: number;
  annualAlternativeUsd: number;
  annualDifferentialUsd: number;
  monthsAlternativeWins: number;
  monthsAlternativeLoses: number;
  monthlyDifferentialUsd: number[];
}

export interface PlanSensitivity {
  label: "eligibility-dependent";
  bySupply: SensitivityPoint[];
  breakEvenSupplyUsdPerKwh: number | null;
  breakEvenInDocumentedRange: boolean;
  crossingDirection: "alternative_wins_above" | "alternative_wins_below" | null;
  tariffVersion: string;
  source: string;
  sourceDate: string;
}

export interface DetailedBillRow {
  period_start: string;
  period_end: string;
  bill_date: string;
  days: number;
  kwh: number;
  peak_kwh: number;
  offpeak_kwh: number;
  basic_daily_rate: number;
  basic_usd: number;
  mfc_rate: number;
  mfc_usd: number;
  del_peak_rate: number;
  del_offpeak_rate: number;
  sup_peak_rate: number;
  sup_offpeak_rate: number;
  delivery_usd: number;
  supply_usd: number;
  der_rate: number;
  der_usd: number;
  other_taxes_usd: number;
  taxes_usd: number;
  bill_usd: number;
}

export interface BillReconciliationRow {
  billDate: string;
  period: string;
  actualUsd: number;
  reconstructedUsd: number;
  errorUsd: number;
}

export interface BillReconciliationSummary {
  method: "csv_rounded_lines" | "per_kwh_rates";
  billCount: number;
  maxAbsErrorUsd: number;
  worstBillDate: string;
  rows: BillReconciliationRow[];
}

export interface PeriodTariffInput {
  periodStart: string;
  periodEnd: string;
  days: number;
  billedUsd?: number | null;
  costsByTariff: Record<string, number>;
  energyByTariff: Record<string, number>;
  fixedByTariff: Record<string, number>;
}

export type GuardStatus = "passed" | "failed" | "unverified";

export interface BatteryConfig {
  capacityKwh: number;
  maxChargeKw: number;
  maxDischargeKw: number;
  roundTripEfficiency: number;
  minSocFraction?: number;
  maxSocFraction?: number;
  initialSocFraction?: number;
  degradationUsdPerKwh?: number;
  allowGridExport?: boolean;
}

export interface BatterySlotResult {
  index: number;
  timestamp?: string;
  priceUsdPerKwh: number;
  baseLoadKwh: number;
  chargeKwh: number;
  dischargeKwh: number;
  netGridKwh: number;
  socKwh: number;
  socFraction: number;
  baselineCostUsd: number;
  adjustedCostUsd: number;
}

export interface BatteryScheduleResult {
  slotHours: number;
  slots: BatterySlotResult[];
  totalChargedKwh: number;
  totalDischargedKwh: number;
  efficiencyLossKwh: number;
  finalSocKwh: number;
  baselineCostUsd: number;
  adjustedEnergyCostUsd: number;
  grossSavingsUsd: number;
  degradationCostUsd: number;
  netSavingsUsd: number;
  equivalentCycles: number;
  effectiveRoundTripEfficiency: number;
}
