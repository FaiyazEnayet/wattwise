package com.wattwise.tariff;

import com.wattwise.data.CsvReader;
import com.wattwise.rates.FederalHolidays;

import java.io.IOException;
import java.nio.file.Path;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.time.YearMonth;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;

/**
 * Tariff assumption sweep (E2): compares alternative plans (Rate 180, Rate 195)
 * against the standardized Rate 194 control across documented supply rates.
 *
 * Ports {@code src/wattwise/tariff_sweep.py} with 1:1 math parity.
 */
public final class TariffSweep {

    public static final String CONTROL_PLAN = "194";
    public static final List<String> ALTERNATIVE_PLANS = List.of("180", "195");
    public static final List<String> PLANS = List.of("180", "194", "195");

    public static final double DEFAULT_SUPPLY = 0.139822;
    public static final double[] PUBLISHED_SUPPLY_SCALARS = {0.139822, 0.1392};
    public static final double SERVICE_USD_PER_DAY = 0.56;
    public static final double NEAR_TIE_USD = 10.0;

    // Schedule 2026.1 standardized rate table: {delivery, supplyMultiplier}.
    private static final double[] R194_SUMMER_PEAK = {0.2217, 1.9505};
    private static final double[] R194_SUMMER_OFFPEAK = {0.1093, 0.83};
    private static final double[] R194_NONSUMMER_PEAK = {0.1885, 2.134};
    private static final double[] R194_NONSUMMER_OFFPEAK = {0.0929, 0.83};

    private static final double[] R195_SUMMER_PEAK = {0.2979, 1.7419};
    private static final double[] R195_SUMMER_OFFPEAK = {0.1388, 1.0};
    private static final double[] R195_SUMMER_NIGHT = {0.0452, 0.6};
    private static final double[] R195_NONSUMMER_PEAK = {0.244, 1.9688};
    private static final double[] R195_NONSUMMER_OFFPEAK = {0.0929, 1.0};
    private static final double[] R195_NONSUMMER_NIGHT = {0.045, 0.6};

    private static final double R180_DELIVERY = 0.1064;
    private static final double R180_SUMMER_HIGH = 0.1348;
    private static final double R180_TIER_KWH = 250.0;

    public static final List<String> CAVEATS = List.of(
        "Standardized 2026 delivery schedule replay; energy and service subtotal only.",
        "Taxes, adjustments, and billing-cycle tier proration are excluded; enrollment eligibility for Rate 180 and Rate 195 applies.",
        "Differentials are conditional on the supply assumption shown; no figure here is a promised saving.",
        "The control is the current standardized Rate 194 at the base supply $0.139822/kWh."
    );

    public record MonthLoad(
        String month,
        int days,
        boolean summer,
        double peakKwh,
        double offpeakKwh,
        double nightKwh
    ) {
        public double totalKwh() {
            return peakKwh + offpeakKwh + nightKwh;
        }
    }

    public record IntervalPoint(LocalDateTime timestamp, double kwh) {}

    public record MonthlyRow(
        String month,
        double controlUsd,
        double alternativeUsd,
        double differentialUsd,
        double regretUsd
    ) {}

    public record SupplyResult(
        double supplyUsdPerKwh,
        double annualControlUsd,
        double annualAlternativeUsd,
        double annualDifferentialUsd,
        double annualRegretUsd,
        List<MonthlyRow> monthly
    ) {}

    public record PlanSweepResult(
        List<SupplyResult> bySupply,
        Double breakEvenSupplyUsdPerKwh,
        boolean breakEvenInDocumentedRange,
        double worstCaseRegretUsd,
        double maxMonthlyRegretUsd,
        Double peakShareThresholdAtBaseSupply,
        boolean recommendsReview,
        String reviewReason
    ) {}

    public record SweepResult(
        String control,
        double baseSupplyUsdPerKwh,
        List<Double> supplyGridUsdPerKwh,
        double serviceUsdPerDay,
        List<String> caveats,
        Map<String, PlanSweepResult> plans,
        String recommendation,
        String recommendationReason
    ) {}

    private TariffSweep() {}

    public static List<Double> documentedSupplyGrid(Path detailsCsvPath) throws IOException {
        List<Map<String, String>> rows = CsvReader.read(detailsCsvPath);
        Set<Double> grid = new TreeSet<>();
        for (Map<String, String> row : rows) {
            double supplyUsd = Double.parseDouble(row.get("supply_usd").trim());
            double kwh = Double.parseDouble(row.get("kwh").trim());
            if (kwh > 0.0 && Double.isFinite(supplyUsd)) {
                double rate = supplyUsd / kwh;
                if (Double.isFinite(rate) && rate > 0.0) {
                    grid.add(rate);
                }
            }
        }
        for (double scalar : PUBLISHED_SUPPLY_SCALARS) {
            grid.add(scalar);
        }
        if (grid.isEmpty()) {
            throw new IllegalArgumentException("documented supply grid must be positive and finite");
        }
        for (double v : grid) {
            if (!Double.isFinite(v) || v <= 0.0) {
                throw new IllegalArgumentException("documented supply grid must be positive and finite");
            }
        }
        return new ArrayList<>(grid);
    }

    public static double monthlyEnergyCost(
        double peakKwh,
        double offpeakKwh,
        double nightKwh,
        boolean summer,
        String plan,
        double supply
    ) {
        validatePlan(plan);
        validateSupply(supply);
        validateKwh(peakKwh, "peak_kwh");
        validateKwh(offpeakKwh, "offpeak_kwh");
        validateKwh(nightKwh, "night_kwh");

        if ("194".equals(plan)) {
            double[] pk = summer ? R194_SUMMER_PEAK : R194_NONSUMMER_PEAK;
            double[] op = summer ? R194_SUMMER_OFFPEAK : R194_NONSUMMER_OFFPEAK;
            return peakKwh * (pk[0] + pk[1] * supply)
                + (offpeakKwh + nightKwh) * (op[0] + op[1] * supply);
        }
        if ("195".equals(plan)) {
            double[] nt = summer ? R195_SUMMER_NIGHT : R195_NONSUMMER_NIGHT;
            double[] pk = summer ? R195_SUMMER_PEAK : R195_NONSUMMER_PEAK;
            double[] op = summer ? R195_SUMMER_OFFPEAK : R195_NONSUMMER_OFFPEAK;
            return nightKwh * (nt[0] + nt[1] * supply)
                + peakKwh * (pk[0] + pk[1] * supply)
                + offpeakKwh * (op[0] + op[1] * supply);
        }
        double total = peakKwh + offpeakKwh + nightKwh;
        double delivery;
        if (summer) {
            double low = Math.min(total, R180_TIER_KWH);
            double high = Math.max(total - R180_TIER_KWH, 0.0);
            delivery = low * R180_DELIVERY + high * R180_SUMMER_HIGH;
        } else {
            delivery = total * R180_DELIVERY;
        }
        return delivery + total * supply;
    }

    public static List<MonthLoad> monthlyProfileFromIntervals(
        List<IntervalPoint> intervals,
        LocalDateTime start,
        LocalDateTime end
    ) {
        if (!start.isBefore(end)) {
            throw new IllegalArgumentException("interval range must be non-empty");
        }
        Map<YearMonth, List<IntervalPoint>> grouped = new TreeMap<>();
        for (IntervalPoint p : intervals) {
            if (!p.timestamp().isBefore(start) && p.timestamp().isBefore(end)) {
                grouped.computeIfAbsent(YearMonth.from(p.timestamp()), k -> new ArrayList<>()).add(p);
            }
        }
        if (grouped.isEmpty()) {
            throw new IllegalArgumentException("no intervals in the requested range");
        }
        List<MonthLoad> rows = new ArrayList<>();
        for (Map.Entry<YearMonth, List<IntervalPoint>> e : grouped.entrySet()) {
            YearMonth ym = e.getKey();
            double peak = 0.0;
            double night = 0.0;
            double total = 0.0;
            Set<LocalDate> dates = new TreeSet<>();
            for (IntervalPoint p : e.getValue()) {
                dates.add(p.timestamp().toLocalDate());
                total += p.kwh();
                if (FederalHolidays.isPeakHour(p.timestamp())) {
                    peak += p.kwh();
                }
                int hour = p.timestamp().getHour();
                if (hour >= 22 || hour < 6) {
                    night += p.kwh();
                }
            }
            double offpeak = total - peak - night;
            if (offpeak < -1e-6) {
                throw new IllegalArgumentException("peak and night shares exceed the month total");
            }
            int m = ym.getMonthValue();
            boolean summer = (m == 6 || m == 7 || m == 8 || m == 9);
            rows.add(new MonthLoad(
                String.format("%04d-%02d", ym.getYear(), m),
                dates.size(),
                summer,
                peak,
                Math.max(offpeak, 0.0),
                night
            ));
        }
        return rows;
    }

    public static double annualEnergyCost(List<MonthLoad> months, String plan, double supply) {
        validatePlan(plan);
        validateSupply(supply);
        validateMonths(months);
        double sum = 0.0;
        for (MonthLoad row : months) {
            sum += monthlyEnergyCost(row.peakKwh(), row.offpeakKwh(), row.nightKwh(), row.summer(), plan, supply);
        }
        return sum;
    }

    public static double annualDifferentialUsd(List<MonthLoad> months, String plan, double supply) {
        validateAlternative(plan);
        return annualEnergyCost(months, plan, supply) - annualEnergyCost(months, CONTROL_PLAN, supply);
    }

    private static List<MonthLoad> withPeakShare(List<MonthLoad> months, double peakShare) {
        List<MonthLoad> rebuilt = new ArrayList<>(months.size());
        for (MonthLoad row : months) {
            double total = row.totalKwh();
            double peak = total * peakShare;
            double offpeak = total - peak - row.nightKwh();
            if (offpeak < -1e-9) {
                throw new IllegalArgumentException("peak share exceeds the non-night load");
            }
            rebuilt.add(new MonthLoad(row.month(), row.days(), row.summer(), peak, Math.max(offpeak, 0.0), row.nightKwh()));
        }
        return rebuilt;
    }

    private static double annualDiffWithPeakShare(List<MonthLoad> months, String plan, double supply, Double peakShare) {
        List<MonthLoad> use = (peakShare == null) ? months : withPeakShare(months, peakShare);
        return annualEnergyCost(use, plan, supply) - annualEnergyCost(use, CONTROL_PLAN, supply);
    }

    public static Double breakEvenSupply(List<MonthLoad> months, String plan) {
        validateAlternative(plan);
        validateMonths(months);
        double atZero = annualDiffWithPeakShare(months, plan, 0.0, null);
        double slope = annualDiffWithPeakShare(months, plan, 1.0, null) - atZero;
        if (slope == 0.0) {
            return null;
        }
        return -atZero / slope;
    }

    public static Double peakShareThreshold(List<MonthLoad> months, String plan, double supply) {
        validateAlternative(plan);
        validateSupply(supply);
        validateMonths(months);
        double pMax = Double.POSITIVE_INFINITY;
        boolean anyPositive = false;
        for (MonthLoad row : months) {
            double total = row.totalKwh();
            if (total > 0.0) {
                anyPositive = true;
                double cap = 1.0 - row.nightKwh() / total;
                if (cap < pMax) {
                    pMax = cap;
                }
            }
        }
        if (!anyPositive || pMax <= 0.0) {
            return null;
        }
        double atZero = annualDiffWithPeakShare(months, plan, supply, 0.0);
        double slope = (annualDiffWithPeakShare(months, plan, supply, pMax) - atZero) / pMax;
        if (slope == 0.0) {
            return null;
        }
        double threshold = -atZero / slope;
        return (threshold >= 0.0 && threshold <= pMax) ? threshold : null;
    }

    public static SweepResult sweepTariffAssumptions(
        List<MonthLoad> months,
        List<String> plans,
        List<Double> supplyGrid,
        double baseSupply,
        double servicePerDay
    ) {
        validateMonths(months);
        for (String plan : plans) {
            validateAlternative(plan);
        }
        validateSupply(baseSupply);
        if (!Double.isFinite(servicePerDay) || servicePerDay < 0.0) {
            throw new IllegalArgumentException("service charge must be finite and nonnegative");
        }
        List<Double> grid = new ArrayList<>(supplyGrid);
        grid.sort(Double::compareTo);
        if (grid.isEmpty()) {
            throw new IllegalArgumentException("supply grid must be positive and finite");
        }
        for (double v : grid) {
            if (!Double.isFinite(v) || v <= 0.0) {
                throw new IllegalArgumentException("supply grid must be positive and finite");
            }
        }

        Map<String, PlanSweepResult> planResults = new LinkedHashMap<>();
        List<String> reviewPlans = new ArrayList<>();
        for (String plan : plans) {
            List<SupplyResult> bySupply = new ArrayList<>();
            double worstRegret = 0.0;
            double maxMonthly = 0.0;
            boolean winsAnywhere = false;
            for (double supply : grid) {
                List<MonthlyRow> monthlyRows = new ArrayList<>();
                double annualControl = 0.0;
                double annualAlt = 0.0;
                double annualRegret = 0.0;
                for (MonthLoad row : months) {
                    double controlEnergy = monthlyEnergyCost(
                        row.peakKwh(), row.offpeakKwh(), row.nightKwh(), row.summer(), CONTROL_PLAN, supply);
                    double altEnergy = monthlyEnergyCost(
                        row.peakKwh(), row.offpeakKwh(), row.nightKwh(), row.summer(), plan, supply);
                    double service = row.days() * servicePerDay;
                    double control = controlEnergy + service;
                    double alternative = altEnergy + service;
                    double differential = alternative - control;
                    double regret = Math.max(differential, 0.0);
                    monthlyRows.add(new MonthlyRow(row.month(), control, alternative, differential, regret));
                    annualControl += control;
                    annualAlt += alternative;
                    annualRegret += regret;
                    if (regret > maxMonthly) {
                        maxMonthly = regret;
                    }
                }
                double annualDiff = annualAlt - annualControl;
                if (annualDiff < 0.0) {
                    winsAnywhere = true;
                }
                if (annualRegret > worstRegret) {
                    worstRegret = annualRegret;
                }
                bySupply.add(new SupplyResult(supply, annualControl, annualAlt, annualDiff, annualRegret, monthlyRows));
            }
            Double breakEven = breakEvenSupply(months, plan);
            boolean inRange = breakEven != null && breakEven >= grid.get(0) && breakEven <= grid.get(grid.size() - 1);
            double baseDiff = annualDiffWithPeakShare(months, plan, baseSupply, null);
            boolean nearTie = Math.abs(baseDiff) <= NEAR_TIE_USD;
            Double threshold = peakShareThreshold(months, plan, baseSupply);
            boolean review = inRange || winsAnywhere || nearTie;
            String reason;
            if (inRange) {
                reason = String.format(
                    "Rate %s ties Rate 194 at a supply of $%.4f/kWh, inside the documented range $%.4f-$%.4f/kWh, so the choice depends on the supply assumption and is worth reviewing.",
                    plan, breakEven, grid.get(0), grid.get(grid.size() - 1));
            } else if (winsAnywhere) {
                reason = String.format(
                    "Rate %s costs less than Rate 194 at some documented supply values (annual differential $%,.2f at the base supply), so the choice is worth reviewing; the figure is conditional on the supply assumption.",
                    plan, baseDiff);
            } else if (nearTie) {
                reason = String.format(
                    "Rate %s is within $%.2f a year of Rate 194 at the base supply ($%,.2f), so the choice is load-shape sensitive and worth reviewing.",
                    plan, NEAR_TIE_USD, baseDiff);
            } else {
                reason = String.format(
                    "Rate 194 costs less than Rate %s at every documented supply value and by more than $%.2f a year at the base supply ($%,.2f).",
                    plan, NEAR_TIE_USD, baseDiff);
            }
            if (review) {
                reviewPlans.add(plan);
            }
            planResults.put(plan, new PlanSweepResult(
                bySupply, breakEven, inRange, worstRegret, maxMonthly, threshold, review, reason
            ));
        }

        String recommendation;
        String recommendationReason;
        if (!reviewPlans.isEmpty()) {
            recommendation = "review";
            List<String> labeled = new ArrayList<>();
            for (String p : reviewPlans) {
                labeled.add("Rate " + p);
            }
            recommendationReason = "Review " + String.join(", ", labeled)
                + " against the Rate 194 control: the choice turns on the supply assumption or the load shape, under the caveats below.";
        } else {
            recommendation = "stay";
            recommendationReason = "Rate 194 costs less than every alternative at every documented supply value by a clear margin; no review is indicated under the documented assumptions.";
        }
        return new SweepResult(CONTROL_PLAN, baseSupply, grid, servicePerDay, CAVEATS, planResults, recommendation, recommendationReason);
    }

    private static void validateSupply(double supply) {
        if (!Double.isFinite(supply) || supply < 0.0) {
            throw new IllegalArgumentException("Supply rate must be finite and nonnegative");
        }
    }

    private static void validatePlan(String plan) {
        if (!PLANS.contains(plan)) {
            throw new IllegalArgumentException("Unknown plan '" + plan + "'; expected one of 180, 194, 195");
        }
    }

    private static void validateAlternative(String plan) {
        validatePlan(plan);
        if (CONTROL_PLAN.equals(plan)) {
            throw new IllegalArgumentException("the control plan cannot be an alternative");
        }
    }

    private static void validateKwh(double value, String name) {
        if (!Double.isFinite(value) || value < 0.0) {
            throw new IllegalArgumentException(name + " must be finite and nonnegative");
        }
    }

    private static void validateMonths(List<MonthLoad> months) {
        if (months == null || months.isEmpty()) {
            throw new IllegalArgumentException("sweep needs at least one month");
        }
        for (MonthLoad row : months) {
            if (row.days() <= 0) {
                throw new IllegalArgumentException("month days must be positive");
            }
            validateKwh(row.peakKwh(), "peak_kwh");
            validateKwh(row.offpeakKwh(), "offpeak_kwh");
            validateKwh(row.nightKwh(), "night_kwh");
        }
    }
}
