package com.wattwise.tariff;

import com.wattwise.data.CsvReader;
import com.wattwise.rates.FederalHolidays;

import java.io.IOException;
import java.nio.file.Path;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.time.YearMonth;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * Interval-level tariff sensitivity analysis (P5): supply-rate grid,
 * exact break-even crossing, leave-one-month-out regret, monthly
 * negative-regret counts, and Rate 180 billing-period proration bounds.
 *
 * Ports {@code src/wattwise/tariff_sensitivity.py}.
 */
public final class TariffSensitivity {

    public static final String CONTROL_PLAN = "194";
    public static final List<String> ALTERNATIVE_PLANS = List.of("180", "195");
    public static final List<String> PLANS = List.of("180", "194", "195");
    public static final String SOURCE_DATE = "2026-01-01";
    public static final String TARIFF_VERSION = "2026.1";

    public static final List<String> CAVEATS = List.of(
        "Standardized 2026 delivery schedule replay (schedule 2026.1, effective 2026-01-01); energy subtotal only.",
        "Taxes, adjustments, and billing-cycle tier proration are excluded; enrollment eligibility for Rate 180 and Rate 195 applies.",
        "Alternative rates are eligibility-dependent.",
        "Differentials are conditional on the supply assumption shown; no figure here is a promised saving.",
        "Not historical alternative bills: this is a standardized counterfactual replay, not a reconstruction of actual household bills."
    );

    public record BillingPeriod(LocalDateTime start, LocalDateTime end) {}

    public record BreakEvenResult(
        Double breakEvenSupplyUsdPerKwh,
        boolean breakEvenInDocumentedRange,
        String crossingDirection,
        String axis,
        String sourceDate,
        String tariffVersion,
        Double threshold
    ) {}

    public record LomoMonthRow(String excludedMonth, double differentialExcludingMonthUsd) {}

    public record LomoResult(
        double fullDifferentialUsd,
        List<LomoMonthRow> months,
        double minDifferentialUsd,
        double maxDifferentialUsd,
        boolean conclusionStable,
        String axis,
        String sourceDate,
        String tariffVersion,
        double threshold
    ) {}

    public record NegativeRegretResult(
        int months,
        int monthsAlternativeWins,
        int monthsAlternativeLoses,
        int monthsTied,
        double worstMonthUsd,
        double bestMonthUsd,
        String axis,
        String sourceDate,
        String tariffVersion,
        double threshold
    ) {}

    public record ProrationBoundsResult(
        double calendarMonthResetUsd,
        double billingPeriodResetUsd,
        double lowerUsd,
        double upperUsd,
        double spreadUsd,
        int billingPeriodsUsed,
        String axis,
        String sourceDate,
        String tariffVersion
    ) {}

    private TariffSensitivity() {}

    public static List<BillingPeriod> documentedBillingPeriods(Path billsCsvPath) throws IOException {
        List<Map<String, String>> rows = CsvReader.read(billsCsvPath);
        List<BillingPeriod> periods = new ArrayList<>();
        for (Map<String, String> row : rows) {
            LocalDateTime start = LocalDate.parse(row.get("period_start").trim()).atStartOfDay();
            LocalDateTime end = LocalDate.parse(row.get("period_end").trim()).atStartOfDay();
            if (!start.isBefore(end)) {
                throw new IllegalArgumentException("documented billing periods must have start < end");
            }
            periods.add(new BillingPeriod(start, end));
        }
        periods.sort(Comparator.comparing(BillingPeriod::start).thenComparing(BillingPeriod::end));
        if (periods.isEmpty()) {
            throw new IllegalArgumentException("documented billing periods must be non-empty");
        }
        return periods;
    }

    /**
     * Replays 15-minute intervals under schedule 2026.1.
     * When {@code tierPeriods} is null, Rate 180 summer tier resets each calendar month;
     * otherwise it resets at each supplied billing period boundary.
     */
    public static double[] replayIntervalCosts(
        List<TariffSweep.IntervalPoint> intervals,
        String plan,
        double supply,
        List<BillingPeriod> tierPeriods
    ) {
        validatePlan(plan);
        validateSupply(supply);
        double[] costs = new double[intervals.size()];
        if ("180".equals(plan)) {
            if (tierPeriods == null) {
                Map<YearMonth, Double> monthCum = new LinkedHashMap<>();
                for (int i = 0; i < intervals.size(); i++) {
                    TariffSweep.IntervalPoint p = intervals.get(i);
                    YearMonth ym = YearMonth.from(p.timestamp());
                    boolean summer = FederalHolidays.isSummer(p.timestamp().toLocalDate());
                    if (!summer) {
                        costs[i] = TariffSweep.monthlyEnergyCost(0.0, p.kwh(), 0.0, false, "180", supply);
                    } else {
                        double prev = monthCum.getOrDefault(ym, 0.0);
                        double next = prev + p.kwh();
                        monthCum.put(ym, next);
                        double cPrev = TariffSweep.monthlyEnergyCost(0.0, prev, 0.0, true, "180", supply);
                        double cNext = TariffSweep.monthlyEnergyCost(0.0, next, 0.0, true, "180", supply);
                        costs[i] = cNext - cPrev;
                    }
                }
            } else {
                double[] periodCum = new double[tierPeriods.size()];
                for (int i = 0; i < intervals.size(); i++) {
                    TariffSweep.IntervalPoint p = intervals.get(i);
                    boolean summer = FederalHolidays.isSummer(p.timestamp().toLocalDate());
                    int idx = findPeriodIndex(tierPeriods, p.timestamp());
                    if (!summer || idx < 0) {
                        costs[i] = TariffSweep.monthlyEnergyCost(0.0, p.kwh(), 0.0, false, "180", supply);
                    } else {
                        double prev = periodCum[idx];
                        double next = prev + p.kwh();
                        periodCum[idx] = next;
                        double cPrev = TariffSweep.monthlyEnergyCost(0.0, prev, 0.0, true, "180", supply);
                        double cNext = TariffSweep.monthlyEnergyCost(0.0, next, 0.0, true, "180", supply);
                        costs[i] = cNext - cPrev;
                    }
                }
            }
            return costs;
        }

        for (int i = 0; i < intervals.size(); i++) {
            TariffSweep.IntervalPoint p = intervals.get(i);
            boolean summer = FederalHolidays.isSummer(p.timestamp().toLocalDate());
            boolean peak = FederalHolidays.isPeakHour(p.timestamp());
            int hour = p.timestamp().getHour();
            boolean night = (hour >= 22 || hour < 6);
            double pk = peak ? p.kwh() : 0.0;
            double nt = (!peak && night) ? p.kwh() : 0.0;
            double op = (!peak && !night) ? p.kwh() : 0.0;
            costs[i] = TariffSweep.monthlyEnergyCost(pk, op, nt, summer, plan, supply);
        }
        return costs;
    }

    public static Map<YearMonth, Double> monthlyCosts(
        List<TariffSweep.IntervalPoint> intervals,
        String plan,
        double supply
    ) {
        double[] costs = replayIntervalCosts(intervals, plan, supply, null);
        Map<YearMonth, Double> byMonth = new TreeMap<>();
        for (int i = 0; i < intervals.size(); i++) {
            YearMonth ym = YearMonth.from(intervals.get(i).timestamp());
            byMonth.merge(ym, costs[i], Double::sum);
        }
        return byMonth;
    }

    public static double annualDifferential(
        List<TariffSweep.IntervalPoint> intervals,
        String plan,
        double supply,
        String control
    ) {
        validateAlternative(plan);
        validateSupply(supply);
        double[] alt = replayIntervalCosts(intervals, plan, supply, null);
        double[] base = replayIntervalCosts(intervals, control, supply, null);
        double sum = 0.0;
        for (int i = 0; i < intervals.size(); i++) {
            sum += alt[i] - base[i];
        }
        return sum;
    }

    public static BreakEvenResult breakEvenCrossing(
        List<TariffSweep.IntervalPoint> intervals,
        String plan,
        List<Double> supplyGrid,
        String control
    ) {
        validateAlternative(plan);
        List<Double> grid = new ArrayList<>(supplyGrid);
        grid.sort(Double::compareTo);
        double atZero = annualDifferential(intervals, plan, 0.0, control);
        double slope = annualDifferential(intervals, plan, 1.0, control) - atZero;
        if (slope == 0.0) {
            return new BreakEvenResult(null, false, null, "supply_usd_per_kwh", SOURCE_DATE, TARIFF_VERSION, null);
        }
        double be = -atZero / slope;
        boolean inRange = be >= grid.get(0) && be <= grid.get(grid.size() - 1);
        String direction = (slope < 0.0) ? "alternative_wins_above" : "alternative_wins_below";
        return new BreakEvenResult(be, inRange, direction, "supply_usd_per_kwh", SOURCE_DATE, TARIFF_VERSION, be);
    }

    public static LomoResult leaveOneMonthOut(
        List<TariffSweep.IntervalPoint> intervals,
        String plan,
        double supply,
        String control
    ) {
        validateAlternative(plan);
        validateSupply(supply);
        double full = annualDifferential(intervals, plan, supply, control);
        Map<YearMonth, Double> altMonthly = monthlyCosts(intervals, plan, supply);
        Map<YearMonth, Double> ctrlMonthly = monthlyCosts(intervals, control, supply);
        if (altMonthly.isEmpty()) {
            throw new IllegalArgumentException("leave-one-month-out needs at least one month");
        }
        List<LomoMonthRow> rows = new ArrayList<>();
        double minDiff = Double.POSITIVE_INFINITY;
        double maxDiff = Double.NEGATIVE_INFINITY;
        boolean stable = true;
        for (YearMonth ym : altMonthly.keySet()) {
            double monthDiff = altMonthly.get(ym) - ctrlMonthly.get(ym);
            double excludedDiff = full - monthDiff;
            rows.add(new LomoMonthRow(ym.toString(), excludedDiff));
            minDiff = Math.min(minDiff, excludedDiff);
            maxDiff = Math.max(maxDiff, excludedDiff);
            if ((excludedDiff > 0.0) != (full > 0.0)) {
                stable = false;
            }
        }
        return new LomoResult(full, rows, minDiff, maxDiff, stable, "excluded_month", SOURCE_DATE, TARIFF_VERSION, 0.0);
    }

    public static NegativeRegretResult monthlyNegativeRegretCount(
        List<TariffSweep.IntervalPoint> intervals,
        String plan,
        double supply,
        String control
    ) {
        validateAlternative(plan);
        validateSupply(supply);
        Map<YearMonth, Double> altMonthly = monthlyCosts(intervals, plan, supply);
        Map<YearMonth, Double> ctrlMonthly = monthlyCosts(intervals, control, supply);
        int wins = 0;
        int loses = 0;
        int tied = 0;
        double worst = Double.NEGATIVE_INFINITY;
        double best = Double.POSITIVE_INFINITY;
        for (YearMonth ym : altMonthly.keySet()) {
            double d = altMonthly.get(ym) - ctrlMonthly.get(ym);
            if (d < 0.0) {
                wins++;
            } else if (d > 0.0) {
                loses++;
            } else {
                tied++;
            }
            worst = Math.max(worst, d);
            best = Math.min(best, d);
        }
        return new NegativeRegretResult(altMonthly.size(), wins, loses, tied, worst, best, "month", SOURCE_DATE, TARIFF_VERSION, 0.0);
    }

    public static ProrationBoundsResult prorationBounds(
        List<TariffSweep.IntervalPoint> intervals,
        String plan,
        double supply,
        List<BillingPeriod> billingPeriods
    ) {
        validatePlan(plan);
        validateSupply(supply);
        double[] cal = replayIntervalCosts(intervals, plan, supply, null);
        double calUsd = sum(cal);
        if (!"180".equals(plan) || intervals.isEmpty()) {
            return new ProrationBoundsResult(calUsd, calUsd, calUsd, calUsd, 0.0, 0, "tier_reset_convention", SOURCE_DATE, TARIFF_VERSION);
        }
        LocalDateTime minTs = intervals.stream().map(TariffSweep.IntervalPoint::timestamp).min(LocalDateTime::compareTo).orElseThrow();
        LocalDateTime maxTs = intervals.stream().map(TariffSweep.IntervalPoint::timestamp).max(LocalDateTime::compareTo).orElseThrow().plusMinutes(15);
        List<BillingPeriod> clipped = new ArrayList<>();
        for (BillingPeriod bp : billingPeriods) {
            if (bp.end().isAfter(minTs) && bp.start().isBefore(maxTs)) {
                LocalDateTime s = bp.start().isBefore(minTs) ? minTs : bp.start();
                LocalDateTime e = bp.end().isAfter(maxTs) ? maxTs : bp.end();
                clipped.add(new BillingPeriod(s, e));
            }
        }
        double billedUsd = sum(replayIntervalCosts(intervals, plan, supply, clipped));
        return new ProrationBoundsResult(
            calUsd,
            billedUsd,
            Math.min(calUsd, billedUsd),
            Math.max(calUsd, billedUsd),
            Math.abs(billedUsd - calUsd),
            clipped.size(),
            "tier_reset_convention",
            SOURCE_DATE,
            TARIFF_VERSION
        );
    }

    private static int findPeriodIndex(List<BillingPeriod> periods, LocalDateTime ts) {
        for (int i = 0; i < periods.size(); i++) {
            BillingPeriod bp = periods.get(i);
            if (!ts.isBefore(bp.start()) && ts.isBefore(bp.end())) {
                return i;
            }
        }
        return -1;
    }

    private static double sum(double[] arr) {
        double s = 0.0;
        for (double v : arr) {
            s += v;
        }
        return s;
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

    private static void validateSupply(double supply) {
        if (!Double.isFinite(supply) || supply < 0.0) {
            throw new IllegalArgumentException("Supply rate must be finite and nonnegative");
        }
    }
}
