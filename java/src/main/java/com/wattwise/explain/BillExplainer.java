package com.wattwise.explain;

import com.wattwise.data.Tariff;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.time.temporal.ChronoUnit;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Exact Shapley bill-change attribution matching src/wattwise/bill_explainer.py (5-factor,
 * 120 permutations) and dashboard_ui/decisions.js (4-factor, 24 permutations).
 */
public final class BillExplainer {
    public record Interval(LocalDateTime timestamp, double kwh) {}

    public record PeriodSummary(
            int billedDays,
            double totalKwh,
            double peakKwh,
            double offpeakKwh,
            double kwhPerBilledDay,
            Double peakShare,
            Double peakPricePerKwh,
            double offpeakPricePerKwh,
            double energyUsd,
            double fixedUsd,
            double totalUsd) {}

    public record Explanation(
            PeriodSummary baseline,
            PeriodSummary current,
            double billDeltaUsd,
            Map<String, Double> shapleyUsd,
            double reconciliationResidualUsd,
            boolean linearFixed) {}

    public record FourFactorExplanation(
            double baselineBillUsd,
            double currentBillUsd,
            double billDeltaUsd,
            double usageUsd,
            double peakShareUsd,
            double energyPricesUsd,
            double fixedAndOtherUsd,
            double reconciliationResidualUsd) {}

    private BillExplainer() {}

    private static final List<String> FIVE_FACTORS = List.of(
            "period_length", "daily_usage_intensity", "peak_timing", "energy_rates", "fixed_charge");

    private static final List<int[]> PERMS_5 = generatePermutations(5);
    private static final List<int[]> PERMS_4 = generatePermutations(4);

    public static Explanation explainBillChange(
            List<Interval> baselineIntervals,
            List<Interval> currentIntervals,
            Tariff baselineTariff,
            Tariff currentTariff,
            Integer baselineDays,
            Integer currentDays) {
        PeriodSummary baseSum = summarizePeriod(baselineIntervals, baselineTariff, baselineDays);
        PeriodSummary curSum = summarizePeriod(currentIntervals, currentTariff, currentDays);

        double baseDailyFixed = baselineTariff.fixedCharge(1);
        double curDailyFixed = currentTariff.fixedCharge(1);
        boolean linearFixed = approxEqual(baseDailyFixed * baseSum.billedDays(), baseSum.fixedUsd())
                && approxEqual(curDailyFixed * curSum.billedDays(), curSum.fixedUsd());

        double[] baseVec = {
                baseSum.billedDays(),
                baseSum.kwhPerBilledDay(),
                baseSum.peakShare() == null ? 0.0 : baseSum.peakShare(),
                baseSum.peakPricePerKwh() == null ? baseSum.offpeakPricePerKwh() : baseSum.peakPricePerKwh(),
                baseSum.offpeakPricePerKwh(),
                linearFixed ? baseDailyFixed : baseSum.fixedUsd()
        };
        double[] curVec = {
                curSum.billedDays(),
                curSum.kwhPerBilledDay(),
                curSum.peakShare() == null ? 0.0 : curSum.peakShare(),
                curSum.peakPricePerKwh() == null ? curSum.offpeakPricePerKwh() : curSum.peakPricePerKwh(),
                curSum.offpeakPricePerKwh(),
                linearFixed ? curDailyFixed : curSum.fixedUsd()
        };

        double[] phi = new double[5];
        for (int[] perm : PERMS_5) {
            boolean[] active = new boolean[5];
            double prev = eval5(active, baseVec, curVec, linearFixed);
            for (int idx : perm) {
                active[idx] = true;
                double next = eval5(active, baseVec, curVec, linearFixed);
                phi[idx] += (next - prev);
                prev = next;
            }
        }
        Map<String, Double> shapley = new LinkedHashMap<>();
        double sumPhi = 0.0;
        for (int i = 0; i < 5; i++) {
            double val = phi[i] / PERMS_5.size();
            shapley.put(FIVE_FACTORS.get(i), val);
            sumPhi += val;
        }
        double delta = curSum.totalUsd() - baseSum.totalUsd();
        return new Explanation(baseSum, curSum, delta, shapley, sumPhi - delta, linearFixed);
    }

    /** Exact 4-factor Shapley attribution over (usage_kwh, peak_share, energy_prices, fixed_and_other). */
    public static FourFactorExplanation explainFourFactor(
            double baseKwh, double basePeakShare, double basePeakPrice, double baseOffPrice, double baseFixed,
            double curKwh, double curPeakShare, double curPeakPrice, double curOffPrice, double curFixed) {
        double[] phi = new double[4];
        for (int[] perm : PERMS_4) {
            boolean[] on = new boolean[4];
            double prev = eval4(on, baseKwh, basePeakShare, basePeakPrice, baseOffPrice, baseFixed,
                    curKwh, curPeakShare, curPeakPrice, curOffPrice, curFixed);
            for (int idx : perm) {
                on[idx] = true;
                double next = eval4(on, baseKwh, basePeakShare, basePeakPrice, baseOffPrice, baseFixed,
                        curKwh, curPeakShare, curPeakPrice, curOffPrice, curFixed);
                phi[idx] += (next - prev);
                prev = next;
            }
        }
        double n = PERMS_4.size();
        double u = phi[0] / n;
        double ps = phi[1] / n;
        double ep = phi[2] / n;
        double fx = phi[3] / n;
        double baseBill = eval4(new boolean[]{false, false, false, false},
                baseKwh, basePeakShare, basePeakPrice, baseOffPrice, baseFixed,
                curKwh, curPeakShare, curPeakPrice, curOffPrice, curFixed);
        double curBill = eval4(new boolean[]{true, true, true, true},
                baseKwh, basePeakShare, basePeakPrice, baseOffPrice, baseFixed,
                curKwh, curPeakShare, curPeakPrice, curOffPrice, curFixed);
        double delta = curBill - baseBill;
        return new FourFactorExplanation(baseBill, curBill, delta, u, ps, ep, fx, (u + ps + ep + fx) - delta);
    }

    private static double eval5(boolean[] active, double[] b, double[] c, boolean linearFixed) {
        double days = active[0] ? c[0] : b[0];
        double intensity = active[1] ? c[1] : b[1];
        double share = active[2] ? c[2] : b[2];
        double peakPrice = active[3] ? c[3] : b[3];
        double offPrice = active[3] ? c[4] : b[4];
        double fixedVal = active[4] ? c[5] : b[5];
        double kwh = days * intensity;
        double energy = kwh * (share * peakPrice + (1.0 - share) * offPrice);
        double fixed = linearFixed ? fixedVal * days : fixedVal;
        return energy + fixed;
    }

    private static double eval4(
            boolean[] on,
            double bKwh, double bShare, double bPeak, double bOff, double bFix,
            double cKwh, double cShare, double cPeak, double cOff, double cFix) {
        double kwh = on[0] ? cKwh : bKwh;
        double share = on[1] ? cShare : bShare;
        double peakP = on[2] ? cPeak : bPeak;
        double offP = on[2] ? cOff : bOff;
        double fix = on[3] ? cFix : bFix;
        return kwh * (share * peakP + (1.0 - share) * offP) + fix;
    }

    public static PeriodSummary summarizePeriod(List<Interval> intervals, Tariff tariff, Integer explicitDays) {
        if (intervals == null || intervals.isEmpty()) {
            throw new IllegalArgumentException("intervals must be non-empty");
        }
        int days;
        if (explicitDays != null) {
            if (explicitDays <= 0) throw new IllegalArgumentException("days must be positive");
            days = explicitDays;
        } else {
            LocalDate min = intervals.stream().map(i -> i.timestamp().toLocalDate()).min(LocalDate::compareTo).orElseThrow();
            LocalDate max = intervals.stream().map(i -> i.timestamp().toLocalDate()).max(LocalDate::compareTo).orElseThrow();
            days = (int) ChronoUnit.DAYS.between(min, max) + 1;
        }

        double peakKwh = 0.0;
        double offKwh = 0.0;
        double peakUsd = 0.0;
        double offUsd = 0.0;
        for (Interval iv : intervals) {
            double k = Tariff.requireNonNegativeFinite("kwh", iv.kwh());
            double price = Tariff.requireNonNegativeFinite("price", tariff.marginalPrice(iv.timestamp()));
            if (tariff.isPeak(iv.timestamp())) {
                peakKwh += k;
                peakUsd += k * price;
            } else {
                offKwh += k;
                offUsd += k * price;
            }
        }
        double totalKwh = peakKwh + offKwh;
        double energyUsd = peakUsd + offUsd;
        double fixedUsd = Tariff.requireNonNegativeFinite("fixed_charge", tariff.fixedCharge(days));
        Double peakShare = totalKwh > 0.0 ? peakKwh / totalKwh : null;
        Double peakPrice = peakKwh > 0.0 ? peakUsd / peakKwh : null;
        double offPrice = offKwh > 0.0 ? offUsd / offKwh : 0.0;
        return new PeriodSummary(
                days, totalKwh, peakKwh, offKwh, totalKwh / days,
                peakShare, peakPrice, offPrice, energyUsd, fixedUsd, energyUsd + fixedUsd);
    }

    private static boolean approxEqual(double a, double b) {
        return Math.abs(a - b) <= 1e-9 + 1e-9 * Math.max(Math.abs(a), Math.abs(b));
    }

    private static List<int[]> generatePermutations(int n) {
        List<int[]> result = new ArrayList<>();
        int[] arr = new int[n];
        for (int i = 0; i < n; i++) arr[i] = i;
        permute(arr, 0, result);
        return result;
    }

    private static void permute(int[] arr, int k, List<int[]> out) {
        if (k == arr.length) {
            out.add(arr.clone());
            return;
        }
        for (int i = k; i < arr.length; i++) {
            int tmp = arr[k]; arr[k] = arr[i]; arr[i] = tmp;
            permute(arr, k + 1, out);
            tmp = arr[k]; arr[k] = arr[i]; arr[i] = tmp;
        }
    }
}
