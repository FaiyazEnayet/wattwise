package com.wattwise.insights;

import com.wattwise.rates.Rate194History;
import java.util.Comparator;
import java.util.List;

/**
 * Household insights helpers mirroring src/wattwise/insights.py: what-if scaling (non-double-counted
 * cooling cut + peak shift through Rate194History.billFor), peak drift, and cost-driver ranking.
 */
public final class InsightsEngine {
    public record WhatIfResult(
            String billDate,
            double baselineBillUsd,
            double scenarioBillUsd,
            double savingsUsd,
            double savingsPct,
            double scenarioPeakKwh,
            double scenarioOffpeakKwh) {}

    public record CostDriver(String appliance, double annualUsd, double sharePct) {}

    private InsightsEngine() {}

    /**
     * Combine a total/cooling usage reduction and a peak-to-offpeak shift without double counting:
     * cut applies to both buckets first, then {@code peakShiftPct} of remaining peak moves off-peak.
     */
    public static WhatIfResult whatIf(
            Rate194History history,
            String billDate,
            double peakShiftPct,
            double coolingCutPct) {
        if (peakShiftPct < 0.0 || peakShiftPct > 100.0) {
            throw new IllegalArgumentException("peakShiftPct must be in [0, 100]");
        }
        if (coolingCutPct < 0.0 || coolingCutPct > 100.0) {
            throw new IllegalArgumentException("coolingCutPct must be in [0, 100]");
        }
        Rate194History.Period p = history.periods().get(billDate);
        if (p == null) {
            throw new IllegalArgumentException("Unknown bill_date: " + billDate);
        }
        double cutFactor = 1.0 - (coolingCutPct / 100.0);
        double peakAfterCut = p.peakKwh() * cutFactor;
        double offAfterCut = p.offpeakKwh() * cutFactor;
        double shifted = peakAfterCut * (peakShiftPct / 100.0);
        double newPeak = peakAfterCut - shifted;
        double newOff = offAfterCut + shifted;

        double baseBill = history.billFor(billDate, p.peakKwh(), p.offpeakKwh());
        double scenBill = history.billFor(billDate, newPeak, newOff);
        double savings = baseBill - scenBill;
        double pct = baseBill > 0.0 ? 100.0 * savings / baseBill : 0.0;
        return new WhatIfResult(billDate, baseBill, scenBill, savings, pct, newPeak, newOff);
    }

    public static double peakSharePct(double peakKwh, double totalKwh) {
        return totalKwh > 0.0 ? 100.0 * peakKwh / totalKwh : 0.0;
    }

    public static List<CostDriver> rankCostDrivers(List<CostDriver> items) {
        return items.stream()
                .sorted(Comparator.comparingDouble(CostDriver::annualUsd).reversed())
                .toList();
    }
}
