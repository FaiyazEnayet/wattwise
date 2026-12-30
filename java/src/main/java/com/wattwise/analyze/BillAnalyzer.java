package com.wattwise.analyze;

import com.wattwise.rates.FederalHolidays;
import com.wattwise.rates.Rate180;
import com.wattwise.rates.Rate194;

import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;

/**
 * Bill math, plan comparison, peak share, appliance breakdown, and savings waterfall.
 *
 * Ports {@code src/wattwise/analyze.py}.
 */
public final class BillAnalyzer {

    public record HourlyPoint(LocalDateTime timestamp, double kwh) {}

    public record BillSummary(double kwh, int days, double energyCharge, double fixedCharge, double total, double avgCentsPerKwh) {}

    public record PlanComparison(BillSummary flat, BillSummary touAsIs, String cheaperPlan, double difference) {}

    public record PeakShareResult(double peakKwh, double peakKwhPct, double peakCostPct) {}

    public record ApplianceRow(String name, double kwh, double pct) {}

    public record WaterfallStep(String label, double usd) {}

    private BillAnalyzer() {}

    public static BillSummary monthlyBillFlat(List<HourlyPoint> hourly, Rate180 rate) {
        if (hourly.isEmpty()) throw new IllegalArgumentException("hourly series must be non-empty");
        LocalDateTime first = hourly.get(0).timestamp();
        LocalDateTime last = hourly.get(hourly.size() - 1).timestamp();
        int days = (int) java.time.Duration.between(first.toLocalDate().atStartOfDay(), last.toLocalDate().atStartOfDay()).toDays() + 1;
        boolean summer = FederalHolidays.isSummer(first.toLocalDate());
        double kwh = 0.0;
        for (HourlyPoint p : hourly) kwh += p.kwh();
        double energy = rate.energyCharge(kwh, summer);
        double fixed = rate.fixedCharge(days);
        double total = energy + fixed;
        return new BillSummary(kwh, days, round2(energy), round2(fixed), round2(total), round2(100.0 * total / Math.max(kwh, 1e-9)));
    }

    public static BillSummary monthlyBillTou(List<HourlyPoint> hourly, Rate194 rate) {
        if (hourly.isEmpty()) throw new IllegalArgumentException("hourly series must be non-empty");
        LocalDateTime first = hourly.get(0).timestamp();
        LocalDateTime last = hourly.get(hourly.size() - 1).timestamp();
        int days = (int) java.time.Duration.between(first.toLocalDate().atStartOfDay(), last.toLocalDate().atStartOfDay()).toDays() + 1;
        double kwh = 0.0;
        double energy = 0.0;
        for (HourlyPoint p : hourly) {
            kwh += p.kwh();
            energy += rate.energyCharge(p.kwh(), p.timestamp());
        }
        double fixed = rate.fixedCharge(days);
        double total = energy + fixed;
        return new BillSummary(kwh, days, round2(energy), round2(fixed), round2(total), round2(100.0 * total / Math.max(kwh, 1e-9)));
    }

    public static PlanComparison comparePlans(List<HourlyPoint> hourly, double supplyRate) {
        BillSummary flat = monthlyBillFlat(hourly, new Rate180(supplyRate));
        BillSummary tou = monthlyBillTou(hourly, new Rate194(supplyRate));
        String winner = (flat.total() <= tou.total()) ? "flat (Rate 180)" : "time-of-day (Rate 194)";
        return new PlanComparison(flat, tou, winner, round2(Math.abs(flat.total() - tou.total())));
    }

    public static PeakShareResult peakShare(List<HourlyPoint> hourly, Rate194 rate) {
        double peakKwh = 0.0;
        double totalKwh = 0.0;
        double peakCost = 0.0;
        double totalCost = 0.0;
        for (HourlyPoint p : hourly) {
            double c = rate.energyCharge(p.kwh(), p.timestamp());
            totalKwh += p.kwh();
            totalCost += c;
            if (FederalHolidays.isPeakHour(p.timestamp())) {
                peakKwh += p.kwh();
                peakCost += c;
            }
        }
        return new PeakShareResult(
            round1(peakKwh),
            round1(100.0 * peakKwh / Math.max(totalKwh, 1e-9)),
            round1(100.0 * peakCost / Math.max(totalCost, 1e-9))
        );
    }

    public static List<ApplianceRow> applianceBreakdown(Map<String, Double> totalsByAppliance) {
        double sum = 0.0;
        for (double v : totalsByAppliance.values()) sum += v;
        double denom = Math.max(sum, 1e-9);
        List<ApplianceRow> rows = new ArrayList<>();
        for (Map.Entry<String, Double> e : totalsByAppliance.entrySet()) {
            double v = e.getValue();
            rows.add(new ApplianceRow(e.getKey(), round1(v), round1(100.0 * v / denom)));
        }
        rows.sort(Comparator.comparingDouble(ApplianceRow::kwh).reversed());
        return rows;
    }

    public static List<WaterfallStep> savingsWaterfall(double billFlat, double billTou, double billOptimized, Double billSolar) {
        List<WaterfallStep> steps = new ArrayList<>();
        steps.add(new WaterfallStep("Flat rate bill (Rate 180)", billFlat));
        steps.add(new WaterfallStep("Switch to time-of-day (Rate 194)", billTou - billFlat));
        steps.add(new WaterfallStep("Shift flexible loads off-peak", billOptimized - billTou));
        if (billSolar != null) {
            steps.add(new WaterfallStep("Add 6 kW rooftop solar", billSolar - billOptimized));
        }
        return steps;
    }

    private static double round1(double v) { return Math.round(v * 10.0) / 10.0; }
    private static double round2(double v) { return Math.round(v * 100.0) / 100.0; }
}
