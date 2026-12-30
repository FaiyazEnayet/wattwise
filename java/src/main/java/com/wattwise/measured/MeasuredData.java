package com.wattwise.measured;

import com.wattwise.data.CsvReader;

import java.io.IOException;
import java.nio.file.Path;
import java.time.LocalDate;
import java.util.List;
import java.util.Map;

/**
 * Measured PSEG Long Island anchor constants and billing-history summary.
 *
 * Ports core helpers from {@code src/wattwise/measured.py}.
 */
public final class MeasuredData {

    public static final LocalDate ANCHOR_PERIOD_START = LocalDate.of(2026, 9, 2);
    public static final LocalDate ANCHOR_PERIOD_END = LocalDate.of(2026, 10, 1);
    public static final double ANCHOR_KWH = 320.25;
    public static final double ANCHOR_BILL_USD = 109.01;
    public static final double ANCHOR_PEAK_COST_USD = 19.0;
    public static final double ANCHOR_PEAK_KWH = 39.0;
    public static final double ANCHOR_OFFPEAK_KWH = 281.0;
    public static final double ANCHOR_ENERGY_CHARGES_USD = 82.0;
    public static final double ANCHOR_TAXES_FEES_USD = 27.0;

    public static final Map<String, List<String>> CATEGORY_TO_END_USES = Map.of(
        "cooling", List.of("hvac"),
        "laundry", List.of("laundry"),
        "always_on", List.of("baseload"),
        "refrigeration", List.of("baseload"),
        "entertainment", List.of("lighting_plug"),
        "lighting", List.of("lighting_plug"),
        "cooking", List.of("cooking"),
        "other", List.of("water_heater", "dishwasher")
    );

    public record HistorySummary(
        int billedPeriods,
        double billsTotalUsd,
        int measuredKwhPeriods,
        double measuredKwhTotal,
        int chartEstimatedKwhPeriods,
        double chartEstimatedKwhTotal,
        String firstPeriodStart,
        String lastPeriodEnd,
        double seasonalMaxKwh,
        String seasonalMaxPeriod,
        double seasonalMinKwh,
        String seasonalMinPeriod,
        double seasonalRatio
    ) {}

    private MeasuredData() {}

    public static HistorySummary historySummary(Path billsCsvPath) throws IOException {
        List<Map<String, String>> rows = CsvReader.read(billsCsvPath);
        int billedCount = 0;
        double billedSum = 0.0;
        int measuredCount = 0;
        double measuredSum = 0.0;
        int chartedCount = 0;
        double chartedSum = 0.0;
        LocalDate minStart = null;
        LocalDate maxEnd = null;
        LocalDate seasonalCutoff = LocalDate.of(2026, 10, 2);

        double maxKwh = Double.NEGATIVE_INFINITY;
        String maxPeriod = null;
        double minKwh = Double.POSITIVE_INFINITY;
        String minPeriod = null;

        for (Map<String, String> row : rows) {
            LocalDate start = LocalDate.parse(row.get("period_start").trim());
            LocalDate end = LocalDate.parse(row.get("period_end").trim());
            if (minStart == null || start.isBefore(minStart)) minStart = start;
            if (maxEnd == null || end.isAfter(maxEnd)) maxEnd = end;

            String billStr = row.getOrDefault("bill_usd", "").trim();
            if (!billStr.isEmpty()) {
                billedCount++;
                billedSum += Double.parseDouble(billStr);
            }
            String kwhStr = row.getOrDefault("kwh", "").trim();
            String source = row.getOrDefault("kwh_source", "").trim();
            if (!kwhStr.isEmpty()) {
                double kwh = Double.parseDouble(kwhStr);
                if ("measured".equals(source)) {
                    measuredCount++;
                    measuredSum += kwh;
                } else if ("portal chart estimate".equals(source)) {
                    chartedCount++;
                    chartedSum += kwh;
                }
                if (!end.isAfter(seasonalCutoff) && !"partial (measured through 2026-10-17)".equals(source)) {
                    if (kwh > maxKwh) {
                        maxKwh = kwh;
                        maxPeriod = start.toString();
                    }
                    if (kwh < minKwh) {
                        minKwh = kwh;
                        minPeriod = start.toString();
                    }
                }
            }
        }
        return new HistorySummary(
            billedCount,
            round2(billedSum),
            measuredCount,
            round2(measuredSum),
            chartedCount,
            round2(chartedSum),
            minStart != null ? minStart.toString() : null,
            maxEnd != null ? maxEnd.toString() : null,
            maxKwh,
            maxPeriod,
            minKwh,
            minPeriod,
            round2(maxKwh / minKwh)
        );
    }

    private static double round2(double v) {
        return Math.round(v * 100.0) / 100.0;
    }
}
