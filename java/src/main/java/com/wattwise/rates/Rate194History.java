package com.wattwise.rates;

import com.wattwise.data.CsvReader;
import com.wattwise.data.Tariff;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * Exact per-period Rate 194 pricing from measured PSEG LI bills (demo/pseg_rates_detailed.csv).
 * Recomputes MFC and DER from per-kWh rates and scales taxes by the period's observed share
 * of the pre-tax subtotal, reproducing all 13 bills within half a cent ($0.004927 max error
 * on 2026-04-06).
 */
public final class Rate194History {
    public record Period(
            String periodStart,
            String periodEnd,
            String billDate,
            double days,
            double kwh,
            double peakKwh,
            double offpeakKwh,
            double basicDailyRate,
            double basicUsd,
            double mfcRate,
            double mfcUsd,
            double delPeakRate,
            double delOffpeakRate,
            double supPeakRate,
            double supOffpeakRate,
            double deliveryUsd,
            double supplyUsd,
            double derRate,
            double derUsd,
            double otherTaxesUsd,
            double taxesUsd,
            double billUsd) {
        public double subtotalFor(double peak, double offpeak) {
            double total = peak + offpeak;
            double energy = peak * (delPeakRate + supPeakRate)
                    + offpeak * (delOffpeakRate + supOffpeakRate);
            return basicUsd + mfcRate * total + energy + derRate * total;
        }
    }

    public record ValidationRow(
            String billDate,
            String period,
            double modeledRounded,
            double actualRounded,
            double errorUnrounded) {}

    private final Map<String, Period> periods;

    public Rate194History(Path csvPath) throws IOException {
        Map<String, Period> map = new TreeMap<>();
        for (Map<String, String> row : CsvReader.read(csvPath)) {
            Period p = new Period(
                    row.get("period_start"),
                    row.get("period_end"),
                    row.get("bill_date"),
                    parseDouble(row, "days"),
                    parseDouble(row, "kwh"),
                    parseDouble(row, "peak_kwh"),
                    parseDouble(row, "offpeak_kwh"),
                    parseDouble(row, "basic_daily_rate"),
                    parseDouble(row, "basic_usd"),
                    parseDouble(row, "mfc_rate"),
                    parseDouble(row, "mfc_usd"),
                    parseDouble(row, "del_peak_rate"),
                    parseDouble(row, "del_offpeak_rate"),
                    parseDouble(row, "sup_peak_rate"),
                    parseDouble(row, "sup_offpeak_rate"),
                    parseDouble(row, "delivery_usd"),
                    parseDouble(row, "supply_usd"),
                    parseDouble(row, "der_rate"),
                    parseDouble(row, "der_usd"),
                    parseDouble(row, "other_taxes_usd"),
                    parseDouble(row, "taxes_usd"),
                    parseDouble(row, "bill_usd"));
            map.put(p.billDate(), p);
        }
        this.periods = Collections.unmodifiableMap(new LinkedHashMap<>(map));
    }

    private static double parseDouble(Map<String, String> row, String key) {
        return Double.parseDouble(row.get(key));
    }

    public Map<String, Period> periods() {
        return periods;
    }

    public double billFor(String billDate, double peakKwh, double offpeakKwh) {
        Tariff.requireNonNegativeFinite("peak_kwh", peakKwh);
        Tariff.requireNonNegativeFinite("offpeak_kwh", offpeakKwh);
        Period p = periods.get(billDate);
        if (p == null) {
            throw new IllegalArgumentException("Unknown bill_date: " + billDate);
        }
        double anchorSubtotal = p.subtotalFor(p.peakKwh(), p.offpeakKwh());
        double taxRatio = p.otherTaxesUsd() / anchorSubtotal;
        return p.subtotalFor(peakKwh, offpeakKwh) * (1.0 + taxRatio);
    }

    public List<ValidationRow> validationReport() {
        List<ValidationRow> rows = new ArrayList<>(periods.size());
        for (Period p : periods.values()) {
            double modeled = billFor(p.billDate(), p.peakKwh(), p.offpeakKwh());
            rows.add(new ValidationRow(
                    p.billDate(),
                    p.periodStart() + " to " + p.periodEnd(),
                    Math.round(modeled * 100.0) / 100.0,
                    Math.round(p.billUsd() * 100.0) / 100.0,
                    modeled - p.billUsd()));
        }
        return rows;
    }

    public double maxError() {
        return validationReport().stream()
                .mapToDouble(r -> Math.abs(r.errorUnrounded()))
                .max()
                .orElse(0.0);
    }
}
