package com.wattwise.rates;

import java.util.ArrayList;
import java.util.List;

/**
 * Dual-mode reconciliation over PSEG LI detailed bills matching both Python paths:
 * - CSV rounded dollar lines (decision_analysis.reconcile_bills): max abs error $0.005136
 * - Per-kWh MFC/DER recomputation (Rate194History.bill_for): max abs error $0.004927
 */
public final class BillReconciler {
    public record CsvLineRow(
            String billDate,
            String periodStart,
            String periodEnd,
            double peakPrice,
            double offpeakPrice,
            double energyCharge,
            double reconstructedUsd,
            double billedUsd,
            double errorUsd) {}

    public record ReconciliationSummary(
            int periodCount,
            double maxCsvLineErrorUsd,
            String worstCsvLineBillDate,
            double maxPerKwhErrorUsd,
            String worstPerKwhBillDate,
            List<CsvLineRow> csvLineRows) {}

    private BillReconciler() {}

    public static ReconciliationSummary reconcile(Rate194History history) {
        List<CsvLineRow> rows = new ArrayList<>();
        double maxCsv = 0.0;
        String worstCsvDate = "";

        for (Rate194History.Period p : history.periods().values()) {
            double pp = p.delPeakRate() + p.supPeakRate();
            double op = p.delOffpeakRate() + p.supOffpeakRate();
            double energy = p.peakKwh() * pp + p.offpeakKwh() * op;
            double reconstructed = energy + p.basicUsd() + p.mfcUsd() + p.derUsd() + p.otherTaxesUsd();
            double err = reconstructed - p.billUsd();
            if (Math.abs(err) >= maxCsv) {
                maxCsv = Math.abs(err);
                worstCsvDate = p.billDate();
            }
            rows.add(new CsvLineRow(
                    p.billDate(), p.periodStart(), p.periodEnd(), pp, op,
                    energy, reconstructed, p.billUsd(), err));
        }

        double maxPerKwh = 0.0;
        String worstPerKwhDate = "";
        for (Rate194History.ValidationRow vr : history.validationReport()) {
            double absErr = Math.abs(vr.errorUnrounded());
            if (absErr >= maxPerKwh) {
                maxPerKwh = absErr;
                worstPerKwhDate = vr.billDate();
            }
        }

        return new ReconciliationSummary(
                rows.size(), maxCsv, worstCsvDate, maxPerKwh, worstPerKwhDate, rows);
    }
}
