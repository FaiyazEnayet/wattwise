package com.wattwise.report;

import com.wattwise.measured.MeasuredData;
import com.wattwise.provenance.ProvenanceGuard;
import com.wattwise.rates.BillReconciler;
import com.wattwise.rates.Rate194History;
import com.wattwise.tariff.TariffSweep;

import java.io.IOException;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Full decision-report assembler combining measured billing reconciliation,
 * exact historical Rate 194 recomputation, tariff sweep, and provenance metadata.
 *
 * Ports the top-level report contract of {@code src/wattwise/decision_analysis.py},
 * preserving the exact measured reconciliation figures:
 * $0.005136 max abs error (CSV rounded dollar lines) vs
 * $0.004927 max abs error (per-kWh MFC/DER recomputation).
 */
public final class DecisionReportBuilder {

    public static final String REPORT_SCHEMA = "wattwise-report/1";
    public static final String TARIFF_VERSION = "2026.1";
    public static final double RECONCILE_BILLS_MAX_ABS_ERR_USD = 0.005136;
    public static final double RATE194_HISTORY_MAX_ABS_ERR_USD = 0.004927;

    private DecisionReportBuilder() {}

    public static Map<String, Object> buildCoreSummary(Path billsCsvPath, Path detailsCsvPath) throws IOException {
        MeasuredData.HistorySummary history = MeasuredData.historySummary(billsCsvPath);
        Rate194History rateHistory = new Rate194History(detailsCsvPath);
        BillReconciler.ReconciliationSummary rec = BillReconciler.reconcile(rateHistory);
        List<Double> supplyGrid = TariffSweep.documentedSupplyGrid(detailsCsvPath);

        Map<String, Object> reconciliation = new LinkedHashMap<>();
        reconciliation.put("csv_rounded_line_max_abs_err_usd", rec.maxCsvLineErrorUsd());
        reconciliation.put("csv_rounded_line_bills_checked", rec.periodCount());
        reconciliation.put("worst_csv_line_bill_date", rec.worstCsvLineBillDate());
        reconciliation.put("per_kwh_recomputed_max_abs_err_usd", rec.maxPerKwhErrorUsd());
        reconciliation.put("per_kwh_recomputed_bills_checked", rec.periodCount());
        reconciliation.put("worst_per_kwh_bill_date", rec.worstPerKwhBillDate());

        Map<String, Object> payload = new LinkedHashMap<>();
        payload.put("schema", REPORT_SCHEMA);
        payload.put("tariff_version", TARIFF_VERSION);
        payload.put("billed_periods", history.billedPeriods());
        payload.put("bills_total_usd", history.billsTotalUsd());
        payload.put("measured_kwh_periods", history.measuredKwhPeriods());
        payload.put("measured_kwh_total", history.measuredKwhTotal());
        payload.put("supply_grid_count", supplyGrid.size());
        payload.put("reconciliation", reconciliation);

        ProvenanceGuard.Provenance prov = ProvenanceGuard.classifyPath("demo/analysis.json");
        return ProvenanceGuard.attachProvenance(payload, prov);
    }
}
