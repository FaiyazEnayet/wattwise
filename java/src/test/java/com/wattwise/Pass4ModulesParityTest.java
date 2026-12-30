package com.wattwise;

import com.wattwise.analyze.BillAnalyzer;
import com.wattwise.appliances.ApplianceLibrary;
import com.wattwise.audit.ModelAudit;
import com.wattwise.forecast.ForecastExperiments;
import com.wattwise.forecast.HorizonOrigins;
import com.wattwise.greenbutton.GreenButtonParser;
import com.wattwise.report.DecisionReportBuilder;
import com.wattwise.synthetic.SyntheticHouseholds;

import java.nio.file.Path;
import java.time.LocalDate;
import java.util.List;
import java.util.Map;

/**
 * Parity tests for Pass 4 modules against live Python outputs.
 */
public final class Pass4ModulesParityTest {

    private static final double TOL = 1e-9;

    public static void greenButtonIngestMatchesPython() throws Exception {
        String xml = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>"
            + "<feed xmlns=\"http://www.w3.org/2005/Atom\" xmlns:espi=\"http://naesb.org/espi\">"
            + "<entry><content><espi:IntervalBlock>"
            + "<espi:ReadingType><espi:powerOfTenMultiplier>0</espi:powerOfTenMultiplier></espi:ReadingType>"
            + "<espi:IntervalReading><espi:timePeriod><espi:start>1783321200</espi:start><espi:duration>3600</espi:duration></espi:timePeriod><espi:value>1500</espi:value></espi:IntervalReading>"
            + "<espi:IntervalReading><espi:timePeriod><espi:start>1783324800</espi:start><espi:duration>3600</espi:duration></espi:timePeriod><espi:value>2500</espi:value></espi:IntervalReading>"
            + "</espi:IntervalBlock></content></entry></feed>";
        GreenButtonParser.IngestResult res = GreenButtonParser.ingestGreenButtonXml(xml);
        assertEqual(2, res.rows(), "gb rows");
        assertEqual("complete", res.dayStates().get("2026-07-06"), "gb day state");
        double total = res.hourlyKwh().values().stream().mapToDouble(Double::doubleValue).sum();
        assertClose(4.0, total, TOL, "gb total kWh");
    }

    public static void horizonOriginsAndForecastExperimentsMatchPython() {
        assertEqual("winter", HorizonOrigins.seasonOf(LocalDate.of(2026, 1, 15)), "season winter");
        assertEqual("spring", HorizonOrigins.seasonOf(LocalDate.of(2026, 4, 15)), "season spring");
        assertEqual("summer", HorizonOrigins.seasonOf(LocalDate.of(2026, 7, 15)), "season summer");
        assertEqual("autumn", HorizonOrigins.seasonOf(LocalDate.of(2026, 10, 15)), "season autumn");
        assertEqual("not_measured", HorizonOrigins.assessIssuedWeather(List.of(), List.of(LocalDate.of(2026, 7, 1)), 7).status(), "empty weather arm");

        double[] yTrue = {10.0, 12.0, 14.0, 16.0};
        double[] yPred = {11.0, 11.0, 15.0, 14.0};
        assertClose(1.25, ForecastExperiments.mae(yTrue, yPred), TOL, "fe mae");
        assertClose(1.3228756555322954, ForecastExperiments.rmse(yTrue, yPred), TOL, "fe rmse");
        assertClose(-0.25, ForecastExperiments.bias(yTrue, yPred), TOL, "fe bias");
        assertClose(1.8, ForecastExperiments.pinballLoss(10.0, 8.0, 0.9), TOL, "fe pinball");
    }

    public static void appliancesAnalyzeSyntheticAndAuditMatchPython() {
        assertEqual(7, ApplianceLibrary.APPLIANCES.size(), "appliance count");
        assertEqual(List.of("water_heater", "dishwasher", "laundry"), ApplianceLibrary.FLEXIBLE_NAMES, "flexible names");

        List<BillAnalyzer.WaterfallStep> wf = BillAnalyzer.savingsWaterfall(120.0, 109.0, 95.0, 40.0);
        assertEqual(4, wf.size(), "waterfall steps");
        assertClose(-11.0, wf.get(1).usd(), TOL, "waterfall tou delta");
        assertClose(-14.0, wf.get(2).usd(), TOL, "waterfall shift delta");
        assertClose(-55.0, wf.get(3).usd(), TOL, "waterfall solar delta");

        List<SyntheticHouseholds.SyntheticInterval> iv = SyntheticHouseholds.makeSyntheticIntervals("synthetic-a");
        assertEqual(62 * 24, iv.size(), "synthetic interval count");

        assertEqual(11, ModelAudit.nFeatures(ModelAudit.ABLATIONS.get("full")), "audit full features");
        assertEqual(1, ModelAudit.nFeatures(ModelAudit.ABLATIONS.get("intercept_only")), "audit intercept features");
    }

    public static void decisionReportBuilderPreservesExactReconciliation() throws Exception {
        Map<String, Object> report = DecisionReportBuilder.buildCoreSummary(
            Path.of("demo/pseg_bills.csv"),
            Path.of("demo/pseg_rates_detailed.csv")
        );
        assertEqual(DecisionReportBuilder.REPORT_SCHEMA, report.get("schema"), "report schema");
        assertEqual(15, report.get("billed_periods"), "billed periods");
        @SuppressWarnings("unchecked")
        Map<String, Object> rec = (Map<String, Object>) report.get("reconciliation");
        assertClose(0.005136, ((Number) rec.get("csv_rounded_line_max_abs_err_usd")).doubleValue(), 1e-6, "exact 0.005136");
        assertClose(0.004927, ((Number) rec.get("per_kwh_recomputed_max_abs_err_usd")).doubleValue(), 1e-6, "exact 0.004927");
        assertEqual(13, rec.get("csv_rounded_line_bills_checked"), "13 bills csv");
        assertEqual(13, rec.get("per_kwh_recomputed_bills_checked"), "13 bills per-kwh");
    }

    private static void assertEqual(Object expected, Object actual, String label) {
        if (expected == null ? actual != null : !expected.equals(actual)) {
            throw new AssertionError(label + ": expected=" + expected + " actual=" + actual);
        }
    }

    private static void assertClose(double expected, double actual, double tol, String label) {
        if (Double.isNaN(actual) || Math.abs(expected - actual) > tol) {
            throw new AssertionError(label + ": expected=" + expected + " actual=" + actual + " diff=" + Math.abs(expected - actual));
        }
    }
}
