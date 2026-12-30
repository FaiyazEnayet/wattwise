package com.wattwise;

import com.wattwise.calibration.Calibration;
import com.wattwise.calibration.CalibrationDrift;
import com.wattwise.contracts.IntervalContracts;
import com.wattwise.measured.MeasuredData;
import com.wattwise.provenance.ProvenanceGuard;
import com.wattwise.tariff.TariffSensitivity;
import com.wattwise.tariff.TariffSweep;
import com.wattwise.weather.WeatherFalsification;

import java.nio.file.Path;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.util.List;
import java.util.Map;

/**
 * Parity tests for Pass 3 modules against live Python outputs.
 */
public final class Pass3ModulesParityTest {

    private static final double TOL = 1e-9;

    public static void tariffSweepMatchesPython() throws Exception {
        Path detailsPath = Path.of("demo/pseg_rates_detailed.csv");
        List<Double> grid = TariffSweep.documentedSupplyGrid(detailsPath);
        assertEqual(15, grid.size(), "documented supply grid length");
        assertClose(0.10995316159250586, grid.get(0), TOL, "grid min");
        assertClose(0.17940928270042195, grid.get(grid.size() - 1), TOL, "grid max");

        List<TariffSweep.MonthLoad> months = List.of(
            new TariffSweep.MonthLoad("2026-07", 31, true, 120.0, 260.0, 200.0),
            new TariffSweep.MonthLoad("2026-10", 31, false, 60.0, 140.0, 120.0)
        );
        TariffSweep.SweepResult res = TariffSweep.sweepTariffAssumptions(
            months, TariffSweep.ALTERNATIVE_PLANS, grid, TariffSweep.DEFAULT_SUPPLY, TariffSweep.SERVICE_USD_PER_DAY
        );
        assertEqual("review", res.recommendation(), "sweep recommendation");

        TariffSweep.PlanSweepResult p180 = res.plans().get("180");
        assertClose(-0.12083752093802391, p180.breakEvenSupplyUsdPerKwh(), TOL, "180 break-even");
        assertEqual(false, p180.breakEvenInDocumentedRange(), "180 in range");
        assertClose(0.0, p180.worstCaseRegretUsd(), TOL, "180 worst regret");
        assertClose(0.13633902033622866, p180.peakShareThresholdAtBaseSupply(), TOL, "180 peak share threshold");
        assertEqual(true, p180.recommendsReview(), "180 recommends review");

        TariffSweep.PlanSweepResult p195 = res.plans().get("195");
        assertClose(0.0388713496448303, p195.breakEvenSupplyUsdPerKwh(), TOL, "195 break-even");
        assertEqual(false, p195.breakEvenInDocumentedRange(), "195 in range");
        assertClose(1.0437367681498984, p195.worstCaseRegretUsd(), TOL, "195 worst regret");
        assertClose(1.0437367681498984, p195.maxMonthlyRegretUsd(), TOL, "195 max monthly regret");
        assertEqual(null, p195.peakShareThresholdAtBaseSupply(), "195 peak threshold");
        assertEqual(true, p195.recommendsReview(), "195 recommends review");
    }

    public static void tariffSensitivityMatchesCoreRules() throws Exception {
        List<TariffSensitivity.BillingPeriod> periods = TariffSensitivity.documentedBillingPeriods(Path.of("demo/pseg_bills.csv"));
        assertEqual(true, !periods.isEmpty(), "billing periods loaded");

        List<TariffSweep.IntervalPoint> iv = List.of(
            new TariffSweep.IntervalPoint(LocalDateTime.of(2026, 7, 6, 16, 0), 100.0),
            new TariffSweep.IntervalPoint(LocalDateTime.of(2026, 7, 6, 2, 0), 200.0),
            new TariffSweep.IntervalPoint(LocalDateTime.of(2026, 10, 5, 16, 0), 50.0)
        );
        double[] c194 = TariffSensitivity.replayIntervalCosts(iv, "194", 0.139822, null);
        double[] c180 = TariffSensitivity.replayIntervalCosts(iv, "180", 0.139822, null);
        double sum194 = c194[0] + c194[1] + c194[2];
        double exp194 = TariffSweep.monthlyEnergyCost(100.0, 0.0, 200.0, true, "194", 0.139822)
            + TariffSweep.monthlyEnergyCost(50.0, 0.0, 0.0, false, "194", 0.139822);
        assertClose(exp194, sum194, TOL, "interval replay 194 matches monthly formula");

        double sum180 = c180[0] + c180[1] + c180[2];
        double exp180 = TariffSweep.monthlyEnergyCost(100.0, 0.0, 200.0, true, "180", 0.139822)
            + TariffSweep.monthlyEnergyCost(50.0, 0.0, 0.0, false, "180", 0.139822);
        assertClose(exp180, sum180, TOL, "interval replay 180 tiered matches monthly formula");

        TariffSensitivity.ProrationBoundsResult pb194 = TariffSensitivity.prorationBounds(iv, "194", 0.139822, periods);
        assertClose(0.0, pb194.spreadUsd(), TOL, "194 proration spread is zero");

        TariffSensitivity.NegativeRegretResult neg = TariffSensitivity.monthlyNegativeRegretCount(iv, "180", 0.139822, "194");
        assertEqual(2, neg.months(), "two months in negative regret check");
        assertEqual(2, neg.monthsAlternativeWins() + neg.monthsAlternativeLoses() + neg.monthsTied(), "counts sum to months");
    }

    public static void calibrationDriftMatchesPython() {
        assertClose(0.16, CalibrationDrift.adaptAlpha(0.2, false), TOL, "adapt_alpha miss");
        assertClose(0.21000000000000002, CalibrationDrift.adaptAlpha(0.2, true), TOL, "adapt_alpha covered");
        assertClose(0.01, CalibrationDrift.adaptAlpha(0.01, false), TOL, "adapt_alpha min clip");
        assertClose(0.99, CalibrationDrift.adaptAlpha(0.99, true), TOL, "adapt_alpha max clip");

        double[] res = {-3, -1, 0, 1, 2, 4, -2, 1.5, -0.5, 2.5};
        Calibration.Band b = CalibrationDrift.adaptedBand(res, 20.0, 0.16);
        assertClose(16.0, b.lower(), TOL, "adapted_band lower");
        assertClose(24.0, b.upper(), TOL, "adapted_band upper");
    }

    public static void weatherFalsificationMatchesPython() {
        Double[] preds = {10.0, null, 14.0};
        double[] actual = {12.0, 13.0, 12.0};
        WeatherFalsification.Summary s = WeatherFalsification.summarize(preds, actual);
        assertEqual(2, s.origins(), "wf summarize origins");
        assertClose(2.0, s.mae(), TOL, "wf summarize mae");
        assertClose(0.0, s.bias(), TOL, "wf summarize bias");
        assertClose(0.16666666666666666, s.wape(), TOL, "wf summarize wape");

        Double[] ctrl = {9.0, 13.0, 11.0};
        WeatherFalsification.PairedImprovement p = WeatherFalsification.pairedImprovement(preds, ctrl, actual);
        assertClose(0.0, p.improvementFraction(), TOL, "wf paired improvement");
        assertClose(2.0, p.pairedControlMae(), TOL, "wf paired control mae");
        assertEqual(2, p.pairedOrigins(), "wf paired origins");

        WeatherFalsification.DecisionResult no = WeatherFalsification.decide("ridge_weather", 0.08, 0.02);
        assertEqual("NO", no.decision(), "attribution guard blocks weekday-only win");
        WeatherFalsification.DecisionResult yes = WeatherFalsification.decide("ridge_weather", 0.08, 0.06);
        assertEqual("YES", yes.decision(), "passes both guards");
        assertEqual("ridge_weather", yes.winner(), "winner set");
    }

    public static void contractsAndProvenanceAndMeasuredMatchPython() throws Exception {
        // Contracts DST checks
        assertEqual(92, IntervalContracts.expectedSlots(LocalDate.of(2026, 3, 8), 15), "spring-forward 92 slots");
        assertEqual(100, IntervalContracts.expectedSlots(LocalDate.of(2026, 11, 1), 15), "fall-back 100 slots");
        assertEqual(true, IntervalContracts.isNonexistentWallTime(LocalDateTime.of(2026, 3, 8, 2, 15)), "nonexistent 02:15");
        assertEqual(true, IntervalContracts.isAmbiguousWallTime(LocalDateTime.of(2026, 11, 1, 1, 30)), "ambiguous 01:30");

        // Provenance fingerprint parity
        Map<String, Object> payload = Map.of("a", 1.0, "b", List.of(2, 3.1415926535));
        ProvenanceGuard.Provenance prov = new ProvenanceGuard.Provenance("observed", "current", "unit_test", "abc", null);
        Map<String, Object> labeled = ProvenanceGuard.attachProvenance(payload, prov);
        @SuppressWarnings("unchecked")
        Map<String, Object> block = (Map<String, Object>) labeled.get("provenance");
        assertEqual("dfc0dfeca74ab0df5020ca9a1fe413d752810f3286a4bcb220bb52242b9db9c7", block.get("numeric_fingerprint"), "numeric fingerprint matches Python");
        assertEqual(12, ProvenanceGuard.registeredPaths().size(), "registered paths count");

        // Measured history summary parity
        MeasuredData.HistorySummary ms = MeasuredData.historySummary(Path.of("demo/pseg_bills.csv"));
        assertEqual(15, ms.billedPeriods(), "billed_periods");
        assertClose(1595.67, ms.billsTotalUsd(), 1e-6, "bills_total_usd");
        assertEqual(4, ms.measuredKwhPeriods(), "measured_kwh_periods");
        assertClose(1680.88, ms.measuredKwhTotal(), 1e-6, "measured_kwh_total");
        assertEqual(9, ms.chartEstimatedKwhPeriods(), "chart_estimated_kwh_periods");
        assertClose(2400.0, ms.chartEstimatedKwhTotal(), 1e-6, "chart_estimated_kwh_total");
        assertClose(619.39, ms.seasonalMaxKwh(), 1e-6, "seasonal_max_kwh");
        assertClose(195.0, ms.seasonalMinKwh(), 1e-6, "seasonal_min_kwh");
        assertClose(3.18, ms.seasonalRatio(), 1e-6, "seasonal_ratio");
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
