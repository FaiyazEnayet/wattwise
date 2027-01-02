package com.wattwise;

import java.util.List;

/** Zero-dependency parity test runner verifying all Java core modules against Python fixtures. */
public final class ParityRunner {
    private static int passed = 0;
    private static int failed = 0;

    public static void assertTrue(boolean cond, String message) {
        if (!cond) throw new AssertionError("Assertion failed: " + message);
    }

    public static void assertEquals(Object expected, Object actual, String message) {
        if (expected == null ? actual != null : !expected.equals(actual)) {
            throw new AssertionError(message + " | expected=" + expected + " actual=" + actual);
        }
    }

    public static void assertApprox(double expected, double actual, double tol, String message) {
        if (!Double.isFinite(actual) || Math.abs(expected - actual) > tol) {
            throw new AssertionError(message + " | expected=" + expected + " actual=" + actual + " tol=" + tol);
        }
    }

    public static void assertThrows(Class<? extends Throwable> type, Runnable action, String message) {
        try {
            action.run();
        } catch (Throwable t) {
            if (type.isInstance(t)) return;
            throw new AssertionError(message + " | expected " + type.getSimpleName() + " got " + t);
        }
        throw new AssertionError(message + " | expected exception " + type.getSimpleName() + " was not thrown");
    }

    private static void runCase(String name, ThrowingRunnable r) {
        try {
            r.run();
            passed++;
            System.out.println("PASS " + name);
        } catch (Throwable t) {
            failed++;
            System.err.println("FAIL " + name + ": " + t.getMessage());
        }
    }

    @FunctionalInterface
    public interface ThrowingRunnable {
        void run() throws Exception;
    }

    public record TestCase(String name, ThrowingRunnable body) {}

    public static void main(String[] args) {
        List<TestCase> suite = List.of(
                new TestCase("federalHolidays2026Exact", RatesAndReconciliationParityTest::federalHolidays2026Exact),
                new TestCase("rate180IncrementalSummerTier", RatesAndReconciliationParityTest::rate180IncrementalSummerTier),
                new TestCase("rate194PublishedApproximation", RatesAndReconciliationParityTest::rate194PublishedApproximation),
                new TestCase("reconciliationPreservesExact005136And004927", RatesAndReconciliationParityTest::reconciliationPreservesExact005136And004927),
                new TestCase("rate194HistoryScalingDoublesAndHalves", RatesAndReconciliationParityTest::rate194HistoryScalingDoublesAndHalves),
                new TestCase("tariffScheduleMatchesGoldenVectors", RatesAndReconciliationParityTest::tariffScheduleMatchesGoldenVectors),
                new TestCase("tariffPolicyFingerprintMatchesPython", TariffPolicyAndOptimizerTest::tariffPolicyFingerprintMatchesPython),
                new TestCase("tariffPolicyMismatchRejected", TariffPolicyAndOptimizerTest::tariffPolicyMismatchRejected),
                new TestCase("loadShiftConservesEnergyAndCapacity", TariffPolicyAndOptimizerTest::loadShiftConservesEnergyAndCapacity),
                new TestCase("contiguousTaskSchedulerAndHoliday", TariffPolicyAndOptimizerTest::contiguousTaskSchedulerAndHoliday),
                new TestCase("tariffChoiceGuardPassFailUnverified", TariffChoiceParityTest::tariffChoiceGuardPassFailUnverified),
                new TestCase("tariffChoiceCoverageRegretAndBootstrap", TariffChoiceParityTest::tariffChoiceCoverageRegretAndBootstrap),
                new TestCase("espiSampleTouAuditMatchesPython", EspiAndRegistryParityTest::espiSampleTouAuditMatchesPython),
                new TestCase("espiRejectsMalformedDuplicateOverlapNegative", EspiAndRegistryParityTest::espiRejectsMalformedDuplicateOverlapNegative),
                new TestCase("registryValidatesAllReferenceTariffs", EspiAndRegistryParityTest::registryValidatesAllReferenceTariffs),
                new TestCase("registryRejectsSemanticViolations", EspiAndRegistryParityTest::registryRejectsSemanticViolations),
                new TestCase("billExplainerFiveFactorShapleyExact", ExtendedModulesParityTest::billExplainerFiveFactorShapleyExact),
                new TestCase("billExplainerFourFactorShapleyExact", ExtendedModulesParityTest::billExplainerFourFactorShapleyExact),
                new TestCase("householdTariffConfigAndDstCoverage", ExtendedModulesParityTest::householdTariffConfigAndDstCoverage),
                new TestCase("disaggregatorNnlsRecoversExactComponents", ExtendedModulesParityTest::disaggregatorNnlsRecoversExactComponents),
                new TestCase("anomalyDetectorFlagsHighWeekdayAndExplains", ExtendedModulesParityTest::anomalyDetectorFlagsHighWeekdayAndExplains),
                new TestCase("insightsWhatIfMatchesPythonScaling", ExtendedModulesParityTest::insightsWhatIfMatchesPythonScaling),
                new TestCase("calibrationScoresAndBandsMatchPython", ExtendedModulesParityTest::calibrationScoresAndBandsMatchPython),
                new TestCase("weatherSensitivityRecoversNonNegativeSlopes", ExtendedModulesParityTest::weatherSensitivityRecoversNonNegativeSlopes),
                new TestCase("billForecasterAndWeeklyNaive", ExtendedModulesParityTest::billForecasterAndWeeklyNaive),
                new TestCase("tariffSweepMatchesPython", Pass3ModulesParityTest::tariffSweepMatchesPython),
                new TestCase("tariffSensitivityMatchesCoreRules", Pass3ModulesParityTest::tariffSensitivityMatchesCoreRules),
                new TestCase("calibrationDriftMatchesPython", Pass3ModulesParityTest::calibrationDriftMatchesPython),
                new TestCase("weatherFalsificationMatchesPython", Pass3ModulesParityTest::weatherFalsificationMatchesPython),
                new TestCase("contractsAndProvenanceAndMeasuredMatchPython", Pass3ModulesParityTest::contractsAndProvenanceAndMeasuredMatchPython),
                new TestCase("greenButtonIngestMatchesPython", Pass4ModulesParityTest::greenButtonIngestMatchesPython),
                new TestCase("horizonOriginsAndForecastExperimentsMatchPython", Pass4ModulesParityTest::horizonOriginsAndForecastExperimentsMatchPython),
                new TestCase("appliancesAnalyzeSyntheticAndAuditMatchPython", Pass4ModulesParityTest::appliancesAnalyzeSyntheticAndAuditMatchPython),
                new TestCase("decisionReportBuilderPreservesExactReconciliation", Pass4ModulesParityTest::decisionReportBuilderPreservesExactReconciliation),
                new TestCase("tournamentDecisionRuleMatchesSpec", Pass5ModulesParityTest::tournamentDecisionRuleMatchesSpec),
                new TestCase("tinyMlpForwardAndAdamFitWork", Pass5ModulesParityTest::tinyMlpForwardAndAdamFitWork),
                new TestCase("outerWindowHarnessAndLegacyNamespaceWork", Pass5ModulesParityTest::outerWindowHarnessAndLegacyNamespaceWork),
                new TestCase("demoProfileCalibratesAndIsDeterministic", Pass6ParityCompletionTest::demoProfileCalibratesAndIsDeterministic),
                new TestCase("whatIfScenariosMatchRatesAndValidate", Pass6ParityCompletionTest::whatIfScenariosMatchRatesAndValidate),
                new TestCase("weatherModelCompleteDaysAndBoundedOls", Pass6ParityCompletionTest::weatherModelCompleteDaysAndBoundedOls),
                new TestCase("taskSchedulerMatchesBruteForceAndCertifies", Pass6ParityCompletionTest::taskSchedulerMatchesBruteForceAndCertifies),
                new TestCase("tariffPolicyHelpersMatchPython", Pass6ParityCompletionTest::tariffPolicyHelpersMatchPython),
                new TestCase("allFiveNewCliCommandsWork", Pass6ParityCompletionTest::allFiveNewCliCommandsWork),
                new TestCase("exactMatchesBruteForceZeroGap", JointEvHvacParityTest::exactMatchesBruteForceZeroGap),
                new TestCase("rate194SummerWeekdaySavesVsBaseline", JointEvHvacParityTest::rate194SummerWeekdaySavesVsBaseline),
                new TestCase("demandChargeCouplingExactVsBruteForce", JointEvHvacParityTest::demandChargeCouplingExactVsBruteForce),
                new TestCase("infeasibleDeadlineDetectedCleanly", JointEvHvacParityTest::infeasibleDeadlineDetectedCleanly),
                new TestCase("randomizedPropertyInvariantsMatchBruteForce", JointEvHvacParityTest::randomizedPropertyInvariantsMatchBruteForce),
                new TestCase("zeroPriceAndPeakDemandOnlyBoundaries", JointEvHvacParityTest::zeroPriceAndPeakDemandOnlyBoundaries),
                new TestCase("panelCapCouplingForcesSequentialScheduling", JointEvHvacParityTest::panelCapCouplingForcesSequentialScheduling),
                new TestCase("invalidProblemInputsRejected", JointEvHvacParityTest::invalidProblemInputsRejected)
        );

        for (TestCase tc : suite) {
            runCase(tc.name(), tc.body());
        }
        System.out.printf("%nSummary: %d passed, %d failed%n", passed, failed);
        if (failed > 0) System.exit(1);
    }
}
