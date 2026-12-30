package com.wattwise;

import com.wattwise.forecast.OuterWindowHarness;
import com.wattwise.forecast.TinyMLP;
import com.wattwise.forecast.Tournament;
import com.wattwise.legacy.LegacyNamespace;

import java.time.LocalDate;
import java.util.ArrayList;
import java.util.List;

/**
 * Parity tests for Pass 5 modules (Tournament, TinyMLP, OuterWindowHarness, LegacyNamespace).
 */
public final class Pass5ModulesParityTest {

    private static final double TOL = 1e-9;

    public static void tournamentDecisionRuleMatchesSpec() {
        List<Tournament.HorizonScore> retainScores = List.of(
            new Tournament.HorizonScore("weekly_naive", 7, 10.0, 20.0, 1.0),
            new Tournament.HorizonScore("weekly_naive", 14, 20.0, 40.0, 1.0),
            new Tournament.HorizonScore("weekly_naive", 28, 40.0, 80.0, 1.0),
            new Tournament.HorizonScore("ridge", 7, 9.8, 19.9, 1.5),
            new Tournament.HorizonScore("ridge", 14, 19.5, 39.8, 1.5),
            new Tournament.HorizonScore("ridge", 28, 39.0, 79.0, 1.5)
        );
        Tournament.DecisionResult retain = Tournament.decide(retainScores);
        assertEqual("retain", retain.decision(), "retain when < 5% MAE gain");
        assertEqual("weekly_naive", retain.winner(), "weekly_naive retained");

        List<Tournament.HorizonScore> replaceScores = List.of(
            new Tournament.HorizonScore("weekly_naive", 7, 10.0, 20.0, 1.0),
            new Tournament.HorizonScore("weekly_naive", 14, 20.0, 40.0, 1.0),
            new Tournament.HorizonScore("weekly_naive", 28, 40.0, 80.0, 1.0),
            new Tournament.HorizonScore("ridge", 7, 9.2, 20.5, 2.0),
            new Tournament.HorizonScore("ridge", 14, 18.8, 41.0, 2.0),
            new Tournament.HorizonScore("ridge", 28, 39.5, 80.0, 2.0)
        );
        Tournament.DecisionResult replace = Tournament.decide(replaceScores);
        assertEqual("replace", replace.decision(), "replace when >= 5% gain on 2+ horizons");
        assertEqual("ridge", replace.winner(), "ridge wins");
    }

    public static void tinyMlpForwardAndAdamFitWork() {
        double[][] w1 = {{0.5, -0.5}, {1.0, 0.25}};
        double[] b1 = {0.1, -0.1};
        double[] w2 = {0.8, -0.4};
        double b2 = 0.2;
        TinyMLP fixed = TinyMLP.fromWeights(w1, b1, w2, b2);
        double expected = b2 + Math.tanh(1.0 * 0.5 + 2.0 * 1.0 + 0.1) * 0.8
            + Math.tanh(1.0 * -0.5 + 2.0 * 0.25 - 0.1) * -0.4;
        assertClose(expected, fixed.predictOne(new double[]{1.0, 2.0}), TOL, "TinyMLP exact forward pass");

        double[][] x = {{0.0}, {1.0}, {2.0}, {3.0}};
        double[] y = {1.0, 3.0, 5.0, 7.0};
        TinyMLP trained = new TinyMLP(1, 8, 0.05, 400, 42L).fit(x, y);
        double mse = 0.0;
        for (int i = 0; i < x.length; i++) {
            double e = trained.predictOne(x[i]) - y[i];
            mse += e * e;
        }
        mse /= x.length;
        if (mse > 0.25) {
            throw new AssertionError("TinyMLP Adam fit did not converge well enough: mse=" + mse);
        }
    }

    public static void outerWindowHarnessAndLegacyNamespaceWork() {
        List<LocalDate> origins = new ArrayList<>();
        for (int i = 0; i < 12; i++) origins.add(LocalDate.of(2026, 7, 1).plusDays(i * 7L));
        List<OuterWindowHarness.OuterWindow> windows = OuterWindowHarness.partitionOuterWindows(origins, 3);
        assertEqual(3, windows.size(), "3 outer windows");
        assertEqual(4, windows.get(0).origins().size(), "window 0 size");
        assertEqual(4, windows.get(2).origins().size(), "window 2 size");

        OuterWindowHarness.PromotionVerdict notMeasured = OuterWindowHarness.evaluatePromotion("ridge", false, 10.0, 8.0, 0.8, 0.8);
        assertEqual("not_measured", notMeasured.status(), "historical data never promotes");
        assertEqual(false, notMeasured.promoted(), "not promoted");

        OuterWindowHarness.PromotionVerdict promote = OuterWindowHarness.evaluatePromotion("ridge", true, 10.0, 9.0, 0.8, 0.78);
        assertEqual("promote", promote.status(), "fresh data clears guardrails");
        assertEqual(true, promote.promoted(), "promoted");

        assertEqual(18, LegacyNamespace.EXPORTED_ENTRYPOINTS.size(), "legacy entrypoint count");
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
