package com.wattwise.forecast;

import java.util.List;

/**
 * Horizon-aware forecasting benchmark metrics, feature specs, and temporal
 * integrity guards (P2).
 *
 * Ports core logic from {@code src/wattwise/forecast_experiments.py}.
 */
public final class ForecastExperiments {

    public static final int SEED = 20261217;
    public static final int[] HORIZONS = {1, 7, 14, 28};
    public static final int MAX_HORIZON = 28;
    public static final int LEARNING_WINDOW_DAYS = 240;
    public static final int MIN_HISTORY_DAYS = 56;
    public static final int EVAL_DAYS = 84;
    public static final int ORIGIN_STEP_DAYS = 7;
    public static final int CALIBRATION_MAX_ORIGINS = 12;
    public static final int BOOTSTRAP_BLOCK_LENGTH = 4;
    public static final int BOOTSTRAP_RESAMPLES = 2000;
    public static final double DECLARED_PEAK_PRICE = 0.30;
    public static final double DECLARED_OFFPEAK_PRICE = 0.15;
    public static final double DECLARED_FLAT_PRICE = 0.20;
    public static final double PROMOTION_MIN_RELATIVE_IMPROVEMENT = 0.05;
    public static final double PROMOTION_MAX_COVERAGE_DROP = 0.05;

    public static final class TemporalIntegrityException extends RuntimeException {
        public TemporalIntegrityException(String message) { super(message); }
    }

    public record FeatureSpec(String name, int lagDays, int windowDays, boolean knownInAdvance) {
        public FeatureSpec {
            if (lagDays < 0) {
                throw new TemporalIntegrityException("feature '" + name + "' has a negative lag");
            }
            if (lagDays == 0 && !knownInAdvance) {
                throw new TemporalIntegrityException(
                    "observed feature '" + name + "' must lag the target day; only calendar facts are known in advance");
            }
            if (windowDays < 1) {
                throw new TemporalIntegrityException("feature '" + name + "' needs a window of at least one day");
            }
        }
    }

    private ForecastExperiments() {}

    public static List<FeatureSpec> dailyFeatureSpecs() {
        return List.of(
            new FeatureSpec("lag_1", 1, 1, false),
            new FeatureSpec("lag_2", 2, 1, false),
            new FeatureSpec("lag_7", 7, 1, false),
            new FeatureSpec("lag_14", 14, 1, false),
            new FeatureSpec("lag_28", 28, 1, false),
            new FeatureSpec("rolling_mean_7", 1, 7, false),
            new FeatureSpec("rolling_mean_28", 1, 28, false),
            new FeatureSpec("weekday_0", 0, 1, true),
            new FeatureSpec("weekday_1", 0, 1, true),
            new FeatureSpec("weekday_2", 0, 1, true),
            new FeatureSpec("weekday_3", 0, 1, true),
            new FeatureSpec("weekday_4", 0, 1, true),
            new FeatureSpec("weekday_5", 0, 1, true)
        );
    }

    public static double mae(double[] actual, double[] predicted) {
        checkEqualLength(actual, predicted);
        double s = 0.0;
        for (int i = 0; i < actual.length; i++) s += Math.abs(actual[i] - predicted[i]);
        return s / actual.length;
    }

    public static double rmse(double[] actual, double[] predicted) {
        checkEqualLength(actual, predicted);
        double s = 0.0;
        for (int i = 0; i < actual.length; i++) {
            double d = actual[i] - predicted[i];
            s += d * d;
        }
        return Math.sqrt(s / actual.length);
    }

    public static double bias(double[] actual, double[] predicted) {
        checkEqualLength(actual, predicted);
        double s = 0.0;
        for (int i = 0; i < actual.length; i++) s += (predicted[i] - actual[i]);
        return s / actual.length;
    }

    public static double pinballLoss(double actual, double predicted, double quantile) {
        double error = actual - predicted;
        return Math.max(quantile * error, (quantile - 1.0) * error);
    }

    public static double billSubtotal(double peakKwh, double offpeakKwh) {
        return peakKwh * DECLARED_PEAK_PRICE + offpeakKwh * DECLARED_OFFPEAK_PRICE;
    }

    private static void checkEqualLength(double[] a, double[] b) {
        if (a == null || b == null || a.length == 0 || a.length != b.length) {
            throw new IllegalArgumentException("arrays must be non-empty and equal length");
        }
    }
}
