package com.wattwise.calibration;

import java.util.Arrays;
import java.util.List;

/**
 * Prequential interval calibration scoring (Winkler interval score, pinball loss,
 * expanding-quantile and rolling conformal-like 80% bands) mirroring src/wattwise/calibration.py.
 */
public final class Calibration {
    public static final double DEFAULT_ALPHA = 0.20;
    public static final double NOMINAL_COVERAGE = 0.80;
    public static final int ROLLING_CALIBRATION_ORIGINS = 12;

    public record Band(double lower, double upper) {
        public double width() {
            return upper - lower;
        }

        public boolean covers(double actual) {
            return actual >= lower && actual <= upper;
        }
    }

    public record IntervalRow(double actual, double lower, double upper) {}

    public record Summary(
            int covered,
            int total,
            Double coverage,
            Double meanWidth,
            Double meanIntervalScore) {}

    private Calibration() {}

    /** Winkler interval score for a central (1 - alpha) band. Lower is better. */
    public static double intervalScore(double actual, double lower, double upper, double alpha) {
        if (alpha <= 0.0 || alpha >= 1.0) {
            throw new IllegalArgumentException("alpha must be in (0, 1)");
        }
        double score = upper - lower;
        if (actual < lower) {
            score += (2.0 / alpha) * (lower - actual);
        } else if (actual > upper) {
            score += (2.0 / alpha) * (actual - upper);
        }
        return score;
    }

    public static double pinballLoss(double actual, double quantileValue, double tau) {
        double error = actual - quantileValue;
        return Math.max(tau * error, (tau - 1.0) * error);
    }

    /** Compute one 80% band using only earlier admissible residuals (0 look-ahead). */
    public static Band band(String method, double[] residuals, double predicted, double alpha) {
        if (residuals == null || residuals.length == 0) {
            throw new IllegalArgumentException("residuals must be non-empty");
        }
        double[] active = residuals;
        if (method.startsWith("rolling") && residuals.length > ROLLING_CALIBRATION_ORIGINS) {
            active = Arrays.copyOfRange(residuals, residuals.length - ROLLING_CALIBRATION_ORIGINS, residuals.length);
        }
        if (method.endsWith("quantile")) {
            double[] sorted = active.clone();
            Arrays.sort(sorted);
            double lo = quantile(sorted, alpha / 2.0);
            double hi = quantile(sorted, 1.0 - alpha / 2.0);
            return new Band(predicted + lo, predicted + hi);
        }
        // Finite-sample conformal-like symmetric band.
        int n = active.length;
        double level = Math.min(Math.ceil((n + 1) * (1.0 - alpha)) / n, 1.0);
        double[] absRes = new double[n];
        for (int i = 0; i < n; i++) absRes[i] = Math.abs(active[i]);
        Arrays.sort(absRes);
        double half = quantile(absRes, level);
        return new Band(predicted - half, predicted + half);
    }

    public static Summary summarize(List<IntervalRow> rows, double alpha) {
        if (rows == null || rows.isEmpty()) {
            return new Summary(0, 0, null, null, null);
        }
        int covered = 0;
        double widthSum = 0.0;
        double scoreSum = 0.0;
        for (IntervalRow r : rows) {
            if (r.actual() >= r.lower() && r.actual() <= r.upper()) covered++;
            widthSum += (r.upper() - r.lower());
            scoreSum += intervalScore(r.actual(), r.lower(), r.upper(), alpha);
        }
        int n = rows.size();
        return new Summary(covered, n, (double) covered / n, widthSum / n, scoreSum / n);
    }

    /** Linear-interpolated quantile matching NumPy's default method="linear". */
    public static double quantile(double[] sorted, double q) {
        if (sorted.length == 0) return 0.0;
        if (q <= 0.0) return sorted[0];
        if (q >= 1.0) return sorted[sorted.length - 1];
        double idx = q * (sorted.length - 1);
        int lo = (int) Math.floor(idx);
        int hi = (int) Math.ceil(idx);
        if (lo == hi) return sorted[lo];
        return sorted[lo] + (idx - lo) * (sorted[hi] - sorted[lo]);
    }
}
