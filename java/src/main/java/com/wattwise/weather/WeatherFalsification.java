package com.wattwise.weather;

import java.time.DayOfWeek;
import java.time.LocalDate;
import java.util.List;
import java.util.Map;

/**
 * Weather association falsification helpers (E4): frozen protocol constants,
 * feature engineering, standardized ridge regression, error summarization,
 * paired improvement checks, and the attribution-guarded decision rule.
 *
 * Ports core logic from {@code src/wattwise/weather_falsification.py}.
 */
public final class WeatherFalsification {

    public static final int N_ORIGINS = 84;
    public static final int N_SELECTION = 56;
    public static final int TRAIN_WINDOW_DAYS = 240;
    public static final double WIN_MARGIN = 0.05;
    public static final double[] THRESHOLD_GRID = {60.0, 62.0, 65.0, 68.0, 70.0, 72.0};
    public static final double RIDGE_PENALTY = 10.0;
    public static final int MIN_TRAIN_SAMPLES = 28;
    public static final List<String> CANDIDATES = List.of(
        "cdd_threshold", "cdd_lagtemp", "cdd_humidity", "ridge_weather", "tree_weather"
    );
    public static final List<String> REGIMES = List.of("realized", "operational");

    public record DailyWeather(double tempF, double humidityPct) {}

    public record Summary(int origins, Double mae, Double bias, Double wape) {}

    public record PairedImprovement(Double improvementFraction, Double pairedControlMae, int pairedOrigins) {}

    public record RidgeModel(double[] coef, double[] xMean, double[] xStd, double yMean, double yStd) {
        public double predict(double[] row) {
            double dot = 0.0;
            for (int i = 0; i < coef.length; i++) {
                dot += ((row[i] - xMean[i]) / xStd[i]) * coef[i];
            }
            return dot * yStd + yMean;
        }
    }

    public record DecisionResult(String decision, String winner) {}

    private WeatherFalsification() {}

    /**
     * One-hot weekday indicators for Monday..Saturday (Sunday is the reference).
     */
    public static double[] weekdayOneHot(LocalDate day) {
        DayOfWeek dow = day.getDayOfWeek();
        double[] out = new double[6];
        // Python weekday(): Monday=0..Saturday=5, Sunday=6; indicators for d in 1..6 (Tue..Sun -> Mon..Sat order).
        int pyWeekday = dow.getValue() - 1;
        for (int i = 0; i < 6; i++) {
            out[i] = (pyWeekday == (i + 1)) ? 1.0 : 0.0;
        }
        return out;
    }

    /**
     * Weather feature vector for one target day, or null if required weather is missing.
     * Order: [lag_temp, temp, humidity_frac, cdd65, cdd65_x_hum, cdd_thresh].
     */
    public static double[] featuresForDay(
        Map<LocalDate, DailyWeather> weather,
        LocalDate day,
        String regime,
        double threshold
    ) {
        DailyWeather lag = weather.get(day.minusDays(1));
        if (lag == null || !Double.isFinite(lag.tempF())) {
            return null;
        }
        LocalDate src = "realized".equals(regime) ? day : day.minusDays(1);
        DailyWeather reg = weather.get(src);
        if (reg == null || !Double.isFinite(reg.tempF()) || !Double.isFinite(reg.humidityPct())) {
            return null;
        }
        double humidityFrac = reg.humidityPct() / 100.0;
        double cdd65 = Math.max(reg.tempF() - 65.0, 0.0);
        return new double[]{
            lag.tempF(),
            reg.tempF(),
            humidityFrac,
            cdd65,
            cdd65 * humidityFrac,
            Math.max(reg.tempF() - threshold, 0.0)
        };
    }

    /**
     * Closed-form ridge regression on standardized features and centered target.
     */
    public static RidgeModel fitRidge(double[][] features, double[] targets, double penalty) {
        int n = features.length;
        int p = features[0].length;
        double[] xMean = new double[p];
        double[] xStd = new double[p];
        for (int j = 0; j < p; j++) {
            double s = 0.0;
            for (int i = 0; i < n; i++) s += features[i][j];
            xMean[j] = s / n;
            double var = 0.0;
            for (int i = 0; i < n; i++) {
                double d = features[i][j] - xMean[j];
                var += d * d;
            }
            double sd = Math.sqrt(var / n);
            xStd[j] = (sd < 1e-8) ? 1.0 : sd;
        }
        double yMean = 0.0;
        for (double y : targets) yMean += y;
        yMean /= n;
        double yVar = 0.0;
        for (double y : targets) {
            double d = y - yMean;
            yVar += d * d;
        }
        double yStd = Math.sqrt(yVar / n);
        if (yStd <= 1e-8) yStd = 1.0;

        double[][] xScaled = new double[n][p];
        double[] yCentered = new double[n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < p; j++) {
                xScaled[i][j] = (features[i][j] - xMean[j]) / xStd[j];
            }
            yCentered[i] = (targets[i] - yMean) / yStd;
        }

        double[][] a = new double[p][p];
        double[] b = new double[p];
        for (int i = 0; i < p; i++) {
            for (int j = 0; j < p; j++) {
                double sum = 0.0;
                for (int r = 0; r < n; r++) sum += xScaled[r][i] * xScaled[r][j];
                a[i][j] = sum + ((i == j) ? penalty : 0.0);
            }
            double rhs = 0.0;
            for (int r = 0; r < n; r++) rhs += xScaled[r][i] * yCentered[r];
            b[i] = rhs;
        }
        double[] coef = solveLinearSystem(a, b);
        return new RidgeModel(coef, xMean, xStd, yMean, yStd);
    }

    public static Summary summarize(Double[] predictions, double[] actual) {
        int count = 0;
        double absErrSum = 0.0;
        double biasSum = 0.0;
        double obsSum = 0.0;
        for (int i = 0; i < actual.length; i++) {
            if (predictions[i] == null) continue;
            count++;
            double err = actual[i] - predictions[i];
            absErrSum += Math.abs(err);
            biasSum += -err;
            obsSum += actual[i];
        }
        if (count == 0) {
            return new Summary(0, null, null, null);
        }
        return new Summary(
            count,
            absErrSum / count,
            biasSum / count,
            absErrSum / Math.max(obsSum, 1e-9)
        );
    }

    public static PairedImprovement pairedImprovement(
        Double[] candidatePredictions,
        Double[] controlPredictions,
        double[] actual
    ) {
        int count = 0;
        double candAbs = 0.0;
        double ctrlAbs = 0.0;
        for (int i = 0; i < actual.length; i++) {
            if (candidatePredictions[i] == null || controlPredictions[i] == null) continue;
            count++;
            candAbs += Math.abs(actual[i] - candidatePredictions[i]);
            ctrlAbs += Math.abs(actual[i] - controlPredictions[i]);
        }
        if (count == 0) {
            return new PairedImprovement(null, null, 0);
        }
        double candMae = candAbs / count;
        double ctrlMae = ctrlAbs / count;
        if (ctrlMae <= 0.0) {
            return new PairedImprovement(null, ctrlMae, count);
        }
        return new PairedImprovement((ctrlMae - candMae) / ctrlMae, ctrlMae, count);
    }

    /**
     * Attribution-guarded falsification rule: operational weather passes only if
     * it beats both the weekday median baseline and the weekday-only regression
     * by at least WIN_MARGIN (5%).
     */
    public static DecisionResult decide(
        String bestOperationalModel,
        Double improvementVsControl,
        Double improvementVsWeekdayOnly
    ) {
        boolean pass = improvementVsControl != null
            && improvementVsControl >= WIN_MARGIN
            && improvementVsWeekdayOnly != null
            && improvementVsWeekdayOnly >= WIN_MARGIN;
        return new DecisionResult(pass ? "YES" : "NO", pass ? bestOperationalModel : null);
    }

    private static double[] solveLinearSystem(double[][] a, double[] b) {
        int n = b.length;
        double[][] m = new double[n][n + 1];
        for (int i = 0; i < n; i++) {
            System.arraycopy(a[i], 0, m[i], 0, n);
            m[i][n] = b[i];
        }
        for (int col = 0; col < n; col++) {
            int pivot = col;
            double best = Math.abs(m[col][col]);
            for (int r = col + 1; r < n; r++) {
                double val = Math.abs(m[r][col]);
                if (val > best) {
                    best = val;
                    pivot = r;
                }
            }
            if (best < 1e-12) {
                throw new IllegalArgumentException("singular matrix in ridge solver");
            }
            double[] tmp = m[col];
            m[col] = m[pivot];
            m[pivot] = tmp;
            double div = m[col][col];
            for (int j = col; j <= n; j++) m[col][j] /= div;
            for (int r = 0; r < n; r++) {
                if (r == col) continue;
                double factor = m[r][col];
                for (int j = col; j <= n; j++) m[r][j] -= factor * m[col][j];
            }
        }
        double[] x = new double[n];
        for (int i = 0; i < n; i++) x[i] = m[i][n];
        return x;
    }
}
