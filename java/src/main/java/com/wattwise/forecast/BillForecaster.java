package com.wattwise.forecast;

import com.wattwise.disagg.Disaggregator;
import java.time.LocalDate;
import java.time.temporal.ChronoUnit;
import java.util.ArrayList;
import java.util.List;

/**
 * Daily electricity forecasting models mirroring src/wattwise/forecast.py:
 * - OLS with linear trend, weekday dummies, weekly Fourier terms, and CDD/HDD
 * - Weekly persistence baseline (weekly_naive)
 * - Mean absolute error (MAE) evaluator
 */
public final class BillForecaster {
    public record DailyForecast(LocalDate date, double forecastKwh, double loKwh, double hiKwh) {}

    private final int nFourier;
    private double[] coef;
    private double residStd;
    private LocalDate origin;

    public BillForecaster() {
        this(2);
    }

    public BillForecaster(int nFourier) {
        this.nFourier = nFourier;
    }

    public BillForecaster fit(List<LocalDate> dates, double[] dailyKwh, double[] cdd, double[] hdd) {
        if (dates.size() != dailyKwh.length || dates.isEmpty()) {
            throw new IllegalArgumentException("dates and dailyKwh must be non-empty and equal length");
        }
        this.origin = dates.get(0);
        int n = dates.size();
        int p = 1 + 1 + 6 + 2 * nFourier + 2;
        double[][] X = designMatrix(dates, cdd, hdd, origin, nFourier);

        double[][] xtx = new double[p][p];
        double[] xty = new double[p];
        for (int i = 0; i < n; i++) {
            for (int r = 0; r < p; r++) {
                xty[r] += X[i][r] * dailyKwh[i];
                for (int c = 0; c < p; c++) xtx[r][c] += X[i][r] * X[i][c];
            }
        }
        for (int d = 0; d < p; d++) xtx[d][d] += 1e-8;
        this.coef = Disaggregator.solveGaussian(xtx, xty);

        double sse = 0.0;
        for (int i = 0; i < n; i++) {
            double pred = dot(X[i], coef);
            double e = dailyKwh[i] - pred;
            sse += e * e;
        }
        int dof = Math.max(1, n - p);
        this.residStd = Math.sqrt(sse / dof);
        return this;
    }

    public List<DailyForecast> predictDays(List<LocalDate> dates, double[] cdd, double[] hdd) {
        if (coef == null) {
            throw new IllegalStateException("Call fit() before predictDays()");
        }
        double[][] X = designMatrix(dates, cdd, hdd, origin, nFourier);
        double half = 1.2816 * residStd;
        List<DailyForecast> out = new ArrayList<>(dates.size());
        for (int i = 0; i < dates.size(); i++) {
            double mu = Math.max(0.5, dot(X[i], coef));
            double lo = Math.max(0.5, mu - half);
            double hi = mu + half;
            out.add(new DailyForecast(dates.get(i), mu, lo, hi));
        }
        return out;
    }

    public double residualStd() {
        return residStd;
    }

    public static double[] weeklyNaiveForecast(double[] history, int horizon) {
        if (history.length < 7) {
            throw new IllegalArgumentException("weekly_naive requires at least 7 days of history");
        }
        double[] out = new double[horizon];
        for (int h = 0; h < horizon; h++) {
            out[h] = history[history.length - 7 + (h % 7)];
        }
        return out;
    }

    public static double mae(double[] actual, double[] predicted) {
        if (actual.length != predicted.length || actual.length == 0) {
            throw new IllegalArgumentException("actual and predicted must be non-empty and equal length");
        }
        double sum = 0.0;
        for (int i = 0; i < actual.length; i++) sum += Math.abs(actual[i] - predicted[i]);
        return sum / actual.length;
    }

    private static double[][] designMatrix(
            List<LocalDate> dates, double[] cdd, double[] hdd, LocalDate origin, int nFourier) {
        int n = dates.size();
        int p = 1 + 1 + 6 + 2 * nFourier + 2;
        double[][] X = new double[n][p];
        for (int i = 0; i < n; i++) {
            LocalDate d = dates.get(i);
            int col = 0;
            X[i][col++] = 1.0;
            double t = ChronoUnit.DAYS.between(origin, d);
            X[i][col++] = t;
            int pyDow = d.getDayOfWeek().getValue() - 1; // Mon=0..Sun=6
            for (int wd = 1; wd <= 6; wd++) {
                X[i][col++] = (pyDow == wd) ? 1.0 : 0.0;
            }
            for (int k = 1; k <= nFourier; k++) {
                double angle = 2.0 * Math.PI * k * t / 7.0;
                X[i][col++] = Math.sin(angle);
                X[i][col++] = Math.cos(angle);
            }
            X[i][col++] = cdd == null ? 0.0 : cdd[i];
            X[i][col] = hdd == null ? 0.0 : hdd[i];
        }
        return X;
    }

    private static double dot(double[] a, double[] b) {
        double s = 0.0;
        for (int i = 0; i < a.length; i++) s += a[i] * b[i];
        return s;
    }
}
