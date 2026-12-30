package com.wattwise.weather;

import com.wattwise.disagg.Disaggregator;
import java.util.Arrays;

/**
 * Cooling/heating degree-day regression with nonnegative slopes matching src/wattwise/weather.py.
 */
public final class WeatherSensitivity {
    public record DegreeDays(double[] cdd, double[] hdd) {}

    public record SensitivityResult(
            double baseKwhPerDay,
            double coolingKwhPerCdd,
            double heatingKwhPerHdd,
            double rSquared,
            double weatherShare,
            int daysUsed) {}

    private WeatherSensitivity() {}

    public static DegreeDays degreeDays(double[] tempMeanF, double baseF) {
        if (!Double.isFinite(baseF)) {
            throw new IllegalArgumentException("baseF must be finite");
        }
        double[] cdd = new double[tempMeanF.length];
        double[] hdd = new double[tempMeanF.length];
        for (int i = 0; i < tempMeanF.length; i++) {
            cdd[i] = Math.max(0.0, tempMeanF[i] - baseF);
            hdd[i] = Math.max(0.0, baseF - tempMeanF[i]);
        }
        return new DegreeDays(cdd, hdd);
    }

    /**
     * Fit kwh/day = base + cool * CDD + heat * HDD with unconstrained intercept and
     * nonnegative slopes (cool >= 0, heat >= 0), checking all active-set combinations.
     */
    public static SensitivityResult temperatureSensitivity(double[] dailyKwh, double[] dailyTempF) {
        if (dailyKwh.length != dailyTempF.length || dailyKwh.length < 4) {
            throw new IllegalArgumentException("temperatureSensitivity needs at least 4 paired complete days");
        }
        int n = dailyKwh.length;
        DegreeDays dd = degreeDays(dailyTempF, 65.0);
        boolean varyC = hasVariation(dd.cdd());
        boolean varyH = hasVariation(dd.hdd());

        // Evaluate all valid nonnegative active sets over {cool, heat} with free intercept.
        double bestSse = Double.POSITIVE_INFINITY;
        double[] bestCoef = {mean(dailyKwh), 0.0, 0.0};

        boolean[][] candidates = {
                {false, false},
                {varyC, false},
                {false, varyH},
                {varyC, varyH}
        };
        for (boolean[] mask : candidates) {
            double[] coef = fitSubset(dailyKwh, dd.cdd(), dd.hdd(), mask[0], mask[1]);
            if (coef == null) continue;
            if (coef[1] < -1e-12 || coef[2] < -1e-12) continue;
            coef[1] = Math.max(0.0, coef[1]);
            coef[2] = Math.max(0.0, coef[2]);
            double sse = 0.0;
            for (int i = 0; i < n; i++) {
                double pred = coef[0] + coef[1] * dd.cdd()[i] + coef[2] * dd.hdd()[i];
                double e = dailyKwh[i] - pred;
                sse += e * e;
            }
            if (sse < bestSse) {
                bestSse = sse;
                bestCoef = coef;
            }
        }

        double yMean = mean(dailyKwh);
        double ssTot = 0.0;
        double ySum = 0.0;
        double weatherKwh = 0.0;
        for (int i = 0; i < n; i++) {
            double d = dailyKwh[i] - yMean;
            ssTot += d * d;
            ySum += dailyKwh[i];
            double yhat = bestCoef[0] + bestCoef[1] * dd.cdd()[i] + bestCoef[2] * dd.hdd()[i];
            weatherKwh += Math.max(0.0, yhat - bestCoef[0]);
        }
        double r2 = ssTot > 0.0 ? 1.0 - (bestSse / ssTot) : 0.0;
        double share = weatherKwh / Math.max(ySum, 1e-9);
        return new SensitivityResult(bestCoef[0], bestCoef[1], bestCoef[2], r2, share, n);
    }

    private static double[] fitSubset(double[] y, double[] cdd, double[] hdd, boolean useC, boolean useH) {
        int n = y.length;
        int cols = 1 + (useC ? 1 : 0) + (useH ? 1 : 0);
        double[][] xtx = new double[cols][cols];
        double[] xty = new double[cols];
        double[] row = new double[cols];
        for (int i = 0; i < n; i++) {
            int k = 0;
            row[k++] = 1.0;
            if (useC) row[k++] = cdd[i];
            if (useH) row[k] = hdd[i];
            for (int r = 0; r < cols; r++) {
                xty[r] += row[r] * y[i];
                for (int c = 0; c < cols; c++) xtx[r][c] += row[r] * row[c];
            }
        }
        double[] sol = Disaggregator.solveGaussian(xtx, xty);
        if (Arrays.stream(sol).anyMatch(v -> !Double.isFinite(v))) return null;
        double base = sol[0];
        int idx = 1;
        double cool = useC ? sol[idx++] : 0.0;
        double heat = useH ? sol[idx] : 0.0;
        return new double[]{base, cool, heat};
    }

    private static boolean hasVariation(double[] arr) {
        double min = arr[0];
        double max = arr[0];
        for (double v : arr) {
            if (v < min) min = v;
            if (v > max) max = v;
        }
        return (max - min) > 0.0;
    }

    private static double mean(double[] arr) {
        double s = 0.0;
        for (double v : arr) s += v;
        return s / arr.length;
    }
}
