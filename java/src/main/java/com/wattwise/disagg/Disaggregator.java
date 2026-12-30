package com.wattwise.disagg;

import java.time.LocalDateTime;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Appliance disaggregation (NILM-lite) using Lawson-Hanson non-negative least squares (NNLS),
 * mirroring src/wattwise/disagg.py.
 */
public final class Disaggregator {
    public static final List<String> APPLIANCE_NAMES = List.of(
            "baseload", "hvac", "water_heater", "dishwasher", "laundry", "cooking", "lighting_plug");

    public record DisaggResult(Map<String, Double> attributionKwh, double rmseKwh) {}

    public record HourlyReading(LocalDateTime timestamp, double kwh) {}

    private Disaggregator() {}

    public static Map<String, double[]> defaultShapes() {
        Map<String, double[]> shapes = new LinkedHashMap<>();
        double[] base = new double[24];
        Arrays.fill(base, 1.0 / 24.0);
        shapes.put("baseload", base);

        double[] hv = new double[24];
        for (int h = 0; h < 24; h++) {
            hv[h] = Math.max(0.0, Math.sin(2.0 * Math.PI * (h - 9) / 24.0));
        }
        shapes.put("hvac", normalize(hv));

        double[] wh = new double[24];
        wh[6] = 0.5; wh[7] = 0.5; wh[18] = 0.5; wh[19] = 0.5;
        shapes.put("water_heater", normalize(wh));

        double[] dw = new double[24];
        dw[20] = 1.0; dw[21] = 1.0;
        shapes.put("dishwasher", normalize(dw));

        double[] ld = new double[24];
        ld[19] = 1.0; ld[20] = 1.0;
        shapes.put("laundry", normalize(ld));

        double[] ck = new double[24];
        ck[17] = 1.0; ck[18] = 1.0;
        shapes.put("cooking", normalize(ck));

        double[] li = new double[24];
        li[6] = 0.2; li[7] = 0.2;
        for (int h = 17; h < 23; h++) li[h] = 0.8;
        shapes.put("lighting_plug", normalize(li));
        return shapes;
    }

    /** Align one day's readings into a 24-element vector indexed by clock hour (DST-safe). */
    public static double[] clockHourVector(List<HourlyReading> dayReadings) {
        double[] vec = new double[24];
        for (HourlyReading r : dayReadings) {
            vec[r.timestamp().getHour()] += r.kwh();
        }
        return vec;
    }

    public static DisaggResult disaggregateDay(double[] hourlyKwh, Map<String, double[]> shapes) {
        if (hourlyKwh.length != 24) {
            throw new IllegalArgumentException(
                    "disaggregateDay needs 24 clock-hour values, got " + hourlyKwh.length);
        }
        int m = 24;
        int n = APPLIANCE_NAMES.size();
        double[][] A = new double[m][n];
        for (int j = 0; j < n; j++) {
            double[] shape = shapes.get(APPLIANCE_NAMES.get(j));
            for (int i = 0; i < m; i++) {
                A[i][j] = shape[i];
            }
        }
        double[] x = nnls(A, hourlyKwh);
        double sse = 0.0;
        for (int i = 0; i < m; i++) {
            double recon = 0.0;
            for (int j = 0; j < n; j++) recon += A[i][j] * x[j];
            double diff = recon - hourlyKwh[i];
            sse += diff * diff;
        }
        Map<String, Double> attr = new LinkedHashMap<>();
        for (int j = 0; j < n; j++) {
            attr.put(APPLIANCE_NAMES.get(j), x[j]);
        }
        return new DisaggResult(attr, Math.sqrt(sse / m));
    }

    /** Active-set Lawson-Hanson NNLS solver minimizing ||Ax - b||_2 subject to x >= 0. */
    public static double[] nnls(double[][] A, double[] b) {
        int m = A.length;
        int n = A[0].length;
        double[] x = new double[n];
        boolean[] passive = new boolean[n];
        int maxIter = 5 * n;

        for (int iter = 0; iter < maxIter; iter++) {
            double[] w = gradient(A, b, x, m, n);
            int bestIdx = -1;
            double bestVal = 1e-12;
            for (int j = 0; j < n; j++) {
                if (!passive[j] && w[j] > bestVal) {
                    bestVal = w[j];
                    bestIdx = j;
                }
            }
            if (bestIdx < 0) break;
            passive[bestIdx] = true;

            while (true) {
                double[] s = solvePassiveLS(A, b, passive, m, n);
                boolean allPositive = true;
                for (int j = 0; j < n; j++) {
                    if (passive[j] && s[j] <= 0.0) {
                        allPositive = false;
                        break;
                    }
                }
                if (allPositive) {
                    System.arraycopy(s, 0, x, 0, n);
                    break;
                }
                double alpha = Double.POSITIVE_INFINITY;
                for (int j = 0; j < n; j++) {
                    if (passive[j] && s[j] <= 0.0) {
                        double ratio = x[j] / (x[j] - s[j]);
                        if (ratio < alpha) alpha = ratio;
                    }
                }
                for (int j = 0; j < n; j++) {
                    x[j] += alpha * (s[j] - x[j]);
                    if (passive[j] && Math.abs(x[j]) <= 1e-12) {
                        x[j] = 0.0;
                        passive[j] = false;
                    }
                }
            }
        }
        return x;
    }

    private static double[] gradient(double[][] A, double[] b, double[] x, int m, int n) {
        double[] r = new double[m];
        for (int i = 0; i < m; i++) {
            double ax = 0.0;
            for (int j = 0; j < n; j++) ax += A[i][j] * x[j];
            r[i] = b[i] - ax;
        }
        double[] w = new double[n];
        for (int j = 0; j < n; j++) {
            double sum = 0.0;
            for (int i = 0; i < m; i++) sum += A[i][j] * r[i];
            w[j] = sum;
        }
        return w;
    }

    private static double[] solvePassiveLS(double[][] A, double[] b, boolean[] passive, int m, int n) {
        int[] cols = new int[n];
        int k = 0;
        for (int j = 0; j < n; j++) {
            if (passive[j]) cols[k++] = j;
        }
        double[][] ata = new double[k][k];
        double[] atb = new double[k];
        for (int r = 0; r < k; r++) {
            int cr = cols[r];
            double rhs = 0.0;
            for (int i = 0; i < m; i++) rhs += A[i][cr] * b[i];
            atb[r] = rhs;
            for (int c = r; c < k; c++) {
                int cc = cols[c];
                double dot = 0.0;
                for (int i = 0; i < m; i++) dot += A[i][cr] * A[i][cc];
                ata[r][c] = dot;
                ata[c][r] = dot;
            }
            ata[r][r] += 1e-12;
        }
        double[] sol = solveGaussian(ata, atb);
        double[] s = new double[n];
        for (int r = 0; r < k; r++) s[cols[r]] = sol[r];
        return s;
    }

    public static double[] solveGaussian(double[][] M, double[] rhs) {
        int n = rhs.length;
        double[][] aug = new double[n][n + 1];
        for (int i = 0; i < n; i++) {
            System.arraycopy(M[i], 0, aug[i], 0, n);
            aug[i][n] = rhs[i];
        }
        for (int col = 0; col < n; col++) {
            int pivot = col;
            double maxAbs = Math.abs(aug[col][col]);
            for (int row = col + 1; row < n; row++) {
                double val = Math.abs(aug[row][col]);
                if (val > maxAbs) {
                    maxAbs = val;
                    pivot = row;
                }
            }
            double[] tmp = aug[col]; aug[col] = aug[pivot]; aug[pivot] = tmp;
            double diag = aug[col][col];
            if (Math.abs(diag) < 1e-15) continue;
            for (int row = col + 1; row < n; row++) {
                double factor = aug[row][col] / diag;
                for (int j = col; j <= n; j++) aug[row][j] -= factor * aug[col][j];
            }
        }
        double[] x = new double[n];
        for (int i = n - 1; i >= 0; i--) {
            double sum = aug[i][n];
            for (int j = i + 1; j < n; j++) sum -= aug[i][j] * x[j];
            x[i] = Math.abs(aug[i][i]) < 1e-15 ? 0.0 : sum / aug[i][i];
        }
        return x;
    }

    private static double[] normalize(double[] v) {
        double sum = 0.0;
        for (double x : v) sum += x;
        if (sum <= 0.0) return v;
        double[] out = new double[v.length];
        for (int i = 0; i < v.length; i++) out[i] = v[i] / sum;
        return out;
    }
}
