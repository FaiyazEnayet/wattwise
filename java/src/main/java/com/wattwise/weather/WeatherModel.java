package com.wattwise.weather;

import java.time.LocalDate;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;

/**
 * Complete-day degree-day aggregation and bounded non-negative temperature
 * sensitivity regression.
 *
 * Mirrors src/wattwise/weather.py. Only complete days (modal finite reading
 * count with distinct timestamps) enter the regression.
 */
public final class WeatherModel {
    private WeatherModel() {}

    public record DegreeDayRow(LocalDate date, double cdd, double hdd, double tempMean) {}

    public record DailyFitRow(LocalDate date, double kwh, double cdd, double hdd, double fitted) {}

    public record SensitivityResult(
            double baseKwhPerDay,
            double coolingKwhPerCdd,
            double heatingKwhPerHdd,
            double rSquared,
            double weatherShare,
            int daysUsed,
            List<DailyFitRow> daily
    ) {}

    public static Map<LocalDate, Double> completeDaily(
            List<LocalDateTime> timestamps, double[] values, String mode) {
        if (timestamps == null || values == null || timestamps.size() != values.length) {
            throw new IllegalArgumentException("timestamps and values must have matching non-null lengths");
        }
        if (!"sum".equals(mode) && !"mean".equals(mode)) {
            throw new IllegalArgumentException("mode must be 'sum' or 'mean', got " + mode);
        }
        if (timestamps.isEmpty()) {
            return Collections.emptyMap();
        }

        Map<LocalDate, List<Double>> valsByDay = new TreeMap<>();
        Map<LocalDate, Set<LocalDateTime>> distinctByDay = new HashMap<>();
        for (int i = 0; i < timestamps.size(); i++) {
            double v = values[i];
            if (!Double.isFinite(v)) {
                continue;
            }
            LocalDateTime ts = timestamps.get(i);
            LocalDate day = ts.toLocalDate();
            valsByDay.computeIfAbsent(day, k -> new ArrayList<>()).add(v);
            distinctByDay.computeIfAbsent(day, k -> new HashSet<>()).add(ts);
        }
        if (valsByDay.isEmpty()) {
            return Collections.emptyMap();
        }

        // Modal positive daily count; ties break to max matching pandas Series.mode().max().
        Map<Integer, Integer> freq = new HashMap<>();
        int maxFreq = 0;
        for (List<Double> list : valsByDay.values()) {
            int f = freq.merge(list.size(), 1, Integer::sum);
            if (f > maxFreq) {
                maxFreq = f;
            }
        }
        int expected = 0;
        for (Map.Entry<Integer, Integer> e : freq.entrySet()) {
            if (e.getValue() == maxFreq && e.getKey() > expected) {
                expected = e.getKey();
            }
        }

        Map<LocalDate, Double> result = new TreeMap<>();
        for (Map.Entry<LocalDate, List<Double>> e : valsByDay.entrySet()) {
            LocalDate day = e.getKey();
            List<Double> list = e.getValue();
            if (list.size() == expected && distinctByDay.get(day).size() == expected) {
                double sum = 0.0;
                for (double v : list) {
                    sum += v;
                }
                result.put(day, "sum".equals(mode) ? sum : sum / expected);
            }
        }
        return result;
    }

    public static Map<LocalDate, DegreeDayRow> degreeDays(
            List<LocalDateTime> timestamps, double[] tempF, double base) {
        if (!Double.isFinite(base)) {
            throw new IllegalArgumentException("base must be finite, got " + base);
        }
        Map<LocalDate, Double> daily = completeDaily(timestamps, tempF, "mean");
        Map<LocalDate, DegreeDayRow> out = new TreeMap<>();
        for (Map.Entry<LocalDate, Double> e : daily.entrySet()) {
            double t = e.getValue();
            out.put(e.getKey(), new DegreeDayRow(
                    e.getKey(),
                    Math.max(t - base, 0.0),
                    Math.max(base - t, 0.0),
                    t));
        }
        return out;
    }

    public static SensitivityResult temperatureSensitivity(
            List<LocalDateTime> loadTimestamps, double[] loadKwh,
            List<LocalDateTime> tempTimestamps, double[] tempF) {
        Map<LocalDate, Double> dailyRaw = completeDaily(loadTimestamps, loadKwh, "sum");
        Map<LocalDate, Double> daily = new TreeMap<>();
        for (Map.Entry<LocalDate, Double> e : dailyRaw.entrySet()) {
            if (e.getValue() > 0.0) {
                daily.put(e.getKey(), e.getValue());
            }
        }
        Map<LocalDate, DegreeDayRow> dd = degreeDays(tempTimestamps, tempF, 65.0);

        List<LocalDate> common = new ArrayList<>();
        for (LocalDate d : daily.keySet()) {
            if (dd.containsKey(d)) {
                common.add(d);
            }
        }
        if (common.size() < 4) {
            throw new IllegalArgumentException(
                    "temperature_sensitivity needs at least 4 complete days with both load and temperature data, got "
                            + common.size());
        }

        int m = common.size();
        double[] y = new double[m];
        double[] cdd = new double[m];
        double[] hdd = new double[m];
        for (int i = 0; i < m; i++) {
            LocalDate d = common.get(i);
            y[i] = daily.get(d);
            DegreeDayRow row = dd.get(d);
            cdd[i] = row.cdd();
            hdd[i] = row.hdd();
        }

        boolean varyCdd = ptp(cdd) > 0.0;
        boolean varyHdd = ptp(hdd) > 0.0;
        double[] coef = fitBoundedOls(cdd, hdd, y, varyCdd, varyHdd);
        double base = coef[0];
        double cool = coef[1];
        double heat = coef[2];

        double yMean = 0.0;
        double ySum = 0.0;
        for (double v : y) {
            ySum += v;
        }
        yMean = ySum / m;

        double ssRes = 0.0;
        double ssTot = 0.0;
        double weatherKwh = 0.0;
        List<DailyFitRow> rows = new ArrayList<>(m);
        for (int i = 0; i < m; i++) {
            double fitted = base + cool * cdd[i] + heat * hdd[i];
            double err = y[i] - fitted;
            ssRes += err * err;
            double dev = y[i] - yMean;
            ssTot += dev * dev;
            weatherKwh += Math.max(fitted - base, 0.0);
            rows.add(new DailyFitRow(common.get(i), y[i], cdd[i], hdd[i], fitted));
        }

        double r2 = ssTot > 0.0 ? 1.0 - ssRes / ssTot : 0.0;
        double weatherShare = weatherKwh / Math.max(ySum, 1e-9);
        return new SensitivityResult(base, cool, heat, r2, weatherShare, m, rows);
    }

    /**
     * Exact bounded OLS for y = b0 + b1*cdd + b2*hdd with b0 unconstrained and b1 >= 0, b2 >= 0.
     * Enumerates active subsets of {cdd, hdd} (at most 4 cases) and returns the feasible
     * candidate with minimum residual sum of squares.
     */
    private static double[] fitBoundedOls(double[] cdd, double[] hdd, double[] y, boolean varyCdd, boolean varyHdd) {
        double bestRss = Double.POSITIVE_INFINITY;
        double[] bestCoef = new double[] {mean(y), 0.0, 0.0};

        // Subset 0: intercept only
        double rss0 = rss(cdd, hdd, y, bestCoef);
        if (rss0 < bestRss) {
            bestRss = rss0;
        }

        // Subset 1: intercept + cdd
        if (varyCdd) {
            double[] c = ols1(cdd, y);
            if (c[1] >= 0.0) {
                double[] full = new double[] {c[0], c[1], 0.0};
                double r = rss(cdd, hdd, y, full);
                if (r < bestRss) {
                    bestRss = r;
                    bestCoef = full;
                }
            }
        }

        // Subset 2: intercept + hdd
        if (varyHdd) {
            double[] c = ols1(hdd, y);
            if (c[1] >= 0.0) {
                double[] full = new double[] {c[0], 0.0, c[1]};
                double r = rss(cdd, hdd, y, full);
                if (r < bestRss) {
                    bestRss = r;
                    bestCoef = full;
                }
            }
        }

        // Subset 3: intercept + cdd + hdd
        if (varyCdd && varyHdd) {
            double[] c = ols2(cdd, hdd, y);
            if (c != null && c[1] >= 0.0 && c[2] >= 0.0) {
                double r = rss(cdd, hdd, y, c);
                if (r < bestRss) {
                    bestCoef = c;
                }
            }
        }

        return bestCoef;
    }

    private static double[] ols1(double[] x, double[] y) {
        double mx = mean(x);
        double my = mean(y);
        double sxx = 0.0;
        double sxy = 0.0;
        for (int i = 0; i < x.length; i++) {
            double dx = x[i] - mx;
            sxx += dx * dx;
            sxy += dx * (y[i] - my);
        }
        if (sxx <= 1e-18) {
            return new double[] {my, 0.0};
        }
        double slope = sxy / sxx;
        return new double[] {my - slope * mx, slope};
    }

    private static double[] ols2(double[] x1, double[] x2, double[] y) {
        double m1 = mean(x1);
        double m2 = mean(x2);
        double my = mean(y);
        double s11 = 0.0, s12 = 0.0, s22 = 0.0, s1y = 0.0, s2y = 0.0;
        for (int i = 0; i < y.length; i++) {
            double d1 = x1[i] - m1;
            double d2 = x2[i] - m2;
            double dy = y[i] - my;
            s11 += d1 * d1;
            s12 += d1 * d2;
            s22 += d2 * d2;
            s1y += d1 * dy;
            s2y += d2 * dy;
        }
        double det = s11 * s22 - s12 * s12;
        if (Math.abs(det) <= 1e-18) {
            return null;
        }
        double b1 = (s22 * s1y - s12 * s2y) / det;
        double b2 = (s11 * s2y - s12 * s1y) / det;
        double b0 = my - b1 * m1 - b2 * m2;
        return new double[] {b0, b1, b2};
    }

    private static double rss(double[] cdd, double[] hdd, double[] y, double[] coef) {
        double sum = 0.0;
        for (int i = 0; i < y.length; i++) {
            double err = y[i] - (coef[0] + coef[1] * cdd[i] + coef[2] * hdd[i]);
            sum += err * err;
        }
        return sum;
    }

    private static double mean(double[] arr) {
        double s = 0.0;
        for (double v : arr) {
            s += v;
        }
        return s / arr.length;
    }

    private static double ptp(double[] arr) {
        double min = Double.POSITIVE_INFINITY;
        double max = Double.NEGATIVE_INFINITY;
        for (double v : arr) {
            if (v < min) min = v;
            if (v > max) max = v;
        }
        return max - min;
    }
}
