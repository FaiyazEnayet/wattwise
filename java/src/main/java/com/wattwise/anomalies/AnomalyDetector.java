package com.wattwise.anomalies;

import com.wattwise.disagg.Disaggregator;
import java.time.DayOfWeek;
import java.time.LocalDate;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;

/**
 * Same-weekday z-score anomaly detection and appliance attribution mirroring src/wattwise/anomalies.py.
 */
public final class AnomalyDetector {
    public record Anomaly(LocalDate date, double kwh, double baselineKwh, double z, double pctOver) {}

    public record Driver(String appliance, double excessKwh) {}

    public record AnomalyExplanation(
            LocalDate date, double excessKwh, double pctOver,
            List<Integer> peakHours, List<Driver> likelyAppliances, String text) {}

    private AnomalyDetector() {}

    public static Set<LocalDate> completeDays(List<Disaggregator.HourlyReading> hourly) {
        Map<LocalDate, Set<Integer>> hoursByDay = new TreeMap<>();
        for (Disaggregator.HourlyReading r : hourly) {
            hoursByDay.computeIfAbsent(r.timestamp().toLocalDate(), k -> new HashSet<>())
                    .add(r.timestamp().getHour());
        }
        Set<LocalDate> out = new HashSet<>();
        for (Map.Entry<LocalDate, Set<Integer>> e : hoursByDay.entrySet()) {
            if (e.getValue().size() >= 23) out.add(e.getKey());
        }
        return out;
    }

    public static List<Anomaly> dailyAnomalies(
            List<Disaggregator.HourlyReading> hourly, double zThresh, int minHistory) {
        Set<LocalDate> complete = completeDays(hourly);
        Map<LocalDate, Double> daily = new TreeMap<>();
        for (Disaggregator.HourlyReading r : hourly) {
            LocalDate d = r.timestamp().toLocalDate();
            if (complete.contains(d)) {
                daily.merge(d, r.kwh(), Double::sum);
            }
        }
        daily.entrySet().removeIf(e -> e.getValue() <= 0.0);

        List<Anomaly> out = new ArrayList<>();
        for (Map.Entry<LocalDate, Double> e : daily.entrySet()) {
            LocalDate d = e.getKey();
            double kwh = e.getValue();
            DayOfWeek wd = d.getDayOfWeek();
            List<Double> peer = new ArrayList<>();
            for (Map.Entry<LocalDate, Double> other : daily.entrySet()) {
                if (!other.getKey().equals(d) && other.getKey().getDayOfWeek() == wd) {
                    peer.add(other.getValue());
                }
            }
            if (peer.size() < minHistory) continue;
            double mu = peer.stream().mapToDouble(Double::doubleValue).average().orElse(0.0);
            double var = 0.0;
            for (double v : peer) var += (v - mu) * (v - mu);
            double sd = Math.sqrt(var / (peer.size() - 1));
            if (sd < 1e-9) continue;
            double z = (kwh - mu) / sd;
            if (Math.abs(z) >= zThresh) {
                out.add(new Anomaly(d, kwh, mu, z, 100.0 * (kwh - mu) / mu));
            }
        }
        out.sort(Comparator.comparingDouble(Anomaly::z).reversed());
        return out;
    }

    public static AnomalyExplanation explainAnomaly(
            List<Disaggregator.HourlyReading> dayReadings,
            LocalDate date,
            Map<String, double[]> shapes,
            double[] baselineProfile) {
        double[] day = Disaggregator.clockHourVector(dayReadings);
        double[] excess = new double[24];
        double excessSum = 0.0;
        double baseSum = 0.0;
        int topHour = 0;
        for (int h = 0; h < 24; h++) {
            excess[h] = Math.max(0.0, day[h] - baselineProfile[h]);
            excessSum += excess[h];
            baseSum += baselineProfile[h];
            if (excess[h] > excess[topHour]) topHour = h;
        }

        Disaggregator.DisaggResult attrDay = Disaggregator.disaggregateDay(day, shapes);
        double[] clippedBase = new double[24];
        for (int h = 0; h < 24; h++) clippedBase[h] = Math.max(0.0, baselineProfile[h]);
        Disaggregator.DisaggResult attrBase = Disaggregator.disaggregateDay(clippedBase, shapes);

        Map<String, Double> growth = new LinkedHashMap<>();
        for (String name : Disaggregator.APPLIANCE_NAMES) {
            if ("baseload".equals(name)) continue;
            growth.put(name, attrDay.attributionKwh().get(name) - attrBase.attributionKwh().get(name));
        }
        List<Driver> drivers = growth.entrySet().stream()
                .sorted(Map.Entry.<String, Double>comparingByValue().reversed())
                .limit(3)
                .filter(en -> en.getValue() > 0.05)
                .map(en -> new Driver(en.getKey(), Math.round(en.getValue() * 100.0) / 100.0))
                .toList();

        List<Integer> hourIdx = new ArrayList<>();
        for (int h = 0; h < 24; h++) hourIdx.add(h);
        hourIdx.sort(Comparator.comparingDouble((Integer h) -> excess[h]).reversed());
        List<Integer> peakHours = hourIdx.stream().limit(4).filter(h -> excess[h] > 0.05).toList();

        double pct = 100.0 * excessSum / Math.max(baseSum, 1e-9);
        String span = formatHour(topHour) + "-" + formatHour(topHour + 1);
        String names = drivers.isEmpty()
                ? "no single appliance"
                : String.join(", ", drivers.stream().map(d -> d.appliance().replace('_', ' ')).toList());
        String dayLabel = date.format(DateTimeFormatter.ofPattern("EEEE MMM dd"));
        String text = String.format("%s ran %.0f%% hot: an extra %.1f kWh, peaking %s; looks like %s.",
                dayLabel, pct, excessSum, span, names);
        return new AnomalyExplanation(date, Math.round(excessSum * 100.0) / 100.0,
                Math.round(pct * 10.0) / 10.0, peakHours, drivers, text);
    }

    private static String formatHour(int h) {
        int hh = h % 24;
        String suffix = hh < 12 ? "AM" : "PM";
        int h12 = hh % 12 == 0 ? 12 : hh % 12;
        return h12 + " " + suffix;
    }
}
