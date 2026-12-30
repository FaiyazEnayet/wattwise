package com.wattwise.synthetic;

import java.time.DayOfWeek;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Random;

/**
 * Anonymous synthetic household specs and interval/bill generator for CI fixtures.
 *
 * Ports {@code src/wattwise/synthetic.py} and {@code src/wattwise/profile.py} constants.
 */
public final class SyntheticHouseholds {

    public static final LocalDateTime START = LocalDateTime.of(2026, 1, 5, 0, 0);
    public static final int DAYS = 62;
    public static final double DEMO_TARGET_BILL = 109.01;
    public static final double DEMO_FIXED_30D = 30.0 * 0.54;

    public record SyntheticSpec(
        long seed,
        double baseKw,
        double morningAmpKw,
        double morningCenterH,
        double morningWidthH,
        double eveningAmpKw,
        double eveningCenterH,
        double eveningWidthH,
        double weekendScale,
        double coldThresholdF,
        double coldKwPerF,
        double noiseSdKw,
        String tariffKind
    ) {}

    public record SyntheticInterval(LocalDateTime timestamp, double kwh) {}

    public static final Map<String, SyntheticSpec> SYNTHETIC_HOMES = Map.of(
        "synthetic-a", new SyntheticSpec(1201L, 0.12, 0.55, 7.5, 1.2, 0.95, 19.0, 2.2, 1.15, 36.0, 0.012, 0.03, "flat"),
        "synthetic-b", new SyntheticSpec(1202L, 0.09, 0.35, 6.8, 1.0, 1.25, 19.5, 1.8, 0.90, 36.0, 0.018, 0.045, "tou")
    );

    private SyntheticHouseholds() {}

    public static SyntheticSpec syntheticSpec(String householdId) {
        SyntheticSpec spec = SYNTHETIC_HOMES.get(householdId);
        if (spec == null) {
            throw new IllegalArgumentException("unknown synthetic household '" + householdId + "'");
        }
        return spec;
    }

    public static List<SyntheticInterval> makeSyntheticIntervals(String householdId) {
        SyntheticSpec s = syntheticSpec(householdId);
        Random rng = new Random(s.seed());
        int totalHours = DAYS * 24;
        double[] temp = new double[totalHours];
        for (int i = 0; i < totalHours; i++) {
            int day = i / 24;
            int hour = i % 24;
            temp[i] = 44.0
                + 8.0 * Math.sin(2.0 * Math.PI * (day - 10) / DAYS)
                + 4.5 * Math.sin(2.0 * Math.PI * (hour - 14) / 24.0)
                + rng.nextGaussian() * 1.2;
        }
        List<SyntheticInterval> rows = new ArrayList<>(totalHours);
        for (int i = 0; i < totalHours; i++) {
            LocalDateTime ts = START.plusHours(i);
            int hour = ts.getHour();
            DayOfWeek dow = ts.getDayOfWeek();
            boolean weekend = (dow == DayOfWeek.SATURDAY || dow == DayOfWeek.SUNDAY);
            double bumps = s.morningAmpKw() * gauss(hour, s.morningCenterH(), s.morningWidthH())
                + s.eveningAmpKw() * gauss(hour, s.eveningCenterH(), s.eveningWidthH());
            double kw = s.baseKw() + (weekend ? bumps * s.weekendScale() : bumps)
                + s.coldKwPerF() * Math.max(s.coldThresholdF() - temp[i], 0.0)
                + rng.nextGaussian() * s.noiseSdKw();
            double kwh = Math.round(Math.max(kw, 0.02) * 10000.0) / 10000.0;
            rows.add(new SyntheticInterval(ts, kwh));
        }
        return rows;
    }

    private static double gauss(double x, double center, double width) {
        double d = x - center;
        return Math.exp(-(d * d) / (2.0 * width * width));
    }
}
