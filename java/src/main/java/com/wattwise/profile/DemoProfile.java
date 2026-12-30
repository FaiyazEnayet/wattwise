package com.wattwise.profile;

import com.wattwise.rates.Rate180;
import java.time.DayOfWeek;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

/**
 * Synthetic 90-day hourly load and weather profiles for the demo house.
 *
 * Builds end-use components (baseload, HVAC, water heating, cooking,
 * laundry, dishwasher, lighting_plug) with weekday/weekend behavior and
 * seeded randomness, then scales so the trailing 30-day bill under Rate 180
 * lands near $109.01.
 *
 * DEMO DATA IS SYNTHETIC. Never treat as a household claim source.
 */
public final class DemoProfile {
    public static final double TARGET_BILL = 109.01;
    public static final double FIXED_30D = 30.0 * 0.54;
    public static final List<String> END_USE_KEYS = List.of(
            "baseload", "hvac", "water_heater", "cooking", "dishwasher", "laundry", "lighting_plug");

    private DemoProfile() {}

    public record WeatherSeries(
            List<LocalDateTime> hours,
            double[] tempF,
            Map<String, Object> provenance
    ) {}

    public record ProfileResult(
            List<LocalDateTime> hours,
            double[] totalKwh,
            Map<String, double[]> endUseKwh,
            double[] tempF,
            double scaleFactor,
            double calibrated30DayBillUsd,
            Map<String, Object> provenance
    ) {}

    public static WeatherSeries makeDemoWeather() {
        return makeDemoWeather(7L, 90, LocalDate.of(2026, 10, 11));
    }

    public static WeatherSeries makeDemoWeather(long seed, int days, LocalDate end) {
        if (days < 1) {
            throw new IllegalArgumentException("days must be >= 1, got " + days);
        }
        Random rng = new Random(seed);
        LocalDate startDate = end.minusDays(days - 1L);
        LocalDateTime start = startDate.atStartOfDay();
        int n = days * 24;
        List<LocalDateTime> hours = new ArrayList<>(n);
        double[] temp = new double[n];
        int firstDoy = start.getDayOfYear();

        for (int t = 0; t < n; t++) {
            LocalDateTime ts = start.plusHours(t);
            hours.add(ts);
            double seasonal = 66.0 - 0.12 * (ts.getDayOfYear() - firstDoy);
            double diurnal = 6.5 * Math.sin(2.0 * Math.PI * (ts.getHour() - 9) / 24.0);
            double systems = 6.0 * Math.sin(2.0 * Math.PI * t / (24.0 * 5.5) + 1.2)
                    + 3.0 * Math.sin(2.0 * Math.PI * t / (24.0 * 3.1) + 4.0);
            double noise = rng.nextGaussian() * 1.2;
            temp[t] = seasonal + diurnal + systems + noise;
        }

        Map<String, Object> prov = provenanceBlock("demo", "historical", "wattwise.profile.make_demo_weather", null);
        return new WeatherSeries(Collections.unmodifiableList(hours), temp, prov);
    }

    public static ProfileResult makeDemoProfile() {
        return makeDemoProfile(7L, 90, LocalDate.of(2026, 10, 11));
    }

    public static ProfileResult makeDemoProfile(long seed, int days, LocalDate end) {
        WeatherSeries weather = makeDemoWeather(seed, days, end);
        List<LocalDateTime> hours = weather.hours();
        double[] temp = weather.tempF();
        int n = hours.size();
        Random rng = new Random(seed + 1L);

        double[] baseload = new double[n];
        double[] hvac = new double[n];
        double[] waterHeater = new double[n];
        double[] cooking = new double[n];
        double[] dishwasher = new double[n];
        double[] laundry = new double[n];
        double[] lightingPlug = new double[n];

        LocalDate firstDate = hours.get(0).toLocalDate();
        boolean[] laundryDays = new boolean[days];
        for (int d = 0; d < days; d++) {
            laundryDays[d] = rng.nextDouble() < (4.0 / 7.0);
        }

        for (int i = 0; i < n; i++) {
            LocalDateTime ts = hours.get(i);
            int hour = ts.getHour();
            DayOfWeek dow = ts.getDayOfWeek();
            boolean weekday = dow != DayOfWeek.SATURDAY && dow != DayOfWeek.SUNDAY;
            int dayIdx = (int) (ts.toLocalDate().toEpochDay() - firstDate.toEpochDay());

            baseload[i] = Math.max(0.0, 0.20 + 0.05 * Math.sin(2.0 * Math.PI * i / 3.7) + rng.nextGaussian() * 0.015);

            double cdh = Math.max(temp[i] - 70.0, 0.0);
            double hdh = Math.max(58.0 - temp[i], 0.0);
            hvac[i] = Math.max(0.0, 0.45 * cdh + 0.18 * hdh + rng.nextGaussian() * 0.02);

            double whBase = ((hour >= 6 && hour < 8) || (hour >= 18 && hour < 21)) ? 4.5 : 0.0;
            double whDuty = (hour >= 18 && hour < 21)
                    ? uniform(rng, 0.45, 0.65)
                    : uniform(rng, 0.85, 1.0);
            waterHeater[i] = Math.max(0.0, whBase * whDuty);

            double cookBase = 0.0;
            if (hour >= 17 && hour < 19) {
                cookBase = 1.6;
            } else if (hour >= 12 && hour < 14 && !weekday) {
                cookBase = 1.2;
            }
            cooking[i] = Math.max(0.0, cookBase * uniform(rng, 0.8, 1.1));

            double dwBase = (hour >= 20 && hour < 22) ? 1.1 : 0.0;
            dishwasher[i] = Math.max(0.0, dwBase * uniform(rng, 0.9, 1.05));

            boolean isLd = dayIdx >= 0 && dayIdx < laundryDays.length && laundryDays[dayIdx];
            double ldVal = 0.0;
            if (isLd) {
                if (weekday && hour >= 19 && hour < 21) {
                    ldVal = 2.8;
                } else if (!weekday && hour >= 10 && hour < 12) {
                    ldVal = 2.8;
                }
            }
            laundry[i] = ldVal;

            double lightBase = 0.0;
            if (hour >= 6 && hour < 8) {
                lightBase = 0.25;
            }
            if (hour >= 17 && hour < 24) {
                lightBase = 0.55;
            }
            if (!weekday && hour >= 9 && hour < 17) {
                lightBase = 0.30;
            }
            if (hour == 0 && !weekday) {
                lightBase = 0.35;
            }
            lightingPlug[i] = Math.max(0.0, lightBase * uniform(rng, 0.9, 1.1));
        }

        double[] total = new double[n];
        for (int i = 0; i < n; i++) {
            total[i] = baseload[i] + hvac[i] + waterHeater[i] + cooking[i]
                    + dishwasher[i] + laundry[i] + lightingPlug[i];
        }

        // Calibrate: scale total so trailing-30-day Rate 180 bill ~= TARGET_BILL.
        int tailStart = Math.max(0, n - 30 * 24);
        boolean summer = isSummer(hours.get(tailStart).toLocalDate());
        double kwh30 = 0.0;
        for (int i = tailStart; i < n; i++) {
            kwh30 += total[i];
        }

        Rate180 rate = new Rate180();
        double lo = 0.2;
        double hi = 3.0;
        for (int iter = 0; iter < 60; iter++) {
            double mid = (lo + hi) * 0.5;
            double bill = rate.energyCharge(kwh30 * mid, summer) + rate.fixedCharge(30);
            if (bill < TARGET_BILL) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        double scale = (lo + hi) * 0.5;
        double calibratedBill = rate.energyCharge(kwh30 * scale, summer) + rate.fixedCharge(30);

        scaleInPlace(baseload, scale);
        scaleInPlace(hvac, scale);
        scaleInPlace(waterHeater, scale);
        scaleInPlace(cooking, scale);
        scaleInPlace(dishwasher, scale);
        scaleInPlace(laundry, scale);
        scaleInPlace(lightingPlug, scale);
        scaleInPlace(total, scale);

        Map<String, double[]> endUse = new LinkedHashMap<>();
        endUse.put("baseload", baseload);
        endUse.put("hvac", hvac);
        endUse.put("water_heater", waterHeater);
        endUse.put("cooking", cooking);
        endUse.put("dishwasher", dishwasher);
        endUse.put("laundry", laundry);
        endUse.put("lighting_plug", lightingPlug);

        Map<String, Object> prov = provenanceBlock(
                "demo", "historical", "wattwise.profile.make_demo_profile",
                "Seeded synthetic demo profile; never a household claim source.");
        return new ProfileResult(hours, total, endUse, temp, scale, calibratedBill, prov);
    }

    private static double uniform(Random rng, double lo, double hi) {
        return lo + rng.nextDouble() * (hi - lo);
    }

    private static void scaleInPlace(double[] arr, double factor) {
        for (int i = 0; i < arr.length; i++) {
            arr[i] *= factor;
        }
    }

    private static boolean isSummer(LocalDate d) {
        int m = d.getMonthValue();
        return m >= 6 && m <= 9;
    }

    private static Map<String, Object> provenanceBlock(String kind, String status, String source, String note) {
        Map<String, Object> m = new HashMap<>();
        m.put("kind", kind);
        m.put("status", status);
        m.put("source", source);
        if (note != null) {
            m.put("note", note);
        }
        return Collections.unmodifiableMap(m);
    }
}
