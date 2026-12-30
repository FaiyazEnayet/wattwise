package com.wattwise.whatif;

import com.wattwise.rates.Rate180;
import com.wattwise.rates.Rate194;
import java.math.BigDecimal;
import java.math.RoundingMode;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.time.temporal.ChronoUnit;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

/**
 * What-if scenario calculators: rooftop solar, EV charging, and heat pump.
 *
 * Mirrors src/wattwise/whatif.py. Each scenario starts from measured or demo
 * hourly load and recomputes the bill under a physical change with explicit
 * assumptions and provenance metadata.
 */
public final class WhatIfScenarios {
    private WhatIfScenarios() {}

    public static Map<String, Object> solarScenario(
            List<LocalDateTime> hours, double[] hourlyKwh, Object rate, double systemKw, long seed) {
        requirePositive("system_kw", systemKw);
        validateSeries(hours, hourlyKwh);

        Random rng = new Random(seed);
        int n = hours.size();
        Map<LocalDate, Double> dayFactors = new HashMap<>();
        double[] gen = new double[n];
        double[] net = new double[n];
        double totalGen = 0.0;
        double selfConsumed = 0.0;

        for (int i = 0; i < n; i++) {
            LocalDateTime ts = hours.get(i);
            LocalDate d = ts.toLocalDate();
            double factor = dayFactors.computeIfAbsent(d, k -> 0.35 + rng.nextDouble() * (1.0 - 0.35));
            double sun = Math.max(0.0, Math.sin(Math.PI * (ts.getHour() - 6.0) / 14.0));
            double g = Math.max(0.0, systemKw * 0.82 * sun * factor);
            gen[i] = g;
            net[i] = hourlyKwh[i] - g;
            totalGen += g;
            selfConsumed += Math.max(0.0, hourlyKwh[i] - Math.max(net[i], 0.0));
        }

        int days = spanDays(hours);
        double baseBill = billFromHourly(hours, hourlyKwh, rate);
        double solarBill = billFromHourly(hours, net, rate);
        double monthlySaving = baseBill - solarBill;
        double annualSaving = monthlySaving * 365.0 / days;
        double installCost = systemKw * 1000.0 * 2.80;
        double paybackYears = installCost / Math.max(annualSaving, 1e-9);
        String kwLabel = formatCompact(systemKw);

        Map<String, Object> out = new LinkedHashMap<>();
        out.put("scenario", kwLabel + " kW rooftop solar");
        out.put("monthly_gen_kwh", totalGen * 30.0 / days);
        out.put("self_consumed_pct", 100.0 * selfConsumed / Math.max(totalGen, 1e-9));
        out.put("bill_before", round(baseBill, 2));
        out.put("bill_after", round(solarBill, 2));
        out.put("monthly_saving", round(monthlySaving, 2));
        out.put("est_install_cost", round(installCost, 2));
        out.put("simple_payback_years", round(paybackYears, 1));
        out.put("assumptions", kwLabel + " kW, 0.82 derate, random cloud 0.35-1.0, $2.80/W installed, no export credit, no incentives");
        out.put("provenance", provenance("scenario", "current", "wattwise.whatif.solar_scenario"));
        return out;
    }

    public static Map<String, Object> evScenario(
            List<LocalDateTime> hours, double[] hourlyKwh, Object rate, double milesPerDay, double kwhPerMile) {
        requirePositive("miles_per_day", milesPerDay);
        requirePositive("kwh_per_mile", kwhPerMile);
        validateSeries(hours, hourlyKwh);

        int n = hours.size();
        int nightHours = 0;
        for (LocalDateTime ts : hours) {
            int h = ts.getHour();
            if (h >= 23 || h < 6) {
                nightHours++;
            }
        }
        int days = spanDays(hours);
        double evKwhTotal = milesPerDay * kwhPerMile * days;
        double perHour = evKwhTotal / Math.max(nightHours, 1);

        double[] newLoad = new double[n];
        double addedSum = 0.0;
        for (int i = 0; i < n; i++) {
            int h = hours.get(i).getHour();
            double add = (h >= 23 || h < 6) ? perHour : 0.0;
            newLoad[i] = hourlyKwh[i] + add;
            addedSum += add;
        }

        double baseBill = billFromHourly(hours, hourlyKwh, rate);
        double evBill = billFromHourly(hours, newLoad, rate);
        double extraKwhMonth = addedSum * 30.0 / days;

        Map<String, Object> out = new LinkedHashMap<>();
        out.put("scenario", "EV, " + formatCompact(milesPerDay) + " mi/day");
        out.put("extra_kwh_per_month", round(extraKwhMonth, 1));
        out.put("bill_before", round(baseBill, 2));
        out.put("bill_after", round(evBill, 2));
        out.put("added_monthly_cost", round(evBill - baseBill, 2));
        out.put("fuel_cost_per_mile_cents",
                round(100.0 * (evBill - baseBill) / Math.max(extraKwhMonth / kwhPerMile, 1e-9), 1));
        out.put("assumptions", formatParam(kwhPerMile) + " kWh/mile, charged 11 PM-6 AM (off-peak), no demand charge modeled");
        out.put("provenance", provenance("scenario", "current", "wattwise.whatif.ev_scenario"));
        return out;
    }

    public static Map<String, Object> heatPumpScenario(
            List<LocalDateTime> hours, double[] hourlyKwh, double[] tempF, Object rate,
            double cop, double heatKwhPerHdd) {
        requirePositive("cop", cop);
        requirePositive("heat_kwh_per_hdd", heatKwhPerHdd);
        validateSeries(hours, hourlyKwh);
        if (tempF == null || tempF.length != hours.size()) {
            throw new IllegalArgumentException("tempF length must match hours length");
        }

        int n = hours.size();
        Map<LocalDate, Double> daySum = new HashMap<>();
        Map<LocalDate, Integer> dayCount = new HashMap<>();
        Map<LocalDate, Integer> heatHourCount = new HashMap<>();

        for (int i = 0; i < n; i++) {
            LocalDateTime ts = hours.get(i);
            LocalDate d = ts.toLocalDate();
            daySum.merge(d, tempF[i], Double::sum);
            dayCount.merge(d, 1, Integer::sum);
            int h = ts.getHour();
            if (h >= 6 && h < 22) {
                heatHourCount.merge(d, 1, Integer::sum);
            }
        }

        double[] newLoad = new double[n];
        double addedSum = 0.0;
        for (int i = 0; i < n; i++) {
            LocalDateTime ts = hours.get(i);
            LocalDate d = ts.toLocalDate();
            double meanTemp = daySum.get(d) / dayCount.get(d);
            double hdd = Math.max(0.0, 65.0 - meanTemp);
            double add = 0.0;
            int h = ts.getHour();
            if (hdd > 0.0 && h >= 6 && h < 22) {
                add = hdd * heatKwhPerHdd / cop / Math.max(heatHourCount.getOrDefault(d, 0), 1);
            }
            newLoad[i] = hourlyKwh[i] + add;
            addedSum += add;
        }

        int days = spanDays(hours);
        double baseBill = billFromHourly(hours, hourlyKwh, rate);
        double hpBill = billFromHourly(hours, newLoad, rate);

        Map<String, Object> out = new LinkedHashMap<>();
        out.put("scenario", "Heat pump (COP " + cop + ")");
        out.put("extra_kwh_per_month", round(addedSum * 30.0 / days, 1));
        out.put("bill_before", round(baseBill, 2));
        out.put("bill_after", round(hpBill, 2));
        out.put("added_monthly_cost", round(hpBill - baseBill, 2));
        out.put("assumptions", heatKwhPerHdd + " thermal kWh/HDD, COP " + cop + ", heat 6 AM-10 PM, no equipment cost modeled");
        out.put("provenance", provenance("scenario", "current", "wattwise.whatif.heat_pump_scenario"));
        return out;
    }

    public static double billFromHourly(List<LocalDateTime> hours, double[] netHourly, Object rate) {
        validateSeries(hours, netHourly);
        int days = spanDays(hours);
        if (rate instanceof Rate180 r180) {
            double totalKwh = 0.0;
            for (double v : netHourly) {
                if (v > 0.0) {
                    totalKwh += v;
                }
            }
            LocalDate first = hours.get(0).toLocalDate();
            boolean summer = first.getMonthValue() >= 6 && first.getMonthValue() <= 9;
            return r180.energyCharge(totalKwh, summer) + r180.fixedCharge(days);
        }
        if (rate instanceof Rate194 r194) {
            double energy = 0.0;
            for (int i = 0; i < hours.size(); i++) {
                energy += r194.energyCharge(Math.max(netHourly[i], 0.0), hours.get(i));
            }
            return energy + r194.fixedCharge(days);
        }
        throw new IllegalArgumentException("Unsupported rate type: " + (rate == null ? "null" : rate.getClass().getName()));
    }

    private static int spanDays(List<LocalDateTime> hours) {
        return (int) ChronoUnit.DAYS.between(hours.get(0), hours.get(hours.size() - 1)) + 1;
    }

    private static void validateSeries(List<LocalDateTime> hours, double[] values) {
        if (hours == null || hours.isEmpty()) {
            throw new IllegalArgumentException("hours must be non-empty");
        }
        if (values == null || values.length != hours.size()) {
            throw new IllegalArgumentException("values length must match hours length");
        }
    }

    private static void requirePositive(String name, double value) {
        if (!Double.isFinite(value) || value <= 0.0) {
            throw new IllegalArgumentException(name + " must be positive, got " + value);
        }
    }

    private static String formatParam(double value) {
        BigDecimal bd = BigDecimal.valueOf(value).setScale(10, RoundingMode.HALF_UP).stripTrailingZeros();
        String s = bd.toPlainString();
        int dot = s.indexOf('.');
        if (dot < 0) {
            return s + ".00";
        }
        int decimals = s.length() - dot - 1;
        if (decimals == 1) {
            return s + "0";
        }
        return s;
    }

    private static String formatCompact(double value) {
        if (Math.rint(value) == value) {
            return Long.toString((long) Math.rint(value));
        }
        return BigDecimal.valueOf(value).stripTrailingZeros().toPlainString();
    }

    private static double round(double value, int places) {
        return BigDecimal.valueOf(value).setScale(places, RoundingMode.HALF_UP).doubleValue();
    }

    private static Map<String, Object> provenance(String kind, String status, String source) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("kind", kind);
        m.put("status", status);
        m.put("source", source);
        return m;
    }
}
