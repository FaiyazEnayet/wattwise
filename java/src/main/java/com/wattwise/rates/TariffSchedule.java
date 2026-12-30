package com.wattwise.rates;

import com.wattwise.registry.JsonValue;
import java.io.IOException;
import java.math.BigDecimal;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Canonical versioned tariff schedule (tariff_schedule.json, e.g. 2026.1) with exact
 * BigDecimal pricing matching tests/fixtures/tariff_golden.json.
 */
public final class TariffSchedule {
    public record RateBucket(BigDecimal delivery, BigDecimal supplyMultiplier) {
        public BigDecimal allInPrice(BigDecimal supplyUsdPerKwh) {
            return delivery.add(supplyMultiplier.multiply(supplyUsdPerKwh));
        }
    }

    private final String version;
    private final LocalDate effectiveFrom;
    private final LocalDate effectiveTo;
    private final BigDecimal baseSupply;
    private final BigDecimal serviceUsdPerDay;
    private final Set<Integer> summerMonths;
    private final int peakStart;
    private final int peakEnd;
    private final boolean peakExcludeHolidays;
    private final Set<Integer> peakWeekdays;
    private final int nightStart;
    private final int nightEnd;
    private final Map<String, Object> plans;

    @SuppressWarnings("unchecked")
    public TariffSchedule(Map<String, Object> raw) {
        this.version = String.valueOf(raw.get("version"));
        this.effectiveFrom = LocalDate.parse(String.valueOf(raw.get("effective_from")));
        Object effTo = raw.get("effective_to");
        this.effectiveTo = effTo == null ? null : LocalDate.parse(String.valueOf(effTo));
        this.baseSupply = dec(raw.get("base_supply_usd_per_kwh"));
        this.serviceUsdPerDay = dec(raw.get("service_usd_per_day"));

        this.summerMonths = new HashSet<>();
        for (Object m : (List<Object>) raw.get("summer_months")) {
            summerMonths.add(((Number) m).intValue());
        }

        Map<String, Object> peak = (Map<String, Object>) raw.get("peak_hours");
        this.peakStart = ((Number) peak.get("start")).intValue();
        this.peakEnd = ((Number) peak.get("end")).intValue();
        this.peakExcludeHolidays = Boolean.TRUE.equals(peak.get("exclude_federal_holidays"));
        this.peakWeekdays = new HashSet<>();
        for (Object d : (List<Object>) peak.get("weekdays")) {
            peakWeekdays.add(((Number) d).intValue());
        }

        Map<String, Object> night = (Map<String, Object>) raw.get("night_hours");
        this.nightStart = ((Number) night.get("start")).intValue();
        this.nightEnd = ((Number) night.get("end")).intValue();
        this.plans = (Map<String, Object>) raw.get("plans");
    }

    public static TariffSchedule load(Path path) throws IOException {
        return new TariffSchedule(JsonValue.parseObject(Files.readString(path, StandardCharsets.UTF_8)));
    }

    public String version() {
        return version;
    }

    public BigDecimal baseSupplyUsdPerKwh() {
        return baseSupply;
    }

    public BigDecimal serviceUsdPerDay() {
        return serviceUsdPerDay;
    }

    public boolean isInForce(LocalDate date) {
        if (date.isBefore(effectiveFrom)) return false;
        return effectiveTo == null || !date.isAfter(effectiveTo);
    }

    public boolean isSummer(LocalDate date) {
        return summerMonths.contains(date.getMonthValue());
    }

    public String classifyBucket(String plan, LocalDateTime ts) {
        if ("180".equals(plan)) return "flat";
        int pyWeekday = ts.getDayOfWeek().getValue() - 1; // Mon=0..Sun=6
        int hour = ts.getHour();
        boolean holiday = peakExcludeHolidays && FederalHolidays.forYear(ts.getYear()).contains(ts.toLocalDate());
        boolean isPeak = !holiday && peakWeekdays.contains(pyWeekday) && hour >= peakStart && hour < peakEnd;
        if (isPeak) return "peak";
        if ("195".equals(plan)) {
            boolean isNight = nightStart > nightEnd
                    ? (hour >= nightStart || hour < nightEnd)
                    : (hour >= nightStart && hour < nightEnd);
            if (isNight) return "night";
        }
        return "offpeak";
    }

    public BigDecimal pricePerKwh(String plan, LocalDateTime ts, BigDecimal supplyUsdPerKwh) {
        return pricePerKwh(plan, ts, supplyUsdPerKwh, true);
    }

    @SuppressWarnings("unchecked")
    public BigDecimal pricePerKwh(String plan, LocalDateTime ts, BigDecimal supplyUsdPerKwh, boolean enforceEffectiveDate) {
        if (enforceEffectiveDate && !isInForce(ts.toLocalDate())) {
            throw new IllegalArgumentException("No tariff schedule in force for " + ts.toLocalDate());
        }
        BigDecimal supply = supplyUsdPerKwh != null ? supplyUsdPerKwh : baseSupply;
        Map<String, Object> planMap = (Map<String, Object>) plans.get(plan);
        if (planMap == null) {
            throw new IllegalArgumentException("Unknown plan: " + plan);
        }
        if ("180".equals(plan)) {
            BigDecimal del = dec(planMap.get("delivery"));
            return del.add(supply);
        }
        String season = isSummer(ts.toLocalDate()) ? "summer" : "nonsummer";
        String bucket = classifyBucket(plan, ts);
        Map<String, Object> seasonMap = (Map<String, Object>) planMap.get(season);
        Map<String, Object> bucketMap = (Map<String, Object>) seasonMap.get(bucket);
        BigDecimal del = dec(bucketMap.get("delivery"));
        BigDecimal mult = dec(bucketMap.get("supply_multiplier"));
        return del.add(mult.multiply(supply));
    }

    private static BigDecimal dec(Object value) {
        return new BigDecimal(String.valueOf(value));
    }
}
