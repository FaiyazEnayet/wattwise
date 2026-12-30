package com.wattwise.household;

import com.wattwise.data.Tariff;
import com.wattwise.rates.Rate194;
import com.wattwise.registry.JsonValue;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.time.ZoneId;
import java.time.ZonedDateTime;
import java.time.temporal.ChronoUnit;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Household tariff interface, strict JSON tariff config loader, and DST-aware interval coverage
 * utilities mirroring src/wattwise/household.py.
 */
public final class Household {
    public static class SchemaException extends IllegalArgumentException {
        public SchemaException(String message) {
            super(message);
        }
    }

    public record Interval(LocalDateTime timestamp, double kwh) {}

    public record CoverageReport(
            int presentSlots,
            int expectedSlots,
            int slotMinutes,
            double coverageRatio,
            boolean complete) {}

    public record FlatTariff(String name, double pricePerKwh, double dailyFixedUsd) implements Tariff {
        public FlatTariff {
            if (name == null || name.isBlank()) throw new SchemaException("tariff name must be nonempty");
            Tariff.requireNonNegativeFinite("price_per_kwh", pricePerKwh);
            Tariff.requireNonNegativeFinite("daily_fixed_usd", dailyFixedUsd);
        }

        @Override
        public double marginalPrice(LocalDateTime timestamp) {
            return pricePerKwh;
        }

        @Override
        public double fixedCharge(int days) {
            return Tariff.requireNonNegativeDays(days) * dailyFixedUsd;
        }
    }

    public static final class TimeOfUseTariff implements Tariff {
        private final String name;
        private final double peakPrice;
        private final double offpeakPrice;
        private final double dailyFixedUsd;
        private final int peakStartHour;
        private final int peakEndHour;
        private final Set<Integer> peakWeekdays; // Mon=0..Sun=6
        private final Set<LocalDate> holidays;

        public TimeOfUseTariff(
                String name, double peakPrice, double offpeakPrice, double dailyFixedUsd,
                int peakStartHour, int peakEndHour, Set<Integer> peakWeekdays, Set<LocalDate> holidays) {
            if (name == null || name.isBlank()) throw new SchemaException("tariff name must be nonempty");
            this.name = name.trim();
            this.peakPrice = Tariff.requireNonNegativeFinite("peak_price", peakPrice);
            this.offpeakPrice = Tariff.requireNonNegativeFinite("offpeak_price", offpeakPrice);
            this.dailyFixedUsd = Tariff.requireNonNegativeFinite("daily_fixed_usd", dailyFixedUsd);
            if (peakStartHour < 0 || peakStartHour > 23 || peakEndHour < 0 || peakEndHour > 24
                    || peakStartHour == peakEndHour) {
                throw new SchemaException("invalid peak hour window: " + peakStartHour + ".." + peakEndHour);
            }
            this.peakStartHour = peakStartHour;
            this.peakEndHour = peakEndHour;
            this.peakWeekdays = Collections.unmodifiableSet(new HashSet<>(peakWeekdays));
            this.holidays = holidays == null ? Set.of() : Collections.unmodifiableSet(new HashSet<>(holidays));
        }

        @Override
        public String name() {
            return name;
        }

        @Override
        public boolean isPeak(LocalDateTime ts) {
            if (holidays.contains(ts.toLocalDate())) return false;
            int pyWd = ts.getDayOfWeek().getValue() - 1;
            if (!peakWeekdays.contains(pyWd)) return false;
            int h = ts.getHour();
            return peakStartHour < peakEndHour
                    ? (h >= peakStartHour && h < peakEndHour)
                    : (h >= peakStartHour || h < peakEndHour);
        }

        @Override
        public double marginalPrice(LocalDateTime ts) {
            return isPeak(ts) ? peakPrice : offpeakPrice;
        }

        @Override
        public double fixedCharge(int days) {
            return Tariff.requireNonNegativeDays(days) * dailyFixedUsd;
        }
    }

    private Household() {}

    public static Tariff loadTariffConfig(Path path) throws IOException {
        Map<String, Object> spec = JsonValue.parseObject(Files.readString(path, StandardCharsets.UTF_8));
        return tariffFromSpec(spec);
    }

    @SuppressWarnings("unchecked")
    public static Tariff tariffFromSpec(Map<String, Object> spec) {
        Object kindObj = spec.get("kind");
        if (!(kindObj instanceof String kind)) {
            throw new SchemaException("tariff config requires string field 'kind'");
        }
        return switch (kind) {
            case "pseg-194" -> {
                Object sup = spec.get("supply_rate");
                double supply = sup == null ? Rate194.DEFAULT_SUPPLY_RATE : requireNumber(sup, "supply_rate");
                yield new Rate194(supply);
            }
            case "flat" -> {
                String name = requireString(spec, "name");
                double price = requireNumber(spec.get("price_per_kwh"), "price_per_kwh");
                double dailyFixed = spec.containsKey("daily_fixed_usd")
                        ? requireNumber(spec.get("daily_fixed_usd"), "daily_fixed_usd") : 0.0;
                yield new FlatTariff(name, price, dailyFixed);
            }
            case "tou" -> {
                String name = requireString(spec, "name");
                double peakPrice = requireNumber(spec.get("peak_price_per_kwh"), "peak_price_per_kwh");
                double offPrice = requireNumber(spec.get("offpeak_price_per_kwh"), "offpeak_price_per_kwh");
                double dailyFixed = spec.containsKey("daily_fixed_usd")
                        ? requireNumber(spec.get("daily_fixed_usd"), "daily_fixed_usd") : 0.0;
                int startHour = requireInt(spec.get("peak_start_hour"), "peak_start_hour", 0, 23);
                int endHour = requireInt(spec.get("peak_end_hour"), "peak_end_hour", 0, 24);
                Set<Integer> weekdays = new HashSet<>();
                Object wdRaw = spec.getOrDefault("peak_weekdays", List.of(0L, 1L, 2L, 3L, 4L));
                for (Object item : (List<Object>) wdRaw) {
                    int wd = requireInt(item, "peak_weekdays", 0, 6);
                    if (!weekdays.add(wd)) throw new SchemaException("duplicate weekday in peak_weekdays: " + wd);
                }
                Set<LocalDate> holidays = new HashSet<>();
                if (spec.containsKey("holidays")) {
                    for (Object hItem : (List<Object>) spec.get("holidays")) {
                        LocalDate d = LocalDate.parse(String.valueOf(hItem));
                        if (!holidays.add(d)) throw new SchemaException("duplicate holiday date: " + d);
                    }
                }
                yield new TimeOfUseTariff(name, peakPrice, offPrice, dailyFixed,
                        startHour, endHour, weekdays, holidays);
            }
            default -> throw new SchemaException("unknown tariff kind: " + kind);
        };
    }

    public static CoverageReport intervalCoverage(
            List<Interval> intervals, LocalDate start, LocalDate end, ZoneId zone) {
        if (intervals == null || intervals.isEmpty()) {
            throw new SchemaException("intervals must be non-empty");
        }
        int slotMinutes = inferSlotMinutes(intervals);
        int present = 0;
        for (Interval iv : intervals) {
            LocalDate d = iv.timestamp().toLocalDate();
            if (!d.isBefore(start) && d.isBefore(end)) {
                present++;
            }
        }
        ZonedDateTime a = start.atStartOfDay(zone);
        ZonedDateTime b = end.atStartOfDay(zone);
        long seconds = ChronoUnit.SECONDS.between(a.toInstant(), b.toInstant());
        int expected = (int) (seconds / (slotMinutes * 60L));
        double ratio = expected > 0 ? (double) present / expected : 0.0;
        return new CoverageReport(present, expected, slotMinutes, ratio, expected > 0 && present == expected);
    }

    private static int inferSlotMinutes(List<Interval> intervals) {
        if (intervals.size() < 2) return 60;
        List<Long> gaps = new ArrayList<>();
        for (int i = 1; i < Math.min(intervals.size(), 200); i++) {
            long m = ChronoUnit.MINUTES.between(intervals.get(i - 1).timestamp(), intervals.get(i).timestamp());
            if (m > 0) gaps.add(m);
        }
        if (gaps.isEmpty()) return 60;
        gaps.sort(Long::compareTo);
        return gaps.get(gaps.size() / 2).intValue();
    }

    private static String requireString(Map<String, Object> spec, String field) {
        Object v = spec.get(field);
        if (!(v instanceof String s) || s.isBlank()) {
            throw new SchemaException(field + " must be a nonempty string");
        }
        return s;
    }

    private static double requireNumber(Object value, String field) {
        if (!(value instanceof Number n)) {
            throw new SchemaException(field + " must be a number, got " + value);
        }
        return Tariff.requireNonNegativeFinite(field, n.doubleValue());
    }

    private static int requireInt(Object value, String field, int lo, int hi) {
        if (!(value instanceof Number n)) {
            throw new SchemaException(field + " must be an integer, got " + value);
        }
        double d = n.doubleValue();
        if (Math.rint(d) != d) {
            throw new SchemaException(field + " must be a whole number, got " + value);
        }
        int i = n.intValue();
        if (i < lo || i > hi) {
            throw new SchemaException(field + " out of range [" + lo + ", " + hi + "]: " + i);
        }
        return i;
    }
}
