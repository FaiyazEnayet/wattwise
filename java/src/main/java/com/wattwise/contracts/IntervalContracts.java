package com.wattwise.contracts;

import java.time.DayOfWeek;
import java.time.Duration;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.time.ZoneId;
import java.time.ZonedDateTime;
import java.time.format.DateTimeFormatter;
import java.time.zone.ZoneOffsetTransition;
import java.time.zone.ZoneRules;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;

/**
 * Data-quality state machine and DST-aware interval auditing (P6).
 *
 * Ports {@code src/wattwise/contracts.py}.
 */
public final class IntervalContracts {

    public static final ZoneId NY_ZONE = ZoneId.of("America/New_York");
    public static final double KW_KWH_TOLERANCE = 0.05;
    private static final DateTimeFormatter TS_FMT = DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss");

    public enum DataQualityKind {
        RAW_TIMESTAMP("raw_timestamp"),
        WALL_CLOCK_AMBIGUOUS("wall_clock_ambiguous"),
        WALL_CLOCK_NONEXISTENT("wall_clock_nonexistent"),
        DUPLICATE("duplicate"),
        NON_MONOTONIC("non_monotonic"),
        GAP("gap"),
        ZERO_READING("zero_reading"),
        PARTIAL_DAY("partial_day"),
        DST_TRANSITION("dst_transition"),
        BILLING_COVERAGE("billing_coverage"),
        TIME_UNIT_MISMATCH("time_unit_mismatch"),
        INVALID_EXPORT("invalid_export");

        private final String value;
        DataQualityKind(String value) { this.value = value; }
        public String value() { return value; }
    }

    public enum DayState {
        COMPLETE("complete"),
        PARTIAL_DAY("partial_day"),
        COVERAGE_GAP("coverage_gap"),
        DST_TRANSITION("dst_transition"),
        DST_UNRESOLVED("dst_unresolved"),
        ZERO_DAY("zero_day"),
        DUPLICATE("duplicate");

        private final String value;
        DayState(String value) { this.value = value; }
        public String value() { return value; }
    }

    public record DataQualityEvent(DataQualityKind kind, String timestamp, String detail, String severity) {}

    public record IntervalRow(LocalDateTime timestamp, double kwh, double kw) {}

    public record IntervalAudit(
        List<DataQualityEvent> events,
        Map<String, String> dayStates,
        Map<String, Integer> expectedSlots,
        List<String> missingSlots,
        List<String> duplicateTimestamps
    ) {}

    public static final class InvalidExportException extends RuntimeException {
        private final List<DataQualityEvent> events;
        public InvalidExportException(String message, List<DataQualityEvent> events) {
            super(message);
            this.events = List.copyOf(events);
        }
        public List<DataQualityEvent> events() { return events; }
    }

    private IntervalContracts() {}

    public static boolean isNonexistentWallTime(LocalDateTime moment) {
        ZoneOffsetTransition t = NY_ZONE.getRules().getTransition(moment);
        return t != null && t.isGap();
    }

    public static boolean isAmbiguousWallTime(LocalDateTime moment) {
        return NY_ZONE.getRules().getValidOffsets(moment).size() > 1;
    }

    /**
     * Returns [springForwardDate, fallBackDate] for America/New_York in the given year.
     */
    public static LocalDate[] dstTransitionDates(int year) {
        LocalDate spring = null;
        LocalDate fall = null;
        LocalDate d = LocalDate.of(year, 3, 1);
        while (d.getMonthValue() == 3) {
            if (d.getDayOfWeek() == DayOfWeek.SUNDAY && isNonexistentWallTime(d.atTime(2, 0))) {
                spring = d;
                break;
            }
            d = d.plusDays(1);
        }
        d = LocalDate.of(year, 11, 1);
        while (d.getMonthValue() == 11) {
            if (d.getDayOfWeek() == DayOfWeek.SUNDAY && isAmbiguousWallTime(d.atTime(1, 0))) {
                fall = d;
                break;
            }
            d = d.plusDays(1);
        }
        return new LocalDate[]{spring, fall};
    }

    public static int expectedSlots(LocalDate day, int intervalMinutes) {
        ZonedDateTime start = day.atStartOfDay(NY_ZONE);
        ZonedDateTime end = day.plusDays(1).atStartOfDay(NY_ZONE);
        long seconds = Duration.between(start.toInstant(), end.toInstant()).getSeconds();
        return (int) (seconds / (intervalMinutes * 60L));
    }

    public static List<LocalDateTime> expectedWallLabels(LocalDate day, int intervalMinutes) {
        LocalDate[] transitions = dstTransitionDates(day.getYear());
        LocalDate spring = transitions[0];
        List<LocalDateTime> labels = new ArrayList<>();
        LocalDateTime cur = day.atStartOfDay();
        while (cur.toLocalDate().equals(day)) {
            if (day.equals(spring) && cur.getHour() == 2) {
                cur = cur.plusMinutes(intervalMinutes);
                continue;
            }
            labels.add(cur);
            cur = cur.plusMinutes(intervalMinutes);
        }
        return labels;
    }

    /**
     * Validates file order and unit consistency (raises InvalidExportException on violations).
     */
    public static void validateExport(List<IntervalRow> rows, int intervalMinutes) {
        if (rows == null || rows.isEmpty()) {
            throw new InvalidExportException(
                "Empty interval frame has no data-quality state",
                List.of(new DataQualityEvent(DataQualityKind.INVALID_EXPORT, null, "empty interval frame", "error"))
            );
        }
        List<DataQualityEvent> orderEvents = new ArrayList<>();
        Map<String, Integer> seen = new HashMap<>();
        for (IntervalRow r : rows) {
            String label = TS_FMT.format(r.timestamp());
            int count = seen.merge(label, 1, Integer::sum);
            if (count == 2) {
                orderEvents.add(new DataQualityEvent(
                    DataQualityKind.DUPLICATE, label,
                    "timestamp appears more than once in the export; never summed blindly", "error"));
            }
        }
        for (int i = 1; i < rows.size(); i++) {
            LocalDateTime prev = rows.get(i - 1).timestamp();
            LocalDateTime curr = rows.get(i).timestamp();
            if (curr.isBefore(prev)) {
                orderEvents.add(new DataQualityEvent(
                    DataQualityKind.NON_MONOTONIC, TS_FMT.format(curr),
                    "export order goes back from " + TS_FMT.format(prev) + " to " + TS_FMT.format(curr) + "; rows are not re-sorted silently",
                    "error"));
                break;
            }
        }
        if (!orderEvents.isEmpty()) {
            boolean hasDup = orderEvents.stream().anyMatch(e -> e.kind() == DataQualityKind.DUPLICATE);
            throw new InvalidExportException(
                hasDup
                    ? "Duplicate wall timestamps require meter timezone or fold metadata; never sum blindly"
                    : "Non-monotonic export order; rows are not re-sorted silently",
                orderEvents);
        }
        for (IntervalRow r : rows) {
            if (!Double.isFinite(r.kwh()) || !Double.isFinite(r.kw()) || r.kwh() < 0.0 || r.kw() < 0.0) {
                throw new InvalidExportException(
                    "Nonfinite or negative readings require explicit export/import semantics",
                    List.of(new DataQualityEvent(DataQualityKind.INVALID_EXPORT, null, "non-finite or negative readings", "error")));
            }
        }
        List<DataQualityEvent> unitEvents = new ArrayList<>();
        double powerFactor = 60.0 / intervalMinutes;
        for (int i = 1; i < rows.size(); i++) {
            long mins = Duration.between(rows.get(i - 1).timestamp(), rows.get(i).timestamp()).toMinutes();
            if (mins < intervalMinutes || (mins % intervalMinutes) != 0) {
                unitEvents.add(new DataQualityEvent(
                    DataQualityKind.TIME_UNIT_MISMATCH, TS_FMT.format(rows.get(i).timestamp()),
                    "interval spacing " + mins + "m is not a multiple of " + intervalMinutes + " minutes", "error"));
                break;
            }
        }
        for (IntervalRow r : rows) {
            if (Math.abs(r.kw() - powerFactor * r.kwh()) > KW_KWH_TOLERANCE) {
                unitEvents.add(new DataQualityEvent(
                    DataQualityKind.TIME_UNIT_MISMATCH, TS_FMT.format(r.timestamp()),
                    "kW disagrees with kWh for a " + intervalMinutes + "-minute interval", "error"));
                break;
            }
        }
        if (!unitEvents.isEmpty()) {
            throw new InvalidExportException(
                "Mismatched time units: spacing or energy/power values do not match the declared interval",
                unitEvents);
        }
    }

    /**
     * Read-only audit of naive America/New_York wall-time interval rows.
     */
    public static IntervalAudit auditIntervals(List<IntervalRow> rows, int intervalMinutes) {
        if (rows == null || rows.isEmpty()) {
            throw new InvalidExportException(
                "Empty interval frame has no data-quality state",
                List.of(new DataQualityEvent(DataQualityKind.INVALID_EXPORT, null, "empty interval frame", "error")));
        }
        List<DataQualityEvent> events = new ArrayList<>();
        Map<String, String> dayStates = new LinkedHashMap<>();
        Map<String, Integer> expected = new LinkedHashMap<>();

        LocalDateTime first = rows.stream().map(IntervalRow::timestamp).min(LocalDateTime::compareTo).orElseThrow();
        LocalDateTime last = rows.stream().map(IntervalRow::timestamp).max(LocalDateTime::compareTo).orElseThrow();
        events.add(new DataQualityEvent(
            DataQualityKind.RAW_TIMESTAMP, TS_FMT.format(first),
            "naive wall time, America/New_York assumed; CSV carries no UTC offset, " + rows.size() + " rows",
            "info"));

        Map<LocalDateTime, Integer> counts = new HashMap<>();
        Set<String> dupes = new TreeSet<>();
        for (IntervalRow r : rows) {
            int c = counts.merge(r.timestamp(), 1, Integer::sum);
            if (c == 2) dupes.add(TS_FMT.format(r.timestamp()));
        }
        for (String ts : dupes) {
            events.add(new DataQualityEvent(DataQualityKind.DUPLICATE, ts, "timestamp appears multiple times; never summed blindly", "error"));
        }

        Set<LocalDateTime> present = counts.keySet();
        Map<Integer, LocalDate> springByYear = new HashMap<>();
        List<LocalDateTime> missingLabels = new ArrayList<>();
        for (LocalDateTime cur = first; !cur.isAfter(last); cur = cur.plusMinutes(intervalMinutes)) {
            LocalDate spring = springByYear.computeIfAbsent(cur.getYear(), y -> dstTransitionDates(y)[0]);
            if (cur.toLocalDate().equals(spring) && cur.getHour() == 2) {
                continue;
            }
            if (!present.contains(cur)) {
                missingLabels.add(cur);
            }
        }
        List<String> missingStrs = new ArrayList<>(missingLabels.size());
        for (LocalDateTime m : missingLabels) missingStrs.add(TS_FMT.format(m));

        // Group rows by day.
        Map<LocalDate, List<IntervalRow>> byDay = new TreeMap<>();
        for (IntervalRow r : rows) {
            byDay.computeIfAbsent(r.timestamp().toLocalDate(), k -> new ArrayList<>()).add(r);
        }
        Set<String> dupeDays = new HashSet<>();
        for (String ts : dupes) dupeDays.add(ts.substring(0, 10));
        LocalDate lastDay = null;
        for (LocalDate d : byDay.keySet()) lastDay = d;

        for (Map.Entry<LocalDate, List<IntervalRow>> e : byDay.entrySet()) {
            LocalDate day = e.getKey();
            String key = day.toString();
            List<IntervalRow> dayRows = e.getValue();
            int count = dayRows.size();
            int exp = expectedSlots(day, intervalMinutes);
            expected.put(key, exp);
            LocalDate[] tr = dstTransitionDates(day.getYear());
            boolean isDstDay = day.equals(tr[0]) || day.equals(tr[1]);

            Set<LocalDateTime> valid = new HashSet<>(expectedWallLabels(day, intervalMinutes));
            Set<LocalDateTime> dayPresent = new HashSet<>();
            int zeros = 0;
            LocalDateTime dayLastTs = dayRows.get(0).timestamp();
            for (IntervalRow r : dayRows) {
                dayPresent.add(r.timestamp());
                if (r.kwh() == 0.0) zeros++;
                if (r.timestamp().isAfter(dayLastTs)) dayLastTs = r.timestamp();
            }
            boolean hasAbsentValid = !dayPresent.containsAll(valid);
            boolean hasDayMissing = missingLabels.stream().anyMatch(m -> m.toLocalDate().equals(day));
            boolean labelsExact = (count == exp) && !hasAbsentValid && !hasDayMissing;
            boolean isPartial = day.equals(lastDay) && dayLastTs.getHour() < 23 && !hasDayMissing;

            if (isDstDay) {
                events.add(new DataQualityEvent(
                    DataQualityKind.DST_TRANSITION, key,
                    "DST transition day: " + count + " of " + exp + " slots", "info"));
            }
            if (zeros > 0) {
                events.add(new DataQualityEvent(
                    DataQualityKind.ZERO_READING, key,
                    zeros + " of " + count + " intervals read 0.00 kWh", "warning"));
            }
            if (isPartial) {
                events.add(new DataQualityEvent(
                    DataQualityKind.PARTIAL_DAY, key,
                    "export ends " + TS_FMT.format(dayLastTs) + "; later slots are not yet exported, not missing", "warning"));
            }

            DayState state;
            if (dupeDays.contains(key)) {
                state = DayState.DUPLICATE;
            } else if (isDstDay && !labelsExact) {
                state = DayState.DST_UNRESOLVED;
            } else if (isPartial) {
                state = DayState.PARTIAL_DAY;
            } else if (count < exp) {
                state = DayState.COVERAGE_GAP;
            } else if (zeros > 0 && zeros == count) {
                state = DayState.ZERO_DAY;
            } else if (isDstDay) {
                state = DayState.DST_TRANSITION;
            } else {
                state = DayState.COMPLETE;
            }
            dayStates.put(key, state.value());
        }
        return new IntervalAudit(events, dayStates, expected, missingStrs, new ArrayList<>(dupes));
    }
}
