package com.wattwise.rates;

import java.time.DayOfWeek;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.time.YearMonth;
import java.util.Collections;
import java.util.HashSet;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

/** OPM rule-based US federal holidays and PSEG LI peak/summer predicates. */
public final class FederalHolidays {
    private static final ConcurrentHashMap<Integer, Set<LocalDate>> CACHE = new ConcurrentHashMap<>();

    private FederalHolidays() {}

    public static Set<LocalDate> forYear(int year) {
        return CACHE.computeIfAbsent(year, FederalHolidays::computeForYear);
    }

    private static Set<LocalDate> computeForYear(int year) {
        Set<LocalDate> raw = new HashSet<>();
        raw.add(observed(LocalDate.of(year, 1, 1)));       // New Year's Day
        raw.add(nthWeekday(year, 1, DayOfWeek.MONDAY, 3));  // MLK Day
        raw.add(nthWeekday(year, 2, DayOfWeek.MONDAY, 3));  // Washington's Birthday
        raw.add(lastWeekday(year, 5, DayOfWeek.MONDAY));    // Memorial Day
        raw.add(observed(LocalDate.of(year, 6, 19)));       // Juneteenth
        raw.add(observed(LocalDate.of(year, 7, 4)));        // Independence Day
        raw.add(nthWeekday(year, 9, DayOfWeek.MONDAY, 1));  // Labor Day
        raw.add(nthWeekday(year, 10, DayOfWeek.MONDAY, 2)); // Columbus Day
        raw.add(observed(LocalDate.of(year, 11, 11)));      // Veterans Day
        raw.add(nthWeekday(year, 11, DayOfWeek.THURSDAY, 4)); // Thanksgiving
        raw.add(observed(LocalDate.of(year, 12, 25)));      // Christmas

        Set<LocalDate> inYear = new HashSet<>();
        for (LocalDate d : raw) {
            if (d.getYear() == year) {
                inYear.add(d);
            }
        }
        if (LocalDate.of(year + 1, 1, 1).getDayOfWeek() == DayOfWeek.SATURDAY) {
            inYear.add(LocalDate.of(year, 12, 31));
        }
        return Collections.unmodifiableSet(inYear);
    }

    private static LocalDate nthWeekday(int year, int month, DayOfWeek target, int n) {
        LocalDate first = LocalDate.of(year, month, 1);
        int offset = (target.getValue() - first.getDayOfWeek().getValue() + 7) % 7;
        return first.plusDays(offset + 7L * (n - 1));
    }

    private static LocalDate lastWeekday(int year, int month, DayOfWeek target) {
        LocalDate last = YearMonth.of(year, month).atEndOfMonth();
        int diff = (last.getDayOfWeek().getValue() - target.getValue() + 7) % 7;
        return last.minusDays(diff);
    }

    private static LocalDate observed(LocalDate d) {
        if (d.getDayOfWeek() == DayOfWeek.SATURDAY) {
            return d.minusDays(1);
        }
        if (d.getDayOfWeek() == DayOfWeek.SUNDAY) {
            return d.plusDays(1);
        }
        return d;
    }

    public static boolean isSummer(LocalDate date) {
        int m = date.getMonthValue();
        return m >= 6 && m <= 9;
    }

    public static boolean isPeakHour(LocalDateTime ts) {
        return isPeakHour(ts, null);
    }

    public static boolean isPeakHour(LocalDateTime ts, Set<LocalDate> explicitHolidays) {
        Set<LocalDate> holidays = explicitHolidays != null ? explicitHolidays : forYear(ts.getYear());
        if (holidays.contains(ts.toLocalDate())) {
            return false;
        }
        DayOfWeek dow = ts.getDayOfWeek();
        if (dow == DayOfWeek.SATURDAY || dow == DayOfWeek.SUNDAY) {
            return false;
        }
        int hour = ts.getHour();
        return hour >= 15 && hour < 19;
    }
}
