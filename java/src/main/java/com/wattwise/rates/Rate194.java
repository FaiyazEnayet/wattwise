package com.wattwise.rates;

import com.wattwise.data.Tariff;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.util.Collections;
import java.util.HashSet;
import java.util.Set;

/** PSEG LI standard time-of-day residential rate (Rate 194) published-rate approximation. */
public final class Rate194 implements Tariff {
    public static final double DEFAULT_SUPPLY_RATE = 0.1392;
    public static final double DAILY_SERVICE_CHARGE = 0.54;

    private final double supplyRate;
    private final Set<LocalDate> explicitHolidays;

    public Rate194() {
        this(DEFAULT_SUPPLY_RATE, null);
    }

    public Rate194(double supplyRate) {
        this(supplyRate, null);
    }

    public Rate194(double supplyRate, Set<LocalDate> holidays) {
        this.supplyRate = Tariff.requireNonNegativeFinite("supply_rate", supplyRate);
        this.explicitHolidays = holidays == null ? null : Collections.unmodifiableSet(new HashSet<>(holidays));
    }

    @Override
    public String name() {
        return "Rate 194 (time-of-day)";
    }

    public double supplyRate() {
        return supplyRate;
    }

    @Override
    public boolean isPeak(LocalDateTime when) {
        Set<LocalDate> holidays = explicitHolidays != null ? explicitHolidays : FederalHolidays.forYear(when.getYear());
        return FederalHolidays.isPeakHour(when, holidays);
    }

    public double energyCharge(double kwh, LocalDateTime when) {
        Tariff.requireNonNegativeFinite("kwh", kwh);
        boolean summer = FederalHolidays.isSummer(when.toLocalDate());
        boolean peak = isPeak(when);
        double delivery;
        double supplyMult;
        if (summer && peak) {
            delivery = 0.2127;
            supplyMult = 1.9465;
        } else if (summer) {
            delivery = 0.1049;
            supplyMult = 0.83;
        } else if (peak) {
            delivery = 0.1809;
            supplyMult = 2.1036;
        } else {
            delivery = 0.0891;
            supplyMult = 0.83;
        }
        return kwh * (delivery + supplyMult * supplyRate);
    }

    @Override
    public double marginalPrice(LocalDateTime when) {
        return energyCharge(1.0, when);
    }

    @Override
    public double fixedCharge(int days) {
        return Tariff.requireNonNegativeDays(days) * DAILY_SERVICE_CHARGE;
    }
}
