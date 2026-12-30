package com.wattwise.rates;

import com.wattwise.data.Tariff;
import java.time.LocalDateTime;

/** PSEG LI optional flat residential rate (Rate 180) published-rate approximation. */
public final class Rate180 implements Tariff {
    public static final double DEFAULT_SUPPLY_RATE = 0.1392;
    public static final double DAILY_SERVICE_CHARGE = 0.54;
    public static final double BASE_DELIVERY = 0.1021;
    public static final double SUMMER_HIGH_DELIVERY = 0.1294;
    public static final double SUMMER_TIER_KWH = 250.0;

    private final double supplyRate;

    public Rate180() {
        this(DEFAULT_SUPPLY_RATE);
    }

    public Rate180(double supplyRate) {
        this.supplyRate = Tariff.requireNonNegativeFinite("supply_rate", supplyRate);
    }

    @Override
    public String name() {
        return "Rate 180 (flat)";
    }

    public double supplyRate() {
        return supplyRate;
    }

    public double deliveryRate(double monthlyKwh, boolean summer) {
        Tariff.requireNonNegativeFinite("monthly_kwh", monthlyKwh);
        if (summer) {
            return monthlyKwh <= SUMMER_TIER_KWH ? BASE_DELIVERY : SUMMER_HIGH_DELIVERY;
        }
        return BASE_DELIVERY;
    }

    /** Incremental block pricing: crossing 250 kWh does not reprice the first block. */
    public double energyCharge(double monthlyKwh, boolean summer) {
        Tariff.requireNonNegativeFinite("monthly_kwh", monthlyKwh);
        double delivery;
        if (summer) {
            double low = Math.min(monthlyKwh, SUMMER_TIER_KWH);
            double high = Math.max(monthlyKwh - SUMMER_TIER_KWH, 0.0);
            delivery = low * BASE_DELIVERY + high * SUMMER_HIGH_DELIVERY;
        } else {
            delivery = monthlyKwh * BASE_DELIVERY;
        }
        return delivery + monthlyKwh * supplyRate;
    }

    public double marginalPrice(LocalDateTime when, double monthlyKwh) {
        return deliveryRate(monthlyKwh, FederalHolidays.isSummer(when.toLocalDate())) + supplyRate;
    }

    @Override
    public double marginalPrice(LocalDateTime when) {
        return marginalPrice(when, 0.0);
    }

    @Override
    public double fixedCharge(int days) {
        return Tariff.requireNonNegativeDays(days) * DAILY_SERVICE_CHARGE;
    }
}
