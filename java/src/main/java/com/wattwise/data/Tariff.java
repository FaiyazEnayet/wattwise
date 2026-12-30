package com.wattwise.data;

import java.time.LocalDateTime;

/** Common tariff interface mirroring wattwise.household tariff objects. */
public interface Tariff {
    String name();

    double marginalPrice(LocalDateTime timestamp);

    double fixedCharge(int days);

    default boolean isPeak(LocalDateTime timestamp) {
        return false;
    }

    static double requireNonNegativeFinite(String field, double value) {
        if (!Double.isFinite(value) || value < 0.0) {
            throw new IllegalArgumentException(field + " must be finite and nonnegative, got " + value);
        }
        return value;
    }

    static int requireNonNegativeDays(int days) {
        if (days < 0) {
            throw new IllegalArgumentException("days must be a nonnegative whole number, got " + days);
        }
        return days;
    }
}
