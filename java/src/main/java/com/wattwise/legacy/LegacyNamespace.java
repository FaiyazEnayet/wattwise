package com.wattwise.legacy;

import java.util.List;

/**
 * Explicit archival namespace for legacy and modeled entrypoints.
 *
 * Ports {@code src/wattwise/legacy.py}. All outputs under this namespace carry
 * {@code scenario} or {@code demo} provenance and must never be used as a source
 * for observed household claims.
 */
public final class LegacyNamespace {

    public static final List<String> EXPORTED_ENTRYPOINTS = List.of(
        "BillForecaster", "forecast_month_bill",
        "cost_drivers", "detect_anomalies", "forecast_next_bill",
        "peak_drift", "report", "seasonal_outlook", "what_if",
        "make_measured_profile",
        "optimize_consecutive_cycles", "optimize_load_shift",
        "optimize_month",
        "make_demo_profile", "make_demo_weather",
        "ev_scenario", "heat_pump_scenario", "solar_scenario"
    );

    public static final String QUARANTINE_NOTICE =
        "All legacy entrypoints carry scenario or demo provenance and cannot source observed household claims.";

    private LegacyNamespace() {}
}
