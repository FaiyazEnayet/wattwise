package com.wattwise.appliances;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * End-use appliance library for optimization and disaggregation.
 *
 * Ports {@code src/wattwise/appliances.py}.
 */
public final class ApplianceLibrary {

    public record Appliance(
        String name,
        double powerKw,
        boolean flexible,
        int windowStartHour,
        int windowEndHour,
        String notes,
        boolean noninterruptible
    ) {}

    public static final List<Appliance> APPLIANCES = List.of(
        new Appliance("baseload", 0.25, false, 0, 24, "Fridge, standby, always-on", false),
        new Appliance("hvac", 3.50, false, 0, 24, "Heating/cooling, comfort-bound", false),
        new Appliance("water_heater", 4.50, true, 0, 24, "Thermal storage: heat any time, use any time", false),
        new Appliance("dishwasher", 1.10, true, 0, 24, "Run after dinner, or overnight", true),
        new Appliance("laundry", 2.80, true, 0, 24, "Washer+dryer, 4x a week", true),
        new Appliance("cooking", 1.60, false, 0, 24, "Meals happen when they happen", false),
        new Appliance("lighting_plug", 0.55, false, 0, 24, "Evening lights and devices", false)
    );

    public static final List<String> FLEXIBLE_NAMES = List.of("water_heater", "dishwasher", "laundry");

    public static final Map<String, Appliance> BY_NAME;
    static {
        Map<String, Appliance> m = new LinkedHashMap<>();
        for (Appliance a : APPLIANCES) m.put(a.name(), a);
        BY_NAME = Map.copyOf(m);
    }

    private ApplianceLibrary() {}
}
