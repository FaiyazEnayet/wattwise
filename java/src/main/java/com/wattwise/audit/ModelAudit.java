package com.wattwise.audit;

import java.util.List;
import java.util.Map;

/**
 * Model audit suite constants, ablation definitions, and feature-count helpers (P9).
 *
 * Ports core definitions from {@code src/wattwise/model_audit.py}.
 */
public final class ModelAudit {

    public static final double INCUMBENT_PENALTY = 10.0;
    public static final double INCUMBENT_THRESHOLD_F = 65.0;
    public static final double[] REGULARIZATION_GRID = {0.1, 1.0, 10.0, 100.0, 1000.0};
    public static final double[] WEATHER_THRESHOLDS_F = {55.0, 60.0, 65.0, 70.0, 75.0};
    public static final int MIN_SEASON_TRAIN_ROWS = 40;
    public static final int STRESS_SEED = 20261217;

    public static final Map<String, Integer> FEATURE_GROUPS = Map.of(
        "load_lags", 3,
        "recent_average", 1,
        "calendar", 6,
        "weather", 1
    );

    public static final Map<String, List<String>> ABLATIONS = Map.of(
        "full", List.of("load_lags", "recent_average", "calendar"),
        "drop_calendar", List.of("load_lags", "recent_average"),
        "drop_load_lags", List.of("recent_average", "calendar"),
        "drop_recent_average", List.of("load_lags", "calendar"),
        "lags_only", List.of("load_lags"),
        "recent_average_only", List.of("recent_average"),
        "calendar_only", List.of("calendar"),
        "intercept_only", List.of()
    );

    public static final List<String> STRESS_PATTERNS = List.of(
        "drop_every_7th_day",
        "drop_contiguous_14_day_block",
        "drop_recent_7_days",
        "drop_random_25pct"
    );

    private ModelAudit() {}

    public static int nFeatures(List<String> groups) {
        int total = 1; // intercept
        for (String g : groups) {
            Integer size = FEATURE_GROUPS.get(g);
            if (size == null) {
                throw new IllegalArgumentException("unknown feature group: " + g);
            }
            total += size;
        }
        return total;
    }
}
