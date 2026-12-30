package com.wattwise.forecast;

import java.time.LocalDate;
import java.util.ArrayList;
import java.util.List;

/**
 * Rolling outer-window partitioning and preregistered promotion evaluation harness (P2 Part 2).
 *
 * Ports {@code outer_window_origins} and {@code evaluate_promotion} from
 * {@code src/wattwise/forecast_experiments.py}.
 */
public final class OuterWindowHarness {

    public static final int OUTER_WINDOW_COUNT = 3;
    public static final int PROMOTION_PRIMARY_HORIZON_DAYS = 7;
    public static final double PROMOTION_MIN_RELATIVE_IMPROVEMENT = 0.05;
    public static final double PROMOTION_MAX_COVERAGE_DROP = 0.05;

    public record OuterWindow(int index, List<LocalDate> origins) {}

    public record PromotionVerdict(
        String status,
        boolean promoted,
        String candidate,
        Double relativeMaeImprovement,
        Double coverageDrop,
        String reason
    ) {}

    private OuterWindowHarness() {}

    /**
     * Partitions chronological weekly origins into {@code windowCount} sequential outer windows.
     */
    public static List<OuterWindow> partitionOuterWindows(List<LocalDate> origins, int windowCount) {
        if (origins == null || origins.isEmpty()) {
            throw new IllegalArgumentException("origins must be non-empty");
        }
        if (windowCount < 1 || windowCount > origins.size()) {
            throw new IllegalArgumentException("windowCount must be between 1 and origins.size()");
        }
        List<OuterWindow> out = new ArrayList<>(windowCount);
        int n = origins.size();
        for (int w = 0; w < windowCount; w++) {
            int start = (w * n) / windowCount;
            int end = ((w + 1) * n) / windowCount;
            out.add(new OuterWindow(w, new ArrayList<>(origins.subList(start, end))));
        }
        return out;
    }

    /**
     * Evaluates the preregistered promotion rule.
     * Synthetic or historical data can validate the harness, never promote:
     * without fresh post-preregistration data the verdict is always {@code not_measured}.
     */
    public static PromotionVerdict evaluatePromotion(
        String candidate,
        boolean freshData,
        double baselineMae7d,
        double candidateMae7d,
        double baselineCoverage,
        double candidateCoverage
    ) {
        if (!freshData) {
            return new PromotionVerdict(
                "not_measured", false, candidate, null, null,
                "Fresh post-preregistration data is required before any promotion call can be made."
            );
        }
        double relImp = (baselineMae7d - candidateMae7d) / Math.max(baselineMae7d, 1e-12);
        double covDrop = baselineCoverage - candidateCoverage;
        boolean pass = relImp >= PROMOTION_MIN_RELATIVE_IMPROVEMENT && covDrop <= PROMOTION_MAX_COVERAGE_DROP;
        return new PromotionVerdict(
            pass ? "promote" : "retain_baseline",
            pass,
            candidate,
            relImp,
            covDrop,
            pass
                ? candidate + " passed fresh-data 7-day MAE improvement and coverage guardrails."
                : candidate + " did not clear the 5% 7-day MAE gain or coverage guardrail."
        );
    }
}
