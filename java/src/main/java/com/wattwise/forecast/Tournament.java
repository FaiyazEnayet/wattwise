package com.wattwise.forecast;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

/**
 * Forecast model tournament: constants, candidate registry, horizon comparison,
 * and predeclared retain-or-replace decision rule.
 *
 * Ports core logic from {@code src/wattwise/tournament.py}.
 */
public final class Tournament {

    public static final int[] LAGS = {1, 2, 3, 7, 14};
    public static final int[] ROLLING = {7, 28};
    public static final int[] SEEDS = {0, 1, 2};
    public static final int[] HORIZONS = {7, 14, 28};
    public static final int N_ORIGINS = 84;
    public static final int N_SELECTION = 56;
    public static final int TRAIN_WINDOW_DAYS = 240;

    public static final double WIN_MARGIN = 0.05;
    public static final double MAX_INTERVAL_REGRESSION = 0.05;
    public static final double MAX_RUNTIME_MULTIPLE = 10.0;
    public static final int WIN_HORIZONS_REQUIRED = 2;

    public static final int TREE_MAX_DEPTH = 3;
    public static final int TREE_MIN_SAMPLES_LEAF = 20;

    public static final List<String> BASELINE_METHODS = List.of("weekly_naive", "weekday_median");
    public static final List<String> CHALLENGERS = List.of("ridge", "tree", "neural", "ensemble");

    public record HorizonScore(
        String model,
        int horizonDays,
        double mae,
        double intervalScore,
        double runtimeMultiple
    ) {}

    public record RankingEntry(String model, double meanMae, int winsVsControl, boolean eligibleToReplace) {}

    public record DecisionResult(String decision, String winner, String reason, List<RankingEntry> ranking) {}

    private Tournament() {}

    /**
     * Applies the predeclared mechanical tournament decision rule:
     * a challenger replaces weekly_naive only if it beats weekly_naive by at least
     * 5% horizon MAE on at least 2 of 3 horizons (7/14/28 days), with interval score
     * no more than 5% worse on those winning horizons, and runtime within 10x.
     */
    public static DecisionResult decide(List<HorizonScore> scores) {
        List<RankingEntry> ranking = new ArrayList<>();
        String bestWinner = null;
        double bestMeanMae = Double.POSITIVE_INFINITY;

        for (String model : CHALLENGERS) {
            int wins = 0;
            double maeSum = 0.0;
            int hCount = 0;
            boolean runtimeOk = true;
            for (int h : HORIZONS) {
                HorizonScore ctrl = findScore(scores, "weekly_naive", h);
                HorizonScore chal = findScore(scores, model, h);
                if (ctrl == null || chal == null) continue;
                hCount++;
                maeSum += chal.mae();
                if (chal.runtimeMultiple() > MAX_RUNTIME_MULTIPLE) {
                    runtimeOk = false;
                }
                double maeImprovement = (ctrl.mae() - chal.mae()) / Math.max(ctrl.mae(), 1e-12);
                double intervalRegression = (chal.intervalScore() - ctrl.intervalScore()) / Math.max(ctrl.intervalScore(), 1e-12);
                if (maeImprovement >= WIN_MARGIN && intervalRegression <= MAX_INTERVAL_REGRESSION) {
                    wins++;
                }
            }
            double meanMae = hCount > 0 ? maeSum / hCount : Double.POSITIVE_INFINITY;
            boolean eligible = runtimeOk && wins >= WIN_HORIZONS_REQUIRED;
            ranking.add(new RankingEntry(model, meanMae, wins, eligible));
            if (eligible && meanMae < bestMeanMae) {
                bestMeanMae = meanMae;
                bestWinner = model;
            }
        }
        ranking.sort(Comparator.comparingDouble(RankingEntry::meanMae));
        if (bestWinner != null) {
            return new DecisionResult(
                "replace",
                bestWinner,
                bestWinner + " cleared the 5% MAE margin on >= 2 horizons without interval regression or excessive runtime.",
                ranking
            );
        }
        return new DecisionResult(
            "retain",
            "weekly_naive",
            "No challenger beat weekly_naive by at least 5% MAE on 2+ horizons with interval and runtime guardrails intact.",
            ranking
        );
    }

    private static HorizonScore findScore(List<HorizonScore> scores, String model, int horizonDays) {
        for (HorizonScore s : scores) {
            if (s.model().equals(model) && s.horizonDays() == horizonDays) return s;
        }
        return null;
    }
}
