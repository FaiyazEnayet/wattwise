package com.wattwise.calibration;

import java.time.LocalDate;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Calibration drift benchmark helpers and prequential adaptive conformal
 * update rules (E6).
 *
 * Ports {@code src/wattwise/calibration_drift.py}.
 */
public final class CalibrationDrift {

    public static final int[] DRIFT_HORIZONS = {1, 7, 14, 28};
    public static final double ADAPTATION_STEP = 0.05;
    public static final double ALPHA_MIN = 0.01;
    public static final double ALPHA_MAX = 0.99;
    public static final int ROLLING_COVERAGE_ORIGINS = 8;
    public static final int MIN_CALIBRATION_ORIGINS = 8;
    public static final int MIN_HISTORY_DAYS = 120;
    public static final int ORIGIN_STRIDE_DAYS = 7;
    public static final int TRAIN_WINDOW_DAYS = 240;
    public static final int FINAL_BLOCK_DAYS = 28;
    public static final List<String> BLOCKS = List.of("early", "middle", "late");
    public static final List<String> SEASONS = List.of("winter", "spring", "summer", "autumn");

    public record ScoredInterval(
        LocalDate origin,
        String season,
        int horizonDays,
        String method,
        String construction,
        double actualKwh,
        double predictedKwh,
        double lowerKwh,
        double upperKwh,
        double widthKwh,
        boolean covered,
        String miss,
        double pinballLossKwh,
        double intervalScoreKwh,
        double alphaT,
        int calibrationOrigins,
        String block
    ) {}

    public record DriftSummary(
        int earlyNumerator,
        int earlyDenominator,
        Double earlyCoverage,
        Double earlyMeanWidthKwh,
        int lateNumerator,
        int lateDenominator,
        Double lateCoverage,
        Double lateMeanWidthKwh,
        Double coverageChangeLateMinusEarly,
        Double blockCoverageRange,
        Double meanWidthChangeLateMinusEarlyKwh
    ) {}

    private CalibrationDrift() {}

    /**
     * Adaptive conformal miscoverage update (ACI).
     * A miss lowers alpha by step * (1 - ALPHA), widening the next band;
     * a covered origin raises alpha by step * ALPHA.
     */
    public static double adaptAlpha(double alphaT, boolean covered) {
        return adaptAlpha(alphaT, covered, ADAPTATION_STEP);
    }

    public static double adaptAlpha(double alphaT, boolean covered, double step) {
        double error = covered ? 0.0 : 1.0;
        double updated = alphaT + step * (Calibration.DEFAULT_ALPHA - error);
        return Math.min(Math.max(updated, ALPHA_MIN), ALPHA_MAX);
    }

    /**
     * Symmetric conformal-like band at the adapted miscoverage level.
     */
    public static Calibration.Band adaptedBand(double[] residuals, double predicted, double alphaT) {
        if (residuals == null || residuals.length == 0) {
            throw new IllegalArgumentException("residuals must be non-empty");
        }
        int n = residuals.length;
        double[] absRes = new double[n];
        for (int i = 0; i < n; i++) {
            absRes[i] = Math.abs(residuals[i]);
        }
        Arrays.sort(absRes);
        double level = Math.min(Math.ceil((n + 1) * (1.0 - alphaT)) / n, 1.0);
        double half = Calibration.quantile(absRes, level);
        return new Calibration.Band(predicted - half, predicted + half);
    }

    public static String seasonOf(LocalDate date) {
        int m = date.getMonthValue();
        if (m == 12 || m == 1 || m == 2) {
            return "winter";
        }
        if (m >= 3 && m <= 5) {
            return "spring";
        }
        if (m >= 6 && m <= 8) {
            return "summer";
        }
        return "autumn";
    }

    /**
     * Evaluates prequential adapted-conformal intervals on chronological
     * point forecast pairs, strictly enforcing that feedback from an origin
     * is applied only after its full target window ends before the scored origin.
     */
    public static List<ScoredInterval> scoreAdaptedConformal(
        List<LocalDate> origins,
        double[] actuals,
        double[] predictions,
        int horizonDays,
        String method
    ) {
        if (origins.size() != actuals.length || actuals.length != predictions.length) {
            throw new IllegalArgumentException("origins, actuals, and predictions must match in length");
        }
        double alphaT = Calibration.DEFAULT_ALPHA;
        List<LocalDate> adaptedOrigins = new ArrayList<>();
        List<Boolean> adaptedCovered = new ArrayList<>();
        int feedbackApplied = 0;
        List<ScoredInterval> raw = new ArrayList<>();

        for (int i = 0; i < origins.size(); i++) {
            LocalDate origin = origins.get(i);
            List<Double> priorRes = new ArrayList<>();
            for (int j = 0; j < i; j++) {
                if (!origins.get(j).plusDays(horizonDays).isAfter(origin)) {
                    priorRes.add(actuals[j] - predictions[j]);
                }
            }
            if (priorRes.size() < MIN_CALIBRATION_ORIGINS) {
                continue;
            }
            while (feedbackApplied < adaptedOrigins.size()) {
                LocalDate fbOrigin = adaptedOrigins.get(feedbackApplied);
                if (fbOrigin.plusDays(horizonDays).isAfter(origin)) {
                    break;
                }
                alphaT = adaptAlpha(alphaT, adaptedCovered.get(feedbackApplied));
                feedbackApplied++;
            }
            double[] residuals = new double[priorRes.size()];
            for (int k = 0; k < priorRes.size(); k++) {
                residuals[k] = priorRes.get(k);
            }
            Calibration.Band band = adaptedBand(residuals, predictions[i], alphaT);
            double actual = actuals[i];
            boolean covered = band.covers(actual);
            String miss = (actual < band.lower()) ? "below" : (actual > band.upper() ? "above" : null);
            double alpha = Calibration.DEFAULT_ALPHA;
            double pinball = (
                Math.max((alpha / 2.0) * (actual - band.lower()), (alpha / 2.0 - 1.0) * (actual - band.lower()))
                + Math.max((1.0 - alpha / 2.0) * (actual - band.upper()), (-alpha / 2.0) * (actual - band.upper()))
            ) / 2.0;
            double score = Calibration.intervalScore(actual, band.lower(), band.upper(), alpha);

            raw.add(new ScoredInterval(
                origin,
                seasonOf(origin),
                horizonDays,
                method,
                "adapted_conformal_absolute",
                actual,
                predictions[i],
                band.lower(),
                band.upper(),
                band.width(),
                covered,
                miss,
                pinball,
                score,
                alphaT,
                residuals.length,
                BLOCKS.get(0)
            ));
            adaptedOrigins.add(origin);
            adaptedCovered.add(covered);
        }

        int n = raw.size();
        List<ScoredInterval> out = new ArrayList<>(n);
        for (int pos = 0; pos < n; pos++) {
            ScoredInterval r = raw.get(pos);
            String block = (n == 0) ? BLOCKS.get(0) : BLOCKS.get(Math.min(2, (3 * pos) / n));
            out.add(new ScoredInterval(
                r.origin(), r.season(), r.horizonDays(), r.method(), r.construction(),
                r.actualKwh(), r.predictedKwh(), r.lowerKwh(), r.upperKwh(), r.widthKwh(),
                r.covered(), r.miss(), r.pinballLossKwh(), r.intervalScoreKwh(),
                r.alphaT(), r.calibrationOrigins(), block
            ));
        }
        return out;
    }

    public static DriftSummary summarizeDrift(List<ScoredInterval> cell) {
        List<Calibration.IntervalRow> earlyRows = new ArrayList<>();
        List<Calibration.IntervalRow> middleRows = new ArrayList<>();
        List<Calibration.IntervalRow> lateRows = new ArrayList<>();
        for (ScoredInterval r : cell) {
            Calibration.IntervalRow row = new Calibration.IntervalRow(r.actualKwh(), r.lowerKwh(), r.upperKwh());
            switch (r.block()) {
                case "early" -> earlyRows.add(row);
                case "middle" -> middleRows.add(row);
                default -> lateRows.add(row);
            }
        }
        Calibration.Summary early = Calibration.summarize(earlyRows, Calibration.DEFAULT_ALPHA);
        Calibration.Summary middle = Calibration.summarize(middleRows, Calibration.DEFAULT_ALPHA);
        Calibration.Summary late = Calibration.summarize(lateRows, Calibration.DEFAULT_ALPHA);

        List<Double> covs = new ArrayList<>();
        if (early.coverage() != null) covs.add(early.coverage());
        if (middle.coverage() != null) covs.add(middle.coverage());
        if (late.coverage() != null) covs.add(late.coverage());
        Double range = null;
        if (!covs.isEmpty()) {
            double min = covs.stream().mapToDouble(Double::doubleValue).min().orElse(0.0);
            double max = covs.stream().mapToDouble(Double::doubleValue).max().orElse(0.0);
            range = max - min;
        }
        Double covChange = (early.coverage() != null && late.coverage() != null)
            ? late.coverage() - early.coverage() : null;
        Double widthChange = (early.meanWidth() != null && late.meanWidth() != null)
            ? late.meanWidth() - early.meanWidth() : null;

        return new DriftSummary(
            early.covered(), early.total(), early.coverage(), early.meanWidth(),
            late.covered(), late.total(), late.coverage(), late.meanWidth(),
            covChange, range, widthChange
        );
    }
}
