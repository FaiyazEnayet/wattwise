package com.wattwise.forecast;

import java.time.LocalDate;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;

/**
 * Multi-origin cumulative-horizon forecast protocol helpers.
 *
 * Ports core logic from {@code src/wattwise/horizon_origins.py}.
 */
public final class HorizonOrigins {

    public static final int[] HORIZONS = {7, 14, 28};
    public static final List<String> METHODS = List.of("weekly_naive", "weekday_median", "ridge_ar");
    public static final int MIN_HISTORY_DAYS = 120;
    public static final int ORIGIN_STRIDE_DAYS = 7;
    public static final int FINAL_BLOCK_DAYS = 28;
    public static final int TRAIN_WINDOW_DAYS = 240;
    public static final int MIN_CALIBRATION_ORIGINS = 8;
    public static final List<String> SEASONS = List.of("winter", "spring", "summer", "autumn");

    public record IssuedWeatherRecord(LocalDateTime issuedAt, LocalDateTime validStart, LocalDateTime validEnd) {}

    public record WeatherAssessment(String status, int horizonDays, int origins, List<String> missingOrigins) {}

    public record OriginRow(double actualKwh, double predictedKwh, Boolean covered, Double intervalWidthKwh) {}

    public record Summary(
        int origins,
        String status,
        Double maeKwh,
        Double rmseKwh,
        Double biasKwh,
        Double maePctOfActual,
        Double meanActualKwh,
        Double coverage80,
        int coverageOrigins,
        Double meanIntervalWidthKwh
    ) {}

    private HorizonOrigins() {}

    public static String seasonOf(LocalDate day) {
        int m = day.getMonthValue();
        if (m == 12 || m == 1 || m == 2) return "winter";
        if (m >= 3 && m <= 5) return "spring";
        if (m >= 6 && m <= 8) return "summer";
        return "autumn";
    }

    public static WeatherAssessment assessIssuedWeather(
        List<IssuedWeatherRecord> records,
        List<LocalDate> origins,
        int horizonDays
    ) {
        List<String> missing = new ArrayList<>();
        for (LocalDate origin : origins) {
            LocalDateTime originStart = origin.atStartOfDay();
            LocalDateTime targetEnd = origin.plusDays(horizonDays - 1).atStartOfDay();
            boolean covered = false;
            if (records != null) {
                for (IssuedWeatherRecord r : records) {
                    if (!r.issuedAt().isAfter(originStart)
                        && !r.validStart().isAfter(originStart)
                        && !r.validEnd().isBefore(targetEnd)) {
                        covered = true;
                        break;
                    }
                }
            }
            if (!covered) missing.add(origin.toString());
        }
        if (!missing.isEmpty()) {
            return new WeatherAssessment("not_measured", horizonDays, origins.size(), missing);
        }
        return new WeatherAssessment("measured", horizonDays, origins.size(), List.of());
    }

    public static List<LocalDate> eligibleOrigins(List<LocalDate> sortedUsableDays, Set<LocalDate> usableSet) {
        if (sortedUsableDays.size() <= FINAL_BLOCK_DAYS) {
            return List.of();
        }
        LocalDate finalStart = sortedUsableDays.get(sortedUsableDays.size() - FINAL_BLOCK_DAYS);
        int maxH = HORIZONS[HORIZONS.length - 1];
        List<LocalDate> origins = new ArrayList<>();
        for (int pos = 0; pos < sortedUsableDays.size(); pos++) {
            if (pos < MIN_HISTORY_DAYS) continue;
            if ((pos - MIN_HISTORY_DAYS) % ORIGIN_STRIDE_DAYS != 0) continue;
            LocalDate day = sortedUsableDays.get(pos);
            LocalDate windowEnd = day.plusDays(maxH - 1);
            if (!windowEnd.isBefore(finalStart)) continue;
            boolean complete = true;
            for (int k = 0; k < maxH; k++) {
                if (!usableSet.contains(day.plusDays(k))) {
                    complete = false;
                    break;
                }
            }
            if (complete) origins.add(day);
        }
        return origins;
    }

    public static Summary summarize(List<OriginRow> rows) {
        if (rows == null || rows.isEmpty()) {
            return new Summary(0, "no_origins", null, null, null, null, null, null, 0, null);
        }
        double absSum = 0.0;
        double sqSum = 0.0;
        double biasSum = 0.0;
        double pctSum = 0.0;
        double actualSum = 0.0;
        int covCount = 0;
        int covHits = 0;
        double widthSum = 0.0;
        for (OriginRow r : rows) {
            double err = r.predictedKwh() - r.actualKwh();
            absSum += Math.abs(err);
            sqSum += err * err;
            biasSum += err;
            pctSum += (Math.abs(err) / r.actualKwh()) * 100.0;
            actualSum += r.actualKwh();
            if (r.covered() != null) {
                covCount++;
                if (r.covered()) covHits++;
                widthSum += r.intervalWidthKwh() != null ? r.intervalWidthKwh() : 0.0;
            }
        }
        int n = rows.size();
        return new Summary(
            n,
            "measured",
            absSum / n,
            Math.sqrt(sqSum / n),
            biasSum / n,
            pctSum / n,
            actualSum / n,
            covCount > 0 ? ((double) covHits / covCount) : null,
            covCount,
            covCount > 0 ? (widthSum / covCount) : null
        );
    }
}
