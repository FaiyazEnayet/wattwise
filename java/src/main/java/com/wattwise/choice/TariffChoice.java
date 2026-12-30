package com.wattwise.choice;

import com.wattwise.data.Tariff;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.time.ZoneId;
import java.time.ZonedDateTime;
import java.time.temporal.ChronoUnit;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;

/**
 * Tariff choice on a household's meter history with reproduction guard, coverage accounting,
 * minimax regret, leave-one-period-out stability, break-even scales, and seeded bootstrap.
 * Mirrors src/wattwise/tariff_choice.py.
 */
public final class TariffChoice {
    public static final String SCHEMA = "wattwise-tariff-choice/1";
    private static final double[] PRICE_SCALES = {0.8, 0.9, 1.0, 1.1, 1.2};

    public record Interval(LocalDateTime timestamp, double kwh) {}

    public record Bill(LocalDate periodStart, LocalDate periodEnd, Double kwh, Double billUsd) {}

    public record GuardPeriod(
            String periodStart, String periodEnd, double billedUsd,
            double reconstructedUsd, double errorUsd) {}

    public record GuardReport(
            String status, String currentTariff, double toleranceUsd,
            int periodsChecked, Double maxAbsErrorUsd, Double meanSignedErrorUsd,
            List<GuardPeriod> periods) {}

    public record TariffRow(
            String name, boolean isCurrent, double totalUsd, double energyUsd, double fixedUsd,
            double usdPerDay, double savingsVsCurrentUsd, Double savingsVsCurrentPct,
            int periodWins, double meanPeriodRegretUsd, double worstPeriodRegretUsd,
            String worstPeriodStart, String worstPeriodEnd,
            Double breakEvenEnergyPriceScale, Double breakEvenUsageScale,
            Map<String, Double> totalUsdAtPriceScales) {}

    public record BootstrapReport(
            int resamples, long seed, Map<String, Double> winnerFrequency,
            double savingsP5, double savingsP50, double savingsP95) {}

    public record Report(
            String schema, String basis, int scoredPeriods, int excludedPeriods,
            int scoredDays, double scoredKwh, String currentTariff,
            GuardReport guard, List<TariffRow> tariffs,
            String cheapestTotal, String minimaxRegretTariff,
            Integer looWindows, Integer looWinnerUnchanged,
            BootstrapReport bootstrap, String recommendation, String verdict) {}

    private TariffChoice() {}

    public static Report compareTariffs(
            List<Interval> intervals,
            List<Tariff> tariffs,
            int currentIndex,
            List<Bill> bills,
            double toleranceUsd,
            int bootstrapResamples,
            long seed) {
        if (intervals == null || intervals.isEmpty()) {
            throw new IllegalArgumentException("intervals must be non-empty");
        }
        if (tariffs == null || tariffs.size() < 2) {
            throw new IllegalArgumentException("tariff choice needs at least two tariffs");
        }
        if (currentIndex < 0 || currentIndex >= tariffs.size()) {
            throw new IllegalArgumentException("currentIndex out of range: " + currentIndex);
        }
        Tariff.requireNonNegativeFinite("tolerance_usd", toleranceUsd);
        if (bootstrapResamples < 0 || bootstrapResamples > 100_000) {
            throw new IllegalArgumentException("bootstrapResamples must be in 0..100000");
        }
        Set<String> seenNames = new HashSet<>();
        List<String> names = new ArrayList<>();
        for (Tariff t : tariffs) {
            String n = t.name() == null ? "" : t.name().trim();
            if (n.isEmpty()) throw new IllegalArgumentException("every tariff needs a nonempty name");
            if (!seenNames.add(n)) throw new IllegalArgumentException("duplicate tariff name: " + n);
            names.add(n);
        }

        // Infer slot minutes from median positive gap.
        int slotMinutes = inferSlotMinutes(intervals);
        ZoneId zone = ZoneId.of("America/New_York");

        record Window(LocalDate start, LocalDate end, int days, Double billedUsd, List<Interval> rows) {}
        List<Window> windows = new ArrayList<>();
        int excluded = 0;
        String basis;

        if (bills != null && !bills.isEmpty()) {
            List<Bill> sortedBills = new ArrayList<>(bills);
            sortedBills.sort(Comparator.comparing(Bill::periodStart));
            for (Bill bill : sortedBills) {
                List<Interval> inPeriod = new ArrayList<>();
                for (Interval iv : intervals) {
                    LocalDate d = iv.timestamp().toLocalDate();
                    if (!d.isBefore(bill.periodStart()) && d.isBefore(bill.periodEnd())) {
                        inPeriod.add(iv);
                    }
                }
                int expectedSlots = expectedSlots(bill.periodStart(), bill.periodEnd(), slotMinutes, zone);
                if (inPeriod.size() == expectedSlots && expectedSlots > 0) {
                    int days = (int) ChronoUnit.DAYS.between(bill.periodStart(), bill.periodEnd());
                    windows.add(new Window(bill.periodStart(), bill.periodEnd(), days, bill.billUsd(), inPeriod));
                } else {
                    excluded++;
                }
            }
            basis = "fully covered billed periods";
        } else {
            LocalDate first = intervals.stream().map(i -> i.timestamp().toLocalDate()).min(LocalDate::compareTo).orElseThrow();
            LocalDate last = intervals.stream().map(i -> i.timestamp().toLocalDate()).max(LocalDate::compareTo).orElseThrow();
            int days = (int) ChronoUnit.DAYS.between(first, last) + 1;
            windows.add(new Window(first, last, days, null, intervals));
            basis = "observed interval span (no bills supplied)";
        }

        if (windows.isEmpty()) {
            throw new IllegalArgumentException("no billed period is fully covered by the intervals");
        }

        int nWin = windows.size();
        int nTar = tariffs.size();
        double[][] energy = new double[nWin][nTar];
        double[][] fixed = new double[nWin][nTar];
        double[][] cost = new double[nWin][nTar];
        double[] totals = new double[nTar];
        int scoredDays = 0;
        double scoredKwh = 0.0;

        for (int w = 0; w < nWin; w++) {
            Window win = windows.get(w);
            scoredDays += win.days();
            for (Interval iv : win.rows()) {
                scoredKwh += iv.kwh();
                for (int t = 0; t < nTar; t++) {
                    energy[w][t] += iv.kwh() * tariffs.get(t).marginalPrice(iv.timestamp());
                }
            }
            for (int t = 0; t < nTar; t++) {
                fixed[w][t] = Tariff.requireNonNegativeFinite("fixed_charge", tariffs.get(t).fixedCharge(win.days()));
                cost[w][t] = energy[w][t] + fixed[w][t];
                totals[t] += cost[w][t];
            }
        }

        // Reproduction guard on the current tariff.
        List<GuardPeriod> guardPeriods = new ArrayList<>();
        for (int w = 0; w < nWin; w++) {
            Window win = windows.get(w);
            if (win.billedUsd() != null) {
                double recon = cost[w][currentIndex];
                guardPeriods.add(new GuardPeriod(
                        win.start().toString(), win.end().toString(),
                        win.billedUsd(), recon, recon - win.billedUsd()));
            }
        }
        String guardStatus;
        Double maxAbsErr = null;
        Double meanSignedErr = null;
        if (guardPeriods.isEmpty()) {
            guardStatus = "unverified";
        } else {
            maxAbsErr = guardPeriods.stream().mapToDouble(g -> Math.abs(g.errorUsd())).max().orElse(0.0);
            meanSignedErr = guardPeriods.stream().mapToDouble(GuardPeriod::errorUsd).average().orElse(0.0);
            guardStatus = maxAbsErr <= toleranceUsd ? "passed" : "failed";
        }
        GuardReport guard = new GuardReport(
                guardStatus, names.get(currentIndex), toleranceUsd,
                guardPeriods.size(), maxAbsErr, meanSignedErr, guardPeriods);

        // Regret calculations.
        double[] bestEach = new double[nWin];
        double[][] regret = new double[nWin][nTar];
        for (int w = 0; w < nWin; w++) {
            double best = cost[w][0];
            for (int t = 1; t < nTar; t++) best = Math.min(best, cost[w][t]);
            bestEach[w] = best;
            for (int t = 0; t < nTar; t++) regret[w][t] = cost[w][t] - best;
        }

        int winner = argMin(totals);
        double currentTotal = totals[currentIndex];
        double currentEnergySum = sumCol(energy, currentIndex);
        double currentFixedSum = sumCol(fixed, currentIndex);

        List<TariffRow> rows = new ArrayList<>(nTar);
        double[] worstRegrets = new double[nTar];
        for (int t = 0; t < nTar; t++) {
            double eSum = sumCol(energy, t);
            double fSum = sumCol(fixed, t);
            int wins = 0;
            double regSum = 0.0;
            int worstIdx = 0;
            for (int w = 0; w < nWin; w++) {
                if (cost[w][t] == bestEach[w]) wins++;
                regSum += regret[w][t];
                if (regret[w][t] > regret[worstIdx][t]) worstIdx = w;
            }
            worstRegrets[t] = regret[worstIdx][t];
            Map<String, Double> scaled = new LinkedHashMap<>();
            for (double s : PRICE_SCALES) {
                scaled.put(String.format("%.1f", s), s * eSum + fSum);
            }
            Double pct = currentTotal == 0.0 ? null : 100.0 * (currentTotal - totals[t]) / currentTotal;
            Double priceBE = t == currentIndex ? null : priceBreakEven(currentTotal, eSum, fSum);
            Double usageBE = t == currentIndex ? null : usageBreakEven(currentEnergySum, currentFixedSum, eSum, fSum);
            rows.add(new TariffRow(
                    names.get(t), t == currentIndex, totals[t], eSum, fSum,
                    totals[t] / scoredDays, currentTotal - totals[t], pct, wins,
                    regSum / nWin, regret[worstIdx][t],
                    windows.get(worstIdx).start().toString(), windows.get(worstIdx).end().toString(),
                    priceBE, usageBE, scaled));
        }
        int minimax = argMin(worstRegrets);

        // Leave-one-period-out stability.
        Integer looWindows = null;
        Integer looUnchanged = null;
        if (nWin >= 2) {
            looWindows = nWin;
            int stable = 0;
            for (int drop = 0; drop < nWin; drop++) {
                double[] rest = new double[nTar];
                for (int w = 0; w < nWin; w++) {
                    if (w == drop) continue;
                    for (int t = 0; t < nTar; t++) rest[t] += cost[w][t];
                }
                if (argMin(rest) == winner) stable++;
            }
            looUnchanged = stable;
        }

        // Seeded period-block bootstrap.
        BootstrapReport bootstrap = null;
        if (nWin >= 3 && bootstrapResamples > 0) {
            Random rng = new Random(seed);
            int[] winCounts = new int[nTar];
            double[] savings = new double[bootstrapResamples];
            for (int r = 0; r < bootstrapResamples; r++) {
                double[] sampleTotals = new double[nTar];
                for (int k = 0; k < nWin; k++) {
                    int idx = rng.nextInt(nWin);
                    for (int t = 0; t < nTar; t++) sampleTotals[t] += cost[idx][t];
                }
                winCounts[argMin(sampleTotals)]++;
                savings[r] = sampleTotals[currentIndex] - sampleTotals[winner];
            }
            Arrays.sort(savings);
            Map<String, Double> freq = new LinkedHashMap<>();
            for (int t = 0; t < nTar; t++) {
                freq.put(names.get(t), (double) winCounts[t] / bootstrapResamples);
            }
            bootstrap = new BootstrapReport(
                    bootstrapResamples, seed, freq,
                    percentile(savings, 5), percentile(savings, 50), percentile(savings, 95));
        }

        String recommendation;
        String verdict;
        if ("failed".equals(guardStatus)) {
            recommendation = null;
            verdict = "Withheld: the current tariff does not reproduce the household's bills within the declared tolerance.";
        } else if (winner == currentIndex) {
            recommendation = names.get(winner);
            verdict = "Stay on " + names.get(winner) + ": it is the cheapest of the compared tariffs on the scored history"
                    + ("passed".equals(guardStatus) ? " and reproduces the bills within tolerance." : ", though no billed period verified it.");
        } else {
            recommendation = names.get(winner);
            verdict = String.format("Switching to %s would have cost $%.2f less over the scored history%s",
                    names.get(winner), currentTotal - totals[winner],
                    "passed".equals(guardStatus)
                            ? "; the current tariff reproduces the bills within tolerance."
                            : "; no billed period verified the current tariff.");
        }

        return new Report(
                SCHEMA, basis, nWin, excluded, scoredDays, scoredKwh,
                names.get(currentIndex), guard, rows, names.get(winner), names.get(minimax),
                looWindows, looUnchanged, bootstrap, recommendation, verdict);
    }

    private static int inferSlotMinutes(List<Interval> intervals) {
        if (intervals.size() < 2) return 60;
        List<Long> gaps = new ArrayList<>();
        for (int i = 1; i < Math.min(intervals.size(), 200); i++) {
            long m = ChronoUnit.MINUTES.between(intervals.get(i - 1).timestamp(), intervals.get(i).timestamp());
            if (m > 0) gaps.add(m);
        }
        if (gaps.isEmpty()) return 60;
        gaps.sort(Long::compareTo);
        return gaps.get(gaps.size() / 2).intValue();
    }

    private static int expectedSlots(LocalDate start, LocalDate end, int slotMinutes, ZoneId zone) {
        ZonedDateTime a = start.atStartOfDay(zone);
        ZonedDateTime b = end.atStartOfDay(zone);
        long seconds = ChronoUnit.SECONDS.between(a.toInstant(), b.toInstant());
        return (int) (seconds / (slotMinutes * 60L));
    }

    private static int argMin(double[] arr) {
        int idx = 0;
        for (int i = 1; i < arr.length; i++) {
            if (arr[i] < arr[idx]) idx = i;
        }
        return idx;
    }

    private static double sumCol(double[][] mat, int col) {
        double sum = 0.0;
        for (double[] row : mat) sum += row[col];
        return sum;
    }

    private static Double priceBreakEven(double currentTotal, double candidateEnergy, double candidateFixed) {
        if (candidateEnergy == 0.0) return null;
        double scale = (currentTotal - candidateFixed) / candidateEnergy;
        return scale >= 0.0 ? scale : null;
    }

    private static Double usageBreakEven(double curE, double curF, double candE, double candF) {
        double denom = curE - candE;
        if (denom == 0.0) return null;
        double scale = (candF - curF) / denom;
        return scale >= 0.0 ? scale : null;
    }

    private static double percentile(double[] sorted, double p) {
        if (sorted.length == 0) return 0.0;
        double rank = (p / 100.0) * (sorted.length - 1);
        int lo = (int) Math.floor(rank);
        int hi = (int) Math.ceil(rank);
        if (lo == hi) return sorted[lo];
        return sorted[lo] + (rank - lo) * (sorted[hi] - sorted[lo]);
    }
}
