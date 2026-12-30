package com.wattwise.optimize;

import com.wattwise.data.Tariff;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;

/**
 * Bounded load-shifting optimizer and contiguous task scheduler mirroring optimize.py and scheduler.py.
 * Conserves shifted energy, enforces receiving-slot capacity limits, and avoids double-counting
 * peak reductions with shifting.
 */
public final class LoadShiftOptimizer {
    public record ShiftResult(
            double[] baselineKwh,
            double[] optimizedKwh,
            double baselineCostUsd,
            double optimizedCostUsd,
            double savingsUsd,
            double shiftedKwh,
            double energyDeltaKwh) {}

    public record TaskScheduleResult(
            int startSlot,
            int endSlotExclusive,
            LocalDateTime startTime,
            LocalDateTime endTime,
            double totalCostUsd,
            double earliestStartCostUsd,
            double savingsVsEarliestUsd) {}

    private LoadShiftOptimizer() {}

    /**
     * Exact greedy marginal-cost LP solution for shifting up to {@code maxShiftKwh} from higher-priced
     * slots into lower-priced slots subject to per-slot {@code slotCapacityKwh}.
     */
    public static ShiftResult optimizeShift(
            double[] baselineKwh,
            double[] pricesPerKwh,
            double maxShiftKwh,
            double slotCapacityKwh) {
        if (baselineKwh.length != pricesPerKwh.length) {
            throw new IllegalArgumentException("baselineKwh and pricesPerKwh must have equal length");
        }
        Tariff.requireNonNegativeFinite("max_shift_kwh", maxShiftKwh);
        Tariff.requireNonNegativeFinite("slot_capacity_kwh", slotCapacityKwh);

        int n = baselineKwh.length;
        double[] opt = Arrays.copyOf(baselineKwh, n);
        double[] added = new double[n];
        double baseCost = 0.0;
        for (int i = 0; i < n; i++) {
            Tariff.requireNonNegativeFinite("baseline_kwh", baselineKwh[i]);
            if (!Double.isFinite(pricesPerKwh[i])) {
                throw new IllegalArgumentException("pricesPerKwh must be finite");
            }
            baseCost += baselineKwh[i] * pricesPerKwh[i];
        }

        List<Integer> donors = new ArrayList<>(n);
        List<Integer> receivers = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            donors.add(i);
            receivers.add(i);
        }
        donors.sort(Comparator.comparingDouble((Integer i) -> pricesPerKwh[i]).reversed());
        receivers.sort(Comparator.comparingDouble(i -> pricesPerKwh[i]));

        double remainingBudget = maxShiftKwh;
        double shifted = 0.0;
        int dIdx = 0;
        int rIdx = 0;

        while (dIdx < n && rIdx < n && remainingBudget > 1e-12) {
            int d = donors.get(dIdx);
            int r = receivers.get(rIdx);
            if (pricesPerKwh[d] <= pricesPerKwh[r] + 1e-12) {
                break;
            }
            double availableToSend = Math.max(0.0, opt[d]);
            double availableToReceive = Math.max(0.0, slotCapacityKwh - opt[r]);
            if (availableToSend <= 1e-12) {
                dIdx++;
                continue;
            }
            if (availableToReceive <= 1e-12) {
                rIdx++;
                continue;
            }
            double move = Math.min(remainingBudget, Math.min(availableToSend, availableToReceive));
            opt[d] -= move;
            opt[r] += move;
            added[r] += move;
            remainingBudget -= move;
            shifted += move;
        }

        double optCost = 0.0;
        double baseSum = 0.0;
        double optSum = 0.0;
        for (int i = 0; i < n; i++) {
            optCost += opt[i] * pricesPerKwh[i];
            baseSum += baselineKwh[i];
            optSum += opt[i];
        }
        return new ShiftResult(
                Arrays.copyOf(baselineKwh, n),
                opt,
                baseCost,
                optCost,
                baseCost - optCost,
                shifted,
                optSum - baseSum);
    }

    /**
     * Find the cheapest contiguous cycle of length {@code durationSlots} within
     * {@code [earliestSlot, deadlineSlotExclusive)}.
     */
    public static TaskScheduleResult scheduleContiguousTask(
            List<LocalDateTime> timestamps,
            Tariff tariff,
            double slotHours,
            double powerKw,
            int durationSlots,
            int earliestSlot,
            int deadlineSlotExclusive) {
        Tariff.requireNonNegativeFinite("power_kw", powerKw);
        Tariff.requireNonNegativeFinite("slot_hours", slotHours);
        if (durationSlots <= 0) {
            throw new IllegalArgumentException("durationSlots must be positive");
        }
        if (earliestSlot < 0 || deadlineSlotExclusive > timestamps.size()
                || earliestSlot + durationSlots > deadlineSlotExclusive) {
            throw new IllegalArgumentException("Task cycle does not fit inside [earliest, deadline)");
        }

        double slotKwh = powerKw * slotHours;
        double[] slotCost = new double[timestamps.size()];
        for (int i = earliestSlot; i < deadlineSlotExclusive; i++) {
            slotCost[i] = tariff.marginalPrice(timestamps.get(i)) * slotKwh;
        }

        double windowCost = 0.0;
        for (int i = earliestSlot; i < earliestSlot + durationSlots; i++) {
            windowCost += slotCost[i];
        }
        double earliestCost = windowCost;
        double bestCost = windowCost;
        int bestStart = earliestSlot;

        for (int start = earliestSlot + 1; start + durationSlots <= deadlineSlotExclusive; start++) {
            windowCost += slotCost[start + durationSlots - 1] - slotCost[start - 1];
            if (windowCost < bestCost - 1e-12) {
                bestCost = windowCost;
                bestStart = start;
            }
        }
        int bestEnd = bestStart + durationSlots;
        LocalDateTime endTime = bestEnd < timestamps.size()
                ? timestamps.get(bestEnd)
                : timestamps.get(timestamps.size() - 1).plusMinutes(Math.round(slotHours * 60.0));
        return new TaskScheduleResult(
                bestStart, bestEnd, timestamps.get(bestStart), endTime,
                bestCost, earliestCost, earliestCost - bestCost);
    }
}
