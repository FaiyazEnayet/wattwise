package com.wattwise;

import com.wattwise.optimize.LoadShiftOptimizer;
import com.wattwise.policy.TariffPolicy;
import com.wattwise.rates.Rate194;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.List;

/** Parity tests for TariffPolicy, LoadShiftOptimizer, and contiguous task scheduling. */
public final class TariffPolicyAndOptimizerTest {
    public static void tariffPolicyFingerprintMatchesPython() {
        TariffPolicy p = TariffPolicy.flatPolicy("flat-test", 0.25, 4, 0.25);
        ParityRunner.assertEquals(
                "a3d050485e4395c747f6bbf404deb55813e8f6bab36bdffbcb8c3df1cf4457c0",
                p.fingerprint(),
                "SHA-256 fingerprint must match Python tariff_engine.flat_policy");
        double[] base = {1.0, 2.0, 1.0, 2.0};
        double[] added = {0.0, 1.0, 0.0, 1.0};
        ParityRunner.assertApprox(0.125, p.incrementalCostUsd(base, added), 1e-12,
                "Incremental cost preserves base load");
    }

    public static void tariffPolicyMismatchRejected() {
        TariffPolicy a = TariffPolicy.flatPolicy("plan-a", 0.20, 4, 0.25);
        TariffPolicy b = TariffPolicy.flatPolicy("plan-a", 0.25, 4, 0.25);
        ParityRunner.assertThrows(TariffPolicy.TariffPolicyMismatchException.class,
                () -> TariffPolicy.assertSamePolicy(a, b),
                "Same policy id with different prices must be rejected");
    }

    public static void loadShiftConservesEnergyAndCapacity() {
        double[] base = {1.0, 1.0, 4.0, 4.0};
        double[] prices = {0.10, 0.15, 0.50, 0.45};
        LoadShiftOptimizer.ShiftResult res = LoadShiftOptimizer.optimizeShift(base, prices, 5.0, 3.0);
        ParityRunner.assertApprox(0.0, res.energyDeltaKwh(), 1e-12, "Shifting must conserve energy");
        ParityRunner.assertApprox(4.0, res.shiftedKwh(), 1e-9, "Should shift until receiver capacity full");
        ParityRunner.assertTrue(res.optimizedKwh()[0] <= 3.0 + 1e-9 && res.optimizedKwh()[1] <= 3.0 + 1e-9,
                "Receiving slots must obey receiving capacity");
        ParityRunner.assertApprox(0.0, res.optimizedKwh()[2], 1e-9, "Highest-price donor drained first");
        ParityRunner.assertTrue(res.savingsUsd() > 0.0, "Shifting from peak to offpeak must save money");
    }

    public static void contiguousTaskSchedulerAndHoliday() {
        Rate194 rate = new Rate194();
        List<LocalDateTime> weekday = new ArrayList<>();
        LocalDateTime start = LocalDateTime.of(2026, 7, 15, 15, 0);
        for (int i = 0; i < 24; i++) {
            weekday.add(start.plusMinutes(15L * i));
        }
        LoadShiftOptimizer.TaskScheduleResult res = LoadShiftOptimizer.scheduleContiguousTask(
                weekday, rate, 0.25, 2.0, 4, 0, weekday.size());
        ParityRunner.assertTrue(res.savingsVsEarliestUsd() > 0.0, "Should move 1h cycle out of 3-7pm peak");
        ParityRunner.assertTrue(res.startSlot() >= 16, "Off-peak starts at 19:00 (slot 16)");

        // On Independence Day observed (2026-07-03), no artificial peak saving exists.
        List<LocalDateTime> holiday = new ArrayList<>();
        LocalDateTime hStart = LocalDateTime.of(2026, 7, 3, 15, 0);
        for (int i = 0; i < 24; i++) holiday.add(hStart.plusMinutes(15L * i));
        LoadShiftOptimizer.TaskScheduleResult hRes = LoadShiftOptimizer.scheduleContiguousTask(
                holiday, rate, 0.25, 2.0, 4, 0, holiday.size());
        ParityRunner.assertApprox(0.0, hRes.savingsVsEarliestUsd(), 1e-12,
                "Holiday tasks must not claim artificial peak savings");
    }
}
