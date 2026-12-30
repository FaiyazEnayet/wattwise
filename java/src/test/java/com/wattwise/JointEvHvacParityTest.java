package com.wattwise;

import com.wattwise.optimize.JointEvHvacOptimizer;
import com.wattwise.optimize.JointEvHvacOptimizer.ComparisonReport;
import com.wattwise.optimize.JointEvHvacOptimizer.Problem;
import com.wattwise.optimize.JointEvHvacOptimizer.Solution;
import java.time.LocalDate;
import java.util.Arrays;

/** Parity and exactness tests for {@link JointEvHvacOptimizer}. */
public final class JointEvHvacParityTest {
    private static final double EPS = 1e-9;

    private JointEvHvacParityTest() {}

    /** Verifies 0.00% optimality gap against exhaustive brute force on a coupled 6-hour horizon. */
    public static void exactMatchesBruteForceZeroGap() {
        double[] prices = {0.18, 0.18, 0.48, 0.48, 0.48, 0.22};
        double[] base = {1.5, 1.5, 2.2, 2.4, 2.0, 1.4};
        double[] outdoor = {84.0, 86.0, 92.0, 94.0, 90.0, 82.0};
        double[] minT = {68.0, 68.0, 68.0, 68.0, 68.0, 68.0};
        double[] maxT = {73.0, 73.0, 73.5, 73.5, 74.0, 74.0};
        boolean[] evAvail = {true, true, true, true, true, true};

        Problem p = new Problem(
                1.0,
                prices,
                base,
                outdoor,
                minT,
                maxT,
                9.5,
                72.0,
                0.78,
                2.5,
                3.2,
                new double[] {0.0, 1.5, 3.0},
                0.0,
                10.8,
                20.0,
                0.90,
                6,
                evAvail,
                new double[] {0.0, 3.0, 6.0},
                0.0);

        Solution exact = JointEvHvacOptimizer.solveExact(p);
        Solution brute = JointEvHvacOptimizer.solveBruteForce(p);

        ParityRunner.assertTrue(exact.feasible(), "exact solver must find feasible schedule");
        ParityRunner.assertTrue(brute.feasible(), "brute force must find feasible schedule");
        ParityRunner.assertApprox(brute.totalCostUsd(), exact.totalCostUsd(), EPS, "0.00% gap vs brute force");
        ParityRunner.assertTrue(exact.nodesExplored() <= brute.nodesExplored(), "branch-and-bound prunes search space");
        ParityRunner.assertTrue(exact.evEnergyKwh()[p.evDeadlineHour()] >= p.evTargetKwh() - EPS, "EV meets deadline");
        for (int t = 0; t < p.horizon(); t++) {
            double total = p.baseLoadKw()[t] + exact.hvacScheduleKw()[t] + exact.evScheduleKw()[t];
            ParityRunner.assertTrue(total <= p.maxTotalKw() + EPS, "panel limit respected at slot " + t);
            ParityRunner.assertTrue(exact.indoorTempF()[t + 1] >= p.minTempF()[t] - EPS, "min temp respected at slot " + t);
            ParityRunner.assertTrue(exact.indoorTempF()[t + 1] <= p.maxTempF()[t] + EPS, "max temp respected at slot " + t);
        }
    }

    /** Verifies exact PSEG Rate 194 summer weekday 24-hour co-optimization beats baseline with pre-cooling. */
    public static void rate194SummerWeekdaySavesVsBaseline() {
        LocalDate summerWeekday = LocalDate.of(2026, 7, 15);
        double[] prices = JointEvHvacOptimizer.rate194HourlyPrices(summerWeekday);

        // Peak window on PSEG LI Rate 194 is 15:00-19:00 (hours 15, 16, 17, 18).
        ParityRunner.assertTrue(prices[15] > prices[12] * 1.8, "Rate 194 summer peak exceeds off-peak");
        ParityRunner.assertApprox(prices[15], prices[18], EPS, "All peak hours share identical Rate 194 rate");

        double[] base = {
            0.7, 0.7, 0.7, 0.7, 0.7, 0.8,
            1.1, 1.4, 1.3, 1.2, 1.2, 1.3,
            1.4, 1.5, 1.6, 2.0, 2.3, 2.4,
            2.1, 1.8, 1.5, 1.2, 0.9, 0.8
        };
        double[] outdoor = {
            72, 71, 70, 70, 70, 72,
            75, 78, 82, 85, 88, 90,
            92, 93, 94, 94, 92, 89,
            86, 82, 79, 77, 75, 73
        };
        double[] minT = new double[24];
        double[] maxT = new double[24];
        boolean[] evAvail = new boolean[24];
        Arrays.fill(minT, 67.0);
        Arrays.fill(maxT, 74.0);
        // EV plugs in at 15:00 (peak start) and must finish 18.0 kWh by midnight (hour 24).
        for (int h = 15; h < 24; h++) {
            evAvail[h] = true;
        }

        Problem p = new Problem(
                1.0,
                prices,
                base,
                outdoor,
                minT,
                maxT,
                9.5,
                72.0,
                0.85,
                4.0,
                3.5,
                new double[] {0.0, 1.5, 3.0, 4.5},
                0.0,
                18.0,
                30.0,
                0.90,
                24,
                evAvail,
                new double[] {0.0, 3.0, 6.0},
                0.0);

        Solution opt = JointEvHvacOptimizer.solveDynamicProgram(p, 0.1, 0.1);
        ComparisonReport report = JointEvHvacOptimizer.compare(p, opt, opt.totalCostUsd());

        ParityRunner.assertTrue(report.baseline().feasible(), "24h baseline feasible: " + report.baseline().note());
        ParityRunner.assertTrue(report.optimal().feasible(), "24h DP optimal feasible: " + report.optimal().note());
        ParityRunner.assertTrue(report.savingsUsd() > 2.50, "Expected meaningful Rate 194 savings > $2.50, got " + report.savingsUsd());
        ParityRunner.assertTrue(report.savingsPct() > 10.0, "Expected > 10% total daily bill reduction, got " + report.savingsPct());

        // Verify optimizer shifts all EV charging out of 15:00-18:59 peak window into cheaper off-peak hours.
        double peakEvKwh = 0.0;
        for (int h = 15; h <= 18; h++) {
            peakEvKwh += opt.evScheduleKw()[h];
        }
        ParityRunner.assertApprox(0.0, peakEvKwh, EPS, "Optimal schedule avoids EV charging during 15:00-18:59 peak");
        ParityRunner.assertTrue(opt.evEnergyKwh()[24] >= 18.0 - EPS, "EV meets 18 kWh target by midnight");

        // Verify pre-cooling occurs before peak (hour 15 indoor temp strictly cooler than baseline).
        ParityRunner.assertTrue(opt.indoorTempF()[15] < report.baseline().indoorTempF()[15], "Pre-cooling lowers temp before peak");
    }

    /** Verifies demand charge coupling keeps exact 0.00% gap against brute force. */
    public static void demandChargeCouplingExactVsBruteForce() {
        double[] prices = {0.20, 0.20, 0.20, 0.20};
        double[] base = {1.0, 1.0, 1.0, 1.0};
        double[] outdoor = {86.0, 88.0, 86.0, 82.0};
        double[] minT = {68.0, 68.0, 68.0, 68.0};
        double[] maxT = {74.0, 74.0, 74.0, 74.0};
        boolean[] evAvail = {true, true, true, true};

        Problem p = new Problem(
                1.0,
                prices,
                base,
                outdoor,
                minT,
                maxT,
                10.0,
                72.0,
                0.75,
                2.5,
                3.0,
                new double[] {0.0, 2.0, 3.0},
                0.0,
                4.0,
                12.0,
                1.0,
                4,
                evAvail,
                new double[] {0.0, 2.0, 4.0},
                1.50);

        Solution exact = JointEvHvacOptimizer.solveExact(p);
        Solution brute = JointEvHvacOptimizer.solveBruteForce(p);

        ParityRunner.assertTrue(exact.feasible(), "exact demand-charge schedule feasible: " + exact.note());
        ParityRunner.assertTrue(brute.feasible(), "brute demand-charge schedule feasible: " + brute.note());
        ParityRunner.assertApprox(brute.totalCostUsd(), exact.totalCostUsd(), EPS, "0.00% gap with demand charge");
        ParityRunner.assertTrue(exact.peakTotalKw() <= brute.peakTotalKw() + EPS, "matches optimal peak");
    }

    /** Verifies infeasible EV deadline or panel constraint is cleanly reported. */
    public static void infeasibleDeadlineDetectedCleanly() {
        double[] prices = {0.20, 0.20, 0.20};
        double[] base = {2.0, 2.0, 2.0};
        double[] outdoor = {72.0, 72.0, 72.0};
        double[] minT = {68.0, 68.0, 68.0};
        double[] maxT = {76.0, 76.0, 76.0};
        boolean[] evAvail = {true, true, false};

        Problem impossible = new Problem(
                1.0,
                prices,
                base,
                outdoor,
                minT,
                maxT,
                5.0,
                72.0,
                0.80,
                3.0,
                3.0,
                new double[] {0.0, 2.0},
                0.0,
                12.0,
                20.0,
                1.0,
                3,
                evAvail,
                new double[] {0.0, 3.0},
                0.0);

        Solution exact = JointEvHvacOptimizer.solveExact(impossible);
        Solution dp = JointEvHvacOptimizer.solveDynamicProgram(impossible, 0.1, 0.1);
        ParityRunner.assertTrue(!exact.feasible(), "exact solver reports infeasibility");
        ParityRunner.assertTrue(!dp.feasible(), "DP solver reports infeasibility");
    }
}
