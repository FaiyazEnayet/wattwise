package com.wattwise;

import com.wattwise.optimize.JointEvHvacOptimizer;
import com.wattwise.optimize.JointEvHvacOptimizer.ComparisonReport;
import com.wattwise.optimize.JointEvHvacOptimizer.Problem;
import com.wattwise.optimize.JointEvHvacOptimizer.Solution;
import java.time.LocalDate;
import java.util.Arrays;
import java.util.Random;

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

    /** Independently verifies every physical, comfort, panel, EV, and cost invariant of a feasible solution. */
    private static void verifyPhysicalAndCostInvariants(Problem p, Solution s, String ctx) {
        int n = p.horizon();
        ParityRunner.assertEquals(n, s.hvacScheduleKw().length, ctx + ": hvac schedule length");
        ParityRunner.assertEquals(n, s.evScheduleKw().length, ctx + ": ev schedule length");
        ParityRunner.assertEquals(n + 1, s.indoorTempF().length, ctx + ": indoor temp length");
        ParityRunner.assertEquals(n + 1, s.evEnergyKwh().length, ctx + ": ev energy length");
        ParityRunner.assertApprox(p.initialTempF(), s.indoorTempF()[0], EPS, ctx + ": initial indoor temp");
        ParityRunner.assertApprox(p.evInitKwh(), s.evEnergyKwh()[0], EPS, ctx + ": initial EV energy");

        double recomputedEnergyCost = 0.0;
        double recomputedPeakKw = 0.0;
        double temp = p.initialTempF();
        double ev = p.evInitKwh();
        for (int t = 0; t < n; t++) {
            double hvac = s.hvacScheduleKw()[t];
            double evKw = s.evScheduleKw()[t];
            ParityRunner.assertTrue(hvac >= -EPS, ctx + ": non-negative hvac at slot " + t);
            ParityRunner.assertTrue(evKw >= -EPS, ctx + ": non-negative ev at slot " + t);
            if (!p.evAvailable()[t]) {
                ParityRunner.assertApprox(0.0, evKw, EPS, ctx + ": ev must be 0 when unavailable at slot " + t);
            }
            double totalKw = p.baseLoadKw()[t] + hvac + evKw;
            ParityRunner.assertTrue(totalKw <= p.maxTotalKw() + EPS, ctx + ": panel cap respected at slot " + t);
            recomputedPeakKw = Math.max(recomputedPeakKw, totalKw);
            recomputedEnergyCost += totalKw * p.dtHours() * p.pricePerKwh()[t];

            double nextTemp = p.thermalAlpha() * temp
                    + (1.0 - p.thermalAlpha()) * p.outdoorTempF()[t]
                    - (p.hvacCop() * hvac * p.dtHours()) / p.thermalCapKwhPerF();
            ParityRunner.assertApprox(nextTemp, s.indoorTempF()[t + 1], 1e-8, ctx + ": thermal transition slot " + t);
            ParityRunner.assertTrue(nextTemp >= p.minTempF()[t] - EPS, ctx + ": minTempF slot " + t);
            ParityRunner.assertTrue(nextTemp <= p.maxTempF()[t] + EPS, ctx + ": maxTempF slot " + t);
            temp = nextTemp;

            double nextEv = ev + p.evEfficiency() * evKw * p.dtHours();
            ParityRunner.assertApprox(nextEv, s.evEnergyKwh()[t + 1], 1e-8, ctx + ": EV transition slot " + t);
            ParityRunner.assertTrue(nextEv <= p.evMaxKwh() + EPS, ctx + ": EV battery cap slot " + t);
            ev = nextEv;
        }
        ParityRunner.assertTrue(
                s.evEnergyKwh()[p.evDeadlineHour()] >= p.evTargetKwh() - EPS,
                ctx + ": EV meets target by deadline");
        double recomputedDemandCost = recomputedPeakKw * p.demandChargePerKw();
        ParityRunner.assertApprox(recomputedPeakKw, s.peakTotalKw(), 1e-8, ctx + ": peak kW exact");
        ParityRunner.assertApprox(recomputedEnergyCost, s.energyCostUsd(), 1e-8, ctx + ": energy cost exact");
        ParityRunner.assertApprox(recomputedDemandCost, s.demandCostUsd(), 1e-8, ctx + ": demand cost exact");
        ParityRunner.assertApprox(
                recomputedEnergyCost + recomputedDemandCost, s.totalCostUsd(), 1e-8, ctx + ": total cost exact");
    }

    /** Property-based check: 48 deterministic random instances verify exactness, pruning, and invariants. */
    public static void randomizedPropertyInvariantsMatchBruteForce() {
        Random rng = new Random(20270101L);
        int feasibleCount = 0;
        int infeasibleCount = 0;

        for (int trial = 0; trial < 48; trial++) {
            int n = 3 + rng.nextInt(3); // 3, 4, or 5 slots keeps brute force fast
            double dt = rng.nextBoolean() ? 1.0 : 0.5;
            double[] prices = new double[n];
            double[] base = new double[n];
            double[] outdoor = new double[n];
            double[] minT = new double[n];
            double[] maxT = new double[n];
            boolean[] evAvail = new boolean[n];
            for (int t = 0; t < n; t++) {
                prices[t] = (rng.nextInt(10) == 0) ? 0.0 : (0.10 + 0.45 * rng.nextDouble());
                base[t] = (rng.nextInt(10) == 0) ? 0.0 : (0.5 + 1.8 * rng.nextDouble());
                outdoor[t] = 74.0 + 18.0 * rng.nextDouble();
                minT[t] = 66.0;
                maxT[t] = 74.0 + 4.0 * rng.nextDouble();
                evAvail[t] = rng.nextDouble() > 0.2;
            }
            double maxTotalKw = 7.0 + 5.0 * rng.nextDouble();
            double initialTemp = 70.0 + 3.0 * rng.nextDouble();
            double alpha = 0.45 + 0.40 * rng.nextDouble();
            double cap = 2.0 + 2.0 * rng.nextDouble();
            double cop = 2.5 + 1.5 * rng.nextDouble();
            double[] hvacLevels = {0.0, 1.5, 3.0};
            double evInit = rng.nextBoolean() ? 0.0 : 1.0;
            double evTarget = evInit + (rng.nextInt(5) == 0 ? 0.0 : (1.0 + 3.0 * rng.nextDouble()));
            double evMax = evTarget + 6.0;
            double evEff = rng.nextBoolean() ? 1.0 : 0.9;
            int deadline = 1 + rng.nextInt(n);
            double[] evLevels = {0.0, 2.0, 4.0};
            double demandCharge = rng.nextBoolean() ? 0.0 : (0.5 + 2.0 * rng.nextDouble());

            Problem p = new Problem(
                    dt, prices, base, outdoor, minT, maxT, maxTotalKw,
                    initialTemp, alpha, cap, cop, hvacLevels,
                    evInit, evTarget, evMax, evEff, deadline, evAvail, evLevels, demandCharge);

            Solution exact = JointEvHvacOptimizer.solveExact(p);
            Solution brute = JointEvHvacOptimizer.solveBruteForce(p);
            String ctx = "trial=" + trial;

            ParityRunner.assertEquals(brute.feasible(), exact.feasible(), ctx + ": feasibility parity");
            ParityRunner.assertTrue(exact.nodesExplored() <= brute.nodesExplored(), ctx + ": pruning monotonicity");

            if (exact.feasible()) {
                feasibleCount++;
                ParityRunner.assertApprox(brute.totalCostUsd(), exact.totalCostUsd(), EPS, ctx + ": 0.00% gap");
                verifyPhysicalAndCostInvariants(p, exact, ctx + ": exact");
                verifyPhysicalAndCostInvariants(p, brute, ctx + ": brute");
            } else {
                infeasibleCount++;
            }
        }
        ParityRunner.assertTrue(feasibleCount >= 10, "expected >= 10 feasible trials, got " + feasibleCount);
        ParityRunner.assertTrue(infeasibleCount >= 1, "expected >= 1 infeasible trial, got " + infeasibleCount);
    }

    /** Boundary checks: zero price, zero base load, zero EV target, deadline=0, and peak-demand-only optimization. */
    public static void zeroPriceAndPeakDemandOnlyBoundaries() {
        double[] zeroPrices = {0.0, 0.0, 0.0, 0.0};
        double[] zeroBase = {0.0, 0.0, 0.0, 0.0};
        double[] outdoor = {72.0, 72.0, 72.0, 72.0};
        double[] minT = {68.0, 68.0, 68.0, 68.0};
        double[] maxT = {76.0, 76.0, 76.0, 76.0};
        boolean[] evAvail = {true, true, true, true};

        // Peak-demand-only: 4 kWh EV target over 4h with zero energy price and $3/kW demand charge.
        // Optimal schedule spreads charging evenly (1.0 kW/h -> peak 1.0 kW, cost $3.00) rather than spiking 4.0 kW.
        Problem demandOnly = new Problem(
                1.0, zeroPrices, zeroBase, outdoor, minT, maxT,
                10.0, 72.0, 0.5, 3.0, 3.0, new double[] {0.0, 2.0},
                0.0, 4.0, 10.0, 1.0, 4, evAvail, new double[] {0.0, 1.0, 4.0}, 3.0);
        Solution exact = JointEvHvacOptimizer.solveExact(demandOnly);
        Solution brute = JointEvHvacOptimizer.solveBruteForce(demandOnly);
        ParityRunner.assertTrue(exact.feasible(), "demand-only problem feasible");
        ParityRunner.assertApprox(0.0, exact.energyCostUsd(), EPS, "zero energy cost");
        ParityRunner.assertApprox(1.0, exact.peakTotalKw(), EPS, "minimum peak 1.0 kW");
        ParityRunner.assertApprox(3.0, exact.demandCostUsd(), EPS, "demand cost $3.00");
        ParityRunner.assertApprox(brute.totalCostUsd(), exact.totalCostUsd(), EPS, "matches brute force");
        verifyPhysicalAndCostInvariants(demandOnly, exact, "demandOnly");

        // EV target already satisfied at t=0 with deadline=0 and all EV unavailable.
        boolean[] noneAvail = {false, false, false, false};
        Problem alreadyCharged = new Problem(
                1.0, zeroPrices, zeroBase, outdoor, minT, maxT,
                10.0, 72.0, 0.5, 3.0, 3.0, new double[] {0.0, 2.0},
                5.0, 5.0, 10.0, 0.9, 0, noneAvail, new double[] {0.0, 2.0}, 1.0);
        Solution acExact = JointEvHvacOptimizer.solveExact(alreadyCharged);
        ParityRunner.assertTrue(acExact.feasible(), "already-charged EV feasible at deadline=0");
        ParityRunner.assertApprox(0.0, acExact.totalCostUsd(), EPS, "zero cost when idle");
        verifyPhysicalAndCostInvariants(alreadyCharged, acExact, "alreadyCharged");
    }

    /** Tight panel coupling: simultaneous max EV and max HVAC would exceed panel limit. */
    public static void panelCapCouplingForcesSequentialScheduling() {
        double[] prices = {0.15, 0.15, 0.15, 0.15};
        double[] base = {1.0, 1.0, 1.0, 1.0};
        double[] outdoor = {88.0, 90.0, 88.0, 84.0};
        double[] minT = {68.0, 68.0, 68.0, 68.0};
        double[] maxT = {78.0, 78.0, 78.0, 78.0};
        boolean[] evAvail = {true, true, true, true};

        // Base 1.0 + HVAC 3.0 + EV 4.0 = 8.0 kW > maxTotalKw 5.5 kW, forcing non-simultaneous scheduling.
        Problem coupled = new Problem(
                1.0, prices, base, outdoor, minT, maxT,
                5.5, 72.0, 0.70, 2.5, 3.2, new double[] {0.0, 1.5, 3.0},
                0.0, 4.0, 10.0, 1.0, 4, evAvail, new double[] {0.0, 4.0}, 0.0);
        Solution exact = JointEvHvacOptimizer.solveExact(coupled);
        Solution brute = JointEvHvacOptimizer.solveBruteForce(coupled);
        ParityRunner.assertTrue(exact.feasible(), "coupled problem feasible");
        ParityRunner.assertApprox(brute.totalCostUsd(), exact.totalCostUsd(), EPS, "coupled 0.00% gap");
        verifyPhysicalAndCostInvariants(coupled, exact, "coupled");
    }

    /** Fail-closed validation checks for invalid problem parameters. */
    public static void invalidProblemInputsRejected() {
        double[] p1 = {0.20, 0.25};
        double[] b1 = {1.0, 1.0};
        double[] out = {80.0, 80.0};
        double[] minT = {68.0, 68.0};
        double[] maxT = {75.0, 75.0};
        boolean[] av = {true, true};
        double[] lv = {0.0, 2.0};

        ParityRunner.assertThrows(IllegalArgumentException.class,
                () -> new Problem(0.0, p1, b1, out, minT, maxT, 10.0, 72.0, 0.5, 3.0, 3.0, lv,
                        0.0, 1.0, 5.0, 1.0, 2, av, lv, 0.0),
                "dtHours == 0 rejected");
        ParityRunner.assertThrows(IllegalArgumentException.class,
                () -> new Problem(1.0, p1, b1, out, minT, maxT, 10.0, 72.0, 1.0, 3.0, 3.0, lv,
                        0.0, 1.0, 5.0, 1.0, 2, av, lv, 0.0),
                "thermalAlpha == 1 rejected");
        ParityRunner.assertThrows(IllegalArgumentException.class,
                () -> new Problem(1.0, p1, b1, out, minT, maxT, 10.0, 72.0, 0.5, 3.0, 3.0, lv,
                        0.0, 1.0, 5.0, 0.0, 2, av, lv, 0.0),
                "evEfficiency == 0 rejected");
        ParityRunner.assertThrows(IllegalArgumentException.class,
                () -> new Problem(1.0, p1, b1, out, minT, maxT, 10.0, 72.0, 0.5, 3.0, 3.0, lv,
                        0.0, 1.0, 5.0, 1.0, 3, av, lv, 0.0),
                "evDeadlineHour > horizon rejected");
        ParityRunner.assertThrows(IllegalArgumentException.class,
                () -> new Problem(1.0, new double[] {-0.05, 0.2}, b1, out, minT, maxT, 10.0, 72.0, 0.5, 3.0, 3.0, lv,
                        0.0, 1.0, 5.0, 1.0, 2, av, lv, 0.0),
                "negative price rejected");
        ParityRunner.assertThrows(IllegalArgumentException.class,
                () -> new Problem(1.0, p1, new double[] {-1.0, 1.0}, out, minT, maxT, 10.0, 72.0, 0.5, 3.0, 3.0, lv,
                        0.0, 1.0, 5.0, 1.0, 2, av, lv, 0.0),
                "negative baseLoad rejected");
        ParityRunner.assertThrows(IllegalArgumentException.class,
                () -> new Problem(1.0, p1, b1, out, new double[] {76.0, 68.0}, maxT, 10.0, 72.0, 0.5, 3.0, 3.0, lv,
                        0.0, 1.0, 5.0, 1.0, 2, av, lv, 0.0),
                "minTempF > maxTempF rejected");
        ParityRunner.assertThrows(IllegalArgumentException.class,
                () -> new Problem(1.0, p1, b1, out, minT, maxT, 10.0, 72.0, 0.5, 3.0, 3.0, lv,
                        0.0, 1.0, 5.0, 1.0, 2, av, lv, -0.5),
                "negative demandCharge rejected");
        ParityRunner.assertThrows(IllegalArgumentException.class,
                () -> new Problem(1.0, p1, new double[] {1.0}, out, minT, maxT, 10.0, 72.0, 0.5, 3.0, 3.0, lv,
                        0.0, 1.0, 5.0, 1.0, 2, av, lv, 0.0),
                "mismatched array length rejected");
        ParityRunner.assertThrows(IllegalArgumentException.class,
                () -> new Problem(1.0, p1, b1, out, minT, maxT, 10.0, 72.0, 0.5, 3.0, 3.0, new double[0],
                        0.0, 1.0, 5.0, 1.0, 2, av, lv, 0.0),
                "empty hvacLevels rejected");
    }
}
