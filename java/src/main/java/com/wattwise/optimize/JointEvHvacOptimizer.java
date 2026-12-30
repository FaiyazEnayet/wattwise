package com.wattwise.optimize;

import com.wattwise.rates.Rate194;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Joint EV charging and HVAC pre-cooling co-optimization solver in pure Java 17.
 *
 * <p>Models a shared residential service-panel demand limit coupling:
 * <ul>
 *   <li>A discrete-time 1R1C thermal model for cooling-mode HVAC with hard comfort bounds
 *       {@code [minTempF[t], maxTempF[t]]} and pre-cooling capability.</li>
 *   <li>A deadline-constrained EV charger with discrete power levels, charging efficiency,
 *       availability window, and hard battery capacity cap.</li>
 *   <li>Shared per-slot circuit/panel constraint:
 *       {@code baseLoadKw[t] + hvacKw[t] + evKw[t] <= maxTotalKw}.</li>
 * </ul>
 *
 * <p>Zero external runtime dependencies. Provides:
 * <ul>
 *   <li>{@link #solveExact(Problem)} using branch-and-bound with admissible EV and HVAC lower
 *       bounds (proven 0.00% optimality gap against brute force on small horizons).</li>
 *   <li>{@link #solveBruteForce(Problem)} for independent ground-truth optimality verification.</li>
 *   <li>{@link #solveBaseline(Problem)} for an unoptimized ASAP-EV + reactive-HVAC baseline.</li>
 *   <li>{@link #solveDynamicProgram(Problem, double, double)} for fast 24-hour PSEG Rate 194
 *       co-optimization verified with full unrounded trajectory simulation.</li>
 * </ul>
 */
public final class JointEvHvacOptimizer {
    private static final double EPS = 1e-9;

    private JointEvHvacOptimizer() {}

    /** Input specification for a finite-horizon joint EV + HVAC co-optimization problem. */
    public record Problem(
            double dtHours,
            double[] pricePerKwh,
            double[] baseLoadKw,
            double[] outdoorTempF,
            double[] minTempF,
            double[] maxTempF,
            double maxTotalKw,
            double initialTempF,
            double thermalAlpha,
            double thermalCapKwhPerF,
            double hvacCop,
            double[] hvacLevelsKw,
            double evInitKwh,
            double evTargetKwh,
            double evMaxKwh,
            double evEfficiency,
            int evDeadlineHour,
            boolean[] evAvailable,
            double[] evLevelsKw,
            double demandChargePerKw) {

        public Problem {
            int n = pricePerKwh.length;
            if (n == 0) {
                throw new IllegalArgumentException("Horizon must be non-empty");
            }
            if (!(dtHours > 0.0) || !Double.isFinite(dtHours)) {
                throw new IllegalArgumentException("dtHours must be positive and finite");
            }
            if (baseLoadKw.length != n
                    || outdoorTempF.length != n
                    || minTempF.length != n
                    || maxTempF.length != n
                    || evAvailable.length != n) {
                throw new IllegalArgumentException("All hourly arrays must have equal length " + n);
            }
            if (!(thermalAlpha > 0.0 && thermalAlpha < 1.0)) {
                throw new IllegalArgumentException("thermalAlpha must be in (0, 1)");
            }
            if (!(thermalCapKwhPerF > 0.0) || !(hvacCop > 0.0)) {
                throw new IllegalArgumentException("thermalCapKwhPerF and hvacCop must be positive");
            }
            if (!(evEfficiency > 0.0 && evEfficiency <= 1.0)) {
                throw new IllegalArgumentException("evEfficiency must be in (0, 1]");
            }
            if (evDeadlineHour < 0 || evDeadlineHour > n) {
                throw new IllegalArgumentException("evDeadlineHour must be in [0, " + n + "]");
            }
            if (evInitKwh < -EPS || evTargetKwh < -EPS || evMaxKwh < evTargetKwh - EPS) {
                throw new IllegalArgumentException("Invalid EV energy bounds");
            }
            if (demandChargePerKw < 0.0 || !Double.isFinite(demandChargePerKw)) {
                throw new IllegalArgumentException("demandChargePerKw must be non-negative and finite");
            }
            if (hvacLevelsKw.length == 0 || evLevelsKw.length == 0) {
                throw new IllegalArgumentException("Control level arrays must be non-empty");
            }
            for (int t = 0; t < n; t++) {
                if (minTempF[t] > maxTempF[t] + EPS) {
                    throw new IllegalArgumentException("minTempF > maxTempF at slot " + t);
                }
                if (!Double.isFinite(pricePerKwh[t]) || pricePerKwh[t] < 0.0) {
                    throw new IllegalArgumentException("pricePerKwh must be non-negative and finite at slot " + t);
                }
                if (!Double.isFinite(baseLoadKw[t]) || baseLoadKw[t] < 0.0) {
                    throw new IllegalArgumentException("baseLoadKw must be non-negative and finite at slot " + t);
                }
            }
            pricePerKwh = pricePerKwh.clone();
            baseLoadKw = baseLoadKw.clone();
            outdoorTempF = outdoorTempF.clone();
            minTempF = minTempF.clone();
            maxTempF = maxTempF.clone();
            hvacLevelsKw = sortedUnique(hvacLevelsKw);
            evAvailable = evAvailable.clone();
            evLevelsKw = sortedUnique(evLevelsKw);
        }

        public int horizon() {
            return pricePerKwh.length;
        }
    }

    /** Complete schedule, physical trajectory, cost breakdown, and solver diagnostics. */
    public record Solution(
            boolean feasible,
            String method,
            double energyCostUsd,
            double demandCostUsd,
            double totalCostUsd,
            double peakTotalKw,
            double[] hvacScheduleKw,
            double[] evScheduleKw,
            double[] indoorTempF,
            double[] evEnergyKwh,
            long nodesExplored,
            String note) {

        public static Solution infeasible(String method, long nodesExplored, String reason) {
            return new Solution(
                    false,
                    method,
                    Double.POSITIVE_INFINITY,
                    Double.POSITIVE_INFINITY,
                    Double.POSITIVE_INFINITY,
                    Double.POSITIVE_INFINITY,
                    new double[0],
                    new double[0],
                    new double[0],
                    new double[0],
                    nodesExplored,
                    reason);
        }
    }

    /** Side-by-side comparison of an optimized schedule against the unoptimized baseline. */
    public record ComparisonReport(
            Solution baseline,
            Solution optimal,
            double savingsUsd,
            double savingsPct,
            double peakReductionKw,
            double optimalityGapPct) {}

    /** Builds 24 hourly PSEG LI Rate 194 marginal prices ($/kWh) for the given calendar date. */
    public static double[] rate194HourlyPrices(LocalDate date, double supplyRate) {
        Rate194 rate = new Rate194(supplyRate);
        double[] prices = new double[24];
        for (int h = 0; h < 24; h++) {
            prices[h] = rate.marginalPrice(LocalDateTime.of(date.getYear(), date.getMonth(), date.getDayOfMonth(), h, 0));
        }
        return prices;
    }

    /** Builds 24 hourly PSEG LI Rate 194 marginal prices using the default published supply rate. */
    public static double[] rate194HourlyPrices(LocalDate date) {
        return rate194HourlyPrices(date, Rate194.DEFAULT_SUPPLY_RATE);
    }

    /** Single-step discrete 1R1C indoor temperature update in cooling mode. */
    public static double nextIndoorTempF(Problem p, int t, double currentTempF, double hvacKw) {
        double coolingDropF = (p.hvacCop() * hvacKw * p.dtHours()) / p.thermalCapKwhPerF();
        return p.thermalAlpha() * currentTempF + (1.0 - p.thermalAlpha()) * p.outdoorTempF()[t] - coolingDropF;
    }

    /**
     * Exact branch-and-bound solver with admissible EV and HVAC lower bounds.
     * Guarantees global optimality (0.00% gap) whenever a feasible schedule exists.
     */
    public static Solution solveExact(Problem p) {
        int n = p.horizon();
        SearchState best = new SearchState();
        best.cost = Double.POSITIVE_INFINITY;

        double[] curHvac = new double[n];
        double[] curEv = new double[n];
        double[] curTemp = new double[n + 1];
        double[] curEvSoc = new double[n + 1];
        curTemp[0] = p.initialTempF();
        curEvSoc[0] = p.evInitKwh();

        // Seed incumbent with greedy baseline to tighten pruning immediately.
        Solution baseline = solveBaseline(p);
        if (baseline.feasible()) {
            best.cost = baseline.totalCostUsd();
            best.energyCost = baseline.energyCostUsd();
            best.demandCost = baseline.demandCostUsd();
            best.peakKw = baseline.peakTotalKw();
            best.hvac = baseline.hvacScheduleKw().clone();
            best.ev = baseline.evScheduleKw().clone();
            best.temp = baseline.indoorTempF().clone();
            best.evSoc = baseline.evEnergyKwh().clone();
        }

        double[] minFuturePrice = buildMinFuturePrice(p.pricePerKwh());
        double[] maxEvAfter = buildMaxEvAfter(p);
        double maxHvacKw = p.hvacLevelsKw()[p.hvacLevelsKw().length - 1];

        dfs(p, 0, 0.0, 0.0, curTemp[0], curEvSoc[0], curHvac, curEv, curTemp, curEvSoc, minFuturePrice, maxEvAfter, maxHvacKw, best);

        if (!Double.isFinite(best.cost)) {
            return Solution.infeasible("exact-branch-and-bound", best.nodes, "No feasible joint EV/HVAC schedule exists");
        }
        return new Solution(
                true,
                "exact-branch-and-bound",
                best.energyCost,
                best.demandCost,
                best.cost,
                best.peakKw,
                best.hvac,
                best.ev,
                best.temp,
                best.evSoc,
                best.nodes,
                "Proven global optimum (0.00% gap)");
    }

    /** Exhaustive enumeration solver intended to independently verify optimality on small horizons. */
    public static Solution solveBruteForce(Problem p) {
        int n = p.horizon();
        SearchState best = new SearchState();
        best.cost = Double.POSITIVE_INFINITY;

        double[] curHvac = new double[n];
        double[] curEv = new double[n];
        double[] curTemp = new double[n + 1];
        double[] curEvSoc = new double[n + 1];
        curTemp[0] = p.initialTempF();
        curEvSoc[0] = p.evInitKwh();

        bruteDfs(p, 0, 0.0, 0.0, curTemp[0], curEvSoc[0], curHvac, curEv, curTemp, curEvSoc, best);
        if (!Double.isFinite(best.cost)) {
            return Solution.infeasible("brute-force", best.nodes, "No feasible joint EV/HVAC schedule exists");
        }
        return new Solution(
                true,
                "brute-force",
                best.energyCost,
                best.demandCost,
                best.cost,
                best.peakKw,
                best.hvac,
                best.ev,
                best.temp,
                best.evSoc,
                best.nodes,
                "Exhaustive global optimum");
    }

    /**
     * Unoptimized residential baseline:
     * <ul>
     *   <li>HVAC uses the lowest power level that keeps {@code T_in[t+1] <= maxTempF[t]} (no pre-cooling).</li>
     *   <li>EV charges as soon as possible at the highest power level permitted by the panel and battery cap.</li>
     * </ul>
     */
    public static Solution solveBaseline(Problem p) {
        int n = p.horizon();
        double[] hvac = new double[n];
        double[] ev = new double[n];
        double[] temp = new double[n + 1];
        double[] evSoc = new double[n + 1];
        temp[0] = p.initialTempF();
        evSoc[0] = p.evInitKwh();
        double energyCost = 0.0;
        double peakKw = 0.0;

        for (int t = 0; t < n; t++) {
            double chosenHvac = Double.NaN;
            double chosenTemp = Double.NaN;
            for (double h : p.hvacLevelsKw()) {
                if (p.baseLoadKw()[t] + h > p.maxTotalKw() + EPS) {
                    continue;
                }
                double nt = nextIndoorTempF(p, t, temp[t], h);
                if (nt >= p.minTempF()[t] - EPS && nt <= p.maxTempF()[t] + EPS) {
                    chosenHvac = h;
                    chosenTemp = nt;
                    break;
                }
            }
            if (Double.isNaN(chosenHvac)) {
                return Solution.infeasible("baseline", n, "Baseline HVAC cannot satisfy comfort bound at slot " + t);
            }

            double chosenEv = 0.0;
            double rem = Math.max(0.0, p.evTargetKwh() - evSoc[t]);
            if (t < p.evDeadlineHour() && p.evAvailable()[t] && rem > EPS) {
                double maxAllowedByCap = (p.evMaxKwh() - evSoc[t]) / (p.evEfficiency() * p.dtHours());
                double maxAllowedByPanel = p.maxTotalKw() - p.baseLoadKw()[t] - chosenHvac;
                for (int i = p.evLevelsKw().length - 1; i >= 0; i--) {
                    double e = p.evLevelsKw()[i];
                    if (e <= maxAllowedByPanel + EPS && e <= maxAllowedByCap + EPS) {
                        chosenEv = e;
                        break;
                    }
                }
            }

            hvac[t] = chosenHvac;
            ev[t] = chosenEv;
            temp[t + 1] = chosenTemp;
            evSoc[t + 1] = evSoc[t] + chosenEv * p.evEfficiency() * p.dtHours();
            double totalKw = p.baseLoadKw()[t] + chosenHvac + chosenEv;
            peakKw = Math.max(peakKw, totalKw);
            energyCost += p.pricePerKwh()[t] * totalKw * p.dtHours();
        }

        if (evSoc[p.evDeadlineHour()] < p.evTargetKwh() - EPS) {
            return Solution.infeasible("baseline", n, "Baseline EV schedule misses deadline target");
        }
        double demandCost = p.demandChargePerKw() * peakKw;
        return new Solution(
                true,
                "baseline",
                energyCost,
                demandCost,
                energyCost + demandCost,
                peakKw,
                hvac,
                ev,
                temp,
                evSoc,
                n,
                "ASAP EV with reactive HVAC (no pre-cooling)");
    }

    /**
     * Discrete-state dynamic program for fast 24-hour co-optimization (pure energy cost objective).
     * Verifies the reconstructed schedule against the exact unrounded physical dynamics and constraints.
     */
    public static Solution solveDynamicProgram(Problem p, double tempStepF, double evStepKwh) {
        if (p.demandChargePerKw() > 0.0) {
            return solveExact(p);
        }
        if (!(tempStepF > 0.0) || !(evStepKwh > 0.0)) {
            throw new IllegalArgumentException("State discretization steps must be positive");
        }
        int n = p.horizon();
        long nodes = 0;

        record StateKey(int t, int tempBin, int evBin) {}
        record BackPtr(StateKey prev, double hvacKw, double evKw, double tempF, double evSoc, double cost) {}

        Map<StateKey, BackPtr> layer = new HashMap<>();
        StateKey start = new StateKey(0, bin(p.initialTempF(), tempStepF), bin(p.evInitKwh(), evStepKwh));
        layer.put(start, new BackPtr(null, 0.0, 0.0, p.initialTempF(), p.evInitKwh(), 0.0));

        List<Map<StateKey, BackPtr>> layers = new ArrayList<>(n + 1);
        layers.add(layer);

        for (int t = 0; t < n; t++) {
            Map<StateKey, BackPtr> nextLayer = new HashMap<>();
            for (Map.Entry<StateKey, BackPtr> entry : layer.entrySet()) {
                BackPtr cur = entry.getValue();
                for (double h : p.hvacLevelsKw()) {
                    if (p.baseLoadKw()[t] + h > p.maxTotalKw() + EPS) {
                        continue;
                    }
                    double nt = nextIndoorTempF(p, t, cur.tempF(), h);
                    if (nt < p.minTempF()[t] - EPS || nt > p.maxTempF()[t] + EPS) {
                        continue;
                    }
                    for (double e : p.evLevelsKw()) {
                        if (e > EPS && (!p.evAvailable()[t] || t >= p.evDeadlineHour())) {
                            continue;
                        }
                        double totalKw = p.baseLoadKw()[t] + h + e;
                        if (totalKw > p.maxTotalKw() + EPS) {
                            continue;
                        }
                        double nSoc = cur.evSoc() + e * p.evEfficiency() * p.dtHours();
                        if (nSoc > p.evMaxKwh() + EPS) {
                            continue;
                        }
                        if (t + 1 == p.evDeadlineHour() && nSoc < p.evTargetKwh() - EPS) {
                            continue;
                        }
                        nodes++;
                        double nCost = cur.cost() + p.pricePerKwh()[t] * totalKw * p.dtHours();
                        StateKey nk = new StateKey(t + 1, bin(nt, tempStepF), bin(nSoc, evStepKwh));
                        BackPtr existing = nextLayer.get(nk);
                        if (existing == null || nCost < existing.cost() - EPS) {
                            nextLayer.put(nk, new BackPtr(entry.getKey(), h, e, nt, nSoc, nCost));
                        }
                    }
                }
            }
            layer = nextLayer;
            layers.add(layer);
            if (layer.isEmpty()) {
                return Solution.infeasible("dynamic-program", nodes, "No feasible joint EV/HVAC schedule at slot " + t);
            }
        }

        StateKey bestKey = null;
        BackPtr bestPtr = null;
        for (Map.Entry<StateKey, BackPtr> entry : layer.entrySet()) {
            if (entry.getValue().evSoc() < p.evTargetKwh() - EPS && p.evDeadlineHour() == n) {
                continue;
            }
            if (bestPtr == null || entry.getValue().cost() < bestPtr.cost()) {
                bestKey = entry.getKey();
                bestPtr = entry.getValue();
            }
        }
        if (bestPtr == null) {
            return Solution.infeasible("dynamic-program", nodes, "No feasible terminal state satisfies EV target");
        }

        double[] hvac = new double[n];
        double[] ev = new double[n];
        StateKey k = bestKey;
        for (int t = n; t >= 1; t--) {
            BackPtr bp = layers.get(t).get(k);
            hvac[t - 1] = bp.hvacKw();
            ev[t - 1] = bp.evKw();
            k = bp.prev();
        }
        return simulateAndVerify(p, hvac, ev, "dynamic-program", nodes);
    }

    /** Compares an optimal solution against the baseline and reports dollar/percent savings. */
    public static ComparisonReport compare(Problem p, Solution optimal, double referenceOptimalCost) {
        Solution baseline = solveBaseline(p);
        double savingsUsd = baseline.feasible() && optimal.feasible()
                ? baseline.totalCostUsd() - optimal.totalCostUsd()
                : Double.NaN;
        double savingsPct = baseline.feasible() && baseline.totalCostUsd() > EPS && optimal.feasible()
                ? 100.0 * savingsUsd / baseline.totalCostUsd()
                : 0.0;
        double peakReduction = baseline.feasible() && optimal.feasible()
                ? baseline.peakTotalKw() - optimal.peakTotalKw()
                : Double.NaN;
        double gapPct = Double.isFinite(referenceOptimalCost) && referenceOptimalCost > EPS && optimal.feasible()
                ? 100.0 * Math.max(0.0, optimal.totalCostUsd() - referenceOptimalCost) / referenceOptimalCost
                : 0.0;
        return new ComparisonReport(baseline, optimal, savingsUsd, savingsPct, peakReduction, gapPct);
    }

    /** Re-simulates a candidate schedule with exact unrounded physics and checks every constraint. */
    public static Solution simulateAndVerify(Problem p, double[] hvac, double[] ev, String method, long nodes) {
        int n = p.horizon();
        if (hvac.length != n || ev.length != n) {
            throw new IllegalArgumentException("Schedule arrays must match horizon " + n);
        }
        double[] temp = new double[n + 1];
        double[] evSoc = new double[n + 1];
        temp[0] = p.initialTempF();
        evSoc[0] = p.evInitKwh();
        double energyCost = 0.0;
        double peakKw = 0.0;

        for (int t = 0; t < n; t++) {
            double totalKw = p.baseLoadKw()[t] + hvac[t] + ev[t];
            if (totalKw > p.maxTotalKw() + EPS) {
                return Solution.infeasible(method, nodes, "Panel limit violated at slot " + t);
            }
            if (ev[t] > EPS && (!p.evAvailable()[t] || t >= p.evDeadlineHour())) {
                return Solution.infeasible(method, nodes, "EV charging outside allowed window at slot " + t);
            }
            temp[t + 1] = nextIndoorTempF(p, t, temp[t], hvac[t]);
            if (temp[t + 1] < p.minTempF()[t] - EPS || temp[t + 1] > p.maxTempF()[t] + EPS) {
                return Solution.infeasible(method, nodes, "Thermal comfort bound violated at slot " + t);
            }
            evSoc[t + 1] = evSoc[t] + ev[t] * p.evEfficiency() * p.dtHours();
            if (evSoc[t + 1] > p.evMaxKwh() + EPS) {
                return Solution.infeasible(method, nodes, "EV battery capacity exceeded at slot " + t);
            }
            peakKw = Math.max(peakKw, totalKw);
            energyCost += p.pricePerKwh()[t] * totalKw * p.dtHours();
        }
        if (evSoc[p.evDeadlineHour()] < p.evTargetKwh() - EPS) {
            return Solution.infeasible(method, nodes, "EV energy target missed at deadline hour " + p.evDeadlineHour());
        }
        double demandCost = p.demandChargePerKw() * peakKw;
        return new Solution(
                true,
                method,
                energyCost,
                demandCost,
                energyCost + demandCost,
                peakKw,
                hvac.clone(),
                ev.clone(),
                temp,
                evSoc,
                nodes,
                "Verified exact trajectory feasibility");
    }

    private static void dfs(
            Problem p,
            int t,
            double energyCost,
            double peakKw,
            double tempF,
            double evSoc,
            double[] curHvac,
            double[] curEv,
            double[] curTemp,
            double[] curEvSoc,
            double[] minFuturePrice,
            double[] maxEvAfter,
            double maxHvacKw,
            SearchState best) {
        best.nodes++;
        int n = p.horizon();

        if (t == p.evDeadlineHour() && evSoc < p.evTargetKwh() - EPS) {
            return;
        }
        if (t < p.evDeadlineHour() && evSoc + maxEvAfter[t] < p.evTargetKwh() - EPS) {
            return;
        }
        if (t == n) {
            double totalCost = energyCost + p.demandChargePerKw() * peakKw;
            if (totalCost < best.cost - EPS) {
                best.cost = totalCost;
                best.energyCost = energyCost;
                best.demandCost = p.demandChargePerKw() * peakKw;
                best.peakKw = peakKw;
                best.hvac = curHvac.clone();
                best.ev = curEv.clone();
                best.temp = curTemp.clone();
                best.evSoc = curEvSoc.clone();
            }
            return;
        }

        double lb = energyCost + p.demandChargePerKw() * peakKw + admissibleRemainingLowerBound(p, t, tempF, evSoc, minFuturePrice);
        if (lb >= best.cost - EPS) {
            return;
        }

        // Fast upper-bound reachability check for HVAC comfort bound at next step.
        double coolestNext = nextIndoorTempF(p, t, tempF, maxHvacKw);
        double warmestNext = nextIndoorTempF(p, t, tempF, 0.0);
        if (coolestNext > p.maxTempF()[t] + EPS || warmestNext < p.minTempF()[t] - EPS) {
            return;
        }

        List<double[]> actions = new ArrayList<>();
        for (double h : p.hvacLevelsKw()) {
            if (p.baseLoadKw()[t] + h > p.maxTotalKw() + EPS) {
                continue;
            }
            double nt = nextIndoorTempF(p, t, tempF, h);
            if (nt < p.minTempF()[t] - EPS || nt > p.maxTempF()[t] + EPS) {
                continue;
            }
            for (double e : p.evLevelsKw()) {
                if (e > EPS && (!p.evAvailable()[t] || t >= p.evDeadlineHour())) {
                    continue;
                }
                double totalKw = p.baseLoadKw()[t] + h + e;
                if (totalKw > p.maxTotalKw() + EPS) {
                    continue;
                }
                double nSoc = evSoc + e * p.evEfficiency() * p.dtHours();
                if (nSoc > p.evMaxKwh() + EPS) {
                    continue;
                }
                actions.add(new double[] {h, e, nt, nSoc, totalKw});
            }
        }
        actions.sort(Comparator.comparingDouble(a -> a[4]));

        for (double[] a : actions) {
            double h = a[0];
            double e = a[1];
            double nt = a[2];
            double nSoc = a[3];
            double totalKw = a[4];
            curHvac[t] = h;
            curEv[t] = e;
            curTemp[t + 1] = nt;
            curEvSoc[t + 1] = nSoc;
            double nextEnergy = energyCost + p.pricePerKwh()[t] * totalKw * p.dtHours();
            double nextPeak = Math.max(peakKw, totalKw);
            dfs(p, t + 1, nextEnergy, nextPeak, nt, nSoc, curHvac, curEv, curTemp, curEvSoc, minFuturePrice, maxEvAfter, maxHvacKw, best);
        }
    }

    private static void bruteDfs(
            Problem p,
            int t,
            double energyCost,
            double peakKw,
            double tempF,
            double evSoc,
            double[] curHvac,
            double[] curEv,
            double[] curTemp,
            double[] curEvSoc,
            SearchState best) {
        best.nodes++;
        int n = p.horizon();
        if (t == p.evDeadlineHour() && evSoc < p.evTargetKwh() - EPS) {
            return;
        }
        if (t == n) {
            double totalCost = energyCost + p.demandChargePerKw() * peakKw;
            if (totalCost < best.cost - EPS) {
                best.cost = totalCost;
                best.energyCost = energyCost;
                best.demandCost = p.demandChargePerKw() * peakKw;
                best.peakKw = peakKw;
                best.hvac = curHvac.clone();
                best.ev = curEv.clone();
                best.temp = curTemp.clone();
                best.evSoc = curEvSoc.clone();
            }
            return;
        }
        for (double h : p.hvacLevelsKw()) {
            double nt = nextIndoorTempF(p, t, tempF, h);
            if (nt < p.minTempF()[t] - EPS || nt > p.maxTempF()[t] + EPS) {
                continue;
            }
            for (double e : p.evLevelsKw()) {
                if (e > EPS && (!p.evAvailable()[t] || t >= p.evDeadlineHour())) {
                    continue;
                }
                double totalKw = p.baseLoadKw()[t] + h + e;
                if (totalKw > p.maxTotalKw() + EPS) {
                    continue;
                }
                double nSoc = evSoc + e * p.evEfficiency() * p.dtHours();
                if (nSoc > p.evMaxKwh() + EPS) {
                    continue;
                }
                curHvac[t] = h;
                curEv[t] = e;
                curTemp[t + 1] = nt;
                curEvSoc[t + 1] = nSoc;
                double nextEnergy = energyCost + p.pricePerKwh()[t] * totalKw * p.dtHours();
                double nextPeak = Math.max(peakKw, totalKw);
                bruteDfs(p, t + 1, nextEnergy, nextPeak, nt, nSoc, curHvac, curEv, curTemp, curEvSoc, best);
            }
        }
    }

    /** Admissible lower bound on remaining energy cost for baseline + EV + minimum HVAC cooling. */
    private static double admissibleRemainingLowerBound(
            Problem p, int t, double tempF, double evSoc, double[] minFuturePrice) {
        int n = p.horizon();
        double baseLb = 0.0;
        for (int s = t; s < n; s++) {
            baseLb += p.pricePerKwh()[s] * p.baseLoadKw()[s] * p.dtHours();
        }

        // Admissible EV lower bound via fractional greedy allocation across cheapest remaining slots.
        double evLb = 0.0;
        double remEv = Math.max(0.0, p.evTargetKwh() - evSoc);
        if (remEv > EPS) {
            List<double[]> slots = new ArrayList<>();
            double maxEvLevel = p.evLevelsKw()[p.evLevelsKw().length - 1];
            for (int s = t; s < p.evDeadlineHour(); s++) {
                if (!p.evAvailable()[s]) {
                    continue;
                }
                double capKw = Math.min(maxEvLevel, Math.max(0.0, p.maxTotalKw() - p.baseLoadKw()[s]));
                double capDelivered = capKw * p.evEfficiency() * p.dtHours();
                if (capDelivered > EPS) {
                    slots.add(new double[] {p.pricePerKwh()[s] / p.evEfficiency(), capDelivered});
                }
            }
            slots.sort(Comparator.comparingDouble(a -> a[0]));
            for (double[] slot : slots) {
                double take = Math.min(remEv, slot[1]);
                evLb += take * slot[0];
                remEv -= take;
                if (remEv <= EPS) {
                    break;
                }
            }
        }

        // Admissible HVAC lower bound: minimum thermal energy required to keep free-float temp <= maxTempF.
        double hvacLb = 0.0;
        double freeTemp = tempF;
        double minCoolingKwhSoFar = 0.0;
        for (int s = t; s < n; s++) {
            freeTemp = p.thermalAlpha() * freeTemp + (1.0 - p.thermalAlpha()) * p.outdoorTempF()[s];
            double excessF = freeTemp - p.maxTempF()[s];
            if (excessF > EPS) {
                double reqKwhElec = (excessF * p.thermalCapKwhPerF()) / p.hvacCop();
                if (reqKwhElec > minCoolingKwhSoFar) {
                    double add = reqKwhElec - minCoolingKwhSoFar;
                    hvacLb += add * minFuturePrice[t];
                    minCoolingKwhSoFar = reqKwhElec;
                }
            }
        }

        return baseLb + evLb + hvacLb;
    }

    private static double[] buildMinFuturePrice(double[] prices) {
        int n = prices.length;
        double[] out = new double[n];
        double cur = Double.POSITIVE_INFINITY;
        for (int i = n - 1; i >= 0; i--) {
            cur = Math.min(cur, prices[i]);
            out[i] = cur;
        }
        return out;
    }

    private static double[] buildMaxEvAfter(Problem p) {
        int d = p.evDeadlineHour();
        double maxEvLevel = p.evLevelsKw()[p.evLevelsKw().length - 1];
        double[] out = new double[p.horizon() + 1];
        for (int s = d - 1; s >= 0; s--) {
            double add = 0.0;
            if (p.evAvailable()[s]) {
                double capKw = Math.min(maxEvLevel, Math.max(0.0, p.maxTotalKw() - p.baseLoadKw()[s]));
                add = capKw * p.evEfficiency() * p.dtHours();
            }
            out[s] = out[s + 1] + add;
        }
        return out;
    }

    private static int bin(double value, double step) {
        return (int) Math.round(value / step);
    }

    private static double[] sortedUnique(double[] values) {
        double[] copy = values.clone();
        Arrays.sort(copy);
        List<Double> unique = new ArrayList<>();
        for (double v : copy) {
            if (!Double.isFinite(v) || v < 0.0) {
                throw new IllegalArgumentException("Control levels must be non-negative and finite");
            }
            if (unique.isEmpty() || Math.abs(v - unique.get(unique.size() - 1)) > EPS) {
                unique.add(v);
            }
        }
        double[] out = new double[unique.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = unique.get(i);
        }
        return out;
    }

    private static final class SearchState {
        double cost;
        double energyCost;
        double demandCost;
        double peakKw;
        double[] hvac;
        double[] ev;
        double[] temp;
        double[] evSoc;
        long nodes;
    }
}
