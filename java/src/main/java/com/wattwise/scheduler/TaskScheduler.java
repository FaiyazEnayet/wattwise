package com.wattwise.scheduler;

import com.wattwise.policy.TariffPolicy;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;

/**
 * Feasibility-certified task scheduling contract and exact branch-and-bound solver.
 *
 * Full Java 17 port of src/wattwise/scheduler.py with zero external runtime
 * dependencies. Enforces contiguity (unless interruptible), release/deadline
 * windows, per-slot weekday eligibility, opt-out fixation, combined and
 * per-circuit caps (at declared upper draw when robust), exact certificate
 * verification, bound-only aggregate estimation, price-sensitivity scenarios,
 * and display-ready payloads.
 */
public final class TaskScheduler {
    public static final Set<String> POWER_SOURCES = Set.of("measured", "declared");
    private static final double EPS = 1e-9;

    private TaskScheduler() {}

    public static class InfeasibleScheduleException extends IllegalStateException {
        public InfeasibleScheduleException(String message) {
            super(message);
        }
    }

    public record TaskSpec(
            String name,
            double powerKw,
            String powerSource,
            int durationSlots,
            int releaseSlot,
            int deadlineSlot,
            boolean interruptible,
            Set<Integer> eligibleWeekdays,
            String circuit,
            boolean optOut,
            Integer baselineStartSlot,
            double inconvenienceCostUsd,
            double powerUncertaintyKw
    ) {
        public TaskSpec {
            if (name == null || name.isEmpty()) {
                throw new IllegalArgumentException("task name must be non-empty");
            }
            if (!Double.isFinite(powerKw) || powerKw <= 0.0) {
                throw new IllegalArgumentException(name + ": power_kw must be positive");
            }
            if (powerSource == null || !POWER_SOURCES.contains(powerSource)) {
                throw new IllegalArgumentException(name + ": power_source must be one of " + POWER_SOURCES);
            }
            if (durationSlots < 1) {
                throw new IllegalArgumentException(name + ": duration_slots must be at least 1");
            }
            if (releaseSlot < 0 || deadlineSlot <= releaseSlot) {
                throw new IllegalArgumentException(name + ": deadline must follow release");
            }
            if (eligibleWeekdays != null) {
                Set<Integer> days = new TreeSet<>(eligibleWeekdays);
                if (days.isEmpty()) {
                    throw new IllegalArgumentException(name + ": eligible_weekdays must be within 0..6");
                }
                for (Integer d : days) {
                    if (d == null || d < 0 || d > 6) {
                        throw new IllegalArgumentException(name + ": eligible_weekdays must be within 0..6");
                    }
                }
                eligibleWeekdays = Collections.unmodifiableSet(days);
            }
            if (baselineStartSlot != null && baselineStartSlot < 0) {
                throw new IllegalArgumentException(name + ": baseline_start_slot is negative");
            }
            if (inconvenienceCostUsd < 0.0) {
                throw new IllegalArgumentException(name + ": inconvenience cost is negative");
            }
            if (powerUncertaintyKw < 0.0 || powerUncertaintyKw > powerKw) {
                throw new IllegalArgumentException(name + ": power uncertainty must lie within the power");
            }
        }

        public double energyKwhPerSlotHour() {
            return powerKw * durationSlots;
        }
    }

    public record HouseholdLimits(Double maxSimultaneousLoadKw, Map<String, Double> circuitCapsKw) {
        public HouseholdLimits {
            if (maxSimultaneousLoadKw != null
                    && (!Double.isFinite(maxSimultaneousLoadKw) || maxSimultaneousLoadKw <= 0.0)) {
                throw new IllegalArgumentException("max_simultaneous_load_kw must be positive");
            }
            Map<String, Double> caps = circuitCapsKw == null
                    ? Collections.emptyMap()
                    : new LinkedHashMap<>(circuitCapsKw);
            for (Map.Entry<String, Double> e : caps.entrySet()) {
                Double cap = e.getValue();
                if (cap == null || !Double.isFinite(cap) || cap <= 0.0) {
                    throw new IllegalArgumentException("circuit cap for " + e.getKey() + " must be positive");
                }
            }
            circuitCapsKw = Collections.unmodifiableMap(caps);
        }

        public static HouseholdLimits none() {
            return new HouseholdLimits(null, Collections.emptyMap());
        }
    }

    public record SchedulingProblem(
            List<TaskSpec> tasks,
            TariffPolicy tariff,
            double[] baseLoadKw,
            HouseholdLimits limits,
            int weekday,
            int[] slotWeekdays,
            boolean robustToPowerUncertainty
    ) {
        public SchedulingProblem {
            if (tasks == null || tariff == null || baseLoadKw == null) {
                throw new IllegalArgumentException("tasks, tariff, and baseLoadKw must be non-null");
            }
            Set<String> seen = new HashSet<>();
            for (TaskSpec t : tasks) {
                if (!seen.add(t.name())) {
                    throw new IllegalArgumentException("task names must be unique");
                }
                if (t.deadlineSlot() > tariff.slots()) {
                    throw new IllegalArgumentException(t.name() + ": deadline is beyond the horizon");
                }
            }
            tasks = List.copyOf(tasks);
            if (baseLoadKw.length != tariff.slots()) {
                throw new IllegalArgumentException("base_load_kw must match the tariff slot grid");
            }
            baseLoadKw = baseLoadKw.clone();
            for (double v : baseLoadKw) {
                if (!Double.isFinite(v) || v < 0.0) {
                    throw new IllegalArgumentException("base_load_kw must be finite and nonnegative");
                }
            }
            if (limits == null) {
                limits = HouseholdLimits.none();
            }
            if (weekday < 0 || weekday > 6) {
                throw new IllegalArgumentException("weekday must be within 0..6");
            }
            if (slotWeekdays != null) {
                if (slotWeekdays.length != tariff.slots()) {
                    throw new IllegalArgumentException("slot_weekdays must match the tariff slot grid");
                }
                slotWeekdays = slotWeekdays.clone();
                for (int d : slotWeekdays) {
                    if (d < 0 || d > 6) {
                        throw new IllegalArgumentException("slot_weekdays must be within 0..6");
                    }
                }
            }
        }

        public int horizonSlots() {
            return tariff.slots();
        }

        public int weekdayAt(int slot) {
            return slotWeekdays != null ? slotWeekdays[slot] : weekday;
        }

        public double capPowerKw(TaskSpec task) {
            return robustToPowerUncertainty ? task.powerKw() + task.powerUncertaintyKw() : task.powerKw();
        }
    }

    public record BaselineCapture(
            Map<String, List<Integer>> placements,
            boolean legal,
            List<String> violations,
            double incrementalCostUsd,
            String tariffPolicyId,
            String tariffFingerprint
    ) {}

    public record ScheduleResult(
            Map<String, List<Integer>> placements,
            Map<String, Integer> startSlots,
            double objectiveUsd,
            double incrementalCostUsd,
            double baseCostUsd,
            double totalCostUsd,
            Double baselineCostUsd,
            Double calculatedSavingsUsd,
            double declaredInconvenienceUsd,
            List<String> optedOutTasks,
            double[] baseLoadKw,
            String tariffPolicyId,
            String tariffFingerprint,
            double solveTimeS,
            double powerUncertaintyFraction,
            String optimality,
            String savingsStatus
    ) {}

    public record BoundOnlyEstimate(
            double incrementalCostLowerBoundUsd,
            Double calculatedSavingsUpperBoundUsd,
            String tariffPolicyId,
            String tariffFingerprint,
            String optimality,
            String savingsStatus
    ) {}

    public record Recommendation(
            boolean recommended,
            double worstCaseBenefitUsd,
            double bestCaseBenefitUsd,
            String reason
    ) {}

    public record ScheduleCertificate(
            boolean valid,
            List<String> violations,
            double recomputedIncrementalCostUsd,
            Double recomputedCalculatedSavingsUsd,
            Map<String, Double> energyKwhByTask,
            double peakLoadKw,
            double peakLoadUpperKw,
            Double minCombinedHeadroomKw,
            String tariffPolicyId,
            String tariffFingerprint
    ) {}

    public record PriceScenario(
            double priceScale,
            String tariffPolicyId,
            String tariffFingerprint,
            Double calculatedSavingsUsd,
            Double benefitOverDeclaredCostUsd,
            boolean recommended,
            String savingsStatus
    ) {}

    public record EndToEndEvaluation(
            BaselineCapture baseline,
            ScheduleResult result,
            BoundOnlyEstimate bound,
            ScheduleCertificate certificate,
            List<PriceScenario> scenarios,
            double boundGapUsd,
            boolean recommendedAcrossScenarios,
            double runtimeS
    ) {}

    public static BaselineCapture captureBaseline(SchedulingProblem problem) {
        Map<String, List<Integer>> placements = new LinkedHashMap<>();
        List<String> violations = new ArrayList<>();
        for (TaskSpec task : problem.tasks()) {
            List<Integer> slots = baselineSlots(task);
            if (slots == null) {
                if (!task.optOut()) {
                    violations.add(task.name() + ": no baseline start declared");
                }
                placements.put(task.name(), Collections.emptyList());
            } else if (slots.get(slots.size() - 1) >= problem.horizonSlots()) {
                violations.add(task.name() + ": baseline runs past the horizon");
                placements.put(task.name(), Collections.emptyList());
            } else {
                placements.put(task.name(), slots);
            }
        }
        violations.addAll(violations(problem, placements));
        return new BaselineCapture(
                placements,
                violations.isEmpty(),
                violations,
                incrementalCost(problem, placements),
                problem.tariff().policyId(),
                problem.tariff().fingerprint());
    }

    public static ScheduleResult solveSchedule(SchedulingProblem problem) {
        return solveSchedule(problem, 20000, 30.0);
    }

    public static ScheduleResult solveSchedule(SchedulingProblem problem, int maxVariables, double timeLimitS) {
        long startedNs = System.nanoTime();
        precheck(problem);

        double[] prices = problem.tariff().pricesPerKwh();
        double slotHours = problem.tariff().slotHours();
        int horizon = problem.horizonSlots();

        List<TaskSpec> movable = new ArrayList<>();
        Map<String, List<Integer>> fixedPlacements = new LinkedHashMap<>();
        for (TaskSpec t : problem.tasks()) {
            if (t.optOut()) {
                List<Integer> bs = baselineSlots(t);
                fixedPlacements.put(t.name(), bs != null ? bs : Collections.emptyList());
            } else {
                movable.add(t);
            }
        }

        // Compute variable count matching Python layout.
        int nVar = 0;
        List<List<Candidate>> candidatesByTask = new ArrayList<>(movable.size());
        for (TaskSpec task : movable) {
            if (task.interruptible()) {
                List<Integer> runSlots = eligibleRunSlots(problem, task);
                boolean movedFlag = task.inconvenienceCostUsd() > 0.0 && task.baselineStartSlot() != null;
                nVar += runSlots.size() + (movedFlag ? 1 : 0);
                candidatesByTask.add(buildInterruptibleCandidates(task, runSlots, prices, slotHours));
            } else {
                List<Integer> starts = legalStarts(problem, task);
                nVar += starts.size();
                candidatesByTask.add(buildContiguousCandidates(task, starts, prices, slotHours));
            }
        }
        if (nVar > maxVariables) {
            throw new IllegalArgumentException(
                    "problem needs " + nVar + " variables, over the declared bound " + maxVariables
                            + "; refusing rather than running unbounded");
        }

        // Build base + fixed load profile.
        double[] basePlusFixed = problem.baseLoadKw().clone();
        Map<String, double[]> circuitFixed = new HashMap<>();
        for (TaskSpec t : problem.tasks()) {
            if (!t.optOut()) continue;
            double capPow = problem.capPowerKw(t);
            for (int s : fixedPlacements.get(t.name())) {
                basePlusFixed[s] += capPow;
                if (t.circuit() != null) {
                    circuitFixed.computeIfAbsent(t.circuit(), k -> new double[horizon])[s] += capPow;
                }
            }
        }

        // Verify fixed tasks alone do not violate circuit caps.
        for (Map.Entry<String, Double> e : problem.limits().circuitCapsKw().entrySet()) {
            double[] arr = circuitFixed.get(e.getKey());
            if (arr != null) {
                for (int s = 0; s < horizon; s++) {
                    if (arr[s] > e.getValue() + EPS) {
                        throw new InfeasibleScheduleException(
                                "no legal schedule exists under the declared limits");
                    }
                }
            }
        }

        // Sort movable tasks by fewest candidates first for fast branch-and-bound pruning.
        Integer[] order = new Integer[movable.size()];
        for (int i = 0; i < order.length; i++) order[i] = i;
        Arrays.sort(order, (a, b) -> Integer.compare(
                candidatesByTask.get(a).size(), candidatesByTask.get(b).size()));

        List<TaskSpec> orderedTasks = new ArrayList<>(movable.size());
        List<List<Candidate>> orderedCands = new ArrayList<>(movable.size());
        for (int idx : order) {
            orderedTasks.add(movable.get(idx));
            orderedCands.add(candidatesByTask.get(idx));
        }

        double[] suffixMinCost = new double[orderedTasks.size() + 1];
        for (int i = orderedTasks.size() - 1; i >= 0; i--) {
            double minC = orderedCands.get(i).isEmpty() ? Double.POSITIVE_INFINITY : orderedCands.get(i).get(0).cost;
            suffixMinCost[i] = suffixMinCost[i + 1] + minC;
        }

        long deadlineNs = startedNs + (long) (timeLimitS * 1e9);
        SearchState state = new SearchState(
                orderedTasks, orderedCands, suffixMinCost, basePlusFixed, circuitFixed,
                problem.limits().maxSimultaneousLoadKw(), problem.limits().circuitCapsKw(), deadlineNs);

        double[] taskCapPower = new double[orderedTasks.size()];
        for (int i = 0; i < orderedTasks.size(); i++) {
            taskCapPower[i] = problem.capPowerKw(orderedTasks.get(i));
        }

        if (orderedTasks.isEmpty()) {
            state.bestObjective = 0.0;
            state.bestChoice = new Candidate[0];
        } else {
            state.dfs(0, 0.0, taskCapPower);
        }

        if (state.timedOut) {
            throw new InfeasibleScheduleException(
                    "solver did not prove an optimal legal schedule within the " + timeLimitS
                            + " s budget; refusing to emit one");
        }
        if (state.bestChoice == null) {
            throw new InfeasibleScheduleException("no legal schedule exists under the declared limits");
        }

        Map<String, List<Integer>> placements = new LinkedHashMap<>();
        for (TaskSpec t : problem.tasks()) {
            if (t.optOut()) {
                placements.put(t.name(), fixedPlacements.get(t.name()));
            } else {
                placements.put(t.name(), Collections.emptyList());
            }
        }
        for (int i = 0; i < orderedTasks.size(); i++) {
            placements.put(orderedTasks.get(i).name(), state.bestChoice[i].slots);
        }

        List<String> contractViolations = violations(problem, placements);
        if (!contractViolations.isEmpty()) {
            throw new InfeasibleScheduleException(
                    "solver placement failed contract verification: " + String.join("; ", contractViolations));
        }

        BaselineCapture baseline = captureBaseline(problem);
        double incremental = incrementalCost(problem, placements);
        double baseCost = problem.tariff().costUsd(problem.baseLoadKw());
        double inconvenience = 0.0;
        double maxPowerUncertaintyFrac = 0.0;
        for (TaskSpec t : movable) {
            List<Integer> bs = baselineSlots(t);
            if (bs != null && !placements.get(t.name()).equals(bs)) {
                inconvenience += t.inconvenienceCostUsd();
            }
            double frac = t.powerUncertaintyKw() / t.powerKw();
            if (frac > maxPowerUncertaintyFrac) {
                maxPowerUncertaintyFrac = frac;
            }
        }

        Map<String, Integer> startSlots = new LinkedHashMap<>();
        List<String> optedOut = new ArrayList<>();
        for (TaskSpec t : problem.tasks()) {
            List<Integer> s = placements.get(t.name());
            startSlots.put(t.name(), s.isEmpty() ? null : s.get(0));
            if (t.optOut()) optedOut.add(t.name());
        }

        double solveTimeS = (System.nanoTime() - startedNs) / 1e9;
        return new ScheduleResult(
                placements,
                startSlots,
                state.bestObjective,
                incremental,
                baseCost,
                baseCost + incremental,
                baseline.legal() ? baseline.incrementalCostUsd() : null,
                baseline.legal() ? baseline.incrementalCostUsd() - incremental : null,
                inconvenience,
                optedOut,
                problem.baseLoadKw().clone(),
                problem.tariff().policyId(),
                problem.tariff().fingerprint(),
                solveTimeS,
                maxPowerUncertaintyFrac,
                "proven_optimal",
                "calculated_not_measured");
    }

    public static BoundOnlyEstimate aggregateShiftBound(SchedulingProblem problem) {
        precheck(problem);
        double[] prices = problem.tariff().pricesPerKwh();
        double slotHours = problem.tariff().slotHours();

        Map<String, List<Integer>> fixedOnly = new LinkedHashMap<>();
        for (TaskSpec t : problem.tasks()) {
            if (t.optOut()) {
                List<Integer> bs = baselineSlots(t);
                fixedOnly.put(t.name(), bs != null ? bs : Collections.emptyList());
            } else {
                fixedOnly.put(t.name(), Collections.emptyList());
            }
        }
        double bound = incrementalCost(problem, fixedOnly);

        for (TaskSpec t : problem.tasks()) {
            if (t.optOut()) continue;
            double cheapest;
            if (t.interruptible()) {
                List<Integer> elig = eligibleRunSlots(problem, t);
                double[] slotPrices = new double[elig.size()];
                for (int i = 0; i < elig.size(); i++) {
                    slotPrices[i] = prices[elig.get(i)];
                }
                Arrays.sort(slotPrices);
                cheapest = 0.0;
                for (int i = 0; i < t.durationSlots(); i++) {
                    cheapest += slotPrices[i];
                }
            } else {
                cheapest = Double.POSITIVE_INFINITY;
                for (int s : legalStarts(problem, t)) {
                    double sum = 0.0;
                    for (int k = s; k < s + t.durationSlots(); k++) {
                        sum += prices[k];
                    }
                    if (sum < cheapest) {
                        cheapest = sum;
                    }
                }
            }
            bound += t.powerKw() * slotHours * cheapest;
        }

        BaselineCapture baseline = captureBaseline(problem);
        return new BoundOnlyEstimate(
                bound,
                baseline.legal() ? baseline.incrementalCostUsd() - bound : null,
                problem.tariff().policyId(),
                problem.tariff().fingerprint(),
                "bound_only_not_a_schedule",
                "calculated_not_measured");
    }

    public static Recommendation recommendAction(ScheduleResult result, double priceUncertaintyFraction) {
        if (priceUncertaintyFraction < 0.0 || priceUncertaintyFraction >= 1.0) {
            throw new IllegalArgumentException("price_uncertainty_fraction must lie in [0, 1)");
        }
        if (result.calculatedSavingsUsd() == null) {
            return new Recommendation(false, 0.0, 0.0, "no legal baseline, so no saving can be claimed");
        }
        double saving = result.calculatedSavingsUsd();
        double cost = result.declaredInconvenienceUsd();
        double pf = result.powerUncertaintyFraction();
        double worst = saving * (1.0 - priceUncertaintyFraction) * (1.0 - pf) - cost;
        double best = saving * (1.0 + priceUncertaintyFraction) * (1.0 + pf) - cost;
        if (worst > 0.0) {
            return new Recommendation(true, worst, best,
                    "calculated saving exceeds the declared inconvenience cost even at the scaled-down price");
        }
        return new Recommendation(false, worst, best,
                "calculated saving does not clear the declared inconvenience cost under the sensitivity test");
    }

    public static Double bruteForceObjective(SchedulingProblem problem) {
        return bruteForceObjective(problem, 200000);
    }

    public static Double bruteForceObjective(SchedulingProblem problem, int maxCombinations) {
        precheck(problem);
        double[] prices = problem.tariff().pricesPerKwh();
        double slotHours = problem.tariff().slotHours();

        List<TaskSpec> movable = new ArrayList<>();
        Map<String, List<Integer>> fixed = new LinkedHashMap<>();
        for (TaskSpec t : problem.tasks()) {
            if (t.optOut()) {
                List<Integer> bs = baselineSlots(t);
                fixed.put(t.name(), bs != null ? bs : Collections.emptyList());
            } else {
                movable.add(t);
            }
        }

        List<List<List<Integer>>> options = new ArrayList<>();
        long combos = 1L;
        for (TaskSpec t : movable) {
            List<List<Integer>> opts = new ArrayList<>();
            if (t.interruptible()) {
                combine(eligibleRunSlots(problem, t), t.durationSlots(), 0, new ArrayList<>(), opts);
            } else {
                for (int s : legalStarts(problem, t)) {
                    opts.add(range(s, s + t.durationSlots()));
                }
            }
            options.add(opts);
            combos *= Math.max(opts.size(), 1);
            if (combos > maxCombinations) {
                throw new IllegalArgumentException(
                        "oracle would enumerate " + combos + " combinations, over the declared bound " + maxCombinations);
            }
        }

        double[] bestHolder = new double[] {Double.POSITIVE_INFINITY};
        boolean[] found = new boolean[] {false};
        Map<String, List<Integer>> current = new LinkedHashMap<>(fixed);
        bruteRecurse(problem, movable, options, prices, slotHours, 0, 0.0, current, bestHolder, found);
        return found[0] ? bestHolder[0] : null;
    }

    public static ScheduleCertificate verifySchedule(SchedulingProblem problem, ScheduleResult result) {
        List<String> violations = new ArrayList<>();
        Map<String, List<Integer>> placements = new LinkedHashMap<>();
        Set<String> declaredNames = new HashSet<>();
        for (TaskSpec t : problem.tasks()) {
            declaredNames.add(t.name());
        }
        List<String> extraNames = new ArrayList<>();
        for (String name : result.placements().keySet()) {
            if (!declaredNames.contains(name)) {
                extraNames.add(name);
            }
        }
        Collections.sort(extraNames);
        for (String name : extraNames) {
            violations.add(name + ": placement for an undeclared task");
        }

        for (TaskSpec task : problem.tasks()) {
            if (!result.placements().containsKey(task.name())) {
                violations.add(task.name() + ": no placement");
                placements.put(task.name(), Collections.emptyList());
                continue;
            }
            List<Integer> slots = List.copyOf(result.placements().get(task.name()));
            placements.put(task.name(), slots);
            Set<Integer> uniq = new HashSet<>(slots);
            if (uniq.size() != slots.size()) {
                violations.add(task.name() + ": duplicate slots");
            }
            boolean badSlot = false;
            for (Integer s : slots) {
                if (s == null || s < 0 || s >= problem.horizonSlots()) {
                    violations.add(task.name() + ": slot outside the horizon");
                    badSlot = true;
                    break;
                }
            }
            if (badSlot) continue;
            if (task.optOut()) {
                List<Integer> expected = baselineSlots(task);
                if (expected == null) expected = Collections.emptyList();
                if (!slots.equals(expected)) {
                    violations.add(task.name() + ": opt-out task was moved or dropped");
                }
                continue;
            }
            if (slots.size() != task.durationSlots()) {
                violations.add(task.name() + ": " + slots.size() + " slots placed, " + task.durationSlots() + " declared");
            }
            if (!slots.isEmpty() && !task.interruptible()) {
                if (!slots.equals(range(slots.get(0), slots.get(0) + slots.size()))) {
                    violations.add(task.name() + ": cycle is not contiguous");
                }
            }
            if (!slots.isEmpty()) {
                int minS = Collections.min(slots);
                int maxS = Collections.max(slots);
                if (minS < task.releaseSlot() || maxS >= task.deadlineSlot()) {
                    violations.add(task.name() + ": outside release/deadline window");
                }
            }
            for (int s : slots) {
                if (!eligibleSlot(problem, task, s)) {
                    violations.add(task.name() + ": placed on a weekday it is not eligible for");
                    break;
                }
            }
        }

        Map<String, List<Integer>> safe = new LinkedHashMap<>();
        for (Map.Entry<String, List<Integer>> e : placements.entrySet()) {
            List<Integer> filtered = new ArrayList<>();
            for (Integer s : e.getValue()) {
                if (s != null && s >= 0 && s < problem.horizonSlots()) {
                    filtered.add(s);
                }
            }
            safe.put(e.getKey(), filtered);
        }

        LoadProfile capProfile = loadProfile(problem, safe, true, false);
        LoadProfile nominalProfile = loadProfile(problem, safe, false, false);
        LoadProfile upperProfile = loadProfile(problem, safe, false, true);

        Double cap = problem.limits().maxSimultaneousLoadKw();
        if (cap != null) {
            for (int s = 0; s < capProfile.load.length; s++) {
                if (capProfile.load[s] > cap + EPS) {
                    violations.add(String.format("slot %d: load %.3f kW over the %.3f kW combined limit",
                            s, capProfile.load[s], cap));
                }
            }
        }
        Map<String, Double> sortedCircuitLoad = new TreeMap<>(capProfile.circuitLoad);
        for (Map.Entry<String, Double> e : sortedCircuitLoad.entrySet()) {
            String[] parts = e.getKey().split(":", 2);
            String circuit = parts[0];
            int slot = Integer.parseInt(parts[1]);
            Double ccap = problem.limits().circuitCapsKw().get(circuit);
            if (ccap != null && e.getValue() > ccap + EPS) {
                violations.add(String.format("slot %d: circuit %s load %.3f kW over its %.3f kW cap",
                        slot, circuit, e.getValue(), ccap));
            }
        }

        double slotHours = problem.tariff().slotHours();
        Map<String, Double> energy = new LinkedHashMap<>();
        for (TaskSpec t : problem.tasks()) {
            double kwh = safe.get(t.name()).size() * t.powerKw() * slotHours;
            energy.put(t.name(), kwh);
            if (!t.optOut() || baselineSlots(t) != null) {
                double declared = t.durationSlots() * t.powerKw() * slotHours;
                if (Math.abs(kwh - declared) > 1e-9) {
                    violations.add(t.name() + ": energy " + kwh + " kWh is not the declared " + declared + " kWh");
                }
            }
        }

        double incremental = incrementalCost(problem, safe);
        BaselineCapture baseline = captureBaseline(problem);
        Double savings = baseline.legal() ? baseline.incrementalCostUsd() - incremental : null;
        double inconvenience = 0.0;
        double maxFrac = 0.0;
        Map<String, List<Integer>> movableOnly = new LinkedHashMap<>();
        for (TaskSpec t : problem.tasks()) {
            if (t.optOut()) {
                movableOnly.put(t.name(), Collections.emptyList());
            } else {
                movableOnly.put(t.name(), safe.get(t.name()));
                List<Integer> bs = baselineSlots(t);
                if (bs != null && !safe.get(t.name()).equals(bs)) {
                    inconvenience += t.inconvenienceCostUsd();
                }
                double frac = t.powerUncertaintyKw() / t.powerKw();
                if (frac > maxFrac) maxFrac = frac;
            }
        }
        double movableIncremental = incrementalCost(problem, movableOnly);
        double baseCost = problem.tariff().costUsd(problem.baseLoadKw());

        checkClose(violations, "incremental cost", result.incrementalCostUsd(), incremental);
        checkClose(violations, "base cost", result.baseCostUsd(), baseCost);
        checkClose(violations, "total cost", result.totalCostUsd(), baseCost + incremental);
        checkClose(violations, "declared inconvenience", result.declaredInconvenienceUsd(), inconvenience);
        checkClose(violations, "objective", result.objectiveUsd(), movableIncremental + inconvenience);
        checkClose(violations, "power uncertainty fraction", result.powerUncertaintyFraction(), maxFrac);
        if (baseline.legal()) {
            checkClose(violations, "baseline cost", result.baselineCostUsd(), baseline.incrementalCostUsd());
            checkClose(violations, "calculated savings", result.calculatedSavingsUsd(), savings);
        } else if (result.calculatedSavingsUsd() != null) {
            violations.add("calculated savings quoted against an illegal baseline");
        }
        if (!Arrays.equals(result.baseLoadKw(), problem.baseLoadKw())) {
            violations.add("base meter load was not preserved");
        }
        if (!problem.tariff().policyId().equals(result.tariffPolicyId())
                || !problem.tariff().fingerprint().equals(result.tariffFingerprint())) {
            violations.add("tariff identity does not match the problem tariff policy");
        }
        if (!"proven_optimal".equals(result.optimality())) {
            violations.add("result is not labelled proven optimal");
        }
        if (!"calculated_not_measured".equals(result.savingsStatus())) {
            violations.add("savings are not labelled calculated_not_measured");
        }

        double peakNominal = Arrays.stream(nominalProfile.load).max().orElse(0.0);
        double peakUpper = Arrays.stream(upperProfile.load).max().orElse(0.0);
        Double minHeadroom = null;
        if (cap != null) {
            double best = Double.POSITIVE_INFINITY;
            for (double v : capProfile.load) {
                if (cap - v < best) best = cap - v;
            }
            minHeadroom = best;
        }

        return new ScheduleCertificate(
                violations.isEmpty(),
                violations,
                incremental,
                savings,
                energy,
                peakNominal,
                peakUpper,
                minHeadroom,
                problem.tariff().policyId(),
                problem.tariff().fingerprint());
    }

    public static List<PriceScenario> priceSensitivityScenarios(
            SchedulingProblem problem, ScheduleResult result, double[] priceScales) {
        if (!problem.tariff().policyId().equals(result.tariffPolicyId())
                || !problem.tariff().fingerprint().equals(result.tariffFingerprint())) {
            throw new TariffPolicy.TariffPolicyMismatchException(
                    "result was priced under a different tariff policy");
        }
        if (priceScales == null || priceScales.length == 0) {
            throw new IllegalArgumentException("price_scales must be positive finite scales");
        }
        for (double s : priceScales) {
            if (!Double.isFinite(s) || s <= 0.0) {
                throw new IllegalArgumentException("price_scales must be positive finite scales");
            }
        }
        BaselineCapture baseline = captureBaseline(problem);
        List<PriceScenario> scenarios = new ArrayList<>(priceScales.length);
        for (double scale : priceScales) {
            double[] scaledPrices = problem.tariff().pricesPerKwh().clone();
            for (int i = 0; i < scaledPrices.length; i++) {
                scaledPrices[i] *= scale;
            }
            String scaleStr = (Math.rint(scale) == scale)
                    ? Long.toString((long) Math.rint(scale))
                    : Double.toString(scale);
            TariffPolicy policy = new TariffPolicy(
                    problem.tariff().policyId() + "@price-scale-" + scaleStr,
                    scaledPrices,
                    problem.tariff().slotHours());
            SchedulingProblem scaled = new SchedulingProblem(
                    problem.tasks(), policy, problem.baseLoadKw(), problem.limits(),
                    problem.weekday(), problem.slotWeekdays(), problem.robustToPowerUncertainty());
            Double savings = null;
            Double benefit = null;
            if (baseline.legal()) {
                savings = incrementalCost(scaled, baseline.placements()) - incrementalCost(scaled, result.placements());
                benefit = savings - result.declaredInconvenienceUsd();
            }
            scenarios.add(new PriceScenario(
                    scale,
                    policy.policyId(),
                    policy.fingerprint(),
                    savings,
                    benefit,
                    benefit != null && benefit > 0.0,
                    "calculated_not_measured"));
        }
        return scenarios;
    }

    public static EndToEndEvaluation evaluateEndToEnd(SchedulingProblem problem, double[] priceScales) {
        return evaluateEndToEnd(problem, priceScales, 20000, 30.0);
    }

    public static EndToEndEvaluation evaluateEndToEnd(
            SchedulingProblem problem, double[] priceScales, int maxVariables, double timeLimitS) {
        long startedNs = System.nanoTime();
        BaselineCapture baseline = captureBaseline(problem);
        ScheduleResult result = solveSchedule(problem, maxVariables, timeLimitS);
        BoundOnlyEstimate bound = aggregateShiftBound(problem);
        ScheduleCertificate certificate = verifySchedule(problem, result);
        List<PriceScenario> scenarios = priceSensitivityScenarios(problem, result, priceScales);
        boolean recAll = scenarios.stream().allMatch(PriceScenario::recommended);
        double runtimeS = (System.nanoTime() - startedNs) / 1e9;
        return new EndToEndEvaluation(
                baseline,
                result,
                bound,
                certificate,
                scenarios,
                result.incrementalCostUsd() - bound.incrementalCostLowerBoundUsd(),
                recAll,
                runtimeS);
    }

    public static Map<String, Object> schedulePayload(SchedulingProblem problem, EndToEndEvaluation eval) {
        ScheduleResult r = eval.result();
        BoundOnlyEstimate b = eval.bound();
        Map<String, Object> out = new LinkedHashMap<>();

        List<Map<String, Object>> tasksList = new ArrayList<>();
        for (TaskSpec t : problem.tasks()) {
            Map<String, Object> tm = new LinkedHashMap<>();
            tm.put("name", t.name());
            tm.put("power_kw", t.powerKw());
            tm.put("power_source", t.powerSource());
            tm.put("duration_slots", t.durationSlots());
            tm.put("release_slot", t.releaseSlot());
            tm.put("deadline_slot", t.deadlineSlot());
            tm.put("interruptible", t.interruptible());
            tm.put("eligible_weekdays", t.eligibleWeekdays() == null ? null : new ArrayList<>(t.eligibleWeekdays()));
            tm.put("circuit", t.circuit());
            tm.put("opt_out", t.optOut());
            tm.put("baseline_start_slot", t.baselineStartSlot());
            tm.put("inconvenience_cost_usd", t.inconvenienceCostUsd());
            tm.put("power_uncertainty_kw", t.powerUncertaintyKw());
            tasksList.add(tm);
        }
        out.put("tasks", tasksList);

        Map<String, Object> baseMap = new LinkedHashMap<>();
        baseMap.put("placements", eval.baseline().placements());
        baseMap.put("legal", eval.baseline().legal());
        baseMap.put("violations", eval.baseline().violations());
        baseMap.put("incremental_cost_usd", eval.baseline().incrementalCostUsd());
        out.put("baseline", baseMap);

        Map<String, Object> schedMap = new LinkedHashMap<>();
        schedMap.put("placements", r.placements());
        schedMap.put("start_slots", r.startSlots());
        schedMap.put("objective_usd", r.objectiveUsd());
        schedMap.put("incremental_cost_usd", r.incrementalCostUsd());
        schedMap.put("base_cost_usd", r.baseCostUsd());
        schedMap.put("total_cost_usd", r.totalCostUsd());
        schedMap.put("baseline_cost_usd", r.baselineCostUsd());
        schedMap.put("calculated_savings_usd", r.calculatedSavingsUsd());
        schedMap.put("declared_inconvenience_usd", r.declaredInconvenienceUsd());
        schedMap.put("opted_out_tasks", r.optedOutTasks());
        schedMap.put("optimality", r.optimality());
        schedMap.put("savings_status", r.savingsStatus());
        schedMap.put("solve_time_s", r.solveTimeS());
        schedMap.put("tariff_policy_id", r.tariffPolicyId());
        schedMap.put("tariff_fingerprint", r.tariffFingerprint());
        out.put("schedule", schedMap);

        Map<String, Object> boundMap = new LinkedHashMap<>();
        boundMap.put("incremental_cost_lower_bound_usd", b.incrementalCostLowerBoundUsd());
        boundMap.put("calculated_savings_upper_bound_usd", b.calculatedSavingsUpperBoundUsd());
        boundMap.put("optimality", b.optimality());
        boundMap.put("savings_status", b.savingsStatus());
        boundMap.put("tariff_policy_id", b.tariffPolicyId());
        boundMap.put("tariff_fingerprint", b.tariffFingerprint());
        out.put("bound_only", boundMap);

        out.put("bound_gap_usd", eval.boundGapUsd());

        Map<String, Object> certMap = new LinkedHashMap<>();
        certMap.put("valid", eval.certificate().valid());
        certMap.put("violations", eval.certificate().violations());
        certMap.put("energy_kwh_by_task", eval.certificate().energyKwhByTask());
        certMap.put("peak_load_kw", eval.certificate().peakLoadKw());
        certMap.put("peak_load_upper_kw", eval.certificate().peakLoadUpperKw());
        certMap.put("min_combined_headroom_kw", eval.certificate().minCombinedHeadroomKw());
        out.put("certificate", certMap);

        List<Map<String, Object>> scList = new ArrayList<>();
        for (PriceScenario s : eval.scenarios()) {
            Map<String, Object> sm = new LinkedHashMap<>();
            sm.put("price_scale", s.priceScale());
            sm.put("tariff_policy_id", s.tariffPolicyId());
            sm.put("tariff_fingerprint", s.tariffFingerprint());
            sm.put("calculated_savings_usd", s.calculatedSavingsUsd());
            sm.put("benefit_over_declared_cost_usd", s.benefitOverDeclaredCostUsd());
            sm.put("recommended", s.recommended());
            sm.put("savings_status", s.savingsStatus());
            scList.add(sm);
        }
        out.put("scenarios", scList);
        out.put("recommended_across_scenarios", eval.recommendedAcrossScenarios());
        out.put("runtime_s", eval.runtimeS());
        out.put("savings_status", "calculated_not_measured");
        return out;
    }

    private static List<Integer> baselineSlots(TaskSpec task) {
        if (task.baselineStartSlot() == null) return null;
        return range(task.baselineStartSlot(), task.baselineStartSlot() + task.durationSlots());
    }

    private static boolean eligibleSlot(SchedulingProblem problem, TaskSpec task, int slot) {
        return task.eligibleWeekdays() == null || task.eligibleWeekdays().contains(problem.weekdayAt(slot));
    }

    private static List<Integer> legalStarts(SchedulingProblem problem, TaskSpec task) {
        List<Integer> out = new ArrayList<>();
        int last = task.deadlineSlot() - task.durationSlots();
        for (int start = task.releaseSlot(); start <= last; start++) {
            boolean ok = true;
            for (int s = start; s < start + task.durationSlots(); s++) {
                if (!eligibleSlot(problem, task, s)) {
                    ok = false;
                    break;
                }
            }
            if (ok) out.add(start);
        }
        return out;
    }

    private static List<Integer> eligibleRunSlots(SchedulingProblem problem, TaskSpec task) {
        List<Integer> out = new ArrayList<>();
        for (int s = task.releaseSlot(); s < task.deadlineSlot(); s++) {
            if (eligibleSlot(problem, task, s)) out.add(s);
        }
        return out;
    }

    private record LoadProfile(double[] load, Map<String, Double> circuitLoad) {}

    private static LoadProfile loadProfile(
            SchedulingProblem problem, Map<String, List<Integer>> placements,
            boolean capPower, boolean upperPower) {
        double[] load = problem.baseLoadKw().clone();
        Map<String, Double> circuitLoad = new HashMap<>();
        for (TaskSpec t : problem.tasks()) {
            double pow;
            if (upperPower) {
                pow = t.powerKw() + t.powerUncertaintyKw();
            } else if (capPower) {
                pow = problem.capPowerKw(t);
            } else {
                pow = t.powerKw();
            }
            for (int s : placements.getOrDefault(t.name(), Collections.emptyList())) {
                load[s] += pow;
                if (t.circuit() != null) {
                    circuitLoad.merge(t.circuit() + ":" + s, pow, Double::sum);
                }
            }
        }
        return new LoadProfile(load, circuitLoad);
    }

    private static List<String> violations(SchedulingProblem problem, Map<String, List<Integer>> placements) {
        List<String> out = new ArrayList<>();
        for (TaskSpec t : problem.tasks()) {
            List<Integer> slots = placements.getOrDefault(t.name(), Collections.emptyList());
            for (int s : slots) {
                if (!eligibleSlot(problem, t, s)) {
                    out.add(t.name() + ": placed on a weekday it is not eligible for");
                    break;
                }
            }
            if (!slots.isEmpty()) {
                int minS = Collections.min(slots);
                int maxS = Collections.max(slots);
                if (minS < t.releaseSlot() || maxS >= t.deadlineSlot()) {
                    out.add(t.name() + ": outside release/deadline window");
                }
            }
        }
        LoadProfile lp = loadProfile(problem, placements, true, false);
        Double cap = problem.limits().maxSimultaneousLoadKw();
        if (cap != null) {
            for (int s = 0; s < lp.load.length; s++) {
                if (lp.load[s] > cap + EPS) {
                    out.add(String.format("slot %d: load %.3f kW over the %.3f kW combined limit",
                            s, lp.load[s], cap));
                }
            }
        }
        Map<String, Double> sortedCirc = new TreeMap<>(lp.circuitLoad);
        for (Map.Entry<String, Double> e : sortedCirc.entrySet()) {
            String[] parts = e.getKey().split(":", 2);
            String circ = parts[0];
            int slot = Integer.parseInt(parts[1]);
            Double ccap = problem.limits().circuitCapsKw().get(circ);
            if (ccap != null && e.getValue() > ccap + EPS) {
                out.add(String.format("slot %d: circuit %s load %.3f kW over its %.3f kW cap",
                        slot, circ, e.getValue(), ccap));
            }
        }
        return out;
    }

    private static double incrementalCost(SchedulingProblem problem, Map<String, List<Integer>> placements) {
        double[] added = new double[problem.horizonSlots()];
        for (TaskSpec t : problem.tasks()) {
            for (int s : placements.getOrDefault(t.name(), Collections.emptyList())) {
                added[s] += t.powerKw();
            }
        }
        return problem.tariff().incrementalCostUsd(problem.baseLoadKw(), added);
    }

    private static void precheck(SchedulingProblem problem) {
        Double cap = problem.limits().maxSimultaneousLoadKw();
        if (cap != null) {
            double maxBase = Arrays.stream(problem.baseLoadKw()).max().orElse(0.0);
            if (maxBase > cap + EPS) {
                throw new InfeasibleScheduleException("base meter load alone exceeds the combined limit");
            }
        }
        for (TaskSpec task : problem.tasks()) {
            if (task.optOut() && task.baselineStartSlot() == null) continue;
            if (!task.optOut()) {
                if (task.interruptible()) {
                    if (eligibleRunSlots(problem, task).size() < task.durationSlots()) {
                        throw new InfeasibleScheduleException(
                                task.name() + ": fewer eligible slots than its " + task.durationSlots() + "-slot duration");
                    }
                } else if (legalStarts(problem, task).isEmpty()) {
                    throw new InfeasibleScheduleException(
                            task.name() + ": no eligible contiguous block between release "
                                    + task.releaseSlot() + " and deadline " + task.deadlineSlot());
                }
            }
            if (task.durationSlots() > task.deadlineSlot() - task.releaseSlot()) {
                throw new InfeasibleScheduleException(
                        task.name() + ": " + task.durationSlots() + "-slot cycle cannot fit between release "
                                + task.releaseSlot() + " and deadline " + task.deadlineSlot());
            }
            if (task.circuit() != null) {
                Double ccap = problem.limits().circuitCapsKw().get(task.circuit());
                if (ccap != null && problem.capPowerKw(task) > ccap + EPS) {
                    throw new InfeasibleScheduleException(
                            task.name() + ": draw " + problem.capPowerKw(task) + " kW exceeds the "
                                    + task.circuit() + " circuit cap " + ccap + " kW");
                }
            }
            if (cap != null && !task.optOut()) {
                double maxHeadroom = Double.NEGATIVE_INFINITY;
                for (int s = task.releaseSlot(); s < task.deadlineSlot(); s++) {
                    double hr = cap - problem.baseLoadKw()[s];
                    if (hr > maxHeadroom) maxHeadroom = hr;
                }
                if (problem.capPowerKw(task) > maxHeadroom + EPS) {
                    throw new InfeasibleScheduleException(
                            task.name() + ": draw " + problem.capPowerKw(task)
                                    + " kW exceeds the combined-limit headroom in its window");
                }
            }
        }
    }

    private record Candidate(List<Integer> slots, double cost) {}

    private static List<Candidate> buildContiguousCandidates(
            TaskSpec task, List<Integer> starts, double[] prices, double slotHours) {
        List<Integer> baseline = baselineSlots(task);
        List<Candidate> out = new ArrayList<>(starts.size());
        for (int start : starts) {
            List<Integer> slots = range(start, start + task.durationSlots());
            double cost = 0.0;
            for (int s : slots) cost += prices[s];
            cost *= task.powerKw() * slotHours;
            if (baseline != null && start != task.baselineStartSlot()) {
                cost += task.inconvenienceCostUsd();
            }
            out.add(new Candidate(slots, cost));
        }
        out.sort((a, b) -> Double.compare(a.cost, b.cost));
        return out;
    }

    private static List<Candidate> buildInterruptibleCandidates(
            TaskSpec task, List<Integer> eligSlots, double[] prices, double slotHours) {
        List<List<Integer>> combos = new ArrayList<>();
        combine(eligSlots, task.durationSlots(), 0, new ArrayList<>(), combos);
        List<Integer> baseline = baselineSlots(task);
        List<Candidate> out = new ArrayList<>(combos.size());
        for (List<Integer> slots : combos) {
            double cost = 0.0;
            for (int s : slots) cost += prices[s];
            cost *= task.powerKw() * slotHours;
            if (baseline != null && !slots.equals(baseline)) {
                cost += task.inconvenienceCostUsd();
            }
            out.add(new Candidate(slots, cost));
        }
        out.sort((a, b) -> Double.compare(a.cost, b.cost));
        return out;
    }

    private static final class SearchState {
        final List<TaskSpec> tasks;
        final List<List<Candidate>> cands;
        final double[] suffixMin;
        final double[] load;
        final Map<String, double[]> circuitLoad;
        final Double maxCap;
        final Map<String, Double> circuitCaps;
        final long deadlineNs;
        final Candidate[] current;
        Candidate[] bestChoice = null;
        double bestObjective = Double.POSITIVE_INFINITY;
        boolean timedOut = false;

        SearchState(
                List<TaskSpec> tasks, List<List<Candidate>> cands, double[] suffixMin,
                double[] basePlusFixed, Map<String, double[]> circuitFixed,
                Double maxCap, Map<String, Double> circuitCaps, long deadlineNs) {
            this.tasks = tasks;
            this.cands = cands;
            this.suffixMin = suffixMin;
            this.load = basePlusFixed.clone();
            this.circuitLoad = new HashMap<>();
            for (Map.Entry<String, double[]> e : circuitFixed.entrySet()) {
                this.circuitLoad.put(e.getKey(), e.getValue().clone());
            }
            this.maxCap = maxCap;
            this.circuitCaps = circuitCaps;
            this.deadlineNs = deadlineNs;
            this.current = new Candidate[tasks.size()];
        }

        void dfs(int idx, double costSoFar, double[] capPowers) {
            if (timedOut) return;
            if (System.nanoTime() > deadlineNs) {
                timedOut = true;
                return;
            }
            if (costSoFar + suffixMin[idx] >= bestObjective - 1e-12) {
                return;
            }
            if (idx == tasks.size()) {
                bestObjective = costSoFar;
                bestChoice = current.clone();
                return;
            }

            TaskSpec task = tasks.get(idx);
            double pow = capPowers[idx];
            String circ = task.circuit();
            Double ccap = circ != null ? circuitCaps.get(circ) : null;
            double[] circArr = circ != null ? circuitLoad.computeIfAbsent(circ, k -> new double[load.length]) : null;

            for (Candidate cand : cands.get(idx)) {
                if (costSoFar + cand.cost + suffixMin[idx + 1] >= bestObjective - 1e-12) {
                    break;
                }
                boolean ok = true;
                for (int s : cand.slots) {
                    if (maxCap != null && load[s] + pow > maxCap + EPS) {
                        ok = false;
                        break;
                    }
                    if (ccap != null && circArr[s] + pow > ccap + EPS) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) continue;

                for (int s : cand.slots) {
                    load[s] += pow;
                    if (circArr != null) circArr[s] += pow;
                }
                current[idx] = cand;
                dfs(idx + 1, costSoFar + cand.cost, capPowers);
                for (int s : cand.slots) {
                    load[s] -= pow;
                    if (circArr != null) circArr[s] -= pow;
                }
            }
        }
    }

    private static void bruteRecurse(
            SchedulingProblem problem, List<TaskSpec> movable, List<List<List<Integer>>> options,
            double[] prices, double slotHours, int idx, double costSoFar,
            Map<String, List<Integer>> current, double[] bestHolder, boolean[] found) {
        if (idx == movable.size()) {
            if (violations(problem, current).isEmpty()) {
                if (!found[0] || costSoFar < bestHolder[0]) {
                    bestHolder[0] = costSoFar;
                    found[0] = true;
                }
            }
            return;
        }
        TaskSpec t = movable.get(idx);
        List<Integer> bs = baselineSlots(t);
        for (List<Integer> slots : options.get(idx)) {
            double c = 0.0;
            for (int s : slots) c += prices[s];
            c *= t.powerKw() * slotHours;
            if (bs != null && !slots.equals(bs)) {
                c += t.inconvenienceCostUsd();
            }
            current.put(t.name(), slots);
            bruteRecurse(problem, movable, options, prices, slotHours, idx + 1, costSoFar + c, current, bestHolder, found);
        }
    }

    private static void combine(
            List<Integer> items, int k, int start, List<Integer> cur, List<List<Integer>> out) {
        if (cur.size() == k) {
            out.add(List.copyOf(cur));
            return;
        }
        for (int i = start; i <= items.size() - (k - cur.size()); i++) {
            cur.add(items.get(i));
            combine(items, k, i + 1, cur, out);
            cur.remove(cur.size() - 1);
        }
    }

    private static List<Integer> range(int fromInclusive, int toExclusive) {
        List<Integer> out = new ArrayList<>(toExclusive - fromInclusive);
        for (int i = fromInclusive; i < toExclusive; i++) {
            out.add(i);
        }
        return out;
    }

    private static void checkClose(List<String> violations, String label, Double claimed, Double recomputed) {
        if (claimed == null || recomputed == null || Math.abs(claimed - recomputed) > 1e-6) {
            violations.add(label + " " + claimed + " does not match recomputed " + recomputed);
        }
    }
}
