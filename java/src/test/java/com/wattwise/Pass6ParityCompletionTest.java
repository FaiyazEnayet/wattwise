package com.wattwise;

import com.wattwise.cli.WattWiseCli;
import com.wattwise.policy.TariffPolicy;
import com.wattwise.profile.DemoProfile;
import com.wattwise.rates.Rate180;
import com.wattwise.rates.Rate194;
import com.wattwise.registry.JsonValue;
import com.wattwise.scheduler.TaskScheduler;
import com.wattwise.weather.WeatherModel;
import com.wattwise.whatif.WhatIfScenarios;
import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Parity tests for Step 1 completion modules: DemoProfile, WhatIfScenarios,
 * WeatherModel, TaskScheduler, TariffPolicy helpers, and all 5 newly wired CLI
 * subcommands (insights, analyze, household, explain-bill, tariff-choice).
 */
public final class Pass6ParityCompletionTest {
    private Pass6ParityCompletionTest() {}

    public static void demoProfileCalibratesAndIsDeterministic() {
        DemoProfile.ProfileResult a = DemoProfile.makeDemoProfile(7L, 90, LocalDate.of(2026, 10, 11));
        DemoProfile.ProfileResult b = DemoProfile.makeDemoProfile(7L, 90, LocalDate.of(2026, 10, 11));
        ParityRunner.assertEquals(90 * 24, a.hours().size(), "90 days of hourly readings");
        ParityRunner.assertEquals(DemoProfile.END_USE_KEYS.size(), a.endUseKwh().size(), "7 end-use keys");
        ParityRunner.assertApprox(DemoProfile.TARGET_BILL, a.calibrated30DayBillUsd(), 0.05, "trailing 30d bill calibrated near $109.01");
        ParityRunner.assertApprox(a.totalKwh()[123], b.totalKwh()[123], 1e-12, "seeded determinism");
        ParityRunner.assertEquals("demo", a.provenance().get("kind"), "demo provenance preserved");
    }

    public static void whatIfScenariosMatchRatesAndValidate() {
        DemoProfile.ProfileResult p = DemoProfile.makeDemoProfile(7L, 30, LocalDate.of(2026, 10, 11));
        Rate180 r180 = new Rate180();
        Rate194 r194 = new Rate194();

        Map<String, Object> solar = WhatIfScenarios.solarScenario(p.hours(), p.totalKwh(), r180, 6.0, 11L);
        ParityRunner.assertEquals("6 kW rooftop solar", solar.get("scenario"), "solar label");
        ParityRunner.assertTrue(((Number) solar.get("monthly_saving")).doubleValue() > 0.0, "solar reduces bill");
        ParityRunner.assertApprox(16800.0, ((Number) solar.get("est_install_cost")).doubleValue(), 1e-6, "6 kW * $2.80/W");

        Map<String, Object> ev = WhatIfScenarios.evScenario(p.hours(), p.totalKwh(), r194, 30.0, 0.30);
        ParityRunner.assertEquals("EV, 30 mi/day", ev.get("scenario"), "ev label");
        ParityRunner.assertApprox(270.0, ((Number) ev.get("extra_kwh_per_month")).doubleValue(), 0.5, "30*0.30*30 kWh");
        ParityRunner.assertTrue(((Number) ev.get("added_monthly_cost")).doubleValue() > 0.0, "EV increases bill");

        Map<String, Object> hp = WhatIfScenarios.heatPumpScenario(p.hours(), p.totalKwh(), p.tempF(), r180, 3.0, 2.2);
        ParityRunner.assertTrue(((Number) hp.get("added_monthly_cost")).doubleValue() >= 0.0, "heat pump non-negative cost");

        ParityRunner.assertThrows(IllegalArgumentException.class,
                () -> WhatIfScenarios.solarScenario(p.hours(), p.totalKwh(), r180, 0.0, 11L),
                "non-positive solar rejected");
        ParityRunner.assertThrows(IllegalArgumentException.class,
                () -> WhatIfScenarios.evScenario(p.hours(), p.totalKwh(), r180, -5.0, 0.30),
                "negative miles rejected");
    }

    public static void weatherModelCompleteDaysAndBoundedOls() {
        List<LocalDateTime> ts = new ArrayList<>();
        List<Double> load = new ArrayList<>();
        List<Double> temp = new ArrayList<>();
        double[] dailyTemps = {45.0, 50.0, 55.0, 65.0, 75.0, 80.0, 85.0, 60.0};
        LocalDate start = LocalDate.of(2026, 7, 1);
        for (int d = 0; d < dailyTemps.length; d++) {
            double cdd = Math.max(dailyTemps[d] - 65.0, 0.0);
            double hdd = Math.max(65.0 - dailyTemps[d], 0.0);
            double dayKwh = 12.0 + 1.5 * cdd + 0.8 * hdd;
            for (int h = 0; h < 24; h++) {
                ts.add(start.plusDays(d).atTime(h, 0));
                load.add(dayKwh / 24.0);
                temp.add(dailyTemps[d]);
            }
        }
        // Add an incomplete trailing day (should be ignored).
        for (int h = 0; h < 5; h++) {
            ts.add(start.plusDays(dailyTemps.length).atTime(h, 0));
            load.add(1.0);
            temp.add(90.0);
        }

        double[] loadArr = load.stream().mapToDouble(Double::doubleValue).toArray();
        double[] tempArr = temp.stream().mapToDouble(Double::doubleValue).toArray();
        WeatherModel.SensitivityResult res = WeatherModel.temperatureSensitivity(ts, loadArr, ts, tempArr);
        ParityRunner.assertEquals(8, res.daysUsed(), "incomplete day dropped");
        ParityRunner.assertApprox(12.0, res.baseKwhPerDay(), 1e-6, "base kWh/day exact");
        ParityRunner.assertApprox(1.5, res.coolingKwhPerCdd(), 1e-6, "cooling slope exact");
        ParityRunner.assertApprox(0.8, res.heatingKwhPerHdd(), 1e-6, "heating slope exact");
        ParityRunner.assertApprox(1.0, res.rSquared(), 1e-6, "R^2 exact");

        // Fewer than 4 overlapping days must throw.
        List<LocalDateTime> shortTs = ts.subList(0, 48);
        double[] shortLoad = new double[48];
        double[] shortTemp = new double[48];
        for (int i = 0; i < 48; i++) {
            shortLoad[i] = loadArr[i];
            shortTemp[i] = tempArr[i];
        }
        ParityRunner.assertThrows(IllegalArgumentException.class,
                () -> WeatherModel.temperatureSensitivity(shortTs, shortLoad, shortTs, shortTemp),
                "fewer than 4 complete days rejected");
    }

    public static void taskSchedulerMatchesBruteForceAndCertifies() {
        double[] prices = {0.10, 0.10, 0.30, 0.40, 0.35, 0.12, 0.10, 0.08};
        TariffPolicy policy = new TariffPolicy("test-tou-8", prices, 1.0);
        double[] base = {1.0, 1.0, 1.5, 2.0, 1.5, 1.0, 1.0, 0.5};

        TaskScheduler.TaskSpec dishwasher = new TaskScheduler.TaskSpec(
                "dishwasher", 1.2, "measured", 2, 0, 8, false, Set.of(0), "kitchen", false, 2, 0.10, 0.1);
        TaskScheduler.TaskSpec evTopup = new TaskScheduler.TaskSpec(
                "ev", 2.0, "declared", 2, 0, 8, true, Set.of(0), "garage", false, 3, 0.05, 0.2);
        TaskScheduler.TaskSpec fridgeDefrost = new TaskScheduler.TaskSpec(
                "defrost", 0.5, "measured", 1, 2, 4, false, null, "kitchen", true, 2, 0.0, 0.0);

        TaskScheduler.HouseholdLimits limits = new TaskScheduler.HouseholdLimits(
                4.2, Map.of("kitchen", 2.0, "garage", 3.0));
        TaskScheduler.SchedulingProblem problem = new TaskScheduler.SchedulingProblem(
                List.of(dishwasher, evTopup, fridgeDefrost), policy, base, limits, 0, null, true);

        TaskScheduler.EndToEndEvaluation eval = TaskScheduler.evaluateEndToEnd(problem, new double[] {0.8, 1.0, 1.2});
        Double oracle = TaskScheduler.bruteForceObjective(problem);

        ParityRunner.assertTrue(oracle != null, "oracle found optimum");
        ParityRunner.assertApprox(oracle, eval.result().objectiveUsd(), 1e-9, "branch-and-bound matches brute-force oracle");
        ParityRunner.assertTrue(eval.certificate().valid(), "certificate valid: " + eval.certificate().violations());
        ParityRunner.assertEquals("proven_optimal", eval.result().optimality(), "optimality label");
        ParityRunner.assertEquals("bound_only_not_a_schedule", eval.bound().optimality(), "bound label");
        ParityRunner.assertEquals("calculated_not_measured", eval.result().savingsStatus(), "savings label");
        ParityRunner.assertTrue(eval.boundGapUsd() >= -1e-9, "schedule cost >= lower bound");
        ParityRunner.assertEquals(3, eval.scenarios().size(), "3 price sensitivity scenarios");

        Map<String, Object> payload = TaskScheduler.schedulePayload(problem, eval);
        ParityRunner.assertEquals("calculated_not_measured", payload.get("savings_status"), "payload savings status");

        // Tampered placement must fail certificate.
        Map<String, List<Integer>> badPlacements = new LinkedHashMap<>(eval.result().placements());
        badPlacements.put("defrost", List.of(5));
        TaskScheduler.ScheduleResult tampered = new TaskScheduler.ScheduleResult(
                badPlacements, eval.result().startSlots(), eval.result().objectiveUsd(),
                eval.result().incrementalCostUsd(), eval.result().baseCostUsd(), eval.result().totalCostUsd(),
                eval.result().baselineCostUsd(), eval.result().calculatedSavingsUsd(),
                eval.result().declaredInconvenienceUsd(), eval.result().optedOutTasks(),
                eval.result().baseLoadKw(), eval.result().tariffPolicyId(), eval.result().tariffFingerprint(),
                eval.result().solveTimeS(), eval.result().powerUncertaintyFraction(),
                eval.result().optimality(), eval.result().savingsStatus());
        TaskScheduler.ScheduleCertificate badCert = TaskScheduler.verifySchedule(problem, tampered);
        ParityRunner.assertTrue(!badCert.valid(), "tampered opt-out task rejected by certificate");

        // Exceeding circuit cap must throw InfeasibleScheduleException.
        TaskScheduler.HouseholdLimits impossible = new TaskScheduler.HouseholdLimits(10.0, Map.of("garage", 1.0));
        TaskScheduler.SchedulingProblem badProblem = new TaskScheduler.SchedulingProblem(
                List.of(evTopup), policy, base, impossible, 0, null, false);
        ParityRunner.assertThrows(TaskScheduler.InfeasibleScheduleException.class,
                () -> TaskScheduler.solveSchedule(badProblem),
                "circuit cap breach throws InfeasibleScheduleException");
    }

    public static void tariffPolicyHelpersMatchPython() {
        TariffPolicy flat = TariffPolicy.flatPolicy("flat-test", 0.22, 4, 0.5);
        ParityRunner.assertEquals(4, flat.slots(), "flat slots");
        ParityRunner.assertApprox(0.22 * 4 * 0.5, flat.costUsd(new double[] {1, 1, 1, 1}), 1e-12, "flat cost");
        ParityRunner.assertApprox(0.22 * 2 * 0.5,
                flat.incrementalCostUsd(new double[] {1, 1, 1, 1}, new double[] {0, 2, 0, 0}),
                1e-12, "incremental cost");

        List<LocalDateTime> stamps = List.of(
                LocalDateTime.of(2026, 7, 1, 15, 0),
                LocalDateTime.of(2026, 7, 1, 16, 0));
        TariffPolicy r194 = TariffPolicy.rate194Policy(stamps, 0.10);
        ParityRunner.assertTrue(r194.policyId().contains("pseg-rate194-published-approx-supply-0.1"), "policy id format");
        ParityRunner.assertApprox(1.0, r194.slotHours(), 1e-12, "inferred 1h slot");
        TariffPolicy.assertSamePolicy(r194, r194);
        ParityRunner.assertThrows(TariffPolicy.TariffPolicyMismatchException.class,
                () -> TariffPolicy.assertSamePolicy(flat, r194),
                "mismatched policy rejected");
    }

    @SuppressWarnings("unchecked")
    public static void allFiveNewCliCommandsWork() throws Exception {
        Path tmpDir = Files.createTempDirectory("ww_cli_test");
        try {
            // 1. insights
            String insightsOut = captureRun("insights");
            ParityRunner.assertTrue(insightsOut.contains("0.005136"), "insights includes $0.005136");
            ParityRunner.assertTrue(insightsOut.contains("0.004927"), "insights includes $0.004927");

            // 2. analyze
            Path analysisPath = tmpDir.resolve("analysis.json");
            String analyzeOut = captureRun("analyze", "--root", ".", "--out", analysisPath.toString());
            ParityRunner.assertTrue(analyzeOut.contains("Wrote "), "analyze prints Wrote");
            Map<String, Object> analysis = JsonValue.parseObject(Files.readString(analysisPath, StandardCharsets.UTF_8));
            Map<String, Object> rec = (Map<String, Object>) analysis.get("reconciliation");
            ParityRunner.assertApprox(0.005136, ((Number) rec.get("csv_rounded_line_max_abs_err_usd")).doubleValue(), 1e-6,
                    "analyze preserves exact $0.005136");
            ParityRunner.assertApprox(0.004927, ((Number) rec.get("per_kwh_recomputed_max_abs_err_usd")).doubleValue(), 1e-6,
                    "analyze preserves exact $0.004927");

            // Prepare temp CSVs and tariff JSONs for household / explain-bill / tariff-choice.
            Path baseCsv = tmpDir.resolve("base.csv");
            Path currCsv = tmpDir.resolve("curr.csv");
            Path flatJson = tmpDir.resolve("flat.json");
            Path touJson = tmpDir.resolve("tou.json");
            Files.writeString(baseCsv,
                    "timestamp,kwh\n2026-01-05T10:00:00,1.0\n2026-01-05T16:00:00,2.0\n",
                    StandardCharsets.UTF_8);
            Files.writeString(currCsv,
                    "timestamp,kwh\n2026-02-05T10:00:00,1.5\n2026-02-05T16:00:00,2.5\n",
                    StandardCharsets.UTF_8);
            Files.writeString(flatJson,
                    "{\"name\":\"flat-a\",\"kind\":\"flat\",\"price_per_kwh\":0.20,\"daily_fixed_usd\":0.50}",
                    StandardCharsets.UTF_8);
            Files.writeString(touJson,
                    "{\"name\":\"flat-b\",\"kind\":\"flat\",\"price_per_kwh\":0.25,\"daily_fixed_usd\":0.40}",
                    StandardCharsets.UTF_8);

            // 3. household
            String hhOut = captureRun("household", "--id", "home-1",
                    "--intervals", baseCsv.toString(), "--tariff-json", flatJson.toString(), "--provenance", "demo");
            Map<String, Object> hh = JsonValue.parseObject(hhOut);
            ParityRunner.assertEquals("home-1", hh.get("household_id"), "household id");
            ParityRunner.assertApprox(1.10, ((Number) hh.get("modeled_bill_usd")).doubleValue(), 1e-9, "3*0.20 + 0.50");

            // 4. explain-bill
            String expOut = captureRun("explain-bill",
                    "--baseline-intervals", baseCsv.toString(),
                    "--current-intervals", currCsv.toString(),
                    "--tariff-json", flatJson.toString(),
                    "--provenance", "demo");
            Map<String, Object> exp = JsonValue.parseObject(expOut);
            ParityRunner.assertApprox(0.20, ((Number) exp.get("bill_change_usd")).doubleValue(), 1e-9, "1 extra kWh * 0.20");
            ParityRunner.assertApprox(0.0, ((Number) exp.get("residual_usd")).doubleValue(), 1e-9, "exact decomposition");

            // 5. tariff-choice
            String chOut = captureRun("tariff-choice",
                    "--intervals", baseCsv.toString(),
                    "--current-tariff-json", flatJson.toString(),
                    "--candidate-tariff-json", touJson.toString(),
                    "--provenance", "demo");
            Map<String, Object> ch = JsonValue.parseObject(chOut);
            ParityRunner.assertEquals("unverified", ch.get("guard_status"), "no bills -> unverified");
            ParityRunner.assertEquals("flat-a", ch.get("recommended"), "flat-a cheaper than flat-b");
        } finally {
            try (var stream = Files.walk(tmpDir)) {
                stream.sorted((a, b) -> b.compareTo(a)).forEach(p -> p.toFile().delete());
            }
        }
    }

    private static String captureRun(String... args) throws Exception {
        PrintStream orig = System.out;
        ByteArrayOutputStream buf = new ByteArrayOutputStream();
        try {
            System.setOut(new PrintStream(buf, true, StandardCharsets.UTF_8));
            int code = WattWiseCli.run(args);
            ParityRunner.assertEquals(0, code, "CLI exit code 0 for " + String.join(" ", args));
            return buf.toString(StandardCharsets.UTF_8);
        } finally {
            System.setOut(orig);
        }
    }
}
