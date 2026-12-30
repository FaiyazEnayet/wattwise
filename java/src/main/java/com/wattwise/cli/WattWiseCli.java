package com.wattwise.cli;

import com.wattwise.choice.TariffChoice;
import com.wattwise.data.CsvReader;
import com.wattwise.data.Tariff;
import com.wattwise.espi.EspiAudit;
import com.wattwise.explain.BillExplainer;
import com.wattwise.household.Household;
import com.wattwise.measured.MeasuredData;
import com.wattwise.profile.DemoProfile;
import com.wattwise.rates.BillReconciler;
import com.wattwise.rates.Rate180;
import com.wattwise.rates.Rate194;
import com.wattwise.rates.Rate194History;
import com.wattwise.rates.TariffSchedule;
import com.wattwise.registry.JsonValue;
import com.wattwise.registry.TariffRegistryValidator;
import com.wattwise.report.DecisionReportBuilder;
import com.wattwise.tariff.TariffSweep;
import com.wattwise.whatif.WhatIfScenarios;
import java.io.IOException;
import java.math.BigDecimal;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.time.OffsetDateTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Unified CLI entrypoint for WattWise Java core subcommands. */
public final class WattWiseCli {
    private WattWiseCli() {}

    public static void main(String[] args) throws Exception {
        int code = run(args);
        if (code != 0) {
            System.exit(code);
        }
    }

    public static int run(String[] args) throws Exception {
        if (args.length == 0 || "help".equals(args[0]) || "--help".equals(args[0])) {
            printUsage();
            return 0;
        }
        String cmd = args[0];
        return switch (cmd) {
            case "insights" -> cmdInsights(args);
            case "analyze" -> cmdAnalyze(args);
            case "household" -> cmdHousehold(args);
            case "explain-bill" -> cmdExplainBill(args);
            case "tariff-choice" -> cmdTariffChoice(args);
            case "reconcile" -> cmdReconcile(args);
            case "validate-tariff" -> cmdValidateTariff(args);
            case "audit-bill" -> cmdAuditBill(args);
            case "golden-check" -> cmdGoldenCheck(args);
            case "report-summary" -> cmdReportSummary(args);
            case "measured-summary" -> cmdMeasuredSummary(args);
            case "supply-grid" -> cmdSupplyGrid(args);
            default -> {
                System.err.println("Unknown command: " + cmd);
                printUsage();
                yield 2;
            }
        };
    }

    private static void printUsage() {
        System.out.println("""
                Usage:
                  wattwise insights [--bills demo/pseg_bills.csv] [--details demo/pseg_rates_detailed.csv]
                  wattwise analyze [--root .] [--out demo/analysis.json]
                  wattwise household --id <slug> --intervals <csv> [--format canonical|pseg] [--bills <csv>] [--tariff-json <file> | --tariff pseg-194] [--supply-rate <r>] [--out <file>] [--provenance observed|scenario|demo]
                  wattwise explain-bill --baseline-intervals <csv> --current-intervals <csv> [--format canonical|pseg] [--tariff-json <file> | --baseline-tariff-json <file> --current-tariff-json <file> | --tariff pseg-194] [--supply-rate <r>] [--baseline-days <n>] [--current-days <n>] [--baseline-billed-usd <amt>] [--current-billed-usd <amt>] [--out <file>] [--provenance observed|scenario|demo]
                  wattwise tariff-choice --intervals <csv> [--format canonical|pseg] [--bills <csv>] [--current-tariff-json <file> | --current-tariff pseg-194] [--supply-rate <r>] --candidate-tariff-json <file>... [--tolerance-usd 0.01] [--out <file>] [--provenance observed|scenario|demo]
                  wattwise audit-bill --xml <file> [--billed-usd <amt>] [--tz America/New_York] [--tolerance 0.01] [--json]
                  wattwise validate-tariff [--kind auto|schedule|registry] [--json] <file...>
                  wattwise reconcile [--csv demo/pseg_rates_detailed.csv] [--json]
                  wattwise golden-check [--schedule src/wattwise/tariff_schedule.json] [--golden tests/fixtures/tariff_golden.json]
                  wattwise report-summary [--bills demo/pseg_bills.csv] [--details demo/pseg_rates_detailed.csv]
                  wattwise measured-summary [--bills demo/pseg_bills.csv]
                  wattwise supply-grid [--details demo/pseg_rates_detailed.csv]
                """);
    }

    private static int cmdInsights(String[] args) throws Exception {
        Path billsPath = Path.of(flagValue(args, "--bills", "demo/pseg_bills.csv"));
        Path detailsPath = Path.of(flagValue(args, "--details", "demo/pseg_rates_detailed.csv"));
        MeasuredData.HistorySummary ms = MeasuredData.historySummary(billsPath);
        Rate194History history = new Rate194History(detailsPath);
        BillReconciler.ReconciliationSummary rec = BillReconciler.reconcile(history);

        DemoProfile.ProfileResult demo = DemoProfile.makeDemoProfile();
        Rate180 r180 = new Rate180();
        Map<String, Object> solar = WhatIfScenarios.solarScenario(demo.hours(), demo.totalKwh(), r180, 6.0, 11L);
        Map<String, Object> ev = WhatIfScenarios.evScenario(demo.hours(), demo.totalKwh(), r180, 30.0, 0.30);
        Map<String, Object> hp = WhatIfScenarios.heatPumpScenario(demo.hours(), demo.totalKwh(), demo.tempF(), r180, 3.0, 2.2);

        StringBuilder sb = new StringBuilder();
        sb.append("WattWise Energy Insights Report\n");
        sb.append("1. Measured History: ")
                .append(ms.billedPeriods()).append(" billed periods, total $")
                .append(String.format("%.2f", ms.billsTotalUsd())).append(" (")
                .append(ms.measuredKwhPeriods()).append(" measured kWh periods, ")
                .append(ms.chartEstimatedKwhPeriods()).append(" chart-estimated).\n");
        sb.append("2. Seasonal Range: ")
                .append(String.format("%.0f", ms.seasonalMinKwh())).append(" kWh min to ")
                .append(String.format("%.0f", ms.seasonalMaxKwh())).append(" kWh max (")
                .append(String.format("%.2fx", ms.seasonalRatio())).append(" ratio).\n");
        sb.append("3. Bill Reconciliation (13 detailed bills): CSV rounded lines max err $")
                .append(String.format("%.6f", rec.maxCsvLineErrorUsd())).append(" (").append(rec.worstCsvLineBillDate())
                .append("); per-kWh MFC/DER max err $")
                .append(String.format("%.6f", rec.maxPerKwhErrorUsd())).append(" (").append(rec.worstPerKwhBillDate())
                .append(").\n");
        sb.append("4. What-If (synthetic demo profile, Rate 180): ")
                .append(solar.get("scenario")).append(" saves $").append(solar.get("monthly_saving")).append("/mo; ")
                .append(ev.get("scenario")).append(" adds $").append(ev.get("added_monthly_cost")).append("/mo; ")
                .append(hp.get("scenario")).append(" adds $").append(hp.get("added_monthly_cost")).append("/mo.\n");
        sb.append("5. Cost Drivers: end-use decomposition available via DemoProfile and Disaggregator.\n");
        sb.append("6. Anomalies: hourly anomaly detection available via AnomalyDetector.\n");
        System.out.print(sb.toString());
        return 0;
    }

    private static int cmdAnalyze(String[] args) throws Exception {
        Path root = Path.of(flagValue(args, "--root", "."));
        Path outPath = Path.of(flagValue(args, "--out", "demo/analysis.json"));
        Path billsPath = root.resolve("demo/pseg_bills.csv");
        Path detailsPath = root.resolve("demo/pseg_rates_detailed.csv");
        Map<String, Object> summary = DecisionReportBuilder.buildCoreSummary(billsPath, detailsPath);
        if (outPath.getParent() != null) {
            Files.createDirectories(outPath.getParent());
        }
        String json = JsonValue.stringifyPretty(summary) + "\n";
        Files.writeString(outPath, json, StandardCharsets.UTF_8);
        System.out.println("Wrote " + outPath);
        return 0;
    }

    private static int cmdHousehold(String[] args) throws Exception {
        String id = flagValue(args, "--id", null);
        String intervalsPath = flagValue(args, "--intervals", null);
        if (id == null || intervalsPath == null) {
            System.err.println("household requires --id <slug> and --intervals <csv>");
            return 2;
        }
        String format = flagValue(args, "--format", "canonical");
        String billsPath = flagValue(args, "--bills", null);
        String outPath = flagValue(args, "--out", null);
        String provKind = flagValue(args, "--provenance", "observed");

        Tariff tariff;
        try {
            tariff = resolveTariff(
                    flagValue(args, "--tariff-json", null),
                    flagValue(args, "--tariff", null),
                    parseOptionalDouble(flagValue(args, "--supply-rate", null)),
                    "household");
        } catch (IllegalArgumentException e) {
            System.err.println(e.getMessage());
            return 2;
        }

        List<Household.Interval> intervals = loadIntervals(Path.of(intervalsPath), format);
        if (intervals.isEmpty()) {
            System.err.println("household: interval CSV contains no rows");
            return 2;
        }

        double totalKwh = 0.0;
        double modeledEnergy = 0.0;
        LocalDate first = intervals.get(0).timestamp().toLocalDate();
        LocalDate last = intervals.get(intervals.size() - 1).timestamp().toLocalDate();
        for (Household.Interval iv : intervals) {
            totalKwh += iv.kwh();
            modeledEnergy += iv.kwh() * tariff.marginalPrice(iv.timestamp());
            LocalDate d = iv.timestamp().toLocalDate();
            if (d.isBefore(first)) first = d;
            if (d.isAfter(last)) last = d;
        }
        int days = (int) (last.toEpochDay() - first.toEpochDay()) + 1;
        double modeledBill = modeledEnergy + tariff.fixedCharge(days);

        Map<String, Object> report = new LinkedHashMap<>();
        report.put("schema", "wattwise-household/1");
        report.put("household_id", id);
        report.put("tariff", tariff.name());
        report.put("interval_count", intervals.size());
        report.put("period_start", first.toString());
        report.put("period_end", last.toString());
        report.put("days", days);
        report.put("total_kwh", totalKwh);
        report.put("modeled_energy_usd", modeledEnergy);
        report.put("modeled_fixed_usd", tariff.fixedCharge(days));
        report.put("modeled_bill_usd", modeledBill);
        if (billsPath != null) {
            List<TariffChoice.Bill> bills = loadBills(Path.of(billsPath));
            report.put("bill_count", bills.size());
        }
        report.put("provenance", provenance(provKind, "wattwise.cli.household"));

        return emitJson(report, outPath);
    }

    private static int cmdExplainBill(String[] args) throws Exception {
        String baseIntervalsPath = flagValue(args, "--baseline-intervals", null);
        String currIntervalsPath = flagValue(args, "--current-intervals", null);
        if (baseIntervalsPath == null || currIntervalsPath == null) {
            System.err.println("explain-bill requires --baseline-intervals and --current-intervals");
            return 2;
        }
        String format = flagValue(args, "--format", "canonical");
        String tariffJson = flagValue(args, "--tariff-json", null);
        String baseTariffJson = flagValue(args, "--baseline-tariff-json", null);
        String currTariffJson = flagValue(args, "--current-tariff-json", null);
        String tariffName = flagValue(args, "--tariff", null);
        Double supplyRate = parseOptionalDouble(flagValue(args, "--supply-rate", null));
        Integer baseDays = parseOptionalInt(flagValue(args, "--baseline-days", null));
        Integer currDays = parseOptionalInt(flagValue(args, "--current-days", null));
        String outPath = flagValue(args, "--out", null);
        String provKind = flagValue(args, "--provenance", "observed");

        boolean perPeriod = baseTariffJson != null || currTariffJson != null;
        if (perPeriod && (tariffJson != null || tariffName != null)) {
            System.err.println("explain-bill: pass either one tariff for both periods or --baseline-tariff-json with --current-tariff-json, not both");
            return 2;
        }
        if (perPeriod && (baseTariffJson == null || currTariffJson == null)) {
            System.err.println("explain-bill: --baseline-tariff-json and --current-tariff-json must be passed together");
            return 2;
        }
        if (perPeriod && supplyRate != null) {
            System.err.println("explain-bill: --supply-rate only applies with --tariff pseg-194");
            return 2;
        }

        Tariff baseTariff;
        Tariff currTariff;
        try {
            if (perPeriod) {
                baseTariff = Household.loadTariffConfig(Path.of(baseTariffJson));
                currTariff = Household.loadTariffConfig(Path.of(currTariffJson));
            } else {
                baseTariff = resolveTariff(tariffJson, tariffName, supplyRate, "explain-bill");
                currTariff = baseTariff;
            }
        } catch (IllegalArgumentException e) {
            System.err.println(e.getMessage());
            return 2;
        }

        List<BillExplainer.Interval> baseIvs = toExplainerIntervals(loadIntervals(Path.of(baseIntervalsPath), format));
        List<BillExplainer.Interval> currIvs = toExplainerIntervals(loadIntervals(Path.of(currIntervalsPath), format));
        BillExplainer.Explanation exp = BillExplainer.explainBillChange(
                baseIvs, currIvs, baseTariff, currTariff, baseDays, currDays);

        Map<String, Object> out = new LinkedHashMap<>();
        out.put("baseline_bill_usd", exp.baseline().totalUsd());
        out.put("current_bill_usd", exp.current().totalUsd());
        out.put("bill_change_usd", exp.billDeltaUsd());
        out.put("factors_usd", exp.shapleyUsd());
        out.put("residual_usd", exp.reconciliationResidualUsd());
        out.put("provenance", provenance(provKind, "wattwise.cli.explain-bill"));
        return emitJson(out, outPath);
    }

    private static int cmdTariffChoice(String[] args) throws Exception {
        String intervalsPath = flagValue(args, "--intervals", null);
        List<String> candidatePaths = flagValues(args, "--candidate-tariff-json");
        if (intervalsPath == null || candidatePaths.isEmpty()) {
            System.err.println("tariff-choice requires --intervals and at least one --candidate-tariff-json");
            return 2;
        }
        String format = flagValue(args, "--format", "canonical");
        String billsPath = flagValue(args, "--bills", null);
        double tolerance = Double.parseDouble(flagValue(args, "--tolerance-usd", "0.01"));
        String outPath = flagValue(args, "--out", null);
        String provKind = flagValue(args, "--provenance", "observed");

        Tariff current;
        try {
            current = resolveTariff(
                    flagValue(args, "--current-tariff-json", null),
                    flagValue(args, "--current-tariff", null),
                    parseOptionalDouble(flagValue(args, "--supply-rate", null)),
                    "tariff-choice");
        } catch (IllegalArgumentException e) {
            System.err.println(e.getMessage());
            return 2;
        }

        List<Tariff> tariffs = new ArrayList<>();
        tariffs.add(current);
        for (String cp : candidatePaths) {
            tariffs.add(Household.loadTariffConfig(Path.of(cp)));
        }

        List<TariffChoice.Interval> ivs = toChoiceIntervals(loadIntervals(Path.of(intervalsPath), format));
        List<TariffChoice.Bill> bills = billsPath == null ? null : loadBills(Path.of(billsPath));
        TariffChoice.Report rep = TariffChoice.compareTariffs(ivs, tariffs, 0, bills, tolerance, 0, 0L);

        Map<String, Object> out = new LinkedHashMap<>();
        out.put("schema", rep.schema());
        out.put("guard_status", rep.guard().status());
        out.put("guard_max_abs_err_usd", rep.guard().maxAbsErrorUsd());
        out.put("recommended", rep.cheapestTotal());
        out.put("current_tariff", rep.currentTariff());
        out.put("provenance", provenance(provKind, "wattwise.cli.tariff-choice"));
        List<Map<String, Object>> rows = new ArrayList<>();
        for (TariffChoice.TariffRow r : rep.tariffs()) {
            Map<String, Object> rm = new LinkedHashMap<>();
            rm.put("tariff", r.name());
            rm.put("total_usd", r.totalUsd());
            rm.put("delta_vs_current_usd", r.savingsVsCurrentUsd());
            rm.put("max_regret_usd", r.worstPeriodRegretUsd());
            rows.add(rm);
        }
        out.put("tariffs", rows);
        return emitJson(out, outPath);
    }

    private static int cmdReconcile(String[] args) throws Exception {
        String csvPath = flagValue(args, "--csv", "demo/pseg_rates_detailed.csv");
        boolean jsonOut = hasFlag(args, "--json");
        Rate194History history = new Rate194History(Path.of(csvPath));
        BillReconciler.ReconciliationSummary summary = BillReconciler.reconcile(history);

        if (jsonOut) {
            Map<String, Object> out = new LinkedHashMap<>();
            out.put("periods", summary.periodCount());
            out.put("max_csv_line_error_usd", summary.maxCsvLineErrorUsd());
            out.put("worst_csv_line_bill_date", summary.worstCsvLineBillDate());
            out.put("max_per_kwh_error_usd", summary.maxPerKwhErrorUsd());
            out.put("worst_per_kwh_bill_date", summary.worstPerKwhBillDate());
            System.out.println(JsonValue.stringifyPretty(out));
        } else {
            System.out.printf("Periods reconciled: %d%n", summary.periodCount());
            System.out.printf("CSV rounded dollar lines max error: $%.6f (%s)%n",
                    summary.maxCsvLineErrorUsd(), summary.worstCsvLineBillDate());
            System.out.printf("Per-kWh MFC/DER recomputation max error: $%.6f (%s)%n",
                    summary.maxPerKwhErrorUsd(), summary.worstPerKwhBillDate());
        }
        return 0;
    }

    private static int cmdValidateTariff(String[] args) {
        String kind = flagValue(args, "--kind", "auto");
        boolean jsonOut = hasFlag(args, "--json");
        List<String> files = new ArrayList<>();
        for (int i = 1; i < args.length; i++) {
            if ("--kind".equals(args[i])) {
                i++;
                continue;
            }
            if ("--json".equals(args[i])) continue;
            files.add(args[i]);
        }
        if (files.isEmpty()) {
            System.err.println("validate-tariff requires at least one JSON file path");
            return 2;
        }
        boolean failed = false;
        List<Map<String, Object>> results = new ArrayList<>();
        for (String f : files) {
            TariffRegistryValidator.ValidationResult res = TariffRegistryValidator.validateFile(Path.of(f), kind);
            if (!res.valid()) failed = true;
            Map<String, Object> map = new LinkedHashMap<>();
            map.put("path", res.path());
            map.put("valid", res.valid());
            if (res.valid()) {
                map.put("kind", res.kind());
                map.put("id", res.id());
            } else {
                map.put("errors", res.errors());
            }
            results.add(map);
        }
        if (jsonOut) {
            System.out.println(JsonValue.stringifyPretty(results));
        } else {
            for (Map<String, Object> r : results) {
                if (Boolean.TRUE.equals(r.get("valid"))) {
                    System.out.printf("OK   %s (%s: %s)%n", r.get("path"), r.get("kind"), r.get("id"));
                } else {
                    System.err.printf("FAIL %s: %s%n", r.get("path"), r.get("errors"));
                }
            }
        }
        return failed ? 1 : 0;
    }

    private static int cmdAuditBill(String[] args) throws Exception {
        String xmlPath = flagValue(args, "--xml", null);
        if (xmlPath == null) {
            System.err.println("audit-bill requires --xml <file>");
            return 2;
        }
        String billedStr = flagValue(args, "--billed-usd", null);
        Double billedUsd = billedStr == null ? null : Double.parseDouble(billedStr);
        String tz = flagValue(args, "--tz", "America/New_York");
        double tol = Double.parseDouble(flagValue(args, "--tolerance", "0.01"));
        boolean jsonOut = hasFlag(args, "--json");

        String xml = Files.readString(Path.of(xmlPath), StandardCharsets.UTF_8);
        EspiAudit.AuditResult res = EspiAudit.auditBill(xml, new Rate194(), tz, billedUsd, tol);
        if (jsonOut) {
            Map<String, Object> out = new LinkedHashMap<>();
            out.put("schema", res.schema());
            out.put("status", res.status());
            out.put("readings", res.readingCount());
            out.put("total_kwh", res.totalKwh());
            out.put("peak_kwh", res.peakKwh());
            out.put("offpeak_kwh", res.offpeakKwh());
            out.put("modeled_bill_usd", res.modeledBillUsd());
            out.put("actual_billed_usd", res.actualBilledUsd());
            out.put("abs_error_usd", res.absErrorUsd());
            System.out.println(JsonValue.stringifyPretty(out));
        } else {
            System.out.printf("ESPI Bill Audit [%s]: %d readings, %.3f kWh (peak %.3f / offpeak %.3f), modeled $%.2f%n",
                    res.status(), res.readingCount(), res.totalKwh(), res.peakKwh(), res.offpeakKwh(), res.modeledBillUsd());
        }
        return 0;
    }

    @SuppressWarnings("unchecked")
    private static int cmdGoldenCheck(String[] args) throws Exception {
        Path schedulePath = Path.of(flagValue(args, "--schedule", "src/wattwise/tariff_schedule.json"));
        Path goldenPath = Path.of(flagValue(args, "--golden", "tests/fixtures/tariff_golden.json"));
        TariffSchedule schedule = TariffSchedule.load(schedulePath);
        Map<String, Object> golden = JsonValue.parseObject(Files.readString(goldenPath, StandardCharsets.UTF_8));
        List<Object> fixtures = (List<Object>) golden.get("fixtures");
        int passed = 0;
        for (Object item : fixtures) {
            Map<String, Object> fx = (Map<String, Object>) item;
            String id = String.valueOf(fx.get("id"));
            String plan = String.valueOf(fx.get("plan"));
            LocalDateTime ts = LocalDateTime.parse(String.valueOf(fx.get("timestamp")));
            BigDecimal supply = new BigDecimal(String.valueOf(fx.get("supply_usd_per_kwh")));
            BigDecimal expectedPrice = new BigDecimal(String.valueOf(fx.get("expected_price_usd_per_kwh")));
            BigDecimal actualPrice = schedule.pricePerKwh(plan, ts, supply, false);
            if (actualPrice.compareTo(expectedPrice) != 0) {
                System.err.printf("FAIL %s: expected %s got %s%n", id, expectedPrice, actualPrice);
                return 1;
            }
            passed++;
        }
        System.out.printf("Golden check passed: %d/%d vectors exact%n", passed, fixtures.size());
        return 0;
    }

    private static int cmdReportSummary(String[] args) throws Exception {
        Path billsPath = Path.of(flagValue(args, "--bills", "demo/pseg_bills.csv"));
        Path detailsPath = Path.of(flagValue(args, "--details", "demo/pseg_rates_detailed.csv"));
        Map<String, Object> summary = DecisionReportBuilder.buildCoreSummary(billsPath, detailsPath);
        System.out.println(JsonValue.stringifyPretty(summary));
        return 0;
    }

    private static int cmdMeasuredSummary(String[] args) throws Exception {
        Path billsPath = Path.of(flagValue(args, "--bills", "demo/pseg_bills.csv"));
        MeasuredData.HistorySummary ms = MeasuredData.historySummary(billsPath);
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("billed_periods", ms.billedPeriods());
        out.put("bills_total_usd", ms.billsTotalUsd());
        out.put("measured_kwh_periods", ms.measuredKwhPeriods());
        out.put("measured_kwh_total", ms.measuredKwhTotal());
        out.put("chart_estimated_kwh_periods", ms.chartEstimatedKwhPeriods());
        out.put("chart_estimated_kwh_total", ms.chartEstimatedKwhTotal());
        out.put("seasonal_max_kwh", ms.seasonalMaxKwh());
        out.put("seasonal_min_kwh", ms.seasonalMinKwh());
        out.put("seasonal_ratio", ms.seasonalRatio());
        System.out.println(JsonValue.stringifyPretty(out));
        return 0;
    }

    private static int cmdSupplyGrid(String[] args) throws Exception {
        Path detailsPath = Path.of(flagValue(args, "--details", "demo/pseg_rates_detailed.csv"));
        List<Double> grid = TariffSweep.documentedSupplyGrid(detailsPath);
        System.out.println(JsonValue.stringifyPretty(grid));
        return 0;
    }

    private static Tariff resolveTariff(String tariffJson, String tariffName, Double supplyRate, String what)
            throws IOException {
        if (tariffJson != null && tariffName != null) {
            throw new IllegalArgumentException(what + ": pass either --tariff-json or --tariff, not both");
        }
        if (supplyRate != null && !"pseg-194".equals(tariffName)) {
            throw new IllegalArgumentException(what + ": --supply-rate only applies with --tariff pseg-194");
        }
        if (supplyRate != null && (!Double.isFinite(supplyRate) || supplyRate < 0.0)) {
            throw new IllegalArgumentException(what + ": --supply-rate must be finite and nonnegative");
        }
        if (tariffJson != null) {
            return Household.loadTariffConfig(Path.of(tariffJson));
        }
        if ("pseg-194".equals(tariffName)) {
            return supplyRate == null ? new Rate194() : new Rate194(supplyRate);
        }
        if (tariffName != null) {
            throw new IllegalArgumentException(what + ": unsupported built-in tariff " + tariffName);
        }
        throw new IllegalArgumentException(what + " requires --tariff-json or --tariff");
    }

    private static List<Household.Interval> loadIntervals(Path path, String format) throws IOException {
        List<Map<String, String>> rows = CsvReader.read(path);
        List<Household.Interval> out = new ArrayList<>(rows.size());
        for (Map<String, String> row : rows) {
            String tsStr = row.getOrDefault("timestamp", row.getOrDefault("interval_start", row.get("start")));
            String kwhStr = row.getOrDefault("kwh", row.getOrDefault("usage_kwh", row.get("value")));
            if (tsStr == null || kwhStr == null) {
                if ("pseg".equals(format)) {
                    throw new IllegalArgumentException("pseg interval CSV missing timestamp/kwh columns");
                }
                throw new IllegalArgumentException("canonical interval CSV requires timestamp and kwh columns");
            }
            out.add(new Household.Interval(parseDateTime(tsStr.trim()), Double.parseDouble(kwhStr.trim())));
        }
        return out;
    }

    private static List<TariffChoice.Bill> loadBills(Path path) throws IOException {
        List<Map<String, String>> rows = CsvReader.read(path);
        List<TariffChoice.Bill> out = new ArrayList<>(rows.size());
        for (Map<String, String> row : rows) {
            String start = row.getOrDefault("period_start", row.get("start"));
            String end = row.getOrDefault("period_end", row.get("end"));
            if (start == null || end == null) continue;
            Double kwh = parseOptionalDouble(row.get("kwh"));
            Double usd = parseOptionalDouble(row.getOrDefault("bill_usd", row.get("amount_usd")));
            out.add(new TariffChoice.Bill(LocalDate.parse(start.trim()), LocalDate.parse(end.trim()), kwh, usd));
        }
        return out;
    }

    private static List<BillExplainer.Interval> toExplainerIntervals(List<Household.Interval> list) {
        List<BillExplainer.Interval> out = new ArrayList<>(list.size());
        for (Household.Interval iv : list) {
            out.add(new BillExplainer.Interval(iv.timestamp(), iv.kwh()));
        }
        return out;
    }

    private static List<TariffChoice.Interval> toChoiceIntervals(List<Household.Interval> list) {
        List<TariffChoice.Interval> out = new ArrayList<>(list.size());
        for (Household.Interval iv : list) {
            out.add(new TariffChoice.Interval(iv.timestamp(), iv.kwh()));
        }
        return out;
    }

    private static LocalDateTime parseDateTime(String raw) {
        String norm = raw.replace(' ', 'T');
        try {
            return OffsetDateTime.parse(norm, DateTimeFormatter.ISO_OFFSET_DATE_TIME).toLocalDateTime();
        } catch (Exception ignored) {
            return LocalDateTime.parse(norm, DateTimeFormatter.ISO_LOCAL_DATE_TIME);
        }
    }

    private static int emitJson(Object obj, String outPath) throws IOException {
        String text = JsonValue.stringifyPretty(obj) + "\n";
        if (outPath != null) {
            Path p = Path.of(outPath);
            if (p.getParent() != null) {
                Files.createDirectories(p.getParent());
            }
            Files.writeString(p, text, StandardCharsets.UTF_8);
            System.out.println("Wrote " + outPath);
        } else {
            System.out.print(text);
        }
        return 0;
    }

    private static Map<String, Object> provenance(String kind, String source) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("kind", kind);
        m.put("status", "demo".equals(kind) ? "historical" : "current");
        m.put("source", source);
        m.put("note", "Operator-declared provenance of the local input files.");
        return m;
    }

    private static Double parseOptionalDouble(String s) {
        return (s == null || s.trim().isEmpty()) ? null : Double.parseDouble(s.trim());
    }

    private static Integer parseOptionalInt(String s) {
        return (s == null || s.trim().isEmpty()) ? null : Integer.parseInt(s.trim());
    }

    private static boolean hasFlag(String[] args, String flag) {
        for (String a : args) {
            if (flag.equals(a)) return true;
        }
        return false;
    }

    private static String flagValue(String[] args, String flag, String fallback) {
        for (int i = 0; i < args.length - 1; i++) {
            if (flag.equals(args[i])) return args[i + 1];
        }
        return fallback;
    }

    private static List<String> flagValues(String[] args, String flag) {
        List<String> out = new ArrayList<>();
        for (int i = 0; i < args.length - 1; i++) {
            if (flag.equals(args[i])) out.add(args[i + 1]);
        }
        return out;
    }
}
