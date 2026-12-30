package com.wattwise.cli;

import com.wattwise.espi.EspiAudit;
import com.wattwise.measured.MeasuredData;
import com.wattwise.rates.BillReconciler;
import com.wattwise.rates.Rate194;
import com.wattwise.rates.Rate194History;
import com.wattwise.rates.TariffSchedule;
import com.wattwise.registry.JsonValue;
import com.wattwise.registry.TariffRegistryValidator;
import com.wattwise.report.DecisionReportBuilder;
import com.wattwise.tariff.TariffSweep;
import java.math.BigDecimal;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDateTime;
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
                  wattwise reconcile [--csv demo/pseg_rates_detailed.csv] [--json]
                  wattwise validate-tariff [--kind auto|schedule|registry] [--json] <file...>
                  wattwise audit-bill --xml <file> [--billed-usd <amt>] [--tz America/New_York] [--tolerance 0.01] [--json]
                  wattwise golden-check [--schedule src/wattwise/tariff_schedule.json] [--golden tests/fixtures/tariff_golden.json]
                  wattwise report-summary [--bills demo/pseg_bills.csv] [--details demo/pseg_rates_detailed.csv]
                  wattwise measured-summary [--bills demo/pseg_bills.csv]
                  wattwise supply-grid [--details demo/pseg_rates_detailed.csv]
                """);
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
}
