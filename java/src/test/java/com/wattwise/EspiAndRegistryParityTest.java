package com.wattwise;

import com.wattwise.espi.EspiAudit;
import com.wattwise.rates.Rate194;
import com.wattwise.registry.JsonValue;
import com.wattwise.registry.TariffRegistryValidator;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

/** Parity tests for Green Button ESPI XML audit and Open Tariff Registry validation. */
public final class EspiAndRegistryParityTest {
    private static Path repoRoot() {
        return Files.exists(Path.of("demo/pseg_rates_detailed.csv")) ? Path.of(".") : Path.of("..");
    }

    public static void espiSampleTouAuditMatchesPython() throws Exception {
        String xml = Files.readString(
                repoRoot().resolve("tests/fixtures/synthetic/espi_sample_tou.xml"), StandardCharsets.UTF_8);
        EspiAudit.AuditResult res = EspiAudit.auditBill(xml, new Rate194(), "America/New_York", 12.34, 0.01);
        ParityRunner.assertEquals("mismatch", res.status(), "ESPI sample billed $12.34 vs modeled $14.19");
        ParityRunner.assertEquals(48, res.readingCount(), "48 hourly ESPI readings");
        ParityRunner.assertApprox(42.3, res.totalKwh(), 1e-6, "Total kWh matches Python");
        ParityRunner.assertApprox(14.4, res.peakKwh(), 1e-6, "Peak kWh matches Python");
        ParityRunner.assertApprox(27.9, res.offpeakKwh(), 1e-6, "Offpeak kWh matches Python");
        ParityRunner.assertApprox(14.194765, res.modeledBillUsd(), 1e-5, "Modeled bill matches Python");
        ParityRunner.assertApprox(1.854765, res.absErrorUsd(), 1e-5, "Absolute error matches Python");
    }

    public static void espiRejectsMalformedDuplicateOverlapNegative() {
        ParityRunner.assertThrows(EspiAudit.InvalidExportException.class,
                () -> EspiAudit.parseIntervals("<feed><unclosed>"),
                "Malformed XML must be rejected");
        String dupXml = """
                <feed xmlns="http://www.w3.org/2005/Atom" xmlns:espi="http://naesb.org/espi">
                  <entry><content><espi:IntervalBlock>
                    <espi:IntervalReading><espi:timePeriod><espi:start>1700000000</espi:start><espi:duration>3600</espi:duration></espi:timePeriod><espi:value>100</espi:value></espi:IntervalReading>
                    <espi:IntervalReading><espi:timePeriod><espi:start>1700000000</espi:start><espi:duration>3600</espi:duration></espi:timePeriod><espi:value>100</espi:value></espi:IntervalReading>
                  </espi:IntervalBlock></content></entry>
                </feed>""";
        ParityRunner.assertThrows(EspiAudit.InvalidExportException.class,
                () -> EspiAudit.parseIntervals(dupXml),
                "Duplicate start epoch must be rejected");

        String negXml = """
                <feed xmlns="http://www.w3.org/2005/Atom" xmlns:espi="http://naesb.org/espi">
                  <entry><content><espi:IntervalBlock>
                    <espi:IntervalReading><espi:timePeriod><espi:start>1700000000</espi:start><espi:duration>3600</espi:duration></espi:timePeriod><espi:value>-5</espi:value></espi:IntervalReading>
                  </espi:IntervalBlock></content></entry>
                </feed>""";
        ParityRunner.assertThrows(EspiAudit.InvalidExportException.class,
                () -> EspiAudit.parseIntervals(negXml),
                "Negative reading must be rejected");
    }

    public static void registryValidatesAllReferenceTariffs() {
        List<String> files = List.of(
                "src/wattwise/tariff_schedule.json",
                "examples/registry/aps-az-tou-demand.json",
                "examples/registry/coned-nyc-el1-tou.json",
                "examples/registry/pge-ca-etou-c.json");
        for (String rel : files) {
            TariffRegistryValidator.ValidationResult res =
                    TariffRegistryValidator.validateFile(repoRoot().resolve(rel), "auto");
            ParityRunner.assertTrue(res.valid(), rel + " should be valid, errors=" + res.errors());
        }
    }

    public static void registryRejectsSemanticViolations() {
        ParityRunner.assertThrows(IllegalArgumentException.class,
                () -> JsonValue.parse("{\"x\": NaN}"),
                "Non-finite JSON NaN must be rejected");
        Map<String, Object> badDates = Map.ofEntries(
                Map.entry("schema", "open-tariff-registry/1"),
                Map.entry("tariff_id", "bad"),
                Map.entry("utility", "Test"),
                Map.entry("plan_name", "Bad"),
                Map.entry("jurisdiction", "US-NY"),
                Map.entry("currency", "USD"),
                Map.entry("timezone", "Invalid/Zone_Name"),
                Map.entry("effective_from", "2026-06-01"),
                Map.entry("effective_to", "2026-01-01"),
                Map.entry("fixed_charges", Map.of("service_usd_per_day", 0.5)),
                Map.entry("seasons", List.of(Map.of("season_id", "s", "months", List.of(1, 2, 3)))),
                Map.entry("tou_windows", List.of(Map.of("window_id", "w", "season_id", "s",
                        "weekdays", List.of(0), "start_hour", 10, "end_hour", 10))),
                Map.entry("provenance", Map.of("retrieved_date", "2026-12-29")));
        ParityRunner.assertThrows(TariffRegistryValidator.TariffRegistryException.class,
                () -> TariffRegistryValidator.validateOpenTariff(badDates),
                "Invalid timezone, inverted dates, missing months, empty hour window must fail closed");
    }
}
