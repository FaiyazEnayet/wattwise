package com.wattwise;

import com.wattwise.rates.BillReconciler;
import com.wattwise.rates.FederalHolidays;
import com.wattwise.rates.Rate180;
import com.wattwise.rates.Rate194;
import com.wattwise.rates.Rate194History;
import com.wattwise.rates.TariffSchedule;
import com.wattwise.registry.JsonValue;
import java.math.BigDecimal;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.util.List;
import java.util.Map;
import java.util.Set;

/** Parity tests for FederalHolidays, Rate180, Rate194, Rate194History, BillReconciler, and TariffSchedule. */
public final class RatesAndReconciliationParityTest {
    private static Path repoRoot() {
        return Files.exists(Path.of("demo/pseg_rates_detailed.csv")) ? Path.of(".") : Path.of("..");
    }

    public static void federalHolidays2026Exact() {
        Set<LocalDate> actual = FederalHolidays.forYear(2026);
        Set<LocalDate> expected = Set.of(
                LocalDate.of(2026, 1, 1), LocalDate.of(2026, 1, 19), LocalDate.of(2026, 2, 16),
                LocalDate.of(2026, 5, 25), LocalDate.of(2026, 6, 19), LocalDate.of(2026, 7, 3),
                LocalDate.of(2026, 9, 7), LocalDate.of(2026, 10, 12), LocalDate.of(2026, 11, 11),
                LocalDate.of(2026, 11, 26), LocalDate.of(2026, 12, 25));
        ParityRunner.assertEquals(expected, actual, "2026 federal holidays");
        ParityRunner.assertTrue(!FederalHolidays.isPeakHour(LocalDateTime.of(2026, 7, 3, 16, 0)),
                "Independence Day observed must not be peak");
        ParityRunner.assertTrue(FederalHolidays.isPeakHour(LocalDateTime.of(2026, 7, 6, 16, 0)),
                "Regular summer Monday 4pm must be peak");
    }

    public static void rate180IncrementalSummerTier() {
        Rate180 r = new Rate180(0.1392);
        // Crossing 250 kWh in summer must not reprice the first 250 kWh.
        double at250 = r.energyCharge(250.0, true);
        double at300 = r.energyCharge(300.0, true);
        ParityRunner.assertApprox(250.0 * (0.1021 + 0.1392), at250, 1e-9, "Rate180 250 kWh summer");
        ParityRunner.assertApprox(50.0 * (0.1294 + 0.1392), at300 - at250, 1e-9, "Rate180 incremental 50 kWh");
        ParityRunner.assertApprox(30 * 0.54, r.fixedCharge(30), 1e-9, "Rate180 fixed charge");
    }

    public static void rate194PublishedApproximation() {
        Rate194 r = new Rate194(0.1392);
        double summerPeak = r.marginalPrice(LocalDateTime.of(2026, 7, 15, 16, 0));
        double summerOff = r.marginalPrice(LocalDateTime.of(2026, 7, 15, 10, 0));
        ParityRunner.assertApprox(0.2127 + 1.9465 * 0.1392, summerPeak, 1e-9, "Rate194 summer peak");
        ParityRunner.assertApprox(0.1049 + 0.83 * 0.1392, summerOff, 1e-9, "Rate194 summer offpeak");
    }

    public static void reconciliationPreservesExact005136And004927() throws Exception {
        Rate194History history = new Rate194History(repoRoot().resolve("demo/pseg_rates_detailed.csv"));
        BillReconciler.ReconciliationSummary summary = BillReconciler.reconcile(history);
        ParityRunner.assertEquals(13, summary.periodCount(), "13 detailed PSEG bills");
        ParityRunner.assertApprox(0.005136, summary.maxCsvLineErrorUsd(), 1e-6,
                "CSV rounded dollar lines max error ($0.005136)");
        ParityRunner.assertApprox(0.004927, summary.maxPerKwhErrorUsd(), 1e-6,
                "Rate194History per-kWh max error ($0.004927)");
        ParityRunner.assertEquals("2026-04-06", summary.worstPerKwhBillDate(),
                "Worst per-kWh period date");
    }

    public static void rate194HistoryScalingDoublesAndHalves() throws Exception {
        Rate194History history = new Rate194History(repoRoot().resolve("demo/pseg_rates_detailed.csv"));
        // 2026-10-07 period: 320 kWh (39 peak, 281 offpeak), bill $109.01
        double doubled = history.billFor("2026-10-07", 78.0, 562.0);
        double halved = history.billFor("2026-10-07", 19.5, 140.5);
        ParityRunner.assertApprox(200.02, doubled, 0.02, "Doubled usage scales MFC/DER/taxes");
        ParityRunner.assertApprox(63.50, halved, 0.02, "Halved usage scales MFC/DER/taxes");
    }

    @SuppressWarnings("unchecked")
    public static void tariffScheduleMatchesGoldenVectors() throws Exception {
        TariffSchedule schedule = TariffSchedule.load(repoRoot().resolve("src/wattwise/tariff_schedule.json"));
        Map<String, Object> golden = JsonValue.parseObject(
                Files.readString(repoRoot().resolve("tests/fixtures/tariff_golden.json"), StandardCharsets.UTF_8));
        List<Object> fixtures = (List<Object>) golden.get("fixtures");
        int checked = 0;
        for (Object item : fixtures) {
            Map<String, Object> fx = (Map<String, Object>) item;
            String id = String.valueOf(fx.get("id"));
            String plan = String.valueOf(fx.get("plan"));
            LocalDateTime ts = LocalDateTime.parse(String.valueOf(fx.get("timestamp")));
            BigDecimal supply = new BigDecimal(String.valueOf(fx.get("supply_usd_per_kwh")));
            BigDecimal expected = new BigDecimal(String.valueOf(fx.get("expected_price_usd_per_kwh")));
            BigDecimal actual = schedule.pricePerKwh(plan, ts, supply, false);
            ParityRunner.assertTrue(actual.compareTo(expected) == 0,
                    "Golden vector " + id + " expected=" + expected + " actual=" + actual);
            checked++;
        }
        ParityRunner.assertTrue(checked >= 10, "Expected at least 10 golden vectors checked");
    }
}
