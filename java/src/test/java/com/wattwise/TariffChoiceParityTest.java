package com.wattwise;

import com.wattwise.choice.TariffChoice;
import com.wattwise.data.Tariff;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.List;

/** Parity tests for TariffChoice reproduction guard, coverage accounting, regret, and bootstrap. */
public final class TariffChoiceParityTest {
    private static Tariff flatTariff(String name, double price, double dailyFixed) {
        return new Tariff() {
            @Override public String name() { return name; }
            @Override public double marginalPrice(LocalDateTime ts) { return price; }
            @Override public double fixedCharge(int days) { return days * dailyFixed; }
        };
    }

    private static List<TariffChoice.Interval> hourlySpan(LocalDate start, int days, double kwh) {
        List<TariffChoice.Interval> out = new ArrayList<>();
        LocalDateTime cur = start.atStartOfDay();
        LocalDateTime end = start.plusDays(days).atStartOfDay();
        while (cur.isBefore(end)) {
            out.add(new TariffChoice.Interval(cur, kwh));
            cur = cur.plusHours(1);
        }
        return out;
    }

    public static void tariffChoiceGuardPassFailUnverified() {
        List<TariffChoice.Interval> iv = hourlySpan(LocalDate.of(2026, 1, 1), 3, 1.0);
        Tariff current = flatTariff("Current", 0.30, 0.50);
        Tariff cheaper = flatTariff("Cheaper", 0.20, 0.50);

        // Exact billed total for 3 days = 72 kWh * 0.30 + 3 * 0.50 = 23.10
        List<TariffChoice.Bill> exactBill = List.of(
                new TariffChoice.Bill(LocalDate.of(2026, 1, 1), LocalDate.of(2026, 1, 4), 72.0, 23.10));
        TariffChoice.Report pass = TariffChoice.compareTariffs(
                iv, List.of(current, cheaper), 0, exactBill, 0.01, 500, 20261228L);
        ParityRunner.assertEquals("passed", pass.guard().status(), "Guard passes on exact bill");
        ParityRunner.assertEquals("Cheaper", pass.recommendation(), "Recommends cheaper plan");

        List<TariffChoice.Bill> wrongBill = List.of(
                new TariffChoice.Bill(LocalDate.of(2026, 1, 1), LocalDate.of(2026, 1, 4), 72.0, 25.00));
        TariffChoice.Report fail = TariffChoice.compareTariffs(
                iv, List.of(current, cheaper), 0, wrongBill, 0.01, 500, 20261228L);
        ParityRunner.assertEquals("failed", fail.guard().status(), "Guard fails on mismatched bill");
        ParityRunner.assertEquals(null, fail.recommendation(), "Withholds recommendation when guard fails");

        TariffChoice.Report unver = TariffChoice.compareTariffs(
                iv, List.of(current, cheaper), 0, null, 0.01, 500, 20261228L);
        ParityRunner.assertEquals("unverified", unver.guard().status(), "No bills -> unverified");
    }

    public static void tariffChoiceCoverageRegretAndBootstrap() {
        // 3 full days + 1 partial day excluded
        List<TariffChoice.Interval> iv = hourlySpan(LocalDate.of(2026, 4, 1), 3, 1.0);
        Tariff a = flatTariff("PlanA", 0.30, 0.50);
        Tariff b = flatTariff("PlanB", 0.20, 0.50);
        List<TariffChoice.Bill> bills = List.of(
                new TariffChoice.Bill(LocalDate.of(2026, 4, 1), LocalDate.of(2026, 4, 2), 24.0, 7.70),
                new TariffChoice.Bill(LocalDate.of(2026, 4, 2), LocalDate.of(2026, 4, 3), 24.0, 7.70),
                new TariffChoice.Bill(LocalDate.of(2026, 4, 3), LocalDate.of(2026, 4, 4), 24.0, 7.70),
                new TariffChoice.Bill(LocalDate.of(2026, 4, 4), LocalDate.of(2026, 4, 5), 24.0, 7.70));
        TariffChoice.Report rep = TariffChoice.compareTariffs(
                iv, List.of(a, b), 0, bills, 0.01, 200, 20261228L);
        ParityRunner.assertEquals(3, rep.scoredPeriods(), "3 fully covered periods scored");
        ParityRunner.assertEquals(1, rep.excludedPeriods(), "1 uncovered period excluded");
        ParityRunner.assertEquals("PlanB", rep.minimaxRegretTariff(), "Minimax regret winner");
        ParityRunner.assertEquals(3, rep.looWinnerUnchanged(), "LOO stable across all 3 periods");
        ParityRunner.assertTrue(rep.bootstrap() != null, "Bootstrap runs for >= 3 periods");
        ParityRunner.assertApprox(1.0, rep.bootstrap().winnerFrequency().get("PlanB"), 1e-12,
                "PlanB wins 100% of resamples");
    }
}
