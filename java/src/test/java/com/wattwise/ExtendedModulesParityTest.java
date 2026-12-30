package com.wattwise;

import com.wattwise.anomalies.AnomalyDetector;
import com.wattwise.calibration.Calibration;
import com.wattwise.disagg.Disaggregator;
import com.wattwise.explain.BillExplainer;
import com.wattwise.forecast.BillForecaster;
import com.wattwise.household.Household;
import com.wattwise.insights.InsightsEngine;
import com.wattwise.rates.Rate194;
import com.wattwise.rates.Rate194History;
import com.wattwise.weather.WeatherSensitivity;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.time.ZoneId;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/** Parity tests for BillExplainer, Household, Disaggregator, AnomalyDetector, InsightsEngine, Calibration, WeatherSensitivity, and BillForecaster. */
public final class ExtendedModulesParityTest {
    private static Path repoRoot() {
        return Files.exists(Path.of("demo/pseg_rates_detailed.csv")) ? Path.of(".") : Path.of("..");
    }

    public static void billExplainerFiveFactorShapleyExact() {
        Rate194 baseTariff = new Rate194(0.13);
        Rate194 curTariff = new Rate194(0.15);
        List<BillExplainer.Interval> base = new ArrayList<>();
        List<BillExplainer.Interval> cur = new ArrayList<>();
        LocalDateTime bStart = LocalDateTime.of(2026, 7, 6, 0, 0);
        LocalDateTime cStart = LocalDateTime.of(2026, 8, 3, 0, 0);
        for (int h = 0; h < 24; h++) {
            base.add(new BillExplainer.Interval(bStart.plusHours(h), h >= 15 && h < 19 ? 2.0 : 1.0));
            cur.add(new BillExplainer.Interval(cStart.plusHours(h), h >= 15 && h < 19 ? 3.0 : 1.1));
        }
        BillExplainer.Explanation exp = BillExplainer.explainBillChange(base, cur, baseTariff, curTariff, 1, 1);
        ParityRunner.assertApprox(0.0, exp.reconciliationResidualUsd(), 1e-10,
                "5-factor Shapley contributions must sum exactly to bill delta");
        ParityRunner.assertTrue(exp.shapleyUsd().size() == 5, "Must produce 5 named factors");
        ParityRunner.assertTrue(exp.billDeltaUsd() > 0.0, "Higher usage and supply rate must increase bill");
    }

    public static void billExplainerFourFactorShapleyExact() {
        BillExplainer.FourFactorExplanation exp = BillExplainer.explainFourFactor(
                300.0, 0.15, 0.45, 0.22, 16.80,
                360.0, 0.20, 0.48, 0.23, 17.36);
        ParityRunner.assertApprox(0.0, exp.reconciliationResidualUsd(), 1e-10,
                "4-factor Shapley contributions must sum exactly to bill delta");
    }

    public static void householdTariffConfigAndDstCoverage() {
        Map<String, Object> flatSpec = Map.of(
                "kind", "flat", "name", "My Flat", "price_per_kwh", 0.24, "daily_fixed_usd", 0.50);
        var flat = Household.tariffFromSpec(flatSpec);
        ParityRunner.assertEquals("My Flat", flat.name(), "Flat tariff name");
        ParityRunner.assertApprox(0.24, flat.marginalPrice(LocalDateTime.of(2026, 7, 1, 16, 0)), 1e-12, "Flat price");
        ParityRunner.assertThrows(Household.SchemaException.class,
                () -> Household.tariffFromSpec(Map.of("kind", "flat", "name", "Bad", "price_per_kwh", "0.24")),
                "String rate must be rejected without coercion");

        // Spring-forward day 2026-03-08 in America/New_York has 92 fifteen-minute slots (23 hours).
        List<Household.Interval> springDay = new ArrayList<>();
        LocalDateTime cursor = LocalDateTime.of(2026, 3, 8, 0, 0);
        for (int i = 0; i < 92; i++) {
            springDay.add(new Household.Interval(cursor.plusMinutes(15L * i), 0.25));
        }
        Household.CoverageReport cov = Household.intervalCoverage(
                springDay, LocalDate.of(2026, 3, 8), LocalDate.of(2026, 3, 9), ZoneId.of("America/New_York"));
        ParityRunner.assertEquals(92, cov.expectedSlots(), "Spring-forward day has 92 15-min slots");
        ParityRunner.assertTrue(cov.complete(), "92 slots on spring-forward day is complete");
    }

    public static void disaggregatorNnlsRecoversExactComponents() {
        Map<String, double[]> shapes = Disaggregator.defaultShapes();
        double[] base = shapes.get("baseload");
        double[] hvac = shapes.get("hvac");
        double[] day = new double[24];
        for (int h = 0; h < 24; h++) day[h] = 12.0 * base[h] + 8.0 * hvac[h];
        Disaggregator.DisaggResult res = Disaggregator.disaggregateDay(day, shapes);
        ParityRunner.assertApprox(12.0, res.attributionKwh().get("baseload"), 1e-6, "Baseload recovered");
        ParityRunner.assertApprox(8.0, res.attributionKwh().get("hvac"), 1e-6, "HVAC recovered");
        ParityRunner.assertApprox(0.0, res.rmseKwh(), 1e-6, "Near-zero reconstruction RMSE");
    }

    public static void anomalyDetectorFlagsHighWeekdayAndExplains() {
        List<Disaggregator.HourlyReading> hourly = new ArrayList<>();
        LocalDate start = LocalDate.of(2026, 1, 5); // Monday
        for (int w = 0; w < 18; w++) {
            LocalDate d = start.plusWeeks(w);
            double mult = (w == 17) ? 3.5 : (1.0 + 0.03 * (w % 3));
            for (int h = 0; h < 24; h++) {
                double val = (h >= 12 && h < 18) ? 0.6 * mult : 0.4;
                hourly.add(new Disaggregator.HourlyReading(d.atTime(h, 0), val));
            }
        }
        List<AnomalyDetector.Anomaly> flags = AnomalyDetector.dailyAnomalies(hourly, 2.5, 14);
        ParityRunner.assertEquals(1, flags.size(), "Flags the single hot Monday");
        ParityRunner.assertEquals(start.plusWeeks(17), flags.get(0).date(), "Flags week 17 Monday");
        double[] baseline = new double[24];
        for (int h = 0; h < 24; h++) baseline[h] = (h >= 12 && h < 18) ? 0.62 : 0.4;
        List<Disaggregator.HourlyReading> hotDay = hourly.subList(hourly.size() - 24, hourly.size());
        AnomalyDetector.AnomalyExplanation exp = AnomalyDetector.explainAnomaly(
                hotDay, start.plusWeeks(17), Disaggregator.defaultShapes(), baseline);
        ParityRunner.assertTrue(exp.excessKwh() > 5.0, "Excess kWh computed");
        ParityRunner.assertTrue(exp.text().contains("ran "), "Human-readable explanation text");
    }

    public static void insightsWhatIfMatchesPythonScaling() throws Exception {
        Rate194History history = new Rate194History(repoRoot().resolve("demo/pseg_rates_detailed.csv"));
        InsightsEngine.WhatIfResult res = InsightsEngine.whatIf(history, "2026-10-07", 0.0, 10.0);
        ParityRunner.assertApprox(9.101225, res.savingsUsd(), 1e-5,
                "10% total cut on 2026-10-07 matches Python $9.101225 saving");
    }

    public static void calibrationScoresAndBandsMatchPython() {
        ParityRunner.assertApprox(4.0, Calibration.intervalScore(10.0, 8.0, 12.0, 0.2), 1e-12, "Covered Winkler score");
        ParityRunner.assertApprox(24.0, Calibration.intervalScore(6.0, 8.0, 12.0, 0.2), 1e-12, "Below Winkler score");
        ParityRunner.assertApprox(1.8, Calibration.pinballLoss(10.0, 8.0, 0.9), 1e-12, "Pinball loss tau=0.9");
        double[] residuals = {-3.0, -1.0, 0.0, 1.0, 2.0, 4.0, -2.0, 1.5, -0.5, 2.5};
        Calibration.Band expQ = Calibration.band("expanding_quantile", residuals, 20.0, 0.2);
        Calibration.Band expC = Calibration.band("expanding_conformal", residuals, 20.0, 0.2);
        ParityRunner.assertApprox(17.9, expQ.lower(), 1e-9, "Expanding quantile lower");
        ParityRunner.assertApprox(22.65, expQ.upper(), 1e-9, "Expanding quantile upper");
        ParityRunner.assertApprox(16.9, expC.lower(), 1e-9, "Expanding conformal lower");
        ParityRunner.assertApprox(23.1, expC.upper(), 1e-9, "Expanding conformal upper");
    }

    public static void weatherSensitivityRecoversNonNegativeSlopes() {
        double[] temps = {50, 55, 60, 65, 70, 75, 80, 85, 72, 68};
        double[] kwh = new double[temps.length];
        for (int i = 0; i < temps.length; i++) {
            double cdd = Math.max(0.0, temps[i] - 65.0);
            double hdd = Math.max(0.0, 65.0 - temps[i]);
            kwh[i] = 10.0 + 0.72 * cdd + 0.15 * hdd;
        }
        WeatherSensitivity.SensitivityResult res = WeatherSensitivity.temperatureSensitivity(kwh, temps);
        ParityRunner.assertApprox(10.0, res.baseKwhPerDay(), 1e-6, "Base load recovered");
        ParityRunner.assertApprox(0.72, res.coolingKwhPerCdd(), 1e-6, "Cooling slope recovered");
        ParityRunner.assertApprox(0.15, res.heatingKwhPerHdd(), 1e-6, "Heating slope recovered");
        ParityRunner.assertApprox(1.0, res.rSquared(), 1e-6, "Perfect R^2 on noiseless data");
    }

    public static void billForecasterAndWeeklyNaive() {
        List<LocalDate> dates = new ArrayList<>();
        double[] kwh = new double[28];
        double[] cdd = new double[28];
        double[] hdd = new double[28];
        LocalDate start = LocalDate.of(2026, 7, 1);
        for (int i = 0; i < 28; i++) {
            dates.add(start.plusDays(i));
            cdd[i] = 5.0 + (i % 5);
            kwh[i] = 12.0 + 0.6 * cdd[i] + ((i % 7 == 5 || i % 7 == 6) ? 2.0 : 0.0);
        }
        BillForecaster fc = new BillForecaster(2).fit(dates, kwh, cdd, hdd);
        List<BillForecaster.DailyForecast> preds = fc.predictDays(dates.subList(21, 28),
                new double[]{5, 6, 7, 8, 9, 5, 6}, new double[7]);
        ParityRunner.assertEquals(7, preds.size(), "Predicts 7 days");
        ParityRunner.assertTrue(preds.get(0).hiKwh() >= preds.get(0).forecastKwh(), "80% band upper >= point");
        double[] naive = BillForecaster.weeklyNaiveForecast(kwh, 7);
        ParityRunner.assertApprox(kwh[21], naive[0], 1e-12, "Weekly naive repeats t-7");
        ParityRunner.assertApprox(0.0, BillForecaster.mae(naive, naive), 1e-12, "MAE self is zero");
    }
}
