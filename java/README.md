# WattWise Java Core

Zero-runtime-dependency Java 17 implementation of WattWise's core tariff, reconciliation, switching-regret, Green Button ESPI XML audit, Open Tariff Registry validation, and load-shifting optimization modules.

## Modules

- `com.wattwise.rates.FederalHolidays`: OPM rule-based US federal holidays and peak/summer predicates across arbitrary years.
- `com.wattwise.rates.Rate180`: Optional flat residential rate with incremental 250 kWh summer tier block.
- `com.wattwise.rates.Rate194`: Standard time-of-day residential rate (published approximation).
- `com.wattwise.rates.Rate194History`: Exact per-period measured PSEG LI bill history (`demo/pseg_rates_detailed.csv`) with scaling `billFor` and unrounded `maxError()` (`$0.004927` on `2026-04-06`, within half a cent).
- `com.wattwise.rates.BillReconciler`: Dual-mode reconciliation preserving both CSV rounded dollar line error (`$0.005136`, matching `decision_analysis.reconcile_bills`) and per-kWh MFC/DER recomputation (`$0.004927`, matching `Rate194History.bill_for`).
- `com.wattwise.rates.TariffSchedule`: Canonical versioned schedule loader (`tariff_schedule.json` `2026.1`) with exact `BigDecimal` pricing matching all 30 golden vectors in `tests/fixtures/tariff_golden.json`.
- `com.wattwise.policy.TariffPolicy`: Immutable policy identity with Python-identical SHA-256 fingerprinting and mismatch guards.
- `com.wattwise.optimize.LoadShiftOptimizer`: Bounded energy-conserving load-shifting optimizer and contiguous task scheduler.
- `com.wattwise.choice.TariffChoice`: Switching-regret analyzer with bill-reproduction guard (`passed` / `failed` / `unverified`), coverage accounting, minimax regret, leave-one-period-out stability, break-even scales, and seeded period-block bootstrap.
- `com.wattwise.espi.EspiAudit`: Strict Green Button ESPI XML Atom feed parser (XXE disabled) and deterministic bill-audit engine.
- `com.wattwise.registry.TariffRegistryValidator`: Fail-closed structural and semantic validator for `tariff_schedule.json` and `open-tariff-registry/1` tariff files.
- `com.wattwise.cli.WattWiseCli`: Unified CLI entrypoint (`insights`, `analyze`, `household`, `explain-bill`, `tariff-choice`, `reconcile`, `validate-tariff`, `audit-bill`, `golden-check`, `report-summary`, `measured-summary`, `supply-grid`).

## Build and test

With Maven (Java 17 or 21):

```bash
mvn -f java/pom.xml test
```

With plain JDK 17 (zero external dependencies):

```bash
mkdir -p build/classes
javac --release 17 -d build/classes $(find java/src/main/java java/src/test/java -name '*.java')
java -cp build/classes com.wattwise.ParityRunner
java -cp build/classes com.wattwise.cli.WattWiseCli reconcile
java -cp build/classes com.wattwise.cli.WattWiseCli golden-check
```

## Migration status

Java 17 is the implementation on `main`. The archived Python baseline is available at tag `python-v1`. The browser `calculator/` package (TypeScript) remains intact so the live calculator continues running unchanged.
