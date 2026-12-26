# Changelog

## Unreleased

### Added
- Bring-your-own tariff config: `wattwise.household.load_tariff_config` loads a validated JSON tariff file (flat, time-of-use with declared peak weekdays and ISO-date holidays, or the built-in PSEG Rate 194 as the exact default), with ready-to-copy examples in `examples/`. Validation is strict and loud: unknown or missing fields, string or boolean rates, negative or non-finite values, duplicate weekdays or holidays, fractional peak hours and an inverted peak window are refused instead of coerced, and the household CLI reports a bad config as one clear line. The PSEG default prices identically to `Rate194` and the measured-history model still reproduces all 13 bills within $0.0049. Tests: `tests/test_tariff_config.py`.
- Robust bill-aware model-predictive scheduling (WW5): `wattwise.optimize` now replans every hour over a look-ahead window, implementing only the first hour before replanning from the updated state, and optimizes the mean bill together with the conditional value at risk of the bill across forecast-error scenarios for the inflexible load, where each scenario bill carries energy charges plus a declared peak-demand charge and the peak already realized floors every later plan. Terminal energy constraints keep a short planning window from stranding demand the remaining window cannot deliver, comfort floors (minimum cumulative energy by a declared hour) and one contiguous block per cycle appliance hold in every plan, and the benchmark scores the robust policy against a deterministic rolling policy on the forecast mean and a fixed overnight schedule under identical demand and service constraints, out of sample, with bills, comfort and cycle violations, energy conservation residuals and compute time reported per policy. On the seeded simulation demo (20 scenarios, invented loads, declared peak-charge parameter, labeled demo and supporting no household claim) the robust policy records a mean out-of-sample bill of $9.88 against $9.95 for the deterministic policy and $12.37 for fixed overnight, with a mean peak of 2.41 kW against 2.45 kW and 4.37 kW, zero cycle, comfort, window and cap violations for every policy, and a maximum energy conservation residual below 1e-15 kWh; the robust maximum bill ($12.440) sits a fraction above the deterministic maximum ($12.436) on these 20 draws, so the tail benefit is measured on the mean and peak here and a larger scenario set is the forward path for the tail claim. Tests: `tests/test_stage3_wattwise_5_mpc.py`.
- Calibration drift benchmark (E6): new `wattwise.calibration_drift` and `scripts/run_calibration_drift.py` score daily and 7/14/28-day cumulative bands on the same 31 weekly origins as the calibration study, with every band and adaptation update using only earlier origins whose whole target window ends before the scored origin (0 look-ahead violations, 0 test-fitted calibration coefficients) and the final 28 usable days untouched. Baselines are the current empirical residual band and rolling historical quantiles beside the expanding and rolling conformal-like bands; the candidate adapts its miscoverage level online with a predeclared fixed step of 0.05 and delayed feedback. For weekly persistence the adapted candidate covers 18/23 daily origins, 18/23 at 7 days, 15/22 at 14 days and 14/20 at 28 days at mean widths of 9.95, 63.93, 110.51 and 190.76 kWh, against expanding-quantile coverage of 14/23, 16/23, 14/22 and 8/20. Chronological-block drift, a rolling trailing-8-origin coverage trajectory and season groups are published in `demo/calibration_drift.json` with coverage numerator and denominator and interval width for every available group: 28-day coverage falls from 5/7 early to 3/6 late for the baseline while the adapted candidate moves from 6/7 to 5/6. Coverage at 14 and 28 days stays below the nominal level for every construction, so no band is certified for risk-aware planning from this benchmark alone and nothing is promoted. Registered as run `calibration-drift-e6`. Tests: `tests/test_stage3_wattwise_e6.py`.
- Model audit suite, ablations and shift tests (P9): new `wattwise.model_audit` and `scripts/run_model_audit.py` audit the regularized autoregression on the same 31 weekly origins and identical evaluation targets as the many-origin study (0 unequal comparisons), with the final 28 usable days untouched and used 0 times for selection. Feature-drop ablations, a regularization sweep, weather cooling-threshold sweeps, realized conditional weather against an available persistence forecast, summer/winter season shift tests, test-day exclusions and missing-data stress tests are published in `demo/model_audit.json` with failures, feature counts, training rows and a deterministic fit-and-predict operation count per arm, and no coefficient is converted to money. Exploratory findings on these origins: dropping the load lags improves 28-day MAE from 82.03 to 72.46 kWh and a recent-average-only ridge with 2 features records 72.98 kWh, while dropping the recent average costs 4.90 kWh; realized conditional weather records 70.25 kWh as conditional association only, while the available persistence forecast records 82.69 kWh and does not improve the candidate; the penalty selected on the first 15 origins (1000) is worse on the remaining 16 evaluation origins than the incumbent penalty 10 (125.79 against 120.18 kWh at 28 days), which is exactly why nothing is promoted from an exploratory audit; winter-trained ridge records 141.30 kWh on the 6 feasible summer origins against 136.12 kWh for the all-history control, and the summer-trained arm on winter origins is not_measured because one seasonal cycle cannot supply it yet; masking the recent 7 training days costs the ridge 15.83 kWh and weekly persistence 35.98 kWh at 28 days. Registered as run `model-audit-p9`. Tests: `tests/test_stage3_wattwise_9.py`.
- Calibration and uncertainty hardening (P8): new `wattwise.calibration` (re-exported as `evaluation.calibration`) and `scripts/run_calibration.py` score 80 percent bands prequentially on the same 31 weekly origins as the many-origin study, at the 7/14/28-day cumulative horizons directly, with every band built only from earlier calibration origins whose whole target window ends before the scored origin (0 look-ahead violations) and residuals measured at the scored horizon. Four constructions are compared on identical scored origins for each point method: expanding and rolling residual quantile bands and expanding and rolling symmetric conformal-like absolute-residual bands. For weekly persistence the expanding-quantile band covers 16/23, 14/22 and 8/20 scored origins at 7, 14 and 28 days with mean widths 48.48, 72.18 and 130.44 kWh; the rolling conformal-like band covers 21/23, 17/22 and 13/20 at wider mean widths of 75.54, 114.46 and 212.24 kWh and records the lowest mean interval score at 14 and 28 days. Coverage, width, pinball loss, interval score, miss direction, conditional misses by season and trailing usage, and temporal drift are published in `demo/calibration.json`; summer carries the 28-day shortfall (4/14 expanding-quantile coverage) and every scored origin falls on a Monday, so other weekdays are recorded as not measured rather than invented. Temporal dependence breaks the exchangeability behind naive conformal guarantees, so coverage is measured with its numerator and denominator and never certified at the nominal level; no construction is promoted, the final 28 usable days stay untouched, issued-at-origin weather stays not_measured, and the open-bill band remains an envelope rather than a calibrated monthly interval. Registered as run `calibration-p8`. Tests: `tests/test_stage3_wattwise_8.py`.
- Forecast usefulness at the actual horizon (WW11): new `wattwise.horizon_origins` and `scripts/run_horizon_origins.py` extend cumulative 7/14/28-day evaluation from the single complete 28-day holdout window to 31 identical weekly chronological origins (January 18 to September 7, 2026) across winter, spring, summer and autumn, comparing weekly persistence, the weekday median and ridge autoregression before any neural architecture, with training and calibration targets ending before each origin and the final 28 usable days (October 9 to November 6, 2026) reserved untouched. Weekly persistence leads every horizon (cumulative MAE 16.84 / 29.64 / 67.91 kWh at 7 / 14 / 28 days against ridge at 18.69 / 36.51 / 82.03 kWh; the regression wins 11, 11 and 14 of 31 origins), summer is the hard regime (persistence 28-day MAE 94.55 kWh over 14 origins), winter and autumn cells stay thin at 4 and 1 origins, and 80 percent calibration coverage runs below target at every horizon (persistence 0.70 / 0.64 / 0.40), all published in `demo/horizon_origins.json` with per-season and per-horizon tables and worst origins, including the June 22, 2026 cooling onset that persistence underpredicts by 53.4 percent at 28 days. No candidate reads weather: the committed file is realized reanalysis, so the issued-at-origin weather arm is not_measured with the exact forecast-archive specification that unblocks it, and records issued after their origin are refused. Nothing is promoted. Registered as run `horizon-origins-ww11`. Tests: `tests/test_stage3_wattwise_11_horizon.py`.
- Horizon-aware forecasting benchmark completed (P2 part 2 of 2): `wattwise.forecast_experiments` now runs three sequential rolling outer windows across the 9 weekly origins of the 84-day evaluation span, with pooled benchmark rows, per-window rows and paired block-bootstrap comparisons covering every origin exactly once, and makes the promotion call under the part 1 preregistered rule. A candidate promotes only on fresh post-preregistration data with at least 5 percent improvement in 7-day total MAE against the frozen seasonal-naive baseline, coverage_80 no more than 5 percentage points below the baseline, and bill error and decision regret not rising; synthetic or historical data and unmeasured guardrails record not_measured and can never promote. The committed interval export ends 2026-11-07 (partial day) and monthly history ends 2026-11-03, both before the preregistration, so no fresh series is committed and the verdict is not_measured with the exact unblocking export recorded in `reproducibility/experiment_manifest.json`: 84 consecutive complete days of quarter-hour interval data collected after the preregistration, with peak-window kWh derivable and at least 56 days of history before the first fresh origin. End-to-end validation on the labelled synthetic fixture (seed 20261217, not measured usage) keeps seasonal naive ahead on 7-day total MAE at about 3.32 kWh against about 3.92 kWh for the closest challenger, ridge recursive, with 80 percent interval coverage about 0.78 for both and decision regret zero at the declared prices; those are fixture properties that rank the harness, not household findings. Adversarial tests inflate every value after the first outer window and prove its rows cannot move, and the part 1 preregistration and digest are unchanged. Tests: `tests/test_forecast_outer_windows.py`.
- Horizon-aware forecasting benchmark foundation (P2 part 1 of 2): new `wattwise.forecast_experiments` builds explicit issue-time datasets at day and quarter-hour scales where every feature declares the latest source it may read, observed features must lag the target, and training and calibration rows are admissible only when their whole target window ends before the origin. Adversarial tests inject future values and prove they cannot move a feature row or enter training. The frozen candidate set covers seasonal naive, moving weekday median, ridge and elastic-net autoregression in recursive and direct multi-horizon variants, a weekday quantile baseline and an equal-weight convex ensemble, all on identical weekly origins with a 240-day learning window and zero search budget. Seasonal naive is the preregistered reference baseline and the harness refuses to reselect it; each row logs model, features, seed and environment beside coverage, MAE, RMSE, bias, quantile loss, interval width, bill subtotal error, decision regret, peak-window exposure error, latency and memory, with paired block-bootstrap intervals and win/loss counts against the baseline. Estimands span next-day kWh, 7/14/28-day totals, peak exposure, bill error and flat versus time-of-use regret under declared prices. Validation runs on a clearly labelled synthetic fixture generated in code (420 days, seed 20261217), not measured usage: on that fixture linear candidates lead next-day MAE (elastic-net direct about 0.58 kWh) while seasonal naive leads the 7-day total (about 3.32 kWh) and 28-day total (about 14.07 kWh), and regret is zero throughout because time-of-use is cheaper at the declared prices. Nothing is promoted in part 1 and the historical final holdout is not reused for tuning; rolling outer windows on future data and the promotion decision belong to part 2. The preregistration and fixture hash are recorded in `reproducibility/experiment_manifest.json`, with the protocol in `docs/methodology.md`. Tests: `tests/test_temporal_integrity.py`, `tests/test_forecast_contract.py`.
- Legacy-path quarantine without losing history (P7): new `wattwise.provenance` makes one explicit, read-only distinction among real observed history, historical modeled experiments, and validated current reports. Every generated output now identifies observed, scenario, or demo provenance with current or historical status: what-if scenarios, the bill forecast, optimizer results, insights sections, tariff arithmetic, the demo and measured-anchor metrics, and the household CLI report (operator-declared, with a demo option for synthetic files). Mixed outputs take the weakest label, so the measured-anchor metrics are scenario because their appliance split and optimizer figures are modeled. Demo output can never be marked current, an outdated output whose recorded input digest no longer matches the current inputs cannot be re-marked as current, scenario and demo output cannot be used as a source for household claims, and labeling never alters a number: each label records a fingerprint of the payload's numeric leaves, so a number replaced after labeling is detected. The legacy demo dashboard path now requires an explicit opt-in and points at the validated dashboard path, the legacy entrypoints are collected under the archival `wattwise.legacy` namespace with a migration notice, and existing import paths keep working unchanged. Historical outputs and research history are retained in place with their numbers untouched; the committed demo and measured-anchor metrics gained labels only. Tests prove the canonical pipelines import no modeled appliance splits as observations and that a fixed generated report corpus is fully labeled. Tests: `tests/test_stage3_wattwise_7.py`.


- Feasibility-certified scheduling contract (P3 part 1): new `wattwise.scheduler` formalizes the task declaration behind a legal schedule (measured or user-declared power, duration, release time, deadline, interruptibility defaulting to false, eligible days, circuit assignment, opt-out safety flag, and optional declared inconvenience cost and power uncertainty) with household limits for max simultaneous load and per-circuit caps where known. An exact time-indexed mixed-integer solver prices the incremental tariff cost on top of the preserved base meter load and refuses with a typed error when no legal schedule exists, including zero-flexibility, ineligible-day, over-cap and too-short-window cases. Baseline capture reports the as-declared placement with any violations named, and no savings figure is quoted against an illegal baseline. Proven-optimal schedules and bound-only aggregate estimates are separate types, an action is recommended only where the calculated saving clears the declared inconvenience cost under a price sensitivity test, and every saving is labelled calculated, not realized, until measured. New `wattwise.tariff_engine` gives each result a tariff policy identity (declared id plus price fingerprint) and refuses comparisons across policies, so a tariff change cannot silently mix pricing; its Rate 194 adapter prices exactly like `wattwise.rates.Rate194`. The solver objective is cross-checked against an independent brute-force oracle on fixtures and 60 seeded small instances, with contiguity, window, energy conservation and combined-limit properties asserted. This is part 1, the contract and verification floor; part 2 builds the remaining functionality on it. Tests: `tests/test_scheduler_properties.py`, `tests/test_solver_optimality.py`, `tests/test_tariff_parity.py`.
- Feasibility-certified scheduling engine completed end to end (P3 part 2): `wattwise.scheduler` now runs the whole declared problem in one evaluation, baseline capture, proven-optimal schedule, bound-only aggregate estimate kept as a separate type with its gap to the legal schedule, price-sensitivity scenarios, and a data-only payload for display surfaces. Multi-day horizons declare one weekday per slot, so a cycle is only placed where every occupied slot falls on an eligible day, including refusing a cycle that would straddle into an ineligible day. Declared power uncertainty now carries weight: with robust checking the combined and circuit caps are charged at each task's upper draw, and the recommendation test scales the calculated saving down by the declared power uncertainty as well as the price uncertainty, so an action is recommended only where the benefit still exceeds the declared inconvenience cost. Each price scenario reprices the same placements under its own scaled tariff policy identity, so scenarios cannot be silently mixed with the base calculation, and an action that fails at half price is not recommended across scenarios even when it passes at full price. An independent certificate recomputes contiguity, windows, eligible days, opt-out placement, caps, energy conservation, costs, the objective and the tariff identity from the declaration, and names every mismatch instead of trusting the result. On a declared 15-minute-day fixture of 12 cycles under a 2.5 kW combined cap the engine solves in about 0.35 s, certifies clean with a 2.4 kW peak, and calculates a $1.23 saving that stays recommended at 0.8x, 1.0x and 1.2x prices; the fixture tasks are declared inputs only, not evidence about any household's appliances, and every saving remains calculated, not realized, until measured. Tests: `tests/test_scheduler_end_to_end.py`.

### Fixed
- Anomaly and disaggregation math now aligns by clock hour instead of position: `typical_weekday_profile` previously reshaped the selected hours into 24-wide rows, which crashes on the shipped interval export itself, whose final day is a 15-hour Saturday (ValueError: cannot reshape 1359 values into 24), and silently shifts every later day into the wrong hours after any gap or daylight-saving day. `explain_anomaly` and `disaggregate` took the first 24 values of a day positionally, dropping the fall-back day's 25th hour and shifting the spring-forward evening an hour early, and a complete 23-hour spring-forward day was skipped by the disaggregator for having fewer than 24 values. A shared `clock_hour_vector` in `wattwise.disagg` now builds each day's 24-vector by clock hour, summing the duplicated fall-back hour so metered energy is conserved, the typical profile averages each clock hour over complete days, and `daily_anomalies` only admits complete days (at least 23 distinct clock hours) so a partial export day can no longer flag as a low-usage anomaly or drag the baseline. On the shipped export the Saturday profile now computes (9.51 kWh/day, midday peak at 12 PM) and the other six weekday profiles are unchanged to the third decimal. Tests: `tests/test_clock_hour_alignment.py`.
- Green Button readings now land in household local time on any host: `read_greenbutton_xml` previously converted epoch starts in the host machine's timezone, so the same PSEG export read on a UTC server stamped the Wednesday 3 PM peak hour as 7 PM and priced it at the summer off-peak $0.2204/kWh instead of the peak $0.4837/kWh, a $0.2632/kWh understatement on every peak hour, with the shift flipping between four and five hours across daylight saving. Epoch seconds are absolute time, so conversion now happens in a declared timezone (America/New_York by default, matching the strict ingest path, overridable per call) and the host timezone never enters it. Readings that are not one hour long also allocate by clock-hour overlap instead of rounded even shares: a 90-minute 0.9 kWh reading starting at 3 PM now splits 0.6/0.3 kWh across the two hours it covers rather than 0.45/0.45, and a 30-minute reading straddling the 3 PM peak boundary splits at the boundary instead of landing whole in the off-peak hour. Energy is conserved exactly, including the fall-back duplicate hour, whose two absolute hours sum onto the single naive 1 AM stamp. Tests: `tests/test_greenbutton_local_time.py`.
- The month-end bill forecast no longer drops the rest of today: when the latest meter reading falls midday, `forecast_month_bill` previously counted only the observed morning as actual, forecast from tomorrow onward, and fit the model on the partial current day as if it were a whole day, so the remaining hours, peak window included, vanished from the projection. On a flat 10 kWh/day load read at noon on October 15 the month projected to 301.3 kWh and $86.77 instead of 310 kWh and about $88.78. The forecast now adds the unobserved share of today's forecast to the remaining full days, and `BillForecaster.fit` trains on complete days only, so a partial first or last day no longer drags the fitted level down. Readings that end at 23:00 project exactly as before. Tests: `tests/test_forecast_partial_day.py`.
- Measured-rate bill pricing now scales every usage-driven component: `Rate194History.bill_for` previously held the MFC charge, the DER charge and taxes and adjustments at the anchor period's dollar amounts no matter what usage it was pricing, even though the bill details show the MFC and DER as per-kWh rates and taxes running at 6.95 to 7.15 percent of the pre-tax subtotal across all 13 stored periods. Pricing double the latest period's usage (640 kWh at the September 2026 rates) now gives $200.02 instead of $191.48, half usage gives $63.50 instead of $67.78, and the insights what-if credits a 10 percent total cut with the $9.10 saving the tariff actually gives instead of $8.25, with peak shifting likewise grossed up by the tax wedge. Only the basic service charge stays fixed for the period. At each period's own measured usage the model still reproduces all 13 utility bills, worst error $0.0049. Tests: `tests/test_rates_bill_scaling.py`.
- What-if scenarios now price Rate 180 on the billing-period total, so the summer 250 kWh delivery tier applies exactly as it does in `monthly_bill`: solar, EV and heat pump scenarios previously sent each hour through the flat rate on its own, and on a hand-checked 720 kWh July example the EV scenario now reports the $202.77 base bill and $72.52 added charging cost the tier math gives. Hourly solar exports still zero out hour by hour before the period total is priced, EV fuel cost per mile and the stated assumptions now follow the efficiency and system size actually requested, and non-positive scenario parameters are refused with a clear error. Rate 194 scenario outputs are unchanged. Tests: `tests/test_whatif.py`.
- Green Button safe ingestion now refuses malformed readings instead of repairing them in silence: `ingest_greenbutton_xml` previously dropped any reading whose start, duration or value was missing or unparseable and imported the rest of the feed cleanly, defaulted a missing duration to one hour, rescaled a whole block by a guessed multiplier of 0 when `powerOfTenMultiplier` did not parse, floored an off-grid start such as 19:30 into the 19:00 hour (moving energy across price boundaries), and accepted infinite values because the finite check only excluded NaN. Each of those now rejects the feed with `InvalidExportError` carrying typed events that name every malformed reading, a start off the hourly grid reports a time-unit mismatch, an unrepresentable multiplier exponent (overflow or underflow to a zero scale) is refused, an out-of-range epoch and malformed XML surface as the same typed error, and valid feeds import exactly as before, with missing hours still reported as gaps rather than filled. Tests: `tests/test_greenbutton_strict_ingest.py`.
- Weather sensitivity no longer treats missing temperature data as a neutral 65 F day: `temperature_sensitivity` previously filled days with no temperature coverage with zero cooling and heating degree-days, so a temperature series that ended halfway through the load history dragged a true 2.0 kWh per cooling degree-day slope down to 1.33. The fit now uses only days that are complete in both the load and temperature series, reports `days_used`, and raises `ValueError` when fewer than four complete days overlap; `degree_days` likewise omits missing and incomplete days instead of averaging the hours that happen to be present.

## v1.3.0 - 2026-12-11

### Data
- November 2026 monthly update: the interval export now runs through November 7, 2026 (39,800 readings, 4,264.91 kWh). The November supply repeats the last 2,940 existing readings exactly and adds 1,824 new ones; its stitched overlap regions carried a zero-valued placeholder beside the real reading for each timestamp, and the placeholders were dropped, not summed. The October 2026 bill is finalized from its bill email and portal breakdown (Oct 2 to Nov 3, 314 kWh, $102.36; peak 35 / off-peak 279 kWh; energy charges $75, taxes and fees $27) with its utility appliance estimates, replacing the partial row. Interval sums now cover 13 fully billed periods, all within 0.48% of billed energy; the new period reconciles at 313.46 kWh against 314 billed (-0.17%). The frozen report is regenerated from the new inputs; the dashboard payload refresh follows through the dashboard batch. With the October bill issued, the billing history has no declared open period, so the open-bill forecast reports unavailable until the next period is declared.
- Weather extension: the matched ERA5 series in `demo/household_weather.csv` now runs through November 7, 2026 (9,960 hourly rows). The previously missing October 14 to 18 hours are populated, and reanalysis values are final through November 2; hours after that are recorded as missing rather than estimated, matching the file's existing convention. The frozen report's weather section is refreshed (407 matched days; cooling slope 0.724 kWh per cooling degree-day; conditional holdout MAE 1.990 kWh/day against 1.544 for the weekday baseline; the cooling model still loses).

### Fixed
- `forecast_analysis` no longer fails the frozen-report build when a cumulative horizon has no complete holdout window: following the `wattwise.tournament` convention, such a horizon reports null holdout metrics instead of NaN. With the export extended past the November DST day, every 28-day holdout window crosses that excluded day, which previously made the report unbuildable. The open-bill tests now declare their period as an in-test fixture, and a regression test covers the null-horizon case.


### Privacy
- Household locality closure (P0): town, ZIP and weather-request coordinates removed from build_report output, the committed weather metadata, the dashboard header and generated docs/dashboard.html. The weather grid point is now a private parameter with no committed defaults; public metadata records provider, date range, variables and row count only. The moving-week bootstrap seed and all published numerical findings are unchanged; the weather CSV is byte-identical. Historical refs (including the v1.2.0 entry below) are retained for auditability.

### Docs
- README header rebuilt with a centered title, a badge row (CI, license, Python, stack) with uniform dark gray labels, and three action buttons in the dashboard's own palette (Open Dashboard, Explore Methodology, Run Locally). The separate demo badge is dropped since the button carries it. Body text, evidence and limitations unchanged.

### Added
- Data-quality state machine and safe ingestion (P6): new `wattwise.contracts` records every day of raw intervals as typed events (raw timestamp, wall-clock ambiguity, duplicate, gap, zero, partial day, DST transition, billing coverage) with one state per day, and `interval_quality` now carries those events and states. `read_intervals` rejects non-monotonic exports instead of re-sorting them silently, and the new `ingest_intervals` also rejects duplicate timestamps, spacing that is not a multiple of the 15-minute grid, and energy/power values inconsistent with a 15-minute interval. `reconcile_bills` reports per-period billing coverage (full/partial/absent with a coverage ratio). The Green Button import gains `ingest_greenbutton_xml`, which returns a timezone-aware series with missing hours left missing instead of zero-filled, and rejects duplicate readings, non-monotonic order and durations that are not whole hours. On the shipped export the audit confirms 39,800 rows and 4,264.91 kWh, with the spring-forward day (92 rows) unresolved because its 02:45 label never occurs and the real 01:45 slot is missing, and both fall-back days unresolved at 96 of 100 slots with no fold recorded. The frozen report is regenerated from the new code fingerprint; every published value is unchanged. Tests: `tests/test_data_states.py`.
- Robust rate regret and threshold sensitivity (P5): new `wattwise.tariff_sensitivity` reports the supply-rate scenario grid, the exact break-even crossing, leave-one-month-out regret and the monthly negative-regret count from the interval-level tariff replay, with every conclusion carrying its axis, source and threshold, and every alternative rate labelled eligibility-dependent. On the Oct 2025 to Sep 2026 replay at the base supply Rate 195 costs $12.71 a year less than Rate 194, and it wins at every documented supply value (break-even -$2.57/kWh, outside the documented $0.110-$0.179/kWh range), but it still loses in 4 of 12 months; Rate 180 loses by $4.45 a year at the base supply (break-even $0.069/kWh, also outside the range) and its leave-one-month-out differentials change sign, so neither single-point advantage is a stable recommendation. The optional billing-day proration bound replays the Rate 180 summer tier resetting at each documented billing-period start instead of each calendar month: on this load the two conventions agree to the cent, a $0.00 spread. The browser pricing kernel gains the same sensitivity calculation, and the two agree on the base differential, the monthly counts and both break-evens. No figure is a promised saving or an actual household bill. Tests: `tests/test_stage3_wattwise_5.py` and `tests/test_dashboard_math.cjs`.
- Pure tariff kernel and cross-language contract tests (P10): the versioned 2026.1 tariff rule schema now lives in one place (`src/wattwise/tariff_schedule.json`) and the Python replay, the browser pricing kernel and the tariff sweep all read from it, so the three copies of the rate table can no longer drift apart. Thirty pinned golden vectors (rate boundaries, federal holidays spanning years, tier crossing, exact schedule start and end, zero kWh, DST and negative inputs) are checked in both languages: Python and browser calculations agree within $0.01 per bill on the same tariff version. Invalid local times are rejected instead of silently mapped to a valid hour: nonexistent spring-forward times, ambiguous fall-back times and out-of-range hours, minutes and dates all raise, in both kernels. Dates with no schedule in force are explicitly unknown. The measured export's DST-day wall labels (one nonexistent 02:45 label and eight ambiguous 01:xx labels) are priced only through an explicit opt-in, since their price buckets are identical under either fold interpretation; the frozen replay totals are unchanged. Tests: `tests/test_stage3_wattwise_10.py` and `tests/test_dashboard_math.cjs`.
- Metrics and artifact registry (P11): new `experiments/registry.jsonl` records the frozen report, neural benchmark and forecast tournament runs with artifact and input hashes, temporal splits and reproduction commands, and new `evaluation/reporting.py` validates every registered metric against its artifact value and renders the README run table from the registry. `scripts/verify_frozen_outputs.py` now fails when a registered artifact is missing or changed. Tests: `tests/test_stage3_wattwise_11.py`.
- Generalized household pipeline (WW12): new `wattwise.household` module packages the analysis for other households: documented schemas for interval and bill CSVs kept in private local files (canonical ISO format, plus the utility export shape), validated on load with `SchemaError` on any mismatch; a uniform tariff interface with declared `FlatTariff` and `TimeOfUseTariff`, a `tariff_from_spec` JSON builder and a `rate194_tariff` adapter for the existing Rate 194; and a `wattwise household` CLI command. Reports keep within-home summaries per household and cross-home aggregates (attributed per-home totals, min/median/max of mean daily use) in separate sections and never pool intervals; output is deterministic canonical JSON. Public CI runs on a new synthetic fixture (`tests/fixtures/synthetic/`: two invented households, 62 days of hourly intervals and two billed periods each, generated by `scripts/make_synthetic_fixture.py` from the declared seeded process in `wattwise.synthetic`; no measured household data is read or transformed) with a generated example report. Guide: `docs/generalized-pipeline.md`. Tests: `tests/test_stage3_wattwise_12.py`.
- WW4 tariff versioning: `rates.federal_holidays(year)` generates the federal holiday set for any year (rule-based, observed dates; reproduces the archived 2026 set exactly), and Rate194 now resolves holidays per timestamp year by default instead of pinning the 2026 set. `decision_analysis` archives the verified delivery schedule as effective-dated version 2026.1 with a `schedule_in_force` selector; `tariff_replay` can pin a schedule version (rejecting intervals outside its range) and can price from `monthly_supply_history` (each bill month's realized supply_usd/kWh from the actual bills). Every counterfactual in the report and the open-bill projection now carries its tariff version. Default replay behavior is unchanged: the declared standardized scenario the published figures come from. Tests: `tests/test_stage3_wattwise_4.py`.
- Neural forecaster benchmark candidate (FIXED-neural): `src/wattwise/neural_forecast.py` and `scripts/run_neural_forecast.py` evaluate a small NumPy MLP (lags 1/2/3/7/14, rolling 7- and 28-day means, weekday one-hot, realized cooling degree-days) against weekly persistence, weekday median and ridge autoregression on identical frozen origins (84 origins, first 56 select, final 28 holdout; three fixed seeds ensembled). Hidden width 8 selected. Final holdout one-step MAE 2.091 kWh/day versus 1.564 weekly persistence and 1.568 autoregression; 7-day MAE 10.872 versus 3.703 autoregression, 14-day 21.994 versus 8.132. The candidate loses and is not promoted; full results in `demo/neural_forecast.json`. Degree-days use realized reanalysis, not a forecast available in advance. Tests: `tests/test_stage3_wattwise_neural.py`.
- Forecast model tournament (E1): `src/wattwise/tournament.py` and `scripts/run_forecast_tournament.py` evaluate weekly persistence, weekday median, ridge, a constrained regression tree (NumPy CART, max depth 3, minimum leaf 20), the neural MLP, and their mean ensemble on identical frozen origins (84 origins, first 56 select, final 28 holdout; three fixed seeds) with 7/14/28-day horizons. No leaked weather: every feature value for a target day comes from data strictly before that day, and recursive paths freeze weather features at origin-day values. Decision rule fixed before evaluation (5 percent horizon MAE improvement on at least 2 of 3 horizons, interval score within 5 percent of control, runtime within 10x of control). Decision: RETAIN weekly persistence. One-step holdout MAE: weekly persistence 1.564, constrained tree 1.601, ridge 1.835, ensemble 1.892, neural 2.414 kWh/day (neural re-evaluated under the stricter no-leak rule; the FIXED-neural published result stands for its own protocol). No challenger beats the control on the 7-day (4.505) or 14-day (10.261) holdout horizons; single-origin 28-day wins are blocked by the interval-score rule. Full results in `demo/forecast_tournament.json`. Tests: `tests/test_stage3_wattwise_1.py`.
- Reproducible evidence manifests and build immutability (P1): the frozen report in `demo/analysis.json` now carries a build manifest recording per-input SHA-256, byte size, row count, source role, parser schema and timestamp convention for all five report inputs, the pricing assumptions (tariff schedule version, declared supply price, rate source), a fingerprint of the analysis source code, and the Python/library environment, with one digest over the canonical ordered entries. `scripts/make_dashboard.py --reuse-analysis` now refuses reuse when the stored digest no longer matches the current inputs and code. New `scripts/verify_frozen_outputs.py` rebuilds the report and dashboard in a temporary copy and fails on a stale committed report (canonical JSON) or compiled-dashboard drift (normalized digest; `--strict` for byte comparison), and a one-line CI step runs it on every change (the workflow edit is recorded with the pull request). The frozen report was regenerated: every published value is unchanged; the only differences are the tariff version fields from WW4 and the new manifest. `docs/dashboard.html` is regenerated through the dashboard batch, not in this change. Tests: `tests/test_report_manifest.py`.
- Consecutive-cycle scheduling in the Python optimizer (WW3): new `optimize_consecutive_cycles` schedules each noninterruptible appliance (dishwasher, laundry, flagged in `src/wattwise/appliances.py`) as one contiguous block at nameplate power using binary start-time variables (SciPy HiGHS MILP, no new dependency), with an optional household power cap; interruptible flexible load (water heater) stays continuous. The LP in `optimize_load_shift` is unchanged and is now documented as the relaxed lower bound, returned on the result as `lower_bound_cost` alongside the chosen `start_hours`. On the toy fixtures the MILP matches brute-force enumeration exactly, respects a 3.0 kW cap the LP violates (LP peak 3.94 kW, MILP peak 2.84 kW), and never beats the LP bound. Cycles are whole hours, so a demand that is not an exact multiple of nameplate power is rejected. Tests: `tests/test_stage3_wattwise_3.py`.
- Scheduler feasibility study (E3): the exact scheduler is now validated against exhaustive enumeration on 20 seeded tiny instances (seed 20261120; varied cycle lengths, windows and power caps including a tight 3.0 kW cap): the MILP objective matches the brute-force optimum within 1e-6 currency units on every instance, with zero interrupted cycles, zero power-cap violations and zero deadline violations, and the MILP never beats the LP lower bound. Infeasible schedules now raise a typed `SchedulerInfeasibleError` (exported from `wattwise`): a power cap below a single appliance draw, and a cycle that cannot fit its window. A non-whole-hour cycle is still rejected with ValueError. Tests: `tests/test_stage3_wattwise_3.py`.

- Tariff assumption sweep (E2): new `wattwise.tariff_sweep` sweeps the documented power-supply assumptions around the current standardized Rate 194 control against Rate 180 and Rate 195, reporting the differential, the exact break-even supply, monthly negative-regret exposure and the worst case, with a fixed review rule (review when an alternative wins at any documented supply value, when the break-even falls inside the documented range, or when the annual differential at the base supply is within $10 of zero). On the household's actual 12-month load Rate 180 loses by $4.45 a year at the base supply (a near tie; the 180 peak-share threshold is 12.87 percent against an actual 12.41 percent) and Rate 195 wins the annual total by $12.71, reported as a conditional differential, not a promised saving, with $4.06 of monthly regret exposure across the year even so. On 20 seeded counterfactual fixtures the calculator matches the independent tariff-replay oracle within $0.01 and finds in-range break-even reversals for Rate 195. Tests: `tests/test_stage3_wattwise_2.py`.

- Weather association falsification (E4): new `wattwise.weather_falsification` module and `scripts/run_weather_falsification.py` ask whether weather improves next-day daily prediction beyond the earlier weekday baseline, on the last 84 usable days as walk-forward origins (first 56 select the CDD threshold, final 28 are a locked holdout). Realized and operational (persistence forecast) regimes are reported separately, and the decision rule is fixed before evaluation: the best operational candidate must beat the weekday baseline and a weekday-only regression fit on the same 240-day window by at least 5 percent one-step MAE. Answer: no. The best operational candidate (constrained tree) is 3.5 percent worse than the baseline on the locked holdout (1.785 versus 1.754 kWh/day); the best realized improvement is 4.4 percent, below the margin and not a pass. The tuned CDD threshold is 72 F. Full results in `demo/weather_falsification.json`, registered as run `weather-falsification-e4`. Tests: `tests/test_stage3_wattwise_e4.py`.
- CPU-grade performance engineering (P12): new `evaluation/benchmark_runtime.py` reports measured wall time, peak memory, platform, serialized payload size and output equivalence for the analysis, the optimizer and the browser arithmetic on the real public data, with no claim beyond what it measured. The federal holiday calendar is now built once per date range and reused, bill reconciliation and the daily report loop share one peak mask over the full history, and the forecast only computes its 28-day fallback median when a lagged day is actually missing. Every published number is unchanged: the rebuilt report matches the original section by section, and the browser reprice totals agree with the Python tariff replay to within a billionth of a dollar. A CI step runs the benchmark on every change. Tests: `tests/test_stage3_wattwise_p12.py`.
## v1.2.0

### Added
- Full-history decision analysis on original meter intervals, with input fingerprints, explicit DST eligibility and end-exclusive bill reconciliation.
- Six-workspace dashboard with bill Shapley attribution, three-plan tariff replay and monthly regret, combined counterfactual savings, a flexibility frontier and contiguous task scheduling.
- Port Jefferson ERA5 cooling analysis with moving-week uncertainty and visible baseline comparisons; building-paid heating excluded.
- Three-model chronological forecast selection, an untouched final holdout, empirical coverage and an explicitly limited open-bill planning subtotal.
- Local intervention notebook with import/export, unadjusted comparisons and earlier weekday/temperature matched controls with overlap refusal.
- Discounted two-scenario decision and perfect-information calculator; cumulative 7-, 14- and 28-day forecast evaluation with calibration targets ending before the holdout.
- Source-backed research figures and an animated chronological meter-history demonstration.
- Separate browser arithmetic tests and CI dashboard regeneration. Existing insights CLI retained; new `wattwise analyze` command added.

### Fixed
- Billing reconciliation included the next period's first day and reused superseded chart totals. Twelve complete line-item periods now reconcile within 0.5% without changing the readings.
- Multi-year tariff windows now use holidays from every represented year in the audited analysis.
- Rate 180 summer energy uses incremental blocks instead of repricing the first 250 kWh at the upper marginal rate; the seeded calibration calls the same charge function.
- Utility appliance cost estimates are kept in dollars rather than presented as measured end-use kWh in the new dashboard.

### Evidence and limits
- Rate replay, hypothetical flexible energy and AC runtime remain declared scenarios, not guaranteed savings.
- The descriptive cooling model loses its held-out comparison; weekly persistence slightly beats the selected autoregression on the final holdout. Both findings remain visible.
- CSV DST conventions, multiday interval calibration, complete future-bill adjustments and causal intervention validation remain explicit limitations.

## Earlier development history

The working-version headings in earlier notes were not published release tags. Their implementation history is retained below; the new published release is v1.2.0.

### Insights engine development

### Added
- `wattwise.insights` module: decision support computed from the
  measured data at exact measured rates. Bill forecast (trailing
  30-day interval total x prior-year seasonal factor, priced at the
  latest period's exact rates, +/-15% band); peak-hour drift alert
  against the 3-period baseline (>15% threshold); what-if scenarios
  (peak shift, cooling cut, total cut); seasonal outlook from last
  year's same-month actuals; cost-driver ranking with 10%/20% cut
  savings; weekday-aware anomaly detection on the interval data.
- `wattwise insights` CLI (`wattwise.cli`, registered as a console
  script) printing the six-section report for the latest period.
- 8 regression tests in `tests/test_insights.py`; full suite 84/84.

### Findings (latest run, measured data)
- Forecast for the next 30 days: $99.13 (range $84.26-$113.99).
- Peak share drifted +18.6% above baseline (12.2% vs 10.3%), a
  $1.64 cost impact; flagged by the drift alert.
- Top cost drivers: cooling ($18), laundry ($16), always-on ($12).

### Detailed bill data development

### Added
- `demo/pseg_rates_detailed.csv`: the full line-item rate breakdown of
  13 billed periods (Oct 2025-Oct 2026), transcribed from the utility's
  own bill detail pages: delivery and power-supply rates for peak and
  off-peak, basic service and MFC charges, the DER rate, and the
  taxes/adjustments total per period. Rates and amounts only; no
  account or personal data.
- `Rate194History` in `wattwise.rates`: stores the exact per-period
  delivery + supply rates and prices any historical period exactly
  (basic service + MFC + energy + DER + actual taxes/adjustments).
  Validation: it reproduces all 13 measured bills with a worst error
  of $0.0051 (about half a cent, the utility's own per-line rounding),
  where the tariff model built from published approximations priced
  the September 2026 anchor month $7.43 low.
- `demo/pseg_daily_oct2026.csv`: daily peak demand (kW) and average
  temperature for Oct 5-19 2026 from the portal's demand chart
  (labeled peaks 3.72 / 2.18 / 1.65 / 1.08 kW are exact; other bars
  are chart estimates). The portal also reports 10.38 kWh for Oct 18
  (22% below the 90-day average) and 71.22 kWh for the week ending
  Oct 11.
- The new data files joined the pattern-based PII scan in
  `tests/test_measured.py`.

### Tests
- 4 new tests in `tests/test_rates.py` (history loads 13 periods,
  spot-checks the September 2026 rates, reproduces the September 2026
  bill within $0.50, reproduces all 13 bills within a cent);
  full suite 71/71 green.

### Measured interval data (Oct 19 follow-up)
- `demo/pseg_interval_15min.csv`: a full year of the household's
  15-minute smart-meter intervals (37,976 rows, 2025-09-19 to
  2026-10-19, 4,086.55 kWh; timestamps, kWh and kW only). This
  supersedes the seeded intraday shape: `make_measured_profile()`
  now builds the Sep 2026 profile from the real interval shape
  (each date keeps its own measured hourly profile where covered;
  Sep 2-18 use the measured fall season/day-type average). Daily
  totals still anchor to the measured sub-period trend, appliance
  totals to the utility's dollar-share mix, and the month to
  exactly 320.25 kWh. Only the appliance split within each hour
  remains modeled.
- `demo/pseg_interval_validation.csv`: per-period reconciliation of
  the interval sums against the billed kWh, plus the
  interval-derived peak kWh (Rate 194 window). Full-coverage periods
  run +0.7% to +3.7% above billed, consistent with per-interval
  rounding in the export; the Jan 2026 period is the outlier at
  +9.6% against a rounded chart estimate. The holiday-adjusted
  weekday 3-7 PM peak reproduces the utility's billed peak kWh
  within a few kWh per period (Sep 2026: 40.52 derived vs 39
  billed), validating the rate window in `wattwise.rates`.
- `demo/pseg_hourly_oct17.csv`: the portal's hourly costs for
  Saturday 2026-10-17 (all off-peak, $2.15 total), the first real
  intraday shape obtained. Against it, the seeded generator's
  Saturday stacked 47% of the day into 5-9 PM versus 23% measured;
  the intraday windows in `wattwise.profile` were corrected (weekend
  laundry late morning, wider evening spread, late-night tail).
- Measured seasonal shapes from the intervals: winter 7.1 kWh/day
  peaking mid-afternoon, summer 15.3 kWh/day with 29% of use between
  midnight and 6 AM (overnight cooling), spring 8.9, fall 10.0.
- `demo/pseg_appliance_estimates.csv`: Jan 2026 rows from the portal
  bill comparison (laundry $17, entertainment $10, cooking $8,
  refrigeration $6, lighting $3, taxes/fees $23); Aug 2026 values
  updated to the comparison values that reconcile exactly to the
  portal's $99 Aug energy charges. The Aug 2025 bill now carries its
  measured 472 kWh from the portal comparison.
- Honest finding: running the optimizer on the real interval shape
  cut the modeled load-shifting saving from $1.12 (seeded shape) to
  $0.58 (0.71%), because the real household puts less energy in the
  weekday peak window than the seeded profile assumed.
- The portal rate-plan page was verified to match `is_peak_hour` in
  `wattwise.rates` exactly (weekdays 3-7 PM peak, weekends and
  federal holidays all off-peak); no code change was needed.

### Tests
- 5 new tests in `tests/test_measured.py` (interval export loads
  37,976 rows / 4,086.55 kWh, per-period reconciliation errors match
  the measured values, interval peak reproduces billed peak kWh,
  the measured profile uses the real interval shape, hourly Oct 17
  loader); the Aug 2025 monthly row now asserts its 472 kWh from
  the portal comparison. Full suite 76/76 green.

### Measured data development

### Added
- Real measured PSEG Long Island billing history in `demo/pseg_bills.csv`
  and `demo/pseg_appliance_estimates.csv`: six billed periods
  (Feb-Oct 2026, $715.52 total), measured kWh for Jul/Aug/Sep 2026
  (619.39 / 427.24 / 320.25), and the utility's appliance dollar
  estimates per period. All identifying fields stripped; aggregates
  only.
- `wattwise.measured` module: `load_billing_history`,
  `load_appliance_estimates`, `history_summary`, and
  `make_measured_profile()`, which anchors the seeded generator to
  the fully specified Sep 2026 period (320.25 kWh, $109.01 bill,
  $19 peak cost). Period totals, appliance mix and bills are
  measured; the intraday shape is modeled (seeded), and that split
  is stated everywhere the numbers appear.
- `demo/real_metrics.json` + `demo/real_profile.csv`: the engine run
  on the measured-calibrated Sep 2026 profile. Two honest findings
  surfaced: the tariff model prices the measured month $7.43 below
  the actual bill (taxes/fees/supply-rate timing it does not carry),
  and the measured end-use mix disagrees with the synthetic demo --
  real Sep usage is HVAC 22.1%, baseload 21.9%, laundry 19.4%, while the
  seeded profile put 33.9% into water heating. Modeled
  load-shifting saving on the measured mix is $1.12 (1.31%), far
  below the synthetic $5.18 (6.21%).

### Data expansion (Oct 19 follow-up)
- Billing history extended to 13 billed periods (Aug 2025-Oct 2026,
  $1,394.07 total) by recovering seven earlier bills from payment
  confirmation emails; period dates for those are inferred from a
  ~9-day payment lag calibrated on periods where both bill and
  payment exist, and are labeled as inferred in the CSV.
- `demo/pseg_subperiod.csv`: 12 measured sub-period kWh increments
  (7-31 days each, Jul 2-Oct 17 2026) derived by differencing the
  cumulative weekly usage snapshots. `make_measured_profile()` now
  also anchors each sub-period's daily mean, so the September
  profile reproduces the measured within-month decline instead of a
  flat seeded trend.
- `demo/pseg_rates.csv`: tariff facts from utility emails
  (Time-of-Day Rate 194, peak 3-7 PM weekdays at ~2x, per-period
  peak-hour spend, and the Feb 2026 power-supply price increase).
- Correction: the Sep 2026 peak-hour cost is $19 (energy-insights
  email subject), not $17; the $17 figure in the email body is the
  above/below-average comparison value, previously misread.

### Portal data (Oct 19 evening follow-up)
- Fourteen exact bills from the utility portal's bill history
  (periods 2025-08-01 through 2026-10-02, $1,493.31 total) replace
  the payment-lag-inferred rows: exact bill dates and days-in-bill,
  with period dates chained backward from the verified 2026-07-02
  anchor, matching every portal day count and the verified
  2026-02-03 and 2025-10-02 boundaries. `demo/pseg_bills.csv` adds a
  bill_date column and a kwh_source label; a regression test
  asserts the full chain.
- `demo/pseg_monthly.csv` (new): monthly kWh totals, peak/off-peak
  splits and average temperature per billing period, read from the
  portal's yearly energy chart. Nine pre-Jul-2026 periods are
  chart estimates (2,400 kWh total), labeled as such; Jul/Aug/Sep
  2026 keep their measured totals.
- The September 2026 anchor is now fully specified from the
  portal's monthly summary: 281 kWh off-peak ($63) and 39 kWh peak
  ($19), $82 of energy charges plus $27 taxes/fees on the $109.01
  bill; peak usage down 7% versus the prior period. New module
  constants and `load_monthly()` in `wattwise.measured`;
  `history_summary()` now reports measured vs chart-estimated kWh
  and the seasonal envelope (619.39 kWh in the Jul 2026 period vs
  ~195 kWh in the Dec-Jan period, a 3.2x summer-to-winter swing
  tracking the chart's temperature curve).
- `demo/pseg_appliance_estimates.csv` carries the $27 taxes/fees row
  for Sep 2026 for reconciliation; the appliance-share mapping
  excludes it (taxes are not an end use).
- `demo/real_metrics.json` rebuilt: unchanged model outputs on the
  Sep profile ($101.58 TOU / $102.22 flat, $1.12 shifting saving),
  plus the measured peak/off-peak split, charge composition and
  the 14-period history.

### Tests
- 10 regression tests in `tests/test_measured.py` (history
  integrity with the chained portal periods, anchor calibration
  with the measured peak/off-peak split and charge composition,
  monthly chart loader with seasonal assertions, totals
  reconciliation, sub-period reconciliation and trend, rates file,
  and a pattern-based PII scan of the shipped data files that
  needs no real tokens); full suite 67/67 green.

## v1.1.0

### Fixed
- Forecast time coordinates now persist across fit and predict: the model
  stores the calendar origin from fit and transforms every timestamp into
  elapsed days from it. Trend and Fourier phase are continuous at the
  fit/predict boundary instead of resetting to zero.
- For 56 days of exact 10+2t load, the next-week forecast is now
  122,124,...,134 kWh/day (was 10,12,...,22).

### Tests
- 2 new regression tests in `tests/test_forecast.py`; full suite 57/57 green.
