# Running WattWise on another household

The frozen report and the measured loaders describe one household.
`wattwise.household` is the reusable path: it runs the same kind of
summary (totals, peak share under a time-of-use tariff, a bill estimate
and a bill reconciliation) on files any household keeps privately on
its own machine. Nothing in this path reads the measured household's
data, and nothing needs to leave the machine it runs on.

## Your files stay local

Prepare two CSVs in the documented schemas. Keep them in a private
folder of your own; the examples below use a folder called `my-home/`
that is never committed anywhere.

Interval CSV, canonical format (one row per interval; hourly,
15-minute and other regular cadences all work):

```csv
timestamp,kwh
2026-01-05T00:00:00,0.1234
2026-01-05T01:00:00,0.0981
```

- `timestamp` is local wall time as exported; the file carries no UTC
  offset and none is invented.
- Rows are strictly increasing, with no duplicate timestamps.
- `kwh` is finite and nonnegative.

A utility export with `Start,kWh,kW` columns and
`%m/%d/%Y %I:%M:%S %p` timestamps is accepted with
`input_format="pseg"` in Python, or `--format pseg` on the command
line.

Bill CSV, one row per billed period, boundaries [start, end):

```csv
period_start,period_end,kwh,bill_usd
2026-01-05,2026-02-05,612.4,181.20
```

`kwh` and `bill_usd` may be blank for a period the utility has not
quantified yet. Periods must not overlap.

Any other columns, unparseable values, duplicate or out-of-order
timestamps, negative energy or overlapping periods raise
`SchemaError` with the reason. A file that does not match the schema
fails loudly instead of being priced as if it did.

## Declare your tariff

A tariff is a small object with a name, a per-timestamp marginal
price, an energy charge and a fixed charge. Two declared-parameter
implementations cover the common residential shapes, and both can be
built from a JSON spec:

```json
{"kind": "flat", "name": "My flat rate", "delivery_per_kwh": 0.11,
 "supply_per_kwh": 0.13, "daily_service_charge": 0.50}
```

```json
{"kind": "tou", "name": "My time-of-use rate",
 "peak_delivery_per_kwh": 0.21, "offpeak_delivery_per_kwh": 0.10,
 "peak_supply_per_kwh": 0.28, "offpeak_supply_per_kwh": 0.11,
 "daily_service_charge": 0.55, "peak_start_hour": 15, "peak_end_hour": 19}
```

The PSEG Rate 194 class is also available through the same interface
as `rate194_tariff()`, or as a config file with
`{"schema": "wattwise-tariff-config/1", "kind": "pseg-194"}`.
Ready-to-copy examples for all three kinds live in `examples/`
(`tariff-flat.example.json`, `tariff-tou.example.json`,
`tariff-pseg-194.example.json`). Config validation is strict:
unknown or missing fields, string or boolean rates, negative or
non-finite values, duplicate weekdays or holidays, and an inverted
peak window all fail with one clear error instead of being coerced,
so a typo in a rate sheet cannot quietly price a home at the wrong
rate. Time-of-use configs may declare `peak_weekdays` (Mon=0) and
`holidays` as ISO dates excluded from peak. Tiered block pricing that needs a monthly total
(Rate 180's summer tier) is not part of this per-interval interface;
it keeps its existing path in `wattwise.analyze`.

## Run it

Command line:

```sh
wattwise household --id my-home --intervals my-home/intervals.csv \
    --bills my-home/bills.csv --tariff-json my-home/tariff.json \
    --out my-home/report.json
```

Python:

```python
from wattwise.household import (HouseholdDataset, build_household_report,
                                load_household_bills,
                                load_household_intervals, tariff_from_spec)

dataset = HouseholdDataset(
    household_id="my-home",
    intervals=load_household_intervals("my-home/intervals.csv"),
    bills=load_household_bills("my-home/bills.csv"),
    tariff=tariff_from_spec({"kind": "flat", "name": "My flat rate",
                             "delivery_per_kwh": 0.11,
                             "supply_per_kwh": 0.13,
                             "daily_service_charge": 0.50}))
report = build_household_report([dataset])
```

The household id is an anonymous label you choose (a lowercase slug
such as `my-home`). Use a label, never a name, an address or an
account number: the id is the only identifier the report carries.

## How results are reported

The report has two separate sections:

- `within_home`: one summary per household, computed only from that
  household's files and its own tariff: coverage, total and mean
  daily kWh, peak share where the tariff has a peak window, the bill
  estimate, and the reconciliation of interval sums against the
  household's billed periods.
- `cross_home`: labeled aggregates over the per-home summaries only
  (how many homes, each home's total attributed to that home, and the
  min/median/max of mean daily use). Intervals are never pooled
  across homes, and aggregates over a few homes describe only those
  homes. They are not population estimates and say nothing about
  households that were not run through the pipeline.

Output is deterministic: the same inputs produce byte-identical
canonical JSON on repeated runs.

## Explain a bill change

`wattwise explain-bill` answers why a bill moved between two periods,
using the same interval schema and tariff configs:

```sh
wattwise explain-bill --baseline-intervals my-home/jan.csv \
    --current-intervals my-home/feb.csv \
    --baseline-tariff-json my-home/tariff-jan.json \
    --current-tariff-json my-home/tariff-feb.json \
    --baseline-days 31 --current-days 28 \
    --baseline-temps my-home/jan-temps.csv \
    --current-temps my-home/feb-temps.csv \
    --baseline-billed-usd 181.20 --current-billed-usd 224.05
```

The output decomposes the change into period length, daily usage
intensity, peak-window timing, effective energy rates and the fixed
charge. The split is an exact Shapley attribution: the components sum
to the change, and no factor is privileged by the order it is applied
in. A longer billing cycle is its own component, so a 35-day bill is
not blamed on usage. When actual billed amounts are supplied, a sixth
component carries the change in billed minus modeled (taxes,
adjustments and anything the tariff interface does not model), and the
components sum to the billed change.

Daily mean temperatures are a `date,temp_f` CSV covering exactly each
period's interval dates. With at least 14 complete baseline days, a
degree-day model fit on the baseline period only estimates how much of
the daily usage change the temperature difference predicts; the rest is
reported as residual. The current period never enters its own weather
fit. Shorter baselines get descriptive degree-day normalization,
labeled as such, and partial interval days make the weather section
unavailable rather than filled in. Weather figures are associations
from supplied temperatures, not causal claims.

Two limits are stated in every output. The rates component is the
change in effective peak and off-peak prices the periods actually
faced, so a seasonal schedule lands under rates; peak timing is the
between-bucket peak share shift only. Peak shares use the current
tariff's peak definition for both periods, with each tariff's own
definition reported alongside, so a redefined peak window cannot
masquerade as a behavior change.

In Python the same decomposition is `wattwise.explain_bill_change`,
returning a structured `BillExplanation` whose `to_dict()` is the JSON
the command prints.

## The public synthetic fixture

Public CI cannot use any real household's files, so
`tests/fixtures/synthetic/` carries two small synthetic households
(62 days of hourly intervals each, two billed periods each, and their
tariff declarations in `households.json`) plus `example_report.json`,
the report the pipeline produces for them.

The fixture is genuinely synthetic. It is generated by
`scripts/make_synthetic_fixture.py` from the declared process in
`wattwise.synthetic`: invented round-number parameters (a constant
base load, Gaussian morning and evening bumps, a weekend scale, a
cold term driven by a synthetic temperature curve, and seeded
Gaussian noise), with fixed seeds, rounded to 4 decimal places. No
measured household data is read, sampled, perturbed or transformed
to make it, and rerunning the generator reproduces the committed
files byte for byte. The synthetic homes exercise the validated path
end to end; their numbers are not findings about any real household.

## Choose between tariffs

`wattwise tariff-choice` answers whether switching plans would have
paid on the household's own recorded usage:

```sh
wattwise tariff-choice --intervals my-home/intervals.csv \
    --bills my-home/bills.csv \
    --current-tariff-json my-home/tariff-current.json \
    --candidate-tariff-json my-home/tariff-tou.json \
    --candidate-tariff-json my-home/tariff-flat.json
```

The current tariff can also be the built-in PSEG Rate 194 with
`--current-tariff pseg-194`. Three rules keep the verdict honest:

- Exact reproduction guard. With bills supplied, the current tariff
  must reproduce the billed amounts on fully covered periods within
  `--tolerance-usd` (default one cent). If it cannot, the rate sheet
  is misdeclared or charges the tariff interface does not model,
  such as taxes, are present; the recommendation is withheld and
  the comparison is labeled untrusted. Declare a tolerance that
  covers the unmodeled charges, or fix the tariff, rather than
  acting on the comparison. With no bills, the verdict runs on the
  observed span and is labeled unverified.
- Coverage accounting. A billed period is scored only when the
  intervals cover every expected slot on the meter's own cadence.
  Partial periods are listed with their coverage and excluded,
  never priced as if the missing slots used no energy.
- Regret, not just totals. Each tariff reports its total, savings
  against the current plan, per-period regret against the cheapest
  plan that period, worst-period regret with the minimax tariff
  named, period wins, exact break-even scales for candidate energy
  prices and for household usage, totals under declared
  energy-price scales, leave-one-period-out winner stability, and
  a seeded whole-period resampling distribution of the winner and
  of savings. The resampling describes how much the verdict
  depends on which observed periods were in the file; it is not a
  forecast.

The same comparison is available in Python as
`wattwise.compare_tariffs(intervals, [current, candidate], bills=bills)`.
