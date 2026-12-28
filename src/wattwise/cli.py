"""Command-line interface for wattwise.

Usage:
    python -m wattwise.cli insights
    wattwise insights   (after pip install)
    wattwise household --id my-home --intervals intervals.csv \
        --tariff-json tariff.json
    wattwise explain-bill --baseline-intervals jan.csv \
        --current-intervals feb.csv --tariff-json tariff.json
    wattwise tariff-choice --intervals intervals.csv \
        --bills bills.csv --current-tariff-json current.json \
        --candidate-tariff-json candidate.json
"""

import argparse
import math

from .insights import report


def _resolve_tariff(parser, tariff_json, tariff_name, supply_rate,
                    what):
    """One tariff from exactly one source; no silent ignoring.

    Passing both a config file and a built-in tariff, or a supply
    rate with no built-in tariff to apply it to, is an error: the
    previous behavior silently priced with one of them and dropped
    the other, which is how a household gets explained at the wrong
    rate with no warning.
    """
    from .household import SchemaError, load_tariff_config, rate194_tariff
    if tariff_json and tariff_name:
        parser.error(
            f"{what}: pass either --tariff-json or --tariff, not both")
    if supply_rate is not None and tariff_name != 'pseg-194':
        parser.error(
            f"{what}: --supply-rate only applies with "
            "--tariff pseg-194")
    if supply_rate is not None and (
            not math.isfinite(supply_rate) or supply_rate < 0):
        parser.error(
            f"{what}: --supply-rate must be finite and nonnegative")
    try:
        if tariff_json:
            return load_tariff_config(tariff_json)
        if tariff_name == 'pseg-194':
            kw = ({} if supply_rate is None
                  else {'supply_rate': supply_rate})
            return rate194_tariff(**kw)
    except (SchemaError, ValueError) as exc:
        parser.error(str(exc))
    parser.error(f"{what} requires --tariff-json or --tariff")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="wattwise",
        description="Home energy analytics on measured smart-meter data.")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser(
        "insights",
        help="Print the six-section insights report (forecast, peak "
             "drift, what-if, seasonal outlook, cost drivers, anomalies) "
             "for the latest measured period.")
    analysis = sub.add_parser('analyze', help='Build the audited full-history decision analysis JSON')
    household = sub.add_parser(
        'household',
        help='Summarize one household from its own local interval/bill '
             'CSVs and a declared tariff (see wattwise.household)')
    household.add_argument('--id', required=True,
                           help='Anonymous household label (lowercase slug)')
    household.add_argument('--intervals', required=True,
                           help='Interval CSV in the wattwise.household schema')
    household.add_argument('--format', default='canonical',
                           choices=['canonical', 'pseg'],
                           help='Interval CSV format (default: canonical)')
    household.add_argument('--bills', default=None,
                           help='Optional bill CSV in the wattwise.household schema')
    household.add_argument('--tariff-json', default=None,
                           help='Bring-your-own tariff config JSON file (see docs/generalized-pipeline.md)')
    household.add_argument('--tariff', default=None, choices=['pseg-194'],
                           help='Built-in tariff to use instead of --tariff-json')
    household.add_argument('--supply-rate', type=float, default=None,
                           help='Supply rate for a built-in tariff')
    household.add_argument('--out', default=None,
                           help='Write the report JSON here (default: stdout)')
    household.add_argument('--provenance', default='observed',
                           choices=['observed', 'scenario', 'demo'],
                           help='Provenance of the input files: observed '
                                'for your own meter and bill files '
                                '(default), demo for synthetic files')
    explain = sub.add_parser(
        'explain-bill',
        help='Explain a bill change between two periods: exact '
             'decomposition into period length, daily usage, peak '
             'timing, energy rates and fixed charge, with optional '
             'weather normalization (see wattwise.bill_explainer)')
    explain.add_argument('--baseline-intervals', required=True,
                         help='Baseline period interval CSV')
    explain.add_argument('--current-intervals', required=True,
                         help='Current period interval CSV')
    explain.add_argument('--format', default='canonical',
                         choices=['canonical', 'pseg'],
                         help='Interval CSV format (default: canonical)')
    explain.add_argument('--tariff-json', default=None,
                         help='Tariff config JSON for both periods')
    explain.add_argument('--baseline-tariff-json', default=None,
                         help='Baseline tariff config JSON (rates changed)')
    explain.add_argument('--current-tariff-json', default=None,
                         help='Current tariff config JSON (rates changed)')
    explain.add_argument('--tariff', default=None, choices=['pseg-194'],
                         help='Built-in tariff for both periods')
    explain.add_argument('--supply-rate', type=float, default=None,
                         help='Supply rate for a built-in tariff')
    explain.add_argument('--baseline-days', type=int, default=None,
                         help='Baseline billed days (default: interval span)')
    explain.add_argument('--current-days', type=int, default=None,
                         help='Current billed days (default: interval span)')
    explain.add_argument('--baseline-temps', default=None,
                         help='Baseline daily mean temperatures CSV '
                              '(date,temp_f)')
    explain.add_argument('--current-temps', default=None,
                         help='Current daily mean temperatures CSV '
                              '(date,temp_f)')
    explain.add_argument('--baseline-billed-usd', type=float, default=None,
                         help='Actual baseline bill in dollars')
    explain.add_argument('--current-billed-usd', type=float, default=None,
                         help='Actual current bill in dollars')
    explain.add_argument('--out', default=None,
                         help='Write the explanation JSON here '
                              '(default: stdout)')
    explain.add_argument('--provenance', default='observed',
                         choices=['observed', 'scenario', 'demo'],
                         help='Provenance of the input files: observed '
                              'for your own meter files (default), '
                              'demo for synthetic files')

    choice = sub.add_parser(
        'tariff-choice',
        help='Compare the current tariff against candidate tariffs '
             'on the household interval history, guarded by exact '
             'reproduction of the supplied bills (see '
             'wattwise.tariff_choice)')
    choice.add_argument('--intervals', required=True,
                        help='Interval CSV in the wattwise.household schema')
    choice.add_argument('--format', default='canonical',
                        choices=['canonical', 'pseg'],
                        help='Interval CSV format (default: canonical)')
    choice.add_argument('--bills', default=None,
                        help='Optional bill CSV; fully covered periods '
                             'are scored and the current tariff must '
                             'reproduce their billed amounts')
    choice.add_argument('--current-tariff-json', default=None,
                        help='Current tariff config JSON file')
    choice.add_argument('--current-tariff', default=None,
                        choices=['pseg-194'],
                        help='Built-in current tariff instead of '
                             '--current-tariff-json')
    choice.add_argument('--supply-rate', type=float, default=None,
                        help='Supply rate for a built-in current tariff')
    choice.add_argument('--candidate-tariff-json', action='append',
                        required=True, dest='candidate_tariff_json',
                        help='Candidate tariff config JSON file; '
                             'repeat for each candidate')
    choice.add_argument('--tolerance-usd', type=float, default=0.01,
                        help='Largest per-period bill reproduction '
                             'error the guard accepts (default: 0.01)')
    choice.add_argument('--out', default=None,
                        help='Write the comparison JSON here '
                             '(default: stdout)')
    choice.add_argument('--provenance', default='observed',
                        choices=['observed', 'scenario', 'demo'],
                        help='Provenance of the input files: observed '
                             'for your own meter and bill files '
                             '(default), demo for synthetic files')
    analysis.add_argument('--root', default='.', help='Repository root containing demo input files')
    analysis.add_argument('--out', default='demo/analysis.json')
    args = parser.parse_args(argv)
    if args.command == "insights":
        print(report())
        return 0
    if args.command == 'analyze':
        import json
        from pathlib import Path
        from .decision_analysis import build_report
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(build_report(args.root), separators=(',', ':'), allow_nan=False), encoding='utf-8')
        print(f'Wrote {output}')
        return 0
    if args.command == 'household':
        from pathlib import Path
        from .household import (HouseholdDataset, SchemaError,
                                build_household_report,
                                load_household_bills,
                                load_household_intervals, report_bytes)
        tariff = _resolve_tariff(
            parser, args.tariff_json, args.tariff, args.supply_rate,
            'household')
        try:
            dataset = HouseholdDataset(
                household_id=args.id,
                intervals=load_household_intervals(
                    args.intervals, input_format=args.format),
                bills=(load_household_bills(args.bills)
                       if args.bills else None),
                tariff=tariff)
            built = build_household_report([dataset])
        except (SchemaError, ValueError, OSError) as exc:
            parser.error(str(exc))
        from .provenance import Provenance, attach_provenance
        report = attach_provenance(
            built,
            Provenance(
                kind=args.provenance,
                status='historical' if args.provenance == 'demo'
                else 'current',
                source='wattwise.cli.household',
                note='Operator-declared provenance of the local '
                     'input files.'))
        text_out = report_bytes(report).decode('utf-8') + '\n'
        if args.out:
            Path(args.out).write_text(text_out, encoding='utf-8')
            print(f'Wrote {args.out}')
        else:
            print(text_out, end='')
        return 0
    if args.command == 'explain-bill':
        import json
        from pathlib import Path
        from .bill_explainer import (explain_bill_change,
                                     load_daily_temperatures)
        from .household import (SchemaError, load_household_intervals,
                                load_tariff_config)
        per_period = (args.baseline_tariff_json
                      or args.current_tariff_json)
        if per_period and (args.tariff_json or args.tariff):
            parser.error(
                'explain-bill: pass either one tariff for both '
                'periods or --baseline-tariff-json with '
                '--current-tariff-json, not both')
        if per_period and not (args.baseline_tariff_json
                               and args.current_tariff_json):
            parser.error(
                'explain-bill: --baseline-tariff-json and '
                '--current-tariff-json must be passed together')
        if per_period and args.supply_rate is not None:
            parser.error(
                'explain-bill: --supply-rate only applies with '
                '--tariff pseg-194')
        try:
            if per_period:
                baseline_tariff = load_tariff_config(
                    args.baseline_tariff_json)
                current_tariff = load_tariff_config(
                    args.current_tariff_json)
            else:
                baseline_tariff = _resolve_tariff(
                    parser, args.tariff_json, args.tariff,
                    args.supply_rate, 'explain-bill')
                current_tariff = baseline_tariff
            explanation = explain_bill_change(
                load_household_intervals(args.baseline_intervals,
                                         input_format=args.format),
                load_household_intervals(args.current_intervals,
                                         input_format=args.format),
                baseline_tariff, current_tariff,
                baseline_days=args.baseline_days,
                current_days=args.current_days,
                baseline_daily_temps_f=(
                    load_daily_temperatures(args.baseline_temps)
                    if args.baseline_temps else None),
                current_daily_temps_f=(
                    load_daily_temperatures(args.current_temps)
                    if args.current_temps else None),
                baseline_billed_usd=args.baseline_billed_usd,
                current_billed_usd=args.current_billed_usd)
        except (SchemaError, ValueError, OSError) as exc:
            parser.error(str(exc))
        from .provenance import Provenance, attach_provenance
        result = attach_provenance(
            explanation.to_dict(),
            Provenance(
                kind=args.provenance,
                status='historical' if args.provenance == 'demo'
                else 'current',
                source='wattwise.cli.explain-bill',
                note='Operator-declared provenance of the local '
                     'input files.'))
        text_out = json.dumps(result, indent=2, sort_keys=True,
                              allow_nan=False) + '\n'
        if args.out:
            Path(args.out).write_text(text_out, encoding='utf-8')
            print(f'Wrote {args.out}')
        else:
            print(text_out, end='')
        return 0

    if args.command == 'tariff-choice':
        import json
        from pathlib import Path
        from .household import (SchemaError, load_household_bills,
                                load_household_intervals,
                                load_tariff_config)
        from .tariff_choice import compare_tariffs
        current = _resolve_tariff(
            parser, args.current_tariff_json, args.current_tariff,
            args.supply_rate, 'tariff-choice')
        try:
            candidates = [load_tariff_config(path)
                          for path in args.candidate_tariff_json]
            result = compare_tariffs(
                load_household_intervals(args.intervals,
                                         input_format=args.format),
                [current, *candidates], current_index=0,
                bills=(load_household_bills(args.bills)
                       if args.bills else None),
                tolerance_usd=args.tolerance_usd)
        except (SchemaError, ValueError, OSError) as exc:
            parser.error(str(exc))
        from .provenance import Provenance, attach_provenance
        report = attach_provenance(
            result.to_dict(),
            Provenance(
                kind=args.provenance,
                status='historical' if args.provenance == 'demo'
                else 'current',
                source='wattwise.cli.tariff-choice',
                note='Operator-declared provenance of the local '
                     'input files.'))
        text_out = json.dumps(report, indent=2, sort_keys=True,
                              allow_nan=False) + '\n'
        if args.out:
            Path(args.out).write_text(text_out, encoding='utf-8')
            print(f'Wrote {args.out}')
        else:
            print(text_out, end='')
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
