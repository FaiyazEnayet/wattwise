# Contributing to WattWise

Thanks for your interest in WattWise. Contributions that make the bill accounting more exact, the tariff support wider, or the documentation clearer are all welcome.

## Getting set up

WattWise targets Java 17 for the core implementation and TypeScript for the browser calculator. From a fresh clone:

```sh
mkdir -p build/classes
javac --release 17 -d build/classes $(find java/src/main/java java/src/test/java -name '*.java')
java -cp build/classes com.wattwise.ParityRunner
node --test tests/test_dashboard_math.cjs
```

The test suite is the same one CI runs on every pull request, so a
green local run is a good predictor of a green CI run.

## How to contribute

1. For a small fix, open a pull request directly. For a larger change,
   or anything that changes reported numbers, please open an issue
   first so the design can be agreed before code is written.
2. Fork the repository, create a branch from `main`, and keep the
   change focused on one thing.
3. Add or update tests with your change. Bug fixes need a regression
   test that fails on the old behavior and passes with the fix.
4. Update the documentation in the same pull request when behavior
   changes, including the README and `CHANGELOG.md` where they state
   the behavior you changed.
5. Make sure the Java parity suite and dashboard arithmetic test pass, then open the pull
   request against `main` with a clear description of what changed and
   why.

## Research standards

WattWise results only mean something if the evaluation stays
honest. Contributions are held to the same standard as the existing
code:

- **Measured, reconstructed, and forecast stay distinct.** Original
  measurements, reconstructed accounting, forecasts, and counterfactual
  scenarios are never blended into one number. Every result states which
  kind of evidence it rests on.
- **Bills reproduce exactly.** Tariff and billing changes keep the
  recorded bills reproduced to the cent, with any residual stated rather
  than rounded away.
- **No invented usage.** Missing interval data stays missing. Gaps are
  reported as gaps, never filled with plausible numbers presented as
  measured.
- **Numbers carry their context.** Reported savings state the tariff,
  the period, and the weather basis behind them, so a counterfactual is
  never read as a measured saving.
- **Bring your own tariff.** New tariff support goes through the shared
  config schema with strict validation, so a malformed config fails
  loudly instead of pricing quietly wrong.

## Data policy

Please do not include household interval data, utility bills, account
numbers, or service addresses in pull requests. Personal energy data
stays local. Code, tests with small synthetic fixtures, example tariff
configs, and documentation are all welcome.

## Code style

Match the style of the surrounding code: plain Java or TypeScript, clear names,
comments that state what a method or function guarantees, and tests that pin
behavior with known answers where possible. There is no separate
formatter config in the repository, so consistency with nearby code is
the guide.

## Conduct

Be respectful and constructive in issues and pull requests. Critique
code and evidence, not people. GitHub's community standards apply:
https://docs.github.com/en/site-policy/github-terms/github-community-guidelines

## Security issues

Please do not report vulnerabilities in public issues. See
[SECURITY.md](SECURITY.md) for the private reporting route.
