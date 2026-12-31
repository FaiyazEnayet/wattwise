# WattWise Java 17 Package (`wattwise:wattwise`)

The standalone, zero-runtime-dependency Java 17 core for WattWise (`wattwise:wattwise`, released as `v2.0.0`). It reproduces household electricity bills from 15-minute smart-meter readings and tariff schedules, reconciles end-exclusive billing periods, audits Green Button ESPI XML exports, computes tariff-switching regret, and solves load-shifting schedules.

## Quick start

### Option A: Download the prebuilt JAR release

Download [`wattwise-java17.jar.zip`](https://github.com/FaiyazEnayet/wattwise/releases/download/v2.0.0/wattwise-java17.jar.zip) from the [`v2.0.0` release](https://github.com/FaiyazEnayet/wattwise/releases/tag/v2.0.0), unzip it, and run the CLI directly with JDK 17+:

```sh
unzip wattwise-java17.jar.zip
java -jar wattwise.jar --help
```

### Option B: Install via Maven (GitHub Packages)

Add the GitHub Packages repository to your Maven `settings.xml` (or project `pom.xml`) and authenticate with a token that has `read:packages`:

```xml
<repositories>
  <repository>
    <id>github</id>
    <url>https://maven.pkg.github.com/FaiyazEnayet/wattwise</url>
  </repository>
</repositories>
```

```xml
<dependency>
  <groupId>wattwise</groupId>
  <artifactId>wattwise</artifactId>
  <version>2.0.0</version>
</dependency>
```

### Option C: Build and verify from source

```sh
cd java
mvn test
./scripts/build_jar.sh
java -jar dist/wattwise.jar --help
```

Expected output: the CLI prints available subcommands and exits cleanly with zero external runtime dependencies.

## What it includes

- **Tariff and billing engine**: Flat, time-of-use, and seasonal tariff evaluation with end-exclusive period reconciliation and exact bill checks.
- **Switching regret**: Year-long replay across Rates 180, 194, and 195 with editable supply assumptions.
- **ESPI XML audit**: Reads and validates Green Button smart-meter XML exports against declared registries.
- **Optimization solvers**: Joint EV and HVAC co-optimization and load-shifting task scheduling with parity verification (`com.wattwise.ParityRunner`).
- **Zero runtime dependencies**: Built and packaged strictly with the JDK 17 standard library.

## Package layout

- `pom.xml`: Maven build and test configuration (`junit-jupiter` test scope only).
- `src/main/java/com/wattwise/`: Tariff, billing, reconciliation, ESPI XML audit, optimization, and CLI entrypoint (`com.wattwise.cli.WattWiseCli`).
- `src/test/java/com/wattwise/`: Unit and parity test suites.
- `scripts/build_jar.sh`: Zero-dependency executable JAR packaging script outputting `dist/wattwise.jar`.
