package com.wattwise.espi;

import com.wattwise.data.Tariff;
import java.io.IOException;
import java.io.StringReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.time.ZoneId;
import java.time.ZonedDateTime;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import javax.xml.XMLConstants;
import javax.xml.parsers.DocumentBuilderFactory;
import org.w3c.dom.Document;
import org.w3c.dom.Element;
import org.w3c.dom.NodeList;
import org.xml.sax.InputSource;

/**
 * Strict Green Button ESPI XML Atom parser and deterministic bill-audit engine mirroring
 * src/wattwise/espi_audit.py. Rejects XXE, malformed XML, bad powerOfTenMultiplier values,
 * negative/non-finite readings, duplicate starts, overlapping intervals, and non-monotonic ordering.
 */
public final class EspiAudit {
    public static final String SCHEMA = "wattwise-espi-bill-audit/1";
    public static final String ESPI_NS = "http://naesb.org/espi";

    public static class InvalidExportException extends IllegalArgumentException {
        public InvalidExportException(String message) {
            super(message);
        }
    }

    public record EspiReading(long epochStart, int durationSeconds, double kwh, int multiplier) {}

    public record AuditResult(
            String schema,
            String timezone,
            String tariffName,
            String status,
            int readingCount,
            int days,
            double totalKwh,
            double peakKwh,
            double offpeakKwh,
            double peakShare,
            double blendedPricePerKwh,
            double peakEnergyUsd,
            double offpeakEnergyUsd,
            double energyUsd,
            double fixedChargeUsd,
            double modeledBillUsd,
            Double actualBilledUsd,
            Double billDiffUsd,
            Double absErrorUsd,
            Double relativeErrorPct,
            double toleranceUsd,
            Boolean withinTolerance) {}

    private EspiAudit() {}

    public static List<EspiReading> parseIntervals(Path xmlPath) throws IOException {
        return parseIntervals(Files.readString(xmlPath, StandardCharsets.UTF_8));
    }

    public static List<EspiReading> parseIntervals(String xmlContent) {
        Document doc;
        try {
            DocumentBuilderFactory factory = DocumentBuilderFactory.newInstance();
            factory.setNamespaceAware(true);
            factory.setFeature(XMLConstants.FEATURE_SECURE_PROCESSING, true);
            factory.setFeature("http://apache.org/xml/features/disallow-doctype-decl", true);
            factory.setFeature("http://xml.org/sax/features/external-general-entities", false);
            factory.setFeature("http://xml.org/sax/features/external-parameter-entities", false);
            doc = factory.newDocumentBuilder().parse(new InputSource(new StringReader(xmlContent)));
        } catch (Exception e) {
            throw new InvalidExportException("Malformed ESPI XML: " + e.getMessage());
        }

        NodeList blocks = doc.getElementsByTagNameNS(ESPI_NS, "IntervalBlock");
        if (blocks.getLength() == 0) {
            throw new InvalidExportException("ESPI feed contains no IntervalBlock elements");
        }

        List<EspiReading> readings = new ArrayList<>();
        long prevStart = Long.MIN_VALUE;
        long prevEnd = Long.MIN_VALUE;

        for (int b = 0; b < blocks.getLength(); b++) {
            Element block = (Element) blocks.item(b);
            int multiplier = 0;
            String multTxt = firstText(block, "powerOfTenMultiplier");
            if (multTxt != null) {
                try {
                    multiplier = Integer.parseInt(multTxt.trim());
                } catch (NumberFormatException e) {
                    throw new InvalidExportException("powerOfTenMultiplier '" + multTxt + "' is not an integer");
                }
            }
            double scale = Math.pow(10.0, multiplier);
            if (scale == 0.0 || !Double.isFinite(scale)) {
                throw new InvalidExportException("powerOfTenMultiplier " + multiplier + " is not representable");
            }

            NodeList items = block.getElementsByTagNameNS(ESPI_NS, "IntervalReading");
            for (int i = 0; i < items.getLength(); i++) {
                Element item = (Element) items.item(i);
                long start = parseRequiredLong(item, "start");
                int duration = (int) parseRequiredLong(item, "duration");
                if (duration <= 0) {
                    throw new InvalidExportException("IntervalReading duration must be positive, got " + duration);
                }
                double rawVal = parseRequiredDouble(item, "value");
                if (!Double.isFinite(rawVal) || rawVal < 0.0) {
                    throw new InvalidExportException("IntervalReading value must be finite and nonnegative, got " + rawVal);
                }
                if (prevStart != Long.MIN_VALUE) {
                    if (start == prevStart) {
                        throw new InvalidExportException("Duplicate IntervalReading start epoch: " + start);
                    }
                    if (start < prevStart) {
                        throw new InvalidExportException("Non-monotonic IntervalReading start epoch: " + start);
                    }
                    if (start < prevEnd) {
                        throw new InvalidExportException("Overlapping IntervalReading at epoch: " + start);
                    }
                }
                // ESPI uom=72 values are Wh scaled by 10^multiplier -> divide by 1000 for kWh.
                double kwh = (rawVal * scale) / 1000.0;
                readings.add(new EspiReading(start, duration, kwh, multiplier));
                prevStart = start;
                prevEnd = start + duration;
            }
        }

        if (readings.isEmpty()) {
            throw new InvalidExportException("ESPI feed contains no IntervalReading elements");
        }
        return readings;
    }

    public static AuditResult auditBill(
            String xmlContent,
            Tariff tariff,
            String timezone,
            Double billedUsd,
            double toleranceUsd) {
        Tariff.requireNonNegativeFinite("tolerance_usd", toleranceUsd);
        ZoneId zone = ZoneId.of(timezone);
        List<EspiReading> readings = parseIntervals(xmlContent);

        double peakKwh = 0.0;
        double offpeakKwh = 0.0;
        double peakUsd = 0.0;
        double offpeakUsd = 0.0;
        Set<LocalDate> localDates = new LinkedHashSet<>();

        for (EspiReading r : readings) {
            ZonedDateTime zdt = Instant.ofEpochSecond(r.epochStart()).atZone(zone);
            LocalDateTime ldt = zdt.toLocalDateTime();
            localDates.add(ldt.toLocalDate());
            double price = tariff.marginalPrice(ldt);
            if (tariff.isPeak(ldt)) {
                peakKwh += r.kwh();
                peakUsd += r.kwh() * price;
            } else {
                offpeakKwh += r.kwh();
                offpeakUsd += r.kwh() * price;
            }
        }

        int days = localDates.size();
        double totalKwh = peakKwh + offpeakKwh;
        double energyUsd = peakUsd + offpeakUsd;
        double fixedUsd = tariff.fixedCharge(days);
        double modeledBillUsd = energyUsd + fixedUsd;
        double peakShare = totalKwh > 0.0 ? peakKwh / totalKwh : 0.0;
        double blendedPrice = totalKwh > 0.0 ? energyUsd / totalKwh : 0.0;

        String status;
        Double diff = null;
        Double absErr = null;
        Double relErr = null;
        Boolean within = null;
        if (billedUsd == null) {
            status = "unverified";
        } else {
            diff = billedUsd - modeledBillUsd;
            absErr = Math.abs(diff);
            relErr = billedUsd != 0.0 ? 100.0 * absErr / billedUsd : 0.0;
            within = absErr <= toleranceUsd;
            status = within ? "match" : "mismatch";
        }

        return new AuditResult(
                SCHEMA, timezone, tariff.name(), status, readings.size(), days,
                totalKwh, peakKwh, offpeakKwh, peakShare, blendedPrice,
                peakUsd, offpeakUsd, energyUsd, fixedUsd, modeledBillUsd,
                billedUsd, diff, absErr, relErr, toleranceUsd, within);
    }

    private static String firstText(Element parent, String localName) {
        NodeList nodes = parent.getElementsByTagNameNS(ESPI_NS, localName);
        if (nodes.getLength() == 0) return null;
        return nodes.item(0).getTextContent();
    }

    private static long parseRequiredLong(Element parent, String localName) {
        String txt = firstText(parent, localName);
        if (txt == null) throw new InvalidExportException("Missing required ESPI field: " + localName);
        try {
            return Long.parseLong(txt.trim());
        } catch (NumberFormatException e) {
            throw new InvalidExportException("Invalid integer for " + localName + ": '" + txt + "'");
        }
    }

    private static double parseRequiredDouble(Element parent, String localName) {
        String txt = firstText(parent, localName);
        if (txt == null) throw new InvalidExportException("Missing required ESPI field: " + localName);
        try {
            return Double.parseDouble(txt.trim());
        } catch (NumberFormatException e) {
            throw new InvalidExportException("Invalid numeric value for " + localName + ": '" + txt + "'");
        }
    }
}
