package com.wattwise.greenbutton;

import com.wattwise.contracts.IntervalContracts;
import org.w3c.dom.Document;
import org.w3c.dom.Element;
import org.w3c.dom.NodeList;
import org.xml.sax.InputSource;

import javax.xml.XMLConstants;
import javax.xml.parsers.DocumentBuilder;
import javax.xml.parsers.DocumentBuilderFactory;
import java.io.IOException;
import java.io.StringReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.time.ZoneId;
import java.time.ZoneOffset;
import java.time.ZonedDateTime;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;

/**
 * Full Green Button ESPI XML parser and strict ingestion validator.
 *
 * Ports {@code src/wattwise/greenbutton.py}.
 */
public final class GreenButtonParser {

    public static final String ESPI_NS = "http://naesb.org/espi";
    public static final ZoneId NY_ZONE = ZoneId.of("America/New_York");

    public record HourSegment(LocalDateTime localHour, double overlapSeconds) {}

    public record RawReading(long epochSeconds, long durationSeconds, double wh) {}

    public record IngestResult(
        Map<ZonedDateTime, Double> hourlyKwh,
        List<IntervalContracts.DataQualityEvent> events,
        Map<String, String> dayStates,
        List<String> missingHours,
        int rows,
        String timezone
    ) {}

    private GreenButtonParser() {}

    /**
     * Splits [epoch, epoch + duration) at local clock-hour boundaries,
     * conserving energy across DST transitions.
     */
    public static List<HourSegment> hourSegments(double epoch, double duration, ZoneId zone) {
        List<HourSegment> out = new ArrayList<>();
        double end = epoch + duration;
        double cursor = epoch;
        while (cursor < end) {
            long sec = (long) Math.floor(cursor);
            long nanos = (long) Math.round((cursor - sec) * 1_000_000_000.0);
            ZonedDateTime local = Instant.ofEpochSecond(sec, nanos).atZone(zone);
            double intoHour = local.getMinute() * 60.0 + local.getSecond() + local.getNano() / 1_000_000_000.0;
            double boundary = cursor - intoHour + 3600.0;
            double segEnd = Math.min(end, boundary);
            LocalDateTime stamp = local.toLocalDateTime().withMinute(0).withSecond(0).withNano(0);
            out.add(new HourSegment(stamp, segEnd - cursor));
            cursor = segEnd;
        }
        return out;
    }

    /**
     * Flexible Green Button XML reader returning hourly kWh indexed by naive local hour.
     * Readings with non-hour durations are allocated across overlapping clock hours.
     */
    public static Map<LocalDateTime, Double> readGreenButtonXml(String pathOrXml, ZoneId zone) throws IOException {
        String xmlText = loadXmlText(pathOrXml);
        Document doc = parseXmlDocument(xmlText);
        TreeMap<LocalDateTime, Double> series = new TreeMap<>();

        NodeList blocks = doc.getElementsByTagNameNS(ESPI_NS, "IntervalBlock");
        for (int bi = 0; bi < blocks.getLength(); bi++) {
            Element block = (Element) blocks.item(bi);
            int multiplier = 0;
            String multTxt = findFirstText(block, "powerOfTenMultiplier");
            if (multTxt != null) {
                try {
                    multiplier = Integer.parseInt(multTxt);
                } catch (NumberFormatException ignored) {
                    multiplier = 0;
                }
            }
            double scale = Math.pow(10.0, multiplier);
            NodeList readings = block.getElementsByTagNameNS(ESPI_NS, "IntervalReading");
            for (int ri = 0; ri < readings.getLength(); ri++) {
                Element reading = (Element) readings.item(ri);
                String startTxt = findChildTimePeriodText(reading, "start");
                String durTxt = findChildTimePeriodText(reading, "duration");
                String valTxt = findDirectChildText(reading, "value");
                if (startTxt == null || valTxt == null) {
                    continue;
                }
                try {
                    long epoch = Long.parseLong(startTxt);
                    Instant.ofEpochSecond(epoch).atZone(zone);
                    double wh = Double.parseDouble(valTxt) * scale;
                    double durS = (durTxt != null && !durTxt.isEmpty()) ? Double.parseDouble(durTxt) : 3600.0;
                    if (durS <= 0.0) continue;
                    double kwhTotal = wh / 1000.0;
                    for (HourSegment seg : hourSegments(epoch, durS, zone)) {
                        series.merge(seg.localHour(), kwhTotal * seg.overlapSeconds() / durS, Double::sum);
                    }
                } catch (RuntimeException ignored) {
                    // Lenient reader skips malformed readings; strict ingest rejects them.
                }
            }
        }
        if (series.isEmpty()) {
            throw new IllegalArgumentException("No interval readings found in Green Button XML.");
        }
        LocalDateTime first = series.firstKey();
        LocalDateTime last = series.lastKey();
        TreeMap<LocalDateTime, Double> dense = new TreeMap<>();
        for (LocalDateTime cur = first; !cur.isAfter(last); cur = cur.plusHours(1)) {
            dense.put(cur, series.getOrDefault(cur, 0.0));
        }
        return dense;
    }

    /**
     * Strict Green Button XML ingestion (P6): refuses malformed XML, bad multipliers,
     * missing fields, duplicates, non-monotonic order, non-hour durations, off-grid starts,
     * negative/non-finite readings, and overlaps. Missing hours stay absent (never zero-filled).
     */
    public static IngestResult ingestGreenButtonXml(String pathOrXml) throws IOException {
        String xmlText = loadXmlText(pathOrXml);
        Document doc;
        try {
            doc = parseXmlDocument(xmlText);
        } catch (RuntimeException ex) {
            throw new IntervalContracts.InvalidExportException(
                "Invalid Green Button export semantics; see events",
                List.of(new IntervalContracts.DataQualityEvent(
                    IntervalContracts.DataQualityKind.INVALID_EXPORT, null,
                    "Green Button feed is not well-formed XML: " + ex.getMessage(), "error")));
        }

        List<RawReading> readings = new ArrayList<>();
        List<IntervalContracts.DataQualityEvent> parseEvents = new ArrayList<>();
        NodeList blocks = doc.getElementsByTagNameNS(ESPI_NS, "IntervalBlock");
        for (int bi = 0; bi < blocks.getLength(); bi++) {
            Element block = (Element) blocks.item(bi);
            String multTxt = findFirstText(block, "powerOfTenMultiplier");
            double scale = 1.0;
            boolean multOk = true;
            if (multTxt != null) {
                try {
                    int m = Integer.parseInt(multTxt);
                    scale = Math.pow(10.0, m);
                    if (!Double.isFinite(scale) || scale == 0.0) {
                        throw new ArithmeticException("unrepresentable multiplier");
                    }
                } catch (RuntimeException ex) {
                    multOk = false;
                    parseEvents.add(new IntervalContracts.DataQualityEvent(
                        IntervalContracts.DataQualityKind.INVALID_EXPORT, null,
                        "powerOfTenMultiplier '" + multTxt + "' is not a representable integer power of ten", "error"));
                }
            }
            NodeList nodes = block.getElementsByTagNameNS(ESPI_NS, "IntervalReading");
            for (int ri = 0; ri < nodes.getLength(); ri++) {
                Element reading = (Element) nodes.item(ri);
                String startTxt = findChildTimePeriodText(reading, "start");
                String durTxt = findChildTimePeriodText(reading, "duration");
                String valTxt = findDirectChildText(reading, "value");
                List<String> missing = new ArrayList<>();
                if (startTxt == null || startTxt.isEmpty()) missing.add("start");
                if (durTxt == null || durTxt.isEmpty()) missing.add("duration");
                if (valTxt == null || valTxt.isEmpty()) missing.add("value");
                if (!missing.isEmpty()) {
                    parseEvents.add(new IntervalContracts.DataQualityEvent(
                        IntervalContracts.DataQualityKind.INVALID_EXPORT, null,
                        "Green Button reading is missing " + String.join(", ", missing), "error"));
                    continue;
                }
                try {
                    long epoch = Long.parseLong(startTxt);
                    long dur = Long.parseLong(durTxt);
                    double wh = multOk ? Double.parseDouble(valTxt) * scale : 0.0;
                    Instant.ofEpochSecond(epoch).atZone(ZoneOffset.UTC);
                    readings.add(new RawReading(epoch, dur, wh));
                } catch (RuntimeException ex) {
                    parseEvents.add(new IntervalContracts.DataQualityEvent(
                        IntervalContracts.DataQualityKind.INVALID_EXPORT, null,
                        "Malformed Green Button reading start=" + startTxt + " duration=" + durTxt + " value=" + valTxt, "error"));
                }
            }
        }
        if (!parseEvents.isEmpty()) {
            throw new IntervalContracts.InvalidExportException("Invalid Green Button export semantics; see events", parseEvents);
        }
        if (readings.isEmpty()) {
            throw new IllegalArgumentException("No interval readings found in Green Button XML.");
        }

        List<IntervalContracts.DataQualityEvent> events = new ArrayList<>();
        Map<Long, Integer> seen = new HashMap<>();
        for (RawReading r : readings) {
            int c = seen.merge(r.epochSeconds(), 1, Integer::sum);
            if (c == 2) {
                events.add(new IntervalContracts.DataQualityEvent(
                    IntervalContracts.DataQualityKind.DUPLICATE,
                    Instant.ofEpochSecond(r.epochSeconds()).toString(),
                    "Green Button reading starts twice at the same epoch; never summed blindly", "error"));
            }
        }
        for (int i = 1; i < readings.size(); i++) {
            if (readings.get(i).epochSeconds() < readings.get(i - 1).epochSeconds()) {
                events.add(new IntervalContracts.DataQualityEvent(
                    IntervalContracts.DataQualityKind.NON_MONOTONIC,
                    Instant.ofEpochSecond(readings.get(i).epochSeconds()).toString(),
                    "Green Button readings are not in epoch order; rows are not re-sorted silently", "error"));
                break;
            }
        }
        for (RawReading r : readings) {
            if (r.durationSeconds() <= 0 || r.durationSeconds() % 3600 != 0) {
                events.add(new IntervalContracts.DataQualityEvent(
                    IntervalContracts.DataQualityKind.TIME_UNIT_MISMATCH,
                    Instant.ofEpochSecond(r.epochSeconds()).toString(),
                    "duration " + r.durationSeconds() + " seconds is not a whole number of hours on the hourly grid", "error"));
                break;
            }
            if (r.epochSeconds() % 3600 != 0) {
                events.add(new IntervalContracts.DataQualityEvent(
                    IntervalContracts.DataQualityKind.TIME_UNIT_MISMATCH,
                    Instant.ofEpochSecond(r.epochSeconds()).toString(),
                    "reading start is not on the hourly grid; its energy is never shifted", "error"));
                break;
            }
            if (!Double.isFinite(r.wh()) || r.wh() < 0.0) {
                events.add(new IntervalContracts.DataQualityEvent(
                    IntervalContracts.DataQualityKind.INVALID_EXPORT,
                    Instant.ofEpochSecond(r.epochSeconds()).toString(),
                    "non-finite or negative reading", "error"));
                break;
            }
        }
        if (!events.isEmpty()) {
            throw new IntervalContracts.InvalidExportException("Invalid Green Button export semantics; see events", events);
        }

        Map<ZonedDateTime, Double> hourly = new TreeMap<>((a, b) -> a.toInstant().compareTo(b.toInstant()));
        Instant minInstant = null;
        Instant maxInstant = null;
        for (RawReading r : readings) {
            long hours = r.durationSeconds() / 3600L;
            double perHour = (r.wh() / 1000.0) / hours;
            for (long i = 0; i < hours; i++) {
                Instant inst = Instant.ofEpochSecond(r.epochSeconds() + i * 3600L);
                ZonedDateTime zdt = inst.atZone(NY_ZONE).withMinute(0).withSecond(0).withNano(0);
                if (hourly.containsKey(zdt)) {
                    throw new IntervalContracts.InvalidExportException(
                        "Overlapping Green Button readings cover the same hour; never summed blindly",
                        List.of(new IntervalContracts.DataQualityEvent(
                            IntervalContracts.DataQualityKind.DUPLICATE, zdt.toString(),
                            "two readings cover the same hour", "error")));
                }
                hourly.put(zdt, perHour);
                if (minInstant == null || inst.isBefore(minInstant)) minInstant = inst;
                if (maxInstant == null || inst.isAfter(maxInstant)) maxInstant = inst;
            }
        }

        Map<ZonedDateTime, Double> grid = new TreeMap<>((a, b) -> a.toInstant().compareTo(b.toInstant()));
        List<String> missingHours = new ArrayList<>();
        Set<LocalDate> days = new TreeSet<>();
        for (Instant cur = minInstant; !cur.isAfter(maxInstant); cur = cur.plusSeconds(3600)) {
            ZonedDateTime zdt = cur.atZone(NY_ZONE).withMinute(0).withSecond(0).withNano(0);
            days.add(zdt.toLocalDate());
            Double v = hourly.get(zdt);
            if (v == null) {
                grid.put(zdt, Double.NaN);
                missingHours.add(zdt.toString());
            } else {
                grid.put(zdt, v);
            }
        }

        List<IntervalContracts.DataQualityEvent> reportEvents = new ArrayList<>();
        reportEvents.add(new IntervalContracts.DataQualityEvent(
            IntervalContracts.DataQualityKind.RAW_TIMESTAMP,
            minInstant.atZone(NY_ZONE).toString(),
            "epoch seconds converted to timezone-aware America/New_York; " + hourly.size() + " readings",
            "info"));
        Map<String, String> dayStates = new LinkedHashMap<>();
        for (LocalDate day : days) {
            int present = 0;
            boolean hasMissing = false;
            for (Map.Entry<ZonedDateTime, Double> e : grid.entrySet()) {
                if (!e.getKey().toLocalDate().equals(day)) continue;
                if (Double.isNaN(e.getValue())) hasMissing = true;
                else present++;
            }
            int expected = IntervalContracts.expectedSlots(day, 60);
            LocalDate[] tr = IntervalContracts.dstTransitionDates(day.getYear());
            boolean isDst = day.equals(tr[0]) || day.equals(tr[1]);
            if (isDst) {
                reportEvents.add(new IntervalContracts.DataQualityEvent(
                    IntervalContracts.DataQualityKind.DST_TRANSITION, day.toString(),
                    "DST transition day: " + present + " of " + expected + " hours", "info"));
            }
            String state;
            if (hasMissing) state = IntervalContracts.DayState.COVERAGE_GAP.value();
            else if (isDst && present == expected) state = IntervalContracts.DayState.DST_TRANSITION.value();
            else if (isDst) state = IntervalContracts.DayState.DST_UNRESOLVED.value();
            else state = IntervalContracts.DayState.COMPLETE.value();
            dayStates.put(day.toString(), state);
        }

        return new IngestResult(
            grid,
            reportEvents,
            dayStates,
            missingHours,
            grid.size(),
            "America/New_York (tz-aware; epoch seconds are absolute, no offset invented)"
        );
    }

    private static String loadXmlText(String pathOrXml) throws IOException {
        String prefix = pathOrXml.length() > 5000 ? pathOrXml.substring(0, 5000) : pathOrXml;
        if (prefix.contains("<feed") || pathOrXml.stripLeading().startsWith("<")) {
            return pathOrXml;
        }
        return Files.readString(Path.of(pathOrXml), StandardCharsets.UTF_8);
    }

    private static Document parseXmlDocument(String xmlText) {
        try {
            DocumentBuilderFactory factory = DocumentBuilderFactory.newInstance();
            factory.setNamespaceAware(true);
            factory.setFeature(XMLConstants.FEATURE_SECURE_PROCESSING, true);
            factory.setFeature("http://apache.org/xml/features/disallow-doctype-decl", true);
            factory.setFeature("http://xml.org/sax/features/external-general-entities", false);
            factory.setFeature("http://xml.org/sax/features/external-parameter-entities", false);
            DocumentBuilder builder = factory.newDocumentBuilder();
            return builder.parse(new InputSource(new StringReader(xmlText)));
        } catch (Exception ex) {
            throw new RuntimeException(ex.getMessage(), ex);
        }
    }

    private static String findFirstText(Element parent, String localName) {
        NodeList list = parent.getElementsByTagNameNS(ESPI_NS, localName);
        if (list.getLength() == 0) return null;
        String text = list.item(0).getTextContent();
        return text == null ? null : text.trim();
    }

    private static String findChildTimePeriodText(Element reading, String localName) {
        NodeList tp = reading.getElementsByTagNameNS(ESPI_NS, "timePeriod");
        if (tp.getLength() == 0) return null;
        return findDirectChildText((Element) tp.item(0), localName);
    }

    private static String findDirectChildText(Element parent, String localName) {
        NodeList children = parent.getChildNodes();
        for (int i = 0; i < children.getLength(); i++) {
            if (children.item(i) instanceof Element el && localName.equals(el.getLocalName())) {
                String text = el.getTextContent();
                return text == null ? null : text.trim();
            }
        }
        return null;
    }
}
