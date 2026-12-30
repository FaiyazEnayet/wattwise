package com.wattwise.provenance;

import java.math.BigDecimal;
import java.math.MathContext;
import java.math.RoundingMode;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;

/**
 * Provenance quarantine for observed, scenario, and demo outputs.
 *
 * Ports {@code src/wattwise/provenance.py}.
 */
public final class ProvenanceGuard {

    public static final String PROVENANCE_SCHEMA = "wattwise-provenance/1";
    public static final Set<String> KINDS = Set.of("observed", "scenario", "demo");
    public static final Set<String> STATUSES = Set.of("current", "historical");

    public static final class ProvenanceException extends RuntimeException {
        public ProvenanceException(String message) { super(message); }
    }

    public record Provenance(String kind, String status, String source, String inputDigest, String note) {
        public Provenance {
            if (!KINDS.contains(kind)) {
                throw new ProvenanceException("unknown provenance kind '" + kind + "'; expected observed, scenario, or demo");
            }
            if (!STATUSES.contains(status)) {
                throw new ProvenanceException("unknown provenance status '" + status + "'; expected current or historical");
            }
            if ("demo".equals(kind) && "current".equals(status)) {
                throw new ProvenanceException("demo output is synthetic and historical by construction; it can never be marked current");
            }
            if (source == null || source.isEmpty()) {
                throw new ProvenanceException("provenance requires a source");
            }
        }

        public boolean householdClaimsAllowed() {
            return "observed".equals(kind) && "current".equals(status);
        }

        public Map<String, Object> toMap() {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("schema", PROVENANCE_SCHEMA);
            m.put("kind", kind);
            m.put("status", status);
            m.put("source", source);
            m.put("household_claims_allowed", householdClaimsAllowed());
            if (inputDigest != null) m.put("input_digest", inputDigest);
            if (note != null) m.put("note", note);
            return m;
        }
    }

    private static final Map<String, Provenance> PATH_REGISTRY = Map.ofEntries(
        Map.entry("demo/analysis.json", new Provenance("observed", "current", "wattwise.decision_analysis.build_report", null, "Validated current report.")),
        Map.entry("docs/dashboard.html", new Provenance("observed", "current", "scripts.make_dashboard.main", null, "Renders demo/analysis.json.")),
        Map.entry("demo/forecast_tournament.json", new Provenance("scenario", "historical", "scripts.run_forecast_tournament", null, "Forecast model tournament.")),
        Map.entry("demo/neural_forecast.json", new Provenance("scenario", "historical", "scripts.run_neural_forecast", null, "Neural forecaster benchmark; not promoted.")),
        Map.entry("demo/weather_falsification.json", new Provenance("scenario", "historical", "scripts.run_weather_falsification", null, "Weather association falsification study.")),
        Map.entry("demo/real_metrics.json", new Provenance("scenario", "historical", "scripts.build_demo.build_measured", null, "Measured totals with modeled appliance split.")),
        Map.entry("demo/real_profile.csv", new Provenance("scenario", "historical", "wattwise.measured.make_measured_profile", null, "Hourly totals anchored to measured data.")),
        Map.entry("demo/metrics.json", new Provenance("demo", "historical", "scripts.build_demo.main", null, "Seeded synthetic demo metrics.")),
        Map.entry("demo/profile.csv", new Provenance("demo", "historical", "wattwise.profile.make_demo_profile", null, null)),
        Map.entry("demo/end_use.csv", new Provenance("demo", "historical", "wattwise.profile.make_demo_profile", null, "Synthetic per-appliance split.")),
        Map.entry("demo/weather.csv", new Provenance("demo", "historical", "wattwise.profile.make_demo_weather", null, null)),
        Map.entry("tests/fixtures/synthetic/example_report.json", new Provenance("demo", "historical", "scripts.make_synthetic_fixture", null, "Invented households for public CI."))
    );

    private ProvenanceGuard() {}

    public static Provenance classifyPath(String path) {
        Provenance p = PATH_REGISTRY.get(path);
        if (p == null) {
            throw new ProvenanceException("'" + path + "' is not classified in the provenance registry");
        }
        return p;
    }

    public static List<String> registeredPaths() {
        List<String> keys = new ArrayList<>(PATH_REGISTRY.keySet());
        Collections.sort(keys);
        return keys;
    }

    /**
     * SHA-256 over canonical 9-significant-digit numeric leaves, excluding top-level "provenance".
     * Matches Python {@code wattwise.provenance.numeric_fingerprint}.
     */
    public static String numericFingerprint(Map<String, Object> payload) {
        List<String[]> leaves = new ArrayList<>();
        collectLeaves(payload, "", leaves);
        StringBuilder json = new StringBuilder("[");
        for (int i = 0; i < leaves.size(); i++) {
            if (i > 0) json.append(',');
            String[] pair = leaves.get(i);
            json.append('[').append(quote(pair[0])).append(',').append(quote(pair[1])).append(']');
        }
        json.append(']');
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            byte[] digest = md.digest(json.toString().getBytes(StandardCharsets.UTF_8));
            StringBuilder hex = new StringBuilder(digest.length * 2);
            for (byte b : digest) hex.append(String.format("%02x", b));
            return hex.toString();
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 unavailable", e);
        }
    }

    public static Map<String, Object> attachProvenance(Map<String, Object> payload, Provenance provenance) {
        if (payload.containsKey("provenance")) {
            throw new ProvenanceException("payload already carries provenance; refusing to replace it");
        }
        String before = numericFingerprint(payload);
        Map<String, Object> labeled = new LinkedHashMap<>(payload);
        Map<String, Object> block = provenance.toMap();
        block.put("numeric_fingerprint", before);
        labeled.put("provenance", block);
        return labeled;
    }

    @SuppressWarnings("unchecked")
    public static Map<String, Object> validateProvenance(Map<String, Object> payload) {
        if (payload == null || !payload.containsKey("provenance")) {
            throw new ProvenanceException("output carries no provenance label");
        }
        Object rawBlock = payload.get("provenance");
        if (!(rawBlock instanceof Map<?, ?> blockMap)) {
            throw new ProvenanceException("provenance block is malformed");
        }
        Map<String, Object> block = (Map<String, Object>) blockMap;
        if (!PROVENANCE_SCHEMA.equals(block.get("schema"))) {
            throw new ProvenanceException("provenance block has an unknown schema");
        }
        new Provenance(
            (String) block.get("kind"),
            (String) block.get("status"),
            (String) block.get("source"),
            (String) block.get("input_digest"),
            (String) block.get("note")
        );
        String recorded = (String) block.get("numeric_fingerprint");
        if (recorded != null && !recorded.equals(numericFingerprint(payload))) {
            throw new ProvenanceException("a numerical value changed after labeling; fingerprint mismatch");
        }
        return block;
    }

    public static Map<String, Object> requireHouseholdClaimSource(Map<String, Object> payload, boolean requireCurrent) {
        Map<String, Object> block = validateProvenance(payload);
        if (!"observed".equals(block.get("kind"))) {
            throw new ProvenanceException(block.get("kind") + " output cannot source a household claim; only observed output can");
        }
        if (requireCurrent && !"current".equals(block.get("status"))) {
            throw new ProvenanceException("historical observed output cannot source a current household claim");
        }
        return block;
    }

    @SuppressWarnings("unchecked")
    private static void collectLeaves(Object value, String path, List<String[]> leaves) {
        if (value instanceof Map<?, ?> map) {
            TreeMap<String, Object> sorted = new TreeMap<>();
            for (Map.Entry<?, ?> e : map.entrySet()) {
                sorted.put(String.valueOf(e.getKey()), e.getValue());
            }
            for (Map.Entry<String, Object> e : sorted.entrySet()) {
                if (path.isEmpty() && "provenance".equals(e.getKey())) continue;
                collectLeaves(e.getValue(), path + "/" + e.getKey(), leaves);
            }
        } else if (value instanceof List<?> list) {
            for (int i = 0; i < list.size(); i++) {
                collectLeaves(list.get(i), path + "[" + i + "]", leaves);
            }
        } else if (value == null || value instanceof Boolean || value instanceof String) {
            // Ignored by numeric fingerprint.
        } else if (value instanceof Number num) {
            BigDecimal bd = BigDecimal.valueOf(num.doubleValue()).round(new MathContext(9, RoundingMode.HALF_EVEN));
            String repr = Double.toString(bd.doubleValue());
            leaves.add(new String[]{path, repr});
        } else {
            leaves.add(new String[]{path, "<" + value.getClass().getSimpleName() + ">"});
        }
    }

    private static String quote(String s) {
        StringBuilder sb = new StringBuilder("\"");
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '"' || c == '\\') sb.append('\\').append(c);
            else sb.append(c);
        }
        sb.append('"');
        return sb.toString();
    }
}
