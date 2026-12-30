package com.wattwise.registry;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDate;
import java.time.ZoneId;
import java.time.format.DateTimeParseException;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;

/**
 * Fail-closed validator for both legacy tariff_schedule.json (2026.1) and Open Tariff Registry
 * entries (open-tariff-registry/1), mirroring src/wattwise/tariff_registry.py.
 */
public final class TariffRegistryValidator {
    public static final String REGISTRY_SCHEMA_ID = "open-tariff-registry/1";

    public static class TariffRegistryException extends IllegalArgumentException {
        private final List<String> errors;

        public TariffRegistryException(List<String> errors) {
            super(String.join("; ", errors));
            this.errors = List.copyOf(errors);
        }

        public List<String> errors() {
            return errors;
        }
    }

    public record ValidationResult(String path, String kind, String id, boolean valid, List<String> errors) {}

    private TariffRegistryValidator() {}

    public static Set<Integer> expandHours(int startHour, int endHour) {
        if (startHour == endHour) {
            throw new IllegalArgumentException(
                    "hour window must be non-empty (" + startHour + " -> " + endHour + ")");
        }
        Set<Integer> hours = new TreeSet<>();
        if (startHour < endHour) {
            for (int h = startHour; h < Math.min(endHour, 24); h++) {
                hours.add(h);
            }
        } else {
            for (int h = startHour; h < 24; h++) hours.add(h);
            for (int h = 0; h < endHour; h++) hours.add(h);
        }
        return hours;
    }

    public static ValidationResult validateFile(Path path, String kind) {
        try {
            String text = Files.readString(path, StandardCharsets.UTF_8);
            Map<String, Object> payload = JsonValue.parseObject(text);
            String matched = validatePayload(payload, kind);
            String id = "registry".equals(matched)
                    ? String.valueOf(payload.get("tariff_id"))
                    : "tariff_schedule/" + payload.get("version");
            return new ValidationResult(path.toString(), matched, id, true, List.of());
        } catch (TariffRegistryException e) {
            return new ValidationResult(path.toString(), kind, "", false, e.errors());
        } catch (IOException | IllegalArgumentException e) {
            return new ValidationResult(path.toString(), kind, "", false, List.of(e.getMessage()));
        }
    }

    public static String validatePayload(Map<String, Object> payload, String kind) {
        String effectiveKind = kind;
        if ("auto".equals(effectiveKind)) {
            effectiveKind = REGISTRY_SCHEMA_ID.equals(payload.get("schema")) ? "registry" : "schedule";
        }
        if ("registry".equals(effectiveKind)) {
            validateOpenTariff(payload);
            return "registry";
        }
        if ("schedule".equals(effectiveKind)) {
            validateSchedule(payload);
            return "schedule";
        }
        throw new TariffRegistryException(List.of("unknown validation kind '" + kind + "'; use auto, schedule, or registry"));
    }

    @SuppressWarnings("unchecked")
    public static void validateSchedule(Map<String, Object> payload) {
        List<String> errors = new ArrayList<>();
        requireKeys(payload, List.of("version", "effective_from", "base_supply_usd_per_kwh",
                "service_usd_per_day", "summer_months", "peak_hours", "night_hours", "plans"), errors);
        if (!errors.isEmpty()) throw new TariffRegistryException(errors);

        checkEffectiveDates(payload, errors);
        Map<String, Object> peak = asMap(payload.get("peak_hours"), "peak_hours", errors);
        Map<String, Object> night = asMap(payload.get("night_hours"), "night_hours", errors);
        if (peak != null && night != null) {
            Set<Integer> pSet = safeExpand(peak, "start", "end", "peak_hours", errors);
            Set<Integer> nSet = safeExpand(night, "start", "end", "night_hours", errors);
            Set<Integer> overlap = new TreeSet<>(pSet);
            overlap.retainAll(nSet);
            if (!overlap.isEmpty()) {
                errors.add("peak_hours and night_hours overlap on hour(s) " + overlap);
            }
        }
        if (!errors.isEmpty()) throw new TariffRegistryException(errors);
    }

    @SuppressWarnings("unchecked")
    public static void validateOpenTariff(Map<String, Object> payload) {
        List<String> errors = new ArrayList<>();
        requireKeys(payload, List.of("schema", "tariff_id", "utility", "plan_name", "jurisdiction",
                "currency", "timezone", "effective_from", "fixed_charges", "seasons",
                "tou_windows", "provenance"), errors);
        if (!REGISTRY_SCHEMA_ID.equals(payload.get("schema"))) {
            errors.add("schema: expected " + REGISTRY_SCHEMA_ID);
        }
        if (!errors.isEmpty()) throw new TariffRegistryException(errors);

        checkEffectiveDates(payload, errors);

        String tzName = String.valueOf(payload.get("timezone"));
        try {
            ZoneId.of(tzName);
        } catch (Exception e) {
            errors.add("timezone: unknown IANA timezone '" + tzName + "'");
        }

        Map<String, Object> prov = asMap(payload.get("provenance"), "provenance", errors);
        if (prov != null && prov.get("retrieved_date") instanceof String rd) {
            parseIsoDate(rd, "provenance.retrieved_date", errors);
        }

        Set<String> seasonIds = checkSeasons(asList(payload.get("seasons"), "seasons", errors), errors);
        checkTouWindows(asList(payload.get("tou_windows"), "tou_windows", errors), seasonIds, errors);
        if (payload.containsKey("energy_tiers")) {
            checkEnergyTiers(asList(payload.get("energy_tiers"), "energy_tiers", errors), seasonIds, errors);
        }
        if (payload.containsKey("demand_riders")) {
            checkDemandRiders(asList(payload.get("demand_riders"), "demand_riders", errors), seasonIds, errors);
        }

        if (!errors.isEmpty()) throw new TariffRegistryException(errors);
    }

    private static void checkEffectiveDates(Map<String, Object> payload, List<String> errors) {
        LocalDate start = payload.get("effective_from") instanceof String s
                ? parseIsoDate(s, "effective_from", errors) : null;
        if (payload.get("effective_to") instanceof String endRaw) {
            LocalDate end = parseIsoDate(endRaw, "effective_to", errors);
            if (start != null && end != null && end.isBefore(start)) {
                errors.add("effective_to (" + endRaw + ") precedes effective_from (" + payload.get("effective_from") + ")");
            }
        }
    }

    private static LocalDate parseIsoDate(String raw, String field, List<String> errors) {
        try {
            return LocalDate.parse(raw);
        } catch (DateTimeParseException e) {
            errors.add(field + ": invalid ISO date '" + raw + "'");
            return null;
        }
    }

    @SuppressWarnings("unchecked")
    private static Set<String> checkSeasons(List<Object> seasons, List<String> errors) {
        Set<String> seasonIds = new HashSet<>();
        Map<Integer, String> monthOwner = new HashMap<>();
        if (seasons == null) return seasonIds;
        for (Object item : seasons) {
            Map<String, Object> season = (Map<String, Object>) item;
            String sid = String.valueOf(season.get("season_id"));
            if (!seasonIds.add(sid)) {
                errors.add("seasons: duplicate season_id '" + sid + "'");
            }
            for (Object mObj : (List<Object>) season.get("months")) {
                int month = ((Number) mObj).intValue();
                if (monthOwner.containsKey(month)) {
                    errors.add("seasons: month " + month + " assigned to both '"
                            + monthOwner.get(month) + "' and '" + sid + "'");
                }
                monthOwner.put(month, sid);
            }
        }
        List<Integer> missing = new ArrayList<>();
        for (int m = 1; m <= 12; m++) {
            if (!monthOwner.containsKey(m)) missing.add(m);
        }
        if (!missing.isEmpty()) {
            errors.add("seasons: uncovered month(s) " + missing + "; months 1..12 must be covered");
        }
        return seasonIds;
    }

    @SuppressWarnings("unchecked")
    private static void checkTouWindows(List<Object> windows, Set<String> seasonIds, List<String> errors) {
        if (windows == null) return;
        Set<String> windowIds = new HashSet<>();
        Map<String, String> occupied = new HashMap<>();
        for (Object item : windows) {
            Map<String, Object> win = (Map<String, Object>) item;
            String wid = String.valueOf(win.get("window_id"));
            String sid = String.valueOf(win.get("season_id"));
            if (!windowIds.add(wid)) {
                errors.add("tou_windows: duplicate window_id '" + wid + "'");
            }
            if (!seasonIds.contains(sid)) {
                errors.add("tou_windows[" + wid + "]: unknown season_id '" + sid + "'");
                continue;
            }
            Set<Integer> hours = safeExpand(win, "start_hour", "end_hour", "tou_windows[" + wid + "]", errors);
            for (Object dObj : (List<Object>) win.get("weekdays")) {
                int day = ((Number) dObj).intValue();
                for (int hour : hours) {
                    String key = sid + "|" + day + "|" + hour;
                    if (occupied.containsKey(key)) {
                        errors.add("tou_windows: overlap on season='" + sid + "' weekday=" + day
                                + " hour=" + hour + " between '" + occupied.get(key) + "' and '" + wid + "'");
                        break;
                    }
                    occupied.put(key, wid);
                }
            }
        }
    }

    @SuppressWarnings("unchecked")
    private static void checkEnergyTiers(List<Object> tiers, Set<String> seasonIds, List<String> errors) {
        if (tiers == null) return;
        Set<String> tierIds = new HashSet<>();
        Map<String, List<Map<String, Object>>> bySeason = new LinkedHashMap<>();
        for (Object item : tiers) {
            Map<String, Object> tier = (Map<String, Object>) item;
            String tid = String.valueOf(tier.get("tier_id"));
            String sid = String.valueOf(tier.get("season_id"));
            if (!tierIds.add(tid)) {
                errors.add("energy_tiers: duplicate tier_id '" + tid + "'");
            }
            if (!seasonIds.contains(sid)) {
                errors.add("energy_tiers[" + tid + "]: unknown season_id '" + sid + "'");
                continue;
            }
            bySeason.computeIfAbsent(sid, k -> new ArrayList<>()).add(tier);
        }
        for (Map.Entry<String, List<Map<String, Object>>> entry : bySeason.entrySet()) {
            String sid = entry.getKey();
            Double prev = null;
            boolean sawUnbounded = false;
            for (Map<String, Object> tier : entry.getValue()) {
                String tid = String.valueOf(tier.get("tier_id"));
                Object boundObj = tier.get("up_to_kwh");
                if (sawUnbounded) {
                    errors.add("energy_tiers[" + tid + "]: tier declared after unbounded tier in season '" + sid + "'");
                }
                if (boundObj == null) {
                    sawUnbounded = true;
                } else {
                    double bound = ((Number) boundObj).doubleValue();
                    if (prev != null && bound <= prev) {
                        errors.add("energy_tiers[" + tid + "]: up_to_kwh " + bound + " must exceed previous " + prev);
                    }
                    prev = bound;
                }
            }
        }
    }

    @SuppressWarnings("unchecked")
    private static void checkDemandRiders(List<Object> riders, Set<String> seasonIds, List<String> errors) {
        if (riders == null) return;
        Set<String> riderIds = new HashSet<>();
        for (Object item : riders) {
            Map<String, Object> rider = (Map<String, Object>) item;
            String rid = String.valueOf(rider.get("rider_id"));
            String sid = String.valueOf(rider.get("season_id"));
            if (!riderIds.add(rid)) {
                errors.add("demand_riders: duplicate rider_id '" + rid + "'");
            }
            if (!seasonIds.contains(sid)) {
                errors.add("demand_riders[" + rid + "]: unknown season_id '" + sid + "'");
            }
            boolean hasStart = rider.containsKey("start_hour");
            boolean hasEnd = rider.containsKey("end_hour");
            if (hasStart != hasEnd) {
                errors.add("demand_riders[" + rid + "]: start_hour and end_hour must be specified together");
            } else if (hasStart) {
                safeExpand(rider, "start_hour", "end_hour", "demand_riders[" + rid + "]", errors);
            }
        }
    }

    private static Set<Integer> safeExpand(Map<String, Object> map, String startKey, String endKey,
                                           String label, List<String> errors) {
        try {
            return expandHours(((Number) map.get(startKey)).intValue(), ((Number) map.get(endKey)).intValue());
        } catch (Exception e) {
            errors.add(label + ": " + e.getMessage());
            return Set.of();
        }
    }

    private static void requireKeys(Map<String, Object> map, List<String> keys, List<String> errors) {
        for (String key : keys) {
            if (!map.containsKey(key)) {
                errors.add("schema[<root>]: missing required property '" + key + "'");
            }
        }
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> asMap(Object obj, String field, List<String> errors) {
        if (obj instanceof Map<?, ?> m) return (Map<String, Object>) m;
        errors.add(field + ": expected JSON object");
        return null;
    }

    @SuppressWarnings("unchecked")
    private static List<Object> asList(Object obj, String field, List<String> errors) {
        if (obj instanceof List<?> l) return (List<Object>) l;
        errors.add(field + ": expected JSON array");
        return null;
    }
}
