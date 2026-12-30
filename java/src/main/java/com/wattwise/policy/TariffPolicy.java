package com.wattwise.policy;

import com.wattwise.rates.Rate194;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Duration;
import java.time.LocalDateTime;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.TreeSet;

/**
 * Immutable tariff policy identity with SHA-256 fingerprint matching wattwise.tariff_engine.
 */
public final class TariffPolicy {
    public static class TariffPolicyMismatchException extends IllegalArgumentException {
        public TariffPolicyMismatchException(String message) {
            super(message);
        }
    }

    private final String policyId;
    private final double[] pricesPerKwh;
    private final double slotHours;
    private final String fingerprint;

    public TariffPolicy(String policyId, double[] pricesPerKwh, double slotHours) {
        if (policyId == null || policyId.isEmpty()) {
            throw new IllegalArgumentException("policy_id must be a non-empty declared name");
        }
        if (pricesPerKwh == null || pricesPerKwh.length == 0) {
            throw new IllegalArgumentException("prices_per_kwh must cover at least one slot");
        }
        for (double p : pricesPerKwh) {
            if (!Double.isFinite(p)) {
                throw new IllegalArgumentException("prices_per_kwh must be finite");
            }
        }
        if (!Double.isFinite(slotHours) || slotHours <= 0.0) {
            throw new IllegalArgumentException("slot_hours must be positive");
        }
        this.policyId = policyId;
        this.pricesPerKwh = Arrays.copyOf(pricesPerKwh, pricesPerKwh.length);
        this.slotHours = slotHours;
        this.fingerprint = computeFingerprint(this.policyId, this.pricesPerKwh, this.slotHours);
    }

    private static String computeFingerprint(String policyId, double[] prices, double slotHours) {
        // Matches Python: json.dumps({"policy_id": ..., "prices_per_kwh": [...], "slot_hours": ...}, sort_keys=True)
        StringBuilder sb = new StringBuilder();
        sb.append("{\"policy_id\": \"").append(policyId.replace("\"", "\\\""))
          .append("\", \"prices_per_kwh\": [");
        for (int i = 0; i < prices.length; i++) {
            if (i > 0) sb.append(", ");
            sb.append(formatPyFloat(prices[i]));
        }
        sb.append("], \"slot_hours\": ").append(formatPyFloat(slotHours)).append("}");
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            byte[] digest = md.digest(sb.toString().getBytes(StandardCharsets.UTF_8));
            StringBuilder hex = new StringBuilder(digest.length * 2);
            for (byte b : digest) {
                hex.append(String.format("%02x", b & 0xff));
            }
            return hex.toString();
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 unavailable", e);
        }
    }

    private static String formatPyFloat(double d) {
        if (d == 0.0) return "0.0";
        return Double.toString(d);
    }

    public String policyId() {
        return policyId;
    }

    public double[] pricesPerKwh() {
        return Arrays.copyOf(pricesPerKwh, pricesPerKwh.length);
    }

    public double slotHours() {
        return slotHours;
    }

    public int slots() {
        return pricesPerKwh.length;
    }

    public String fingerprint() {
        return fingerprint;
    }

    public double costUsd(double[] loadKw) {
        if (loadKw.length != pricesPerKwh.length) {
            throw new IllegalArgumentException(
                    "load profile has " + loadKw.length + " slots, policy has " + pricesPerKwh.length);
        }
        double sum = 0.0;
        for (int i = 0; i < loadKw.length; i++) {
            sum += pricesPerKwh[i] * loadKw[i];
        }
        return sum * slotHours;
    }

    public double incrementalCostUsd(double[] baseLoadKw, double[] addedLoadKw) {
        if (baseLoadKw.length != pricesPerKwh.length || addedLoadKw.length != pricesPerKwh.length) {
            throw new IllegalArgumentException("base and added profiles must match the policy");
        }
        return costUsd(addedLoadKw);
    }

    public static void assertSamePolicy(TariffPolicy... policies) {
        Set<String> identities = new HashSet<>();
        Set<String> ids = new TreeSet<>();
        for (TariffPolicy p : policies) {
            identities.add(p.policyId + "|" + p.fingerprint);
            ids.add(p.policyId);
        }
        if (identities.size() > 1) {
            throw new TariffPolicyMismatchException(
                    "results were priced under different tariff policies: " + String.join(", ", ids));
        }
    }

    public static TariffPolicy flatPolicy(String policyId, double pricePerKwh, int slots, double slotHours) {
        double[] prices = new double[slots];
        Arrays.fill(prices, pricePerKwh);
        return new TariffPolicy(policyId, prices, slotHours);
    }

    public static TariffPolicy rate194Policy(List<LocalDateTime> timestamps, Double supplyRate) {
        if (timestamps == null || timestamps.isEmpty()) {
            throw new IllegalArgumentException("timestamps must cover at least one slot");
        }
        double slotHours = 1.0;
        if (timestamps.size() > 1) {
            Duration firstGap = Duration.between(timestamps.get(0), timestamps.get(1));
            for (int i = 1; i < timestamps.size() - 1; i++) {
                if (!Duration.between(timestamps.get(i), timestamps.get(i + 1)).equals(firstGap)) {
                    throw new IllegalArgumentException("timestamps must be evenly spaced");
                }
            }
            slotHours = firstGap.toSeconds() / 3600.0;
        }
        double supply = supplyRate != null ? supplyRate : Rate194.DEFAULT_SUPPLY_RATE;
        Rate194 rate = new Rate194(supply);
        double[] prices = new double[timestamps.size()];
        for (int i = 0; i < timestamps.size(); i++) {
            prices[i] = rate.marginalPrice(timestamps.get(i));
        }
        return new TariffPolicy("pseg-rate194-published-approx-supply-" + supply, prices, slotHours);
    }
}
