package com.wattwise.forecast;

import java.util.Random;

/**
 * Pure-Java 1-hidden-layer tanh MLP with linear output and full-batch Adam.
 *
 * Ports {@code TinyMLP} from {@code src/wattwise/neural_forecast.py} with zero
 * external dependencies for CPU inference and training parity.
 */
public final class TinyMLP {

    public static final int[] LAGS = {1, 2, 3, 7, 14};
    public static final int[] ROLLING = {7, 28};
    public static final int N_FEATURES = LAGS.length + ROLLING.length + 7 + 1;

    private final int nInputs;
    private final int hidden;
    private final double lr;
    private final int epochs;

    private final double[][] w1;
    private final double[] b1;
    private final double[] w2;
    private double b2;

    public TinyMLP(int nInputs, int hidden, double lr, int epochs, long seed) {
        this.nInputs = nInputs;
        this.hidden = hidden;
        this.lr = lr;
        this.epochs = epochs;
        Random rng = new Random(seed);
        double scale1 = Math.sqrt(2.0 / (nInputs + hidden));
        double scale2 = Math.sqrt(2.0 / (hidden + 1.0));
        this.w1 = new double[nInputs][hidden];
        this.b1 = new double[hidden];
        this.w2 = new double[hidden];
        this.b2 = 0.0;
        for (int i = 0; i < nInputs; i++) {
            for (int j = 0; j < hidden; j++) {
                this.w1[i][j] = rng.nextGaussian() * scale1;
            }
        }
        for (int j = 0; j < hidden; j++) {
            this.w2[j] = rng.nextGaussian() * scale2;
        }
    }

    /**
     * Constructs an inference-only MLP initialized from exact weight arrays.
     */
    public static TinyMLP fromWeights(double[][] w1, double[] b1, double[] w2, double b2) {
        int nInputs = w1.length;
        int hidden = b1.length;
        TinyMLP mlp = new TinyMLP(nInputs, hidden, 0.0, 0, 0L);
        for (int i = 0; i < nInputs; i++) {
            System.arraycopy(w1[i], 0, mlp.w1[i], 0, hidden);
        }
        System.arraycopy(b1, 0, mlp.b1, 0, hidden);
        System.arraycopy(w2, 0, mlp.w2, 0, hidden);
        mlp.b2 = b2;
        return mlp;
    }

    public double predictOne(double[] x) {
        double out = b2;
        for (int j = 0; j < hidden; j++) {
            double z = b1[j];
            for (int i = 0; i < nInputs; i++) {
                z += x[i] * w1[i][j];
            }
            out += Math.tanh(z) * w2[j];
        }
        return out;
    }

    public double[] predict(double[][] x) {
        double[] out = new double[x.length];
        for (int r = 0; r < x.length; r++) {
            out[r] = predictOne(x[r]);
        }
        return out;
    }

    public TinyMLP fit(double[][] x, double[] y) {
        int n = y.length;
        double[][] mW1 = new double[nInputs][hidden];
        double[][] vW1 = new double[nInputs][hidden];
        double[] mB1 = new double[hidden];
        double[] vB1 = new double[hidden];
        double[] mW2 = new double[hidden];
        double[] vW2 = new double[hidden];
        double mB2 = 0.0;
        double vB2 = 0.0;

        for (int step = 1; step <= epochs; step++) {
            double[][] gW1 = new double[nInputs][hidden];
            double[] gB1 = new double[hidden];
            double[] gW2 = new double[hidden];
            double gB2 = 0.0;

            double[] h = new double[hidden];
            for (int r = 0; r < n; r++) {
                double pred = b2;
                for (int j = 0; j < hidden; j++) {
                    double z = b1[j];
                    for (int i = 0; i < nInputs; i++) {
                        z += x[r][i] * w1[i][j];
                    }
                    h[j] = Math.tanh(z);
                    pred += h[j] * w2[j];
                }
                double gradOut = (2.0 / n) * (pred - y[r]);
                gB2 += gradOut;
                for (int j = 0; j < hidden; j++) {
                    gW2[j] += h[j] * gradOut;
                    double gh = gradOut * w2[j] * (1.0 - h[j] * h[j]);
                    gB1[j] += gh;
                    for (int i = 0; i < nInputs; i++) {
                        gW1[i][j] += x[r][i] * gh;
                    }
                }
            }

            double bc1 = 1.0 - Math.pow(0.9, step);
            double bc2 = 1.0 - Math.pow(0.999, step);
            for (int i = 0; i < nInputs; i++) {
                for (int j = 0; j < hidden; j++) {
                    double g = gW1[i][j];
                    mW1[i][j] = 0.9 * mW1[i][j] + 0.1 * g;
                    vW1[i][j] = 0.999 * vW1[i][j] + 0.001 * g * g;
                    w1[i][j] -= lr * (mW1[i][j] / bc1) / (Math.sqrt(vW1[i][j] / bc2) + 1e-8);
                }
            }
            for (int j = 0; j < hidden; j++) {
                double gb = gB1[j];
                mB1[j] = 0.9 * mB1[j] + 0.1 * gb;
                vB1[j] = 0.999 * vB1[j] + 0.001 * gb * gb;
                b1[j] -= lr * (mB1[j] / bc1) / (Math.sqrt(vB1[j] / bc2) + 1e-8);

                double gw = gW2[j];
                mW2[j] = 0.9 * mW2[j] + 0.1 * gw;
                vW2[j] = 0.999 * vW2[j] + 0.001 * gw * gw;
                w2[j] -= lr * (mW2[j] / bc1) / (Math.sqrt(vW2[j] / bc2) + 1e-8);
            }
            mB2 = 0.9 * mB2 + 0.1 * gB2;
            vB2 = 0.999 * vB2 + 0.001 * gB2 * gB2;
            b2 -= lr * (mB2 / bc1) / (Math.sqrt(vB2 / bc2) + 1e-8);
        }
        return this;
    }

    public int nInputs() { return nInputs; }
    public int hidden() { return hidden; }
}
