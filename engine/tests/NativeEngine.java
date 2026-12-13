package md.th0rgal.monolithkeyboard.engine;

import java.util.Arrays;

public class NativeEngine {
    private native long nativeCreate();
    private native void nativeDestroy(long ptr);
    private native boolean nativeLoadLexicon(long ptr, String path);
    private native boolean nativeLoadModel(long ptr, String path, int threads);
    private native String[] nativeDecideOnCommit(long ptr, int display, String raw,
        float[] xs, float[] ys, byte[] keys, String context);
    private native String[] nativePredictNextWords(long ptr, String context, int count);

    private void compareClippedContexts(long ptr) {
        String[] contexts = {"je préfère ", "please check the ", "j'ai teste\u0301 le ", "🙂 merci pour "};
        long[][] nanos = new long[2][contexts.length * 10];
        int pairs = 0;
        for (int round = -1; round < 10; round++) {
            for (String context : contexts) {
                String[] inputs = {context, "\ude42" + context};
                String[][] predictions = new String[2][];
                for (int call = 0; call < 2; call++) {
                    int variant = (round + call) & 1;
                    long start = System.nanoTime();
                    predictions[variant] = nativePredictNextWords(ptr, inputs[variant], 3);
                    if (round >= 0) nanos[variant][pairs] = System.nanoTime() - start;
                }
                if (predictions[0].length == 0 || !Arrays.equals(predictions[0], predictions[1])) {
                    throw new AssertionError("Clipped context changed ordered predictions");
                }
                if (round >= 0) pairs++;
            }
        }
        for (long[] samples : nanos) Arrays.sort(samples);
        System.out.printf("Matched pairs=%d intact/clipped p50_us=%d/%d p95_us=%d/%d%n", pairs,
            nanos[0][pairs / 2 - 1] / 1000, nanos[1][pairs / 2 - 1] / 1000,
            nanos[0][pairs * 95 / 100 - 1] / 1000, nanos[1][pairs * 95 / 100 - 1] / 1000);
    }

    private void verify(String lexicon, String model) {
        long ptr = nativeCreate();
        try {
            if (!nativeLoadLexicon(ptr, lexicon) || !nativeLoadModel(ptr, model, 2)) {
                throw new AssertionError("Cannot load fixtures");
            }
            for (String raw : new String[]{"cafe\u0301", "<s>", "👍🏽😊", "A\0B#"}) {
                String[] result = nativeDecideOnCommit(ptr, 0, raw, null, null, null, "un café 😊 ");
                if (result.length < 4 || !raw.equals(result[0]) || !"0".equals(result[1])) {
                    throw new AssertionError("Literal did not round-trip");
                }
            }
            for (String malformed : new String[]{"\ud800", "\ude42mot", "ab\ude42cd"}) {
                if (nativeDecideOnCommit(ptr, 0, malformed, null, null, null, "").length != 0) {
                    throw new AssertionError("Malformed input must trigger Kotlin raw fallback");
                }
            }
            String[] first = nativePredictNextWords(ptr, "je préfère ", 3);
            if (first.length == 0 || !Arrays.equals(first, nativePredictNextWords(ptr, "je pre\u0301fe\u0300re ", 3))) {
                throw new AssertionError("Context normalization");
            }
            if (!Arrays.equals(first, nativePredictNextWords(ptr, "\ude42je préfère ", 3))) {
                throw new AssertionError("A clipped leading surrogate discarded the valid context suffix");
            }
            String[] empty = nativePredictNextWords(ptr, "", 3);
            for (String invalid : new String[]{"\ude42", "\ude42\ude42je préfère ", "je \ude42préfère ", "je préfère \ud800"}) {
                if (!Arrays.equals(empty, nativePredictNextWords(ptr, invalid, 3))) {
                    throw new AssertionError("Only one clipped leading unit may be ignored");
                }
            }
            compareClippedContexts(ptr);
            if (nativeLoadModel(ptr, lexicon, 2) || !nativeLoadModel(ptr, model, 2)) {
                throw new AssertionError("Model swap");
            }
            System.out.println("JNI smoke passed");
        } finally {
            nativeDestroy(ptr);
        }
    }

    public static void main(String[] args) {
        System.load(args[0]);
        new NativeEngine().verify(args[1], args[2]);
    }
}
