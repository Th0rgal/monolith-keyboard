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
            if (nativeDecideOnCommit(ptr, 0, "\ud800", null, null, null, "").length != 0) {
                throw new AssertionError("Malformed input must trigger Kotlin raw fallback");
            }
            String[] first = nativePredictNextWords(ptr, "je préfère ", 3);
            if (first.length == 0 || !Arrays.equals(first, nativePredictNextWords(ptr, "je pre\u0301fe\u0300re ", 3))) {
                throw new AssertionError("Context normalization");
            }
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
