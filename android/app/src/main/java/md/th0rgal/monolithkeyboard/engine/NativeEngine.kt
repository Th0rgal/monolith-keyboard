package md.th0rgal.monolithkeyboard.engine

import android.content.Context
import android.util.Log
import java.io.File
import java.io.FileOutputStream

data class TouchSample(
    val x: Float,
    val y: Float,
    val key: Char,
    val dtMs: Int = 0
)

data class CommitResult(
    val commitText: String,
    val rawText: String,
    val wasAutocorrected: Boolean,
    val isAccentOnly: Boolean,
    val confidence: Float,
    val suggestions: List<String>
)

class NativeEngine {
    private var ptr: Long = 0L
    @Volatile var modelLoaded: Boolean = false
        private set
    @Volatile var modelPathLoaded: String? = null
        private set

    init {
        System.loadLibrary("monolith_ime")
        ptr = nativeCreate()
    }

    /**
     * Lightweight initialization for SpellCheckerService: loads only the binary lexicon
     * and personal dictionary (<3 MiB RAM, no 35 MiB GGUF Transformer loaded).
     */
    fun initializeLexiconOnly(context: Context) {
        val filesDir = context.filesDir
        val lexFile = File(filesDir, "monolith_lexicon.bin")
        copyAssetIfNeeded(context, "monolith_lexicon.bin", lexFile)
        if (lexFile.exists()) {
            val ok = nativeLoadLexicon(ptr, lexFile.absolutePath)
            Log.i(TAG, "Loaded lexicon (${lexFile.length() / 1024} KiB): ok=$ok")
        }

        // Load personal dictionary (imported from iPhone or learned locally)
        val personalFile = File(filesDir, "personal_lexicon.tsv")
        if (personalFile.exists()) {
            val n = nativeLoadPersonalDict(ptr, personalFile.absolutePath)
            Log.i(TAG, "Loaded personal dictionary: $n words")
        }
    }

    fun initializeAssets(context: Context) {
        initializeLexiconOnly(context)
        val filesDir = context.filesDir

        // Load personal text replacement shortcuts (imported from iPhone TextReplacements.db)
        val shortcutsFile = File(filesDir, "shortcuts.tsv")
        if (shortcutsFile.exists()) {
            val n = nativeLoadShortcuts(ptr, shortcutsFile.absolutePath)
            Log.i(TAG, "Loaded shortcuts: $n entries")
        }

        // Load per-display spatial calibration JSON if present
        for (displayId in intArrayOf(0, 1)) {
            val calFile = File(filesDir, "spatial_cal_d$displayId.json")
            if (calFile.exists()) {
                nativeLoadCalibration(ptr, displayId, calFile.readText())
            }
        }

        // Load bilingual FR/EN Transformer GGUF (prefer user-updated file in filesDir, else bundled asset)
        val userGguf = File(filesDir, "monolith-bilingual-fr-en.gguf")
        if (!userGguf.exists()) {
            // Check bundled asset (Q4_K_M or Q8_0)
            val assets = context.assets.list("")?.toSet().orEmpty()
            val bundled = when {
                "monolith-bilingual-fr-en-q8_0.gguf" in assets -> "monolith-bilingual-fr-en-q8_0.gguf"
                "monolith-bilingual-fr-en-q4_k_m.gguf" in assets -> "monolith-bilingual-fr-en-q4_k_m.gguf"
                else -> null
            }
            if (bundled != null) {
                copyAssetIfNeeded(context, bundled, userGguf)
            }
        }
        if (userGguf.exists() && userGguf.length() > 1_000_000L) {
            val ok = nativeLoadModel(ptr, userGguf.absolutePath, 4)
            modelLoaded = ok
            if (ok) modelPathLoaded = userGguf.absolutePath
            Log.i(TAG, "Loaded GGUF LM (${userGguf.length() / (1024 * 1024)} MiB): ok=$ok")
        }
    }

    fun reloadLanguageModel(ggufFile: File): Boolean {
        if (!ggufFile.exists() || ptr == 0L) return false
        val ok = nativeLoadModel(ptr, ggufFile.absolutePath, 4)
        modelLoaded = ok
        if (ok) modelPathLoaded = ggufFile.absolutePath
        return ok
    }

    /**
     * Hot-reloads updated calibration, personal dictionary, shortcuts, and GGUF model
     * downloaded by SparkSyncWorker without restarting the IME service.
     */
    fun hotReloadArtifacts(context: Context) {
        if (ptr == 0L) return
        val filesDir = context.filesDir
        val personalFile = File(filesDir, "personal_lexicon.tsv")
        if (personalFile.exists()) {
            val n = nativeLoadPersonalDict(ptr, personalFile.absolutePath)
            Log.i(TAG, "Hot-reloaded personal dictionary: $n words")
        }
        val shortcutsFile = File(filesDir, "shortcuts.tsv")
        if (shortcutsFile.exists()) {
            val n = nativeLoadShortcuts(ptr, shortcutsFile.absolutePath)
            Log.i(TAG, "Hot-reloaded shortcuts: $n entries")
        }
        for (displayId in intArrayOf(0, 1)) {
            val calFile = File(filesDir, "spatial_cal_d$displayId.json")
            if (calFile.exists()) {
                nativeLoadCalibration(ptr, displayId, calFile.readText())
            }
        }
        val userGguf = File(filesDir, "monolith-bilingual-fr-en.gguf")
        if (userGguf.exists() && userGguf.length() > 1_000_000L) {
            val ok = nativeLoadModel(ptr, userGguf.absolutePath, 4)
            modelLoaded = ok
            if (ok) modelPathLoaded = userGguf.absolutePath
            Log.i(TAG, "Hot-reloaded GGUF LM (${userGguf.length() / (1024 * 1024)} MiB): ok=$ok")
        }
    }

    fun reloadPersonalDict(path: String): Int {
        if (ptr == 0L) return 0
        return nativeLoadPersonalDict(ptr, path)
    }

    fun reloadShortcuts(path: String): Int {
        if (ptr == 0L) return 0
        return nativeLoadShortcuts(ptr, path)
    }

    fun setSubtletyPreset(level: Int) {
        if (ptr == 0L) return
        nativeSetSubtlety(ptr, level.coerceIn(0, 2))
    }

    fun suggestWhileTyping(
        displayId: Int,
        rawTyped: String,
        touches: List<TouchSample>,
        contextBefore: String
    ): List<String> {
        if (ptr == 0L || rawTyped.isEmpty()) return emptyList()
        val (xs, ys, ks) = packTouches(touches)
        return nativeSuggestWhileTyping(ptr, displayId, rawTyped, xs, ys, ks, contextBefore).toList()
    }

    fun decideOnCommit(
        displayId: Int,
        rawTyped: String,
        touches: List<TouchSample>,
        contextBefore: String
    ): CommitResult {
        if (ptr == 0L || rawTyped.isEmpty()) {
            return CommitResult(rawTyped, rawTyped, false, false, 1f, emptyList())
        }
        val (xs, ys, ks) = packTouches(touches)
        val packed = nativeDecideOnCommit(ptr, displayId, rawTyped, xs, ys, ks, contextBefore)
        if (packed.size < 4) {
            return CommitResult(rawTyped, rawTyped, false, false, 1f, emptyList())
        }
        return CommitResult(
            commitText = packed[0],
            rawText = rawTyped,
            wasAutocorrected = packed[1] == "1",
            isAccentOnly = packed[2] == "1",
            confidence = packed[3].toFloatOrNull() ?: 0f,
            suggestions = if (packed.size > 4) packed.slice(4 until packed.size) else emptyList()
        )
    }

    fun predictNextWords(contextBefore: String, topK: Int = 3): List<String> {
        if (ptr == 0L) return emptyList()
        return nativePredictNextWords(ptr, contextBefore, topK).toList()
    }

    fun recordAccepted(displayId: Int, word: String, touches: List<TouchSample>) {
        if (ptr == 0L) return
        val (xs, ys, ks) = packTouches(touches)
        nativeRecordAccepted(ptr, displayId, word, xs, ys, ks)
    }

    fun recordReverted(rawTyped: String, rejectedCorrection: String) {
        if (ptr == 0L) return
        nativeRecordReverted(ptr, rawTyped, rejectedCorrection)
    }

    fun isValidWord(word: String): Boolean {
        if (ptr == 0L || word.isEmpty()) return true
        return nativeIsValidWord(ptr, word)
    }

    fun addPersonalWord(word: String) {
        if (ptr == 0L) return
        nativeAddPersonalWord(ptr, word)
    }

    fun saveCalibration(context: Context, displayId: Int) {
        if (ptr == 0L) return
        val json = nativeExportCalibration(ptr, displayId)
        File(context.filesDir, "spatial_cal_d$displayId.json").writeText(json)
    }

    fun exportCalibrationJson(displayId: Int): String {
        if (ptr == 0L) return "{}"
        return nativeExportCalibration(ptr, displayId)
    }

    fun destroy() {
        if (ptr != 0L) {
            nativeDestroy(ptr)
            ptr = 0L
        }
    }

    private fun packTouches(touches: List<TouchSample>): Triple<FloatArray, FloatArray, ByteArray> {
        val n = touches.size
        val xs = FloatArray(n)
        val ys = FloatArray(n)
        val ks = ByteArray(n)
        for (i in 0 until n) {
            xs[i] = touches[i].x
            ys[i] = touches[i].y
            ks[i] = touches[i].key.code.toByte()
        }
        return Triple(xs, ys, ks)
    }

    private fun copyAssetIfNeeded(context: Context, assetName: String, dest: File) {
        try {
            val afd = context.assets.openFd(assetName)
            val assetLen = afd.length
            afd.close()
            if (dest.exists() && dest.length() == assetLen) return
        } catch (_: Exception) {
            // Compressed or missing asset; fall through to stream copy if present
        }
        try {
            context.assets.open(assetName).use { input ->
                FileOutputStream(dest).use { output ->
                    input.copyTo(output, bufferSize = 64 * 1024)
                }
            }
        } catch (e: Exception) {
            Log.w(TAG, "Asset $assetName not copied: ${e.message}")
        }
    }

    private external fun nativeCreate(): Long
    private external fun nativeDestroy(ptr: Long)
    private external fun nativeLoadLexicon(ptr: Long, path: String): Boolean
    private external fun nativeLoadPersonalDict(ptr: Long, path: String): Int
    private external fun nativeLoadShortcuts(ptr: Long, path: String): Int
    private external fun nativeSetSubtlety(ptr: Long, preset: Int)
    private external fun nativeLoadModel(ptr: Long, ggufPath: String, threads: Int): Boolean
    private external fun nativeLoadCalibration(ptr: Long, displayId: Int, json: String): Boolean
    private external fun nativeExportCalibration(ptr: Long, displayId: Int): String
    private external fun nativeSuggestWhileTyping(
        ptr: Long, displayId: Int, raw: String,
        xs: FloatArray, ys: FloatArray, keys: ByteArray, ctx: String
    ): Array<String>
    private external fun nativeDecideOnCommit(
        ptr: Long, displayId: Int, raw: String,
        xs: FloatArray, ys: FloatArray, keys: ByteArray, ctx: String
    ): Array<String>
    private external fun nativePredictNextWords(ptr: Long, ctx: String, topK: Int): Array<String>
    private external fun nativeRecordAccepted(
        ptr: Long, displayId: Int, word: String,
        xs: FloatArray, ys: FloatArray, keys: ByteArray
    )
    private external fun nativeRecordReverted(ptr: Long, raw: String, rejected: String)
    private external fun nativeIsValidWord(ptr: Long, word: String): Boolean
    private external fun nativeAddPersonalWord(ptr: Long, word: String)

    companion object {
        private const val TAG = "MonolithEngine"
    }
}
