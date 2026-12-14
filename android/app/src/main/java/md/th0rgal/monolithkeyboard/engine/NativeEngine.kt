package md.th0rgal.monolithkeyboard.engine

import android.content.Context
import android.util.Log
import md.th0rgal.monolithkeyboard.telemetry.PersonalizationSnapshot
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.atomic.AtomicReference
import java.util.concurrent.locks.ReentrantLock

data class OfflinePersonalizationResult(
    val status: String,
    val abortReason: String,
    val summary: String,
    val trainEvents: Int,
    val holdoutEvents: Int,
    val learnedVocabWords: Int,
    val calibratedTouchesD0: Int,
    val calibratedTouchesD1: Int,
    val personalHeadEnabled: Boolean,
    val baseHoldoutFalseChanges: Int,
    val candHoldoutFalseChanges: Int,
    val baseHoldoutRecoveries: Int,
    val candHoldoutRecoveries: Int,
    val recoveredInterruptedWrite: Boolean
)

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

class NativeEngine(ime: Boolean = false) {
    private val lock = ReentrantLock()
    private val cancelLock = ReentrantLock()
    @Volatile private var closed = false
    @Volatile private var status = "Initialisation"
    @Volatile private var preset = 1
    private var appliedPreset = 1
    private var ptr: Long = 0L
    @Volatile private var loadedPath: String? = null
    val modelPathLoaded: String? get() = if (closed) null else loadedPath
    val modelLoaded: Boolean get() = modelPathLoaded != null

    init {
        System.loadLibrary("monolith_ime")
        ptr = nativeCreate()
        if (ime) activeIme.set(this)
    }

    private inline fun <Result> access(fallback: Result, wait: Boolean = false, action: () -> Result): Result {
        if (closed) return fallback
        if (wait) lock.lock() else if (!lock.tryLock()) return fallback
        try {
            if (closed || ptr == 0L) return fallback
            val requested = preset
            if (appliedPreset != requested) {
                nativeSetSubtlety(ptr, requested)
                appliedPreset = requested
            }
            return action()
        } finally {
            lock.unlock()
            if (closed && !lock.isHeldByCurrentThread) destroy()
        }
    }

    /**
     * Lightweight initialization for SpellCheckerService: loads only the binary lexicon
     * and personal dictionary (<3 MiB RAM, no neural .linfer pack loaded).
     */
    fun initializeLexiconOnly(context: Context) = access(Unit, wait = true) {
        val filesDir = context.filesDir
        nativeRecoverPersonalization(filesDir.absolutePath)

        val lexFile = File(filesDir, "monolith_lexicon.bin")
        copyAssetIfNeeded(context, "monolith_lexicon.bin", lexFile)
        if (lexFile.exists()) {
            val ok = nativeLoadLexicon(ptr, lexFile.absolutePath)
            Log.i(TAG, "Loaded lexicon (${lexFile.length() / 1024} KiB): ok=$ok")
        }

        // Load static imported personal dictionary (e.g. imported from iPhone)
        val personalFile = File(filesDir, "personal_lexicon.tsv")
        if (personalFile.exists()) {
            val n = nativeLoadPersonalDict(ptr, personalFile.absolutePath)
            Log.i(TAG, "Loaded personal dictionary: $n words")
        }

        // Load C5 offline-promoted learned personal vocabulary if present
        val learnedFile = File(filesDir, LEARNED_PERSONAL_LEXICON_FILE_NAME)
        if (learnedFile.exists()) {
            val n = nativeLoadPersonalDict(ptr, learnedFile.absolutePath)
            Log.i(TAG, "Loaded C5 learned vocabulary: $n words")
        }
    }

    fun initializeAssets(context: Context) = access(Unit, wait = true) {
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

        // Load optional C3/C5 ranker weights override if present (compiled-in C3 defaults remain active otherwise)
        val rankerFile = File(filesDir, RANKER_WEIGHTS_FILE_NAME)
        if (rankerFile.isFile) {
            nativeLoadRankerWeights(ptr, rankerFile.readText())
        }

        // Stage bundled lean-infer v2 .linfer pack and tokenizer.json if present in APK assets
        val assets = context.assets.list("")?.toSet().orEmpty()
        val tokFile = File(filesDir, TOKENIZER_FILE_NAME)
        if (!tokFile.exists() && TOKENIZER_FILE_NAME in assets) {
            copyAssetIfNeeded(context, TOKENIZER_FILE_NAME, tokFile)
        }
        val linferFile = File(filesDir, DEFAULT_LINFER_FILE_NAME)
        if (!linferFile.exists()) {
            val bundled = when {
                DEFAULT_LINFER_FILE_NAME in assets -> DEFAULT_LINFER_FILE_NAME
                FALLBACK_F32_LINFER_FILE_NAME in assets -> FALLBACK_F32_LINFER_FILE_NAME
                else -> null
            }
            if (bundled != null) {
                copyAssetIfNeeded(context, bundled, linferFile)
            }
        }
        openLanguageModel(linferFile, tokFile.takeIf { it.isFile })
        Unit
    }

    /**
     * C1 lean-infer in-process contract: `open`, `reset`, `scoreCandidates`, `nextLogits`, `cancel`, `close`.
     */
    fun openLanguageModel(
        linferFile: File,
        tokenizerFile: File? = null,
        threads: Int = DEFAULT_CPU_THREADS,
        maxCtx: Int = DEFAULT_MAX_CTX
    ): Boolean = access(false, wait = true) {
        status = "lean-infer · Chargement du modèle"
        loadedPath = null
        val tokPath = tokenizerFile?.absolutePath.orEmpty()
        val ok = nativeOpenModel(ptr, linferFile.absolutePath, tokPath, threads, maxCtx)
        status = when {
            ok -> nativeModelStatus(ptr)
            !linferFile.isFile -> "lean-infer · Modèle .linfer absent (mode lexique)"
            !linferFile.canRead() -> "lean-infer · Modèle .linfer illisible (mode lexique)"
            else -> {
                val err = nativeModelError(ptr).ifBlank { "modèle incompatible" }
                "lean-infer · Échec ($err) · mode lexique"
            }
        }
        if (ok) loadedPath = linferFile.absolutePath
        ok && !closed
    }

    fun reloadLanguageModel(linferFile: File): Boolean = openLanguageModel(linferFile)

    fun resetLanguageModel() {
        cancelLanguageModel(0L)
        access(Unit, wait = true) {
            nativeResetModel(ptr)
        }
    }

    fun cancelLanguageModel(generation: Long = 0L) {
        if (closed) return
        cancelLock.lock()
        try {
            if (!closed && ptr != 0L) {
                nativeCancelModel(ptr, generation)
            }
        } finally {
            cancelLock.unlock()
        }
    }

    fun closeLanguageModel() {
        cancelLanguageModel(0L)
        access(Unit, wait = true) {
            nativeCloseModel(ptr)
            loadedPath = null
            status = "lean-infer · Déchargé (mode lexique)"
        }
    }

    fun nextGeneration(): Long = access(0L) {
        nativeNextGeneration(ptr)
    }

    fun scoreCandidates(
        contextBefore: String,
        candidates: List<String>,
        maxBudgetMs: Int = 22,
        generation: Long = 0L
    ): FloatArray = access(FloatArray(0)) {
        if (candidates.isEmpty()) return@access FloatArray(0)
        nativeScoreCandidates(ptr, contextBefore, candidates.toTypedArray(), maxBudgetMs, generation)
    }

    fun scoreCandidateBranches(
        contextIds: IntArray,
        branchSuffixes: List<IntArray>,
        maxBudgetMs: Int = 22,
        generation: Long = 0L
    ): FloatArray = access(FloatArray(0)) {
        if (contextIds.isEmpty() || branchSuffixes.isEmpty()) return@access FloatArray(0)
        val lengths = IntArray(branchSuffixes.size)
        var total = 0
        for (i in branchSuffixes.indices) {
            val len = branchSuffixes[i].size
            if (len <= 0) return@access FloatArray(0)
            lengths[i] = len
            total += len
        }
        val flat = IntArray(total)
        var cursor = 0
        for (suf in branchSuffixes) {
            System.arraycopy(suf, 0, flat, cursor, suf.size)
            cursor += suf.size
        }
        nativeScoreBranches(ptr, contextIds, flat, lengths, maxBudgetMs, generation)
    }

    fun nextLogits(
        contextIds: IntArray,
        maxBudgetMs: Int = 22,
        generation: Long = 0L
    ): FloatArray = access(FloatArray(0)) {
        if (contextIds.isEmpty()) return@access FloatArray(0)
        nativeNextLogits(ptr, contextIds, maxBudgetMs, generation)
    }

    /**
     * Hot-reloads updated calibration, personal dictionary, shortcuts, and local .linfer model
     * without restarting the IME service.
     */
    fun hotReloadArtifacts(context: Context) = access(Unit, wait = true) {
        val filesDir = context.filesDir
        nativeRecoverPersonalization(filesDir.absolutePath)

        // Reload clean base lexicon first so wiped/rolled-back personal words do not linger in RAM
        val lexFile = File(filesDir, "monolith_lexicon.bin")
        copyAssetIfNeeded(context, "monolith_lexicon.bin", lexFile)
        if (lexFile.exists()) {
            nativeLoadLexicon(ptr, lexFile.absolutePath)
        }
        val personalFile = File(filesDir, "personal_lexicon.tsv")
        if (personalFile.exists()) {
            val n = nativeLoadPersonalDict(ptr, personalFile.absolutePath)
            Log.i(TAG, "Hot-reloaded personal dictionary: $n words")
        }
        val learnedFile = File(filesDir, LEARNED_PERSONAL_LEXICON_FILE_NAME)
        if (learnedFile.exists()) {
            val n = nativeLoadPersonalDict(ptr, learnedFile.absolutePath)
            Log.i(TAG, "Hot-reloaded C5 learned vocabulary: $n words")
        }
        val shortcutsFile = File(filesDir, "shortcuts.tsv")
        if (shortcutsFile.exists()) {
            val n = nativeLoadShortcuts(ptr, shortcutsFile.absolutePath)
            Log.i(TAG, "Hot-reloaded shortcuts: $n entries")
        }
        for (displayId in intArrayOf(0, 1)) {
            val calFile = File(filesDir, "spatial_cal_d$displayId.json")
            if (calFile.exists()) {
                if (!nativeLoadCalibration(ptr, displayId, calFile.readText())) {
                    nativeResetCalibration(ptr, displayId)
                }
            } else {
                nativeResetCalibration(ptr, displayId)
            }
        }
        val rankerFile = File(filesDir, RANKER_WEIGHTS_FILE_NAME)
        if (rankerFile.isFile) {
            if (!nativeLoadRankerWeights(ptr, rankerFile.readText())) {
                nativeResetRankerWeights(ptr)
            }
        } else {
            nativeResetRankerWeights(ptr)
        }
        val tokFile = File(filesDir, TOKENIZER_FILE_NAME).takeIf { it.isFile }
        val linferFile = File(filesDir, DEFAULT_LINFER_FILE_NAME)
        openLanguageModel(linferFile, tokFile)
        Unit
    }

    fun reloadPersonalDict(path: String): Int = access(0, wait = true) {
        nativeLoadPersonalDict(ptr, path)
    }

    fun reloadShortcuts(path: String): Int = access(0, wait = true) {
        nativeLoadShortcuts(ptr, path)
    }

    fun setSubtletyPreset(level: Int) {
        preset = level.coerceIn(0, 2)
    }

    fun suggestWhileTyping(
        displayId: Int,
        rawTyped: String,
        touches: List<TouchSample>,
        contextBefore: String
    ): List<String> = access(emptyList()) {
        if (rawTyped.isEmpty()) return@access emptyList()
        val (xs, ys, ks) = packTouches(touches)
        nativeSuggestWhileTyping(ptr, displayId, rawTyped, xs, ys, ks, contextBefore).toList()
    }

    fun decideOnCommit(
        displayId: Int,
        rawTyped: String,
        touches: List<TouchSample>,
        contextBefore: String
    ): CommitResult {
        val unchanged = CommitResult(rawTyped, rawTyped, false, false, 1f, emptyList())
        if (rawTyped.isEmpty()) return unchanged
        val packed = access(emptyArray<String>()) {
            val (xs, ys, ks) = packTouches(touches)
            nativeDecideOnCommit(ptr, displayId, rawTyped, xs, ys, ks, contextBefore)
        }
        if (packed.size < 4) return unchanged
        return CommitResult(
            commitText = packed[0],
            rawText = rawTyped,
            wasAutocorrected = packed[1] == "1",
            isAccentOnly = packed[2] == "1",
            confidence = packed[3].toFloatOrNull() ?: 0f,
            suggestions = if (packed.size > 4) packed.slice(4 until packed.size) else emptyList()
        )
    }

    fun predictNextWords(contextBefore: String, topK: Int = 3): List<String> = access(emptyList()) {
        nativePredictNextWords(ptr, contextBefore, topK).toList()
    }

    fun recordAccepted(displayId: Int, word: String, touches: List<TouchSample>) = access(Unit) {
        val (xs, ys, ks) = packTouches(touches)
        nativeRecordAccepted(ptr, displayId, word, xs, ys, ks)
    }

    fun recordReverted(rawTyped: String, rejectedCorrection: String) = access(Unit) {
        nativeRecordReverted(ptr, rawTyped, rejectedCorrection)
    }

    fun isValidWord(word: String): Boolean = access(true) {
        word.isEmpty() || nativeIsValidWord(ptr, word)
    }

    fun addPersonalWord(word: String) = access(Unit) {
        nativeAddPersonalWord(ptr, word)
    }

    fun saveCalibration(context: Context, displayId: Int) {
        val json = access<String?>(null, wait = true) { nativeExportCalibration(ptr, displayId) } ?: return
        File(context.filesDir, "spatial_cal_d$displayId.json").writeText(json)
    }

    fun exportCalibrationJson(displayId: Int): String = access("{}") {
        nativeExportCalibration(ptr, displayId)
    }

    fun loadRankerWeightsJson(json: String): Boolean = access(false, wait = true) {
        nativeLoadRankerWeights(ptr, json)
    }

    fun exportRankerWeightsJson(): String = access("{}") {
        nativeExportRankerWeights(ptr)
    }

    fun destroy() {
        closed = true
        activeIme.compareAndSet(this, null)
        cancelLock.lock()
        try {
            if (ptr != 0L) {
                nativeCancelModel(ptr, 0L)
            }
        } finally {
            cancelLock.unlock()
        }
        if (lock.isHeldByCurrentThread || !lock.tryLock()) return
        try {
            cancelLock.lock()
            try {
                if (ptr != 0L) {
                    nativeDestroy(ptr)
                    ptr = 0L
                }
            } finally {
                cancelLock.unlock()
            }
            loadedPath = null
        } finally {
            lock.unlock()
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
    private external fun nativeOpenModel(
        ptr: Long, linferPath: String, tokenizerPath: String, threads: Int, maxCtx: Int
    ): Boolean
    private external fun nativeLoadModel(ptr: Long, linferPath: String, threads: Int): Boolean
    private external fun nativeResetModel(ptr: Long)
    private external fun nativeCancelModel(ptr: Long, generation: Long)
    private external fun nativeCloseModel(ptr: Long)
    private external fun nativeNextGeneration(ptr: Long): Long
    private external fun nativeTokenizerProfile(ptr: Long): Int
    private external fun nativeModelStatus(ptr: Long): String
    private external fun nativeModelError(ptr: Long): String
    private external fun nativeScoreCandidates(
        ptr: Long, ctx: String, candidates: Array<String>, budgetMs: Int, generation: Long
    ): FloatArray
    private external fun nativeScoreBranches(
        ptr: Long, ctxIds: IntArray, flatSuffixIds: IntArray, suffixLengths: IntArray,
        budgetMs: Int, generation: Long
    ): FloatArray
    private external fun nativeNextLogits(
        ptr: Long, ctxIds: IntArray, budgetMs: Int, generation: Long
    ): FloatArray
    fun setPersonalizationAbortFlag(abortCode: Int) {
        nativeSetPersonalizationAbortFlag(abortCode)
    }

    fun recoverPersonalization(context: Context): Boolean =
        nativeRecoverPersonalization(context.filesDir.absolutePath)

    fun rollbackPersonalization(context: Context): Boolean =
        nativeRollbackPersonalization(context.filesDir.absolutePath)

    fun wipePersonalization(context: Context) {
        nativeWipePersonalization(context.filesDir.absolutePath)
    }

    fun probeHexagonLab(faultCode: Int = 0): String =
        nativeProbeHexagon(faultCode)

    fun runOfflinePersonalization(
        context: Context,
        snapshot: PersonalizationSnapshot,
        nowMs: Long = System.currentTimeMillis(),
        maxWallMs: Int = 5000
    ): OfflinePersonalizationResult {
        val filesDir = context.filesDir
        val lexFile = File(filesDir, "monolith_lexicon.bin")
        copyAssetIfNeeded(context, "monolith_lexicon.bin", lexFile)
        val staticPersonal = File(filesDir, "personal_lexicon.tsv").takeIf { it.isFile }?.absolutePath.orEmpty()
        val linferPath = File(filesDir, DEFAULT_LINFER_FILE_NAME).takeIf { it.isFile }?.absolutePath.orEmpty()
        val tokPath = File(filesDir, TOKENIZER_FILE_NAME).takeIf { it.isFile }?.absolutePath.orEmpty()

        val raw = nativeRunOfflinePersonalization(
            lexFile.absolutePath,
            filesDir.absolutePath,
            staticPersonal,
            linferPath,
            tokPath,
            nowMs,
            maxWallMs,
            snapshot.touchTs,
            snapshot.touchDisplayId,
            snapshot.touchRawKey,
            snapshot.touchCommittedChar,
            snapshot.touchNormX,
            snapshot.touchNormY,
            snapshot.touchDtMs,
            snapshot.corrTs,
            snapshot.corrDisplayId,
            snapshot.corrContextPrev,
            snapshot.corrRawTyped,
            snapshot.corrProposed,
            snapshot.corrFinalWord,
            snapshot.corrOutcome,
            snapshot.corrIsAccent,
            snapshot.vocabWords,
            snapshot.vocabCounts,
            snapshot.vocabSources,
            snapshot.vocabUpdatedMs
        )
        if (raw.size < 14) {
            return OfflinePersonalizationResult(
                status = "io_or_asset_error",
                abortReason = "none",
                summary = "JNI response truncated",
                trainEvents = 0,
                holdoutEvents = 0,
                learnedVocabWords = 0,
                calibratedTouchesD0 = 0,
                calibratedTouchesD1 = 0,
                personalHeadEnabled = false,
                baseHoldoutFalseChanges = 0,
                candHoldoutFalseChanges = 0,
                baseHoldoutRecoveries = 0,
                candHoldoutRecoveries = 0,
                recoveredInterruptedWrite = false
            )
        }
        return OfflinePersonalizationResult(
            status = raw[0],
            abortReason = raw[1],
            summary = raw[2],
            trainEvents = raw[3].toIntOrNull() ?: 0,
            holdoutEvents = raw[4].toIntOrNull() ?: 0,
            learnedVocabWords = raw[5].toIntOrNull() ?: 0,
            calibratedTouchesD0 = raw[6].toIntOrNull() ?: 0,
            calibratedTouchesD1 = raw[7].toIntOrNull() ?: 0,
            personalHeadEnabled = raw[8] == "1",
            baseHoldoutFalseChanges = raw[9].toIntOrNull() ?: 0,
            candHoldoutFalseChanges = raw[10].toIntOrNull() ?: 0,
            baseHoldoutRecoveries = raw[11].toIntOrNull() ?: 0,
            candHoldoutRecoveries = raw[12].toIntOrNull() ?: 0,
            recoveredInterruptedWrite = raw[13] == "1"
        )
    }

    private external fun nativeLoadCalibration(ptr: Long, displayId: Int, json: String): Boolean
    private external fun nativeExportCalibration(ptr: Long, displayId: Int): String
    private external fun nativeResetCalibration(ptr: Long, displayId: Int)
    private external fun nativeLoadRankerWeights(ptr: Long, json: String): Boolean
    private external fun nativeExportRankerWeights(ptr: Long): String
    private external fun nativeResetRankerWeights(ptr: Long)
    private external fun nativeIsSafeWordForLearning(word: String): Boolean
    private external fun nativeRecoverPersonalization(stateDir: String): Boolean
    private external fun nativeRollbackPersonalization(stateDir: String): Boolean
    private external fun nativeWipePersonalization(stateDir: String)
    private external fun nativeProbeHexagon(faultCode: Int): String
    private external fun nativeSetPersonalizationAbortFlag(abortCode: Int)
    private external fun nativeRunOfflinePersonalization(
        baseLexPath: String,
        stateDir: String,
        staticPersonalPath: String,
        linferPath: String,
        tokenizerPath: String,
        nowMs: Long,
        maxWallMs: Int,
        touchTs: LongArray,
        touchDisp: IntArray,
        touchRawKey: ByteArray,
        touchCommChar: ByteArray,
        touchX: FloatArray,
        touchY: FloatArray,
        touchDt: IntArray,
        corrTs: LongArray,
        corrDisp: IntArray,
        corrCtx: Array<String>,
        corrRaw: Array<String>,
        corrProp: Array<String>,
        corrFinal: Array<String>,
        corrOutcome: Array<String>,
        corrAccent: BooleanArray,
        vocabWords: Array<String>,
        vocabCounts: IntArray,
        vocabSources: Array<String>,
        vocabUpdated: LongArray
    ): Array<String>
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
        const val DEFAULT_LINFER_FILE_NAME = "monolith-v2-hq8.linfer"
        const val FALLBACK_F32_LINFER_FILE_NAME = "monolith-v2-f32.linfer"
        const val TOKENIZER_FILE_NAME = "tokenizer.json"
        const val RANKER_WEIGHTS_FILE_NAME = "c3_ranker_weights.json"
        const val LEARNED_PERSONAL_LEXICON_FILE_NAME = "learned_personal_lexicon.tsv"
        const val PERSONALIZATION_RECEIPT_FILE_NAME = "personalization_receipt.json"
        const val DEFAULT_CPU_THREADS = 1
        const val DEFAULT_MAX_CTX = 128

        private val activeIme = AtomicReference<NativeEngine?>()
        fun imeStatus(): String = activeIme.get()?.status ?: "Clavier non initialisé"
        private const val TAG = "MonolithEngine"
    }
}
