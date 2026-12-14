package md.th0rgal.monolithkeyboard.telemetry

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import org.json.JSONObject
import java.io.File
import java.util.concurrent.Executors

data class CorrectionRecord(
    val rawTyped: String,
    val proposed: String,
    val finalWord: String,
    val outcome: String,
    val isAccent: Boolean
)

data class TelemetryStats(
    val touchCount: Long,
    val correctionCount: Long,
    val acceptedCount: Long,
    val revertedCount: Long,
    val personalVocabCount: Long
)

data class PersonalizationSnapshot(
    val touchTs: LongArray,
    val touchDisplayId: IntArray,
    val touchRawKey: ByteArray,
    val touchCommittedChar: ByteArray,
    val touchNormX: FloatArray,
    val touchNormY: FloatArray,
    val touchDtMs: IntArray,
    val corrTs: LongArray,
    val corrDisplayId: IntArray,
    val corrContextPrev: Array<String>,
    val corrRawTyped: Array<String>,
    val corrProposed: Array<String>,
    val corrFinalWord: Array<String>,
    val corrOutcome: Array<String>,
    val corrIsAccent: BooleanArray,
    val vocabWords: Array<String>,
    val vocabCounts: IntArray,
    val vocabSources: Array<String>,
    val vocabUpdatedMs: LongArray
)

/**
 * Strictly local SQLite store for opt-in personal touch calibration & autocorrect feedback.
 * Zero network permissions; never uploaded off-device; wiped completely on 1-tap reset.
 */
class TypingTelemetryDb(context: Context) :
    SQLiteOpenHelper(context.applicationContext, "monolith_telemetry.db", null, 1) {

    private val ioExecutor = Executors.newSingleThreadExecutor()
    @Volatile var enabled: Boolean = false

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS touch_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_ms INTEGER NOT NULL,
                display_id INTEGER NOT NULL,
                raw_key TEXT NOT NULL,
                committed_char TEXT NOT NULL,
                norm_x REAL NOT NULL,
                norm_y REAL NOT NULL,
                dt_ms INTEGER NOT NULL
            )
            """.trimIndent()
        )
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS correction_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_ms INTEGER NOT NULL,
                display_id INTEGER NOT NULL,
                app_category TEXT NOT NULL,
                context_prev TEXT NOT NULL,
                raw_typed TEXT NOT NULL,
                proposed TEXT NOT NULL,
                final_word TEXT NOT NULL,
                outcome TEXT NOT NULL,
                is_accent INTEGER NOT NULL,
                confidence REAL NOT NULL
            )
            """.trimIndent()
        )
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS personal_vocab (
                word TEXT PRIMARY KEY,
                count INTEGER NOT NULL,
                source TEXT NOT NULL,
                updated_ms INTEGER NOT NULL
            )
            """.trimIndent()
        )
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) = Unit

    fun logTouchBatch(
        displayId: Int,
        committedWord: String,
        rawKeys: CharArray,
        xs: FloatArray,
        ys: FloatArray,
        dts: IntArray
    ) {
        if (!enabled || !PrivacyGuard.isSafeWordForLearning(committedWord)) return
        val ts = System.currentTimeMillis()
        ioExecutor.execute {
            try {
                val db = writableDatabase
                db.beginTransaction()
                try {
                    val n = minOf(rawKeys.size, xs.size, ys.size, dts.size)
                    for (i in 0 until n) {
                        val cChar = if (i < committedWord.length) committedWord[i].toString() else rawKeys[i].toString()
                        val cv = ContentValues().apply {
                            put("ts_ms", ts)
                            put("display_id", displayId)
                            put("raw_key", rawKeys[i].toString())
                            put("committed_char", cChar)
                            put("norm_x", xs[i])
                            put("norm_y", ys[i])
                            put("dt_ms", dts[i])
                        }
                        db.insert("touch_events", null, cv)
                    }
                    db.setTransactionSuccessful()
                } finally {
                    db.endTransaction()
                }
            } catch (_: Exception) {
            }
        }
    }

    fun logCorrection(
        displayId: Int,
        appCategory: String,
        contextPrev: String,
        rawTyped: String,
        proposed: String,
        finalWord: String,
        outcome: String,
        isAccent: Boolean,
        confidence: Float
    ) {
        if (!enabled) return
        if (!PrivacyGuard.isSafeWordForLearning(rawTyped) || !PrivacyGuard.isSafeWordForLearning(finalWord)) return
        val ts = System.currentTimeMillis()
        val sanitizedCtx = PrivacyGuard.sanitizeContextForLocalStore(contextPrev, maxChars = 60)
        ioExecutor.execute {
            try {
                val cv = ContentValues().apply {
                    put("ts_ms", ts)
                    put("display_id", displayId)
                    put("app_category", appCategory)
                    put("context_prev", sanitizedCtx)
                    put("raw_typed", rawTyped)
                    put("proposed", proposed)
                    put("final_word", finalWord)
                    put("outcome", outcome)
                    put("is_accent", if (isAccent) 1 else 0)
                    put("confidence", confidence)
                }
                writableDatabase.insert("correction_events", null, cv)
            } catch (_: Exception) {
            }
        }
    }

    fun recordPersonalVocab(word: String, source: String) {
        if (!enabled) return
        val clean = word.trim()
        if (!PrivacyGuard.isSafeWordForLearning(clean)) return
        val ts = System.currentTimeMillis()
        ioExecutor.execute {
            try {
                writableDatabase.execSQL(
                    """
                    INSERT INTO personal_vocab(word, count, source, updated_ms)
                    VALUES(?, 1, ?, ?)
                    ON CONFLICT(word) DO UPDATE SET count = count + 1, updated_ms = excluded.updated_ms
                    """.trimIndent(),
                    arrayOf(clean, source, ts)
                )
            } catch (_: Exception) {
            }
        }
    }

    fun getStats(): TelemetryStats {
        val db = readableDatabase
        fun count(q: String): Long {
            db.rawQuery(q, null).use { c -> return if (c.moveToFirst()) c.getLong(0) else 0L }
        }
        return TelemetryStats(
            touchCount = count("SELECT COUNT(*) FROM touch_events"),
            correctionCount = count("SELECT COUNT(*) FROM correction_events"),
            acceptedCount = count("SELECT COUNT(*) FROM correction_events WHERE outcome='accepted'"),
            revertedCount = count("SELECT COUNT(*) FROM correction_events WHERE outcome='reverted_backspace'"),
            personalVocabCount = count("SELECT COUNT(*) FROM personal_vocab")
        )
    }

    fun getRecentCorrections(limit: Int = 12): List<CorrectionRecord> {
        val out = ArrayList<CorrectionRecord>(limit)
        readableDatabase.rawQuery(
            """
            SELECT raw_typed, proposed, final_word, outcome, is_accent
            FROM correction_events
            WHERE outcome IN ('accepted', 'reverted_backspace', 'tap_raw', 'tap_suggestion')
            ORDER BY id DESC LIMIT ?
            """.trimIndent(),
            arrayOf(limit.toString())
        ).use { c ->
            while (c.moveToNext()) {
                out.add(
                    CorrectionRecord(
                        rawTyped = c.getString(0),
                        proposed = c.getString(1),
                        finalWord = c.getString(2),
                        outcome = c.getString(3),
                        isAccent = c.getInt(4) == 1
                    )
                )
            }
        }
        return out
    }

    fun readPersonalizationSnapshot(
        maxTouches: Int = 4000,
        maxCorrections: Int = 2000,
        maxVocab: Int = 500
    ): PersonalizationSnapshot {
        val db = readableDatabase

        val tTs = ArrayList<Long>()
        val tDisp = ArrayList<Int>()
        val tRk = ArrayList<Byte>()
        val tCc = ArrayList<Byte>()
        val tX = ArrayList<Float>()
        val tY = ArrayList<Float>()
        val tDt = ArrayList<Int>()
        db.rawQuery(
            """
            SELECT ts_ms, display_id, raw_key, committed_char, norm_x, norm_y, dt_ms
            FROM (
                SELECT id, ts_ms, display_id, raw_key, committed_char, norm_x, norm_y, dt_ms
                FROM touch_events
                ORDER BY id DESC LIMIT ?
            )
            ORDER BY id ASC
            """.trimIndent(),
            arrayOf(maxTouches.toString())
        ).use { c ->
            while (c.moveToNext()) {
                val rk = c.getString(2).firstOrNull()?.lowercaseChar() ?: continue
                val cc = c.getString(3).firstOrNull()?.lowercaseChar() ?: rk
                tTs.add(c.getLong(0))
                tDisp.add(c.getInt(1))
                tRk.add(rk.code.toByte())
                tCc.add(cc.code.toByte())
                tX.add(c.getFloat(4))
                tY.add(c.getFloat(5))
                tDt.add(c.getInt(6))
            }
        }

        val cTs = ArrayList<Long>()
        val cDisp = ArrayList<Int>()
        val cCtx = ArrayList<String>()
        val cRaw = ArrayList<String>()
        val cProp = ArrayList<String>()
        val cFin = ArrayList<String>()
        val cOut = ArrayList<String>()
        val cAcc = ArrayList<Boolean>()
        db.rawQuery(
            """
            SELECT ts_ms, display_id, context_prev, raw_typed, proposed, final_word, outcome, is_accent
            FROM (
                SELECT id, ts_ms, display_id, context_prev, raw_typed, proposed, final_word, outcome, is_accent
                FROM correction_events
                ORDER BY id DESC LIMIT ?
            )
            ORDER BY id ASC
            """.trimIndent(),
            arrayOf(maxCorrections.toString())
        ).use { c ->
            while (c.moveToNext()) {
                cTs.add(c.getLong(0))
                cDisp.add(c.getInt(1))
                cCtx.add(c.getString(2))
                cRaw.add(c.getString(3))
                cProp.add(c.getString(4))
                cFin.add(c.getString(5))
                cOut.add(c.getString(6))
                cAcc.add(c.getInt(7) == 1)
            }
        }

        val vWord = ArrayList<String>()
        val vCount = ArrayList<Int>()
        val vSrc = ArrayList<String>()
        val vUpd = ArrayList<Long>()
        db.rawQuery(
            "SELECT word, count, source, updated_ms FROM personal_vocab ORDER BY count DESC LIMIT ?",
            arrayOf(maxVocab.toString())
        ).use { c ->
            while (c.moveToNext()) {
                vWord.add(c.getString(0))
                vCount.add(c.getInt(1))
                vSrc.add(c.getString(2))
                vUpd.add(c.getLong(3))
            }
        }

        return PersonalizationSnapshot(
            touchTs = tTs.toLongArray(),
            touchDisplayId = tDisp.toIntArray(),
            touchRawKey = tRk.toByteArray(),
            touchCommittedChar = tCc.toByteArray(),
            touchNormX = tX.toFloatArray(),
            touchNormY = tY.toFloatArray(),
            touchDtMs = tDt.toIntArray(),
            corrTs = cTs.toLongArray(),
            corrDisplayId = cDisp.toIntArray(),
            corrContextPrev = cCtx.toTypedArray(),
            corrRawTyped = cRaw.toTypedArray(),
            corrProposed = cProp.toTypedArray(),
            corrFinalWord = cFin.toTypedArray(),
            corrOutcome = cOut.toTypedArray(),
            corrIsAccent = cAcc.toBooleanArray(),
            vocabWords = vWord.toTypedArray(),
            vocabCounts = vCount.toIntArray(),
            vocabSources = vSrc.toTypedArray(),
            vocabUpdatedMs = vUpd.toLongArray()
        )
    }

    fun exportToJsonl(outDir: File): Pair<File, File> {
        outDir.mkdirs()
        val touchesFile = File(outDir, "touch_events.jsonl")
        val corrFile = File(outDir, "correction_events.jsonl")
        val db = readableDatabase

        touchesFile.bufferedWriter().use { w ->
            db.rawQuery(
                "SELECT ts_ms,display_id,raw_key,committed_char,norm_x,norm_y,dt_ms FROM touch_events ORDER BY id ASC",
                null
            ).use { c ->
                while (c.moveToNext()) {
                    val obj = JSONObject()
                        .put("ts_ms", c.getLong(0))
                        .put("display_id", c.getInt(1))
                        .put("raw_key", c.getString(2))
                        .put("committed_char", c.getString(3))
                        .put("norm_x", c.getDouble(4))
                        .put("norm_y", c.getDouble(5))
                        .put("dt_ms", c.getInt(6))
                    w.write(obj.toString())
                    w.newLine()
                }
            }
        }

        corrFile.bufferedWriter().use { w ->
            db.rawQuery(
                "SELECT ts_ms,display_id,app_category,context_prev,raw_typed,proposed,final_word,outcome,is_accent,confidence FROM correction_events ORDER BY id ASC",
                null
            ).use { c ->
                while (c.moveToNext()) {
                    val obj = JSONObject()
                        .put("ts_ms", c.getLong(0))
                        .put("display_id", c.getInt(1))
                        .put("app_category", c.getString(2))
                        .put("context_prev", c.getString(3))
                        .put("raw_typed", c.getString(4))
                        .put("proposed", c.getString(5))
                        .put("final_word", c.getString(6))
                        .put("outcome", c.getString(7))
                        .put("is_accent", c.getInt(8) == 1)
                        .put("confidence", c.getDouble(9))
                    w.write(obj.toString())
                    w.newLine()
                }
            }
        }
        return touchesFile to corrFile
    }

    fun wipeAllSync() {
        try {
            val db = writableDatabase
            db.beginTransaction()
            try {
                db.delete("touch_events", null, null)
                db.delete("correction_events", null, null)
                db.delete("personal_vocab", null, null)
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
            }
        } catch (_: Exception) {
        }
    }

    fun wipeAll() {
        ioExecutor.execute { wipeAllSync() }
    }
}
