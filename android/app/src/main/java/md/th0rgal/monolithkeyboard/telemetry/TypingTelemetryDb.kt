package md.th0rgal.monolithkeyboard.telemetry

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import org.json.JSONArray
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

/**
 * Strictly local SQLite store for Thomas's personal touch calibration & autocorrect feedback.
 * Zero network permissions; exported only explicitly by the user via UI or ADB/SSH.
 */
class TypingTelemetryDb(context: Context) :
    SQLiteOpenHelper(context.applicationContext, "monolith_telemetry.db", null, 1) {

    private val ioExecutor = Executors.newSingleThreadExecutor()
    @Volatile var enabled: Boolean = true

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
        if (!enabled) return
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
        val ts = System.currentTimeMillis()
        // Keep only the last 60 chars of preceding context
        val trimmedCtx = if (contextPrev.length > 60) contextPrev.takeLast(60) else contextPrev
        ioExecutor.execute {
            try {
                val cv = ContentValues().apply {
                    put("ts_ms", ts)
                    put("display_id", displayId)
                    put("app_category", appCategory)
                    put("context_prev", trimmedCtx)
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
        val clean = word.trim()
        if (clean.length < 2) return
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

    fun exportToJsonl(outDir: File): Pair<File, File> {
        outDir.mkdirs()
        val touchesFile = File(outDir, "touch_events.jsonl")
        val corrFile = File(outDir, "correction_events.jsonl")
        val db = readableDatabase

        touchesFile.bufferedWriter().use { w ->
            db.rawQuery("SELECT ts_ms,display_id,raw_key,committed_char,norm_x,norm_y,dt_ms FROM touch_events ORDER BY id ASC", null).use { c ->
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

    data class IncrementalBatch(
        val touches: JSONArray,
        val maxTouchId: Long,
        val corrections: JSONArray,
        val maxCorrectionId: Long,
        val vocab: JSONArray
    )

    fun readUnsyncedBatch(afterTouchId: Long, afterCorrId: Long, limit: Int = 500): IncrementalBatch {
        val db = readableDatabase
        val touches = JSONArray()
        var maxT = afterTouchId
        db.rawQuery(
            "SELECT id,ts_ms,display_id,raw_key,committed_char,norm_x,norm_y,dt_ms FROM touch_events WHERE id > ? ORDER BY id ASC LIMIT ?",
            arrayOf(afterTouchId.toString(), limit.toString())
        ).use { c ->
            while (c.moveToNext()) {
                val id = c.getLong(0)
                if (id > maxT) maxT = id
                touches.put(
                    JSONObject()
                        .put("id", id)
                        .put("ts_ms", c.getLong(1))
                        .put("display_id", c.getInt(2))
                        .put("raw_key", c.getString(3))
                        .put("committed_char", c.getString(4))
                        .put("norm_x", c.getDouble(5))
                        .put("norm_y", c.getDouble(6))
                        .put("dt_ms", c.getInt(7))
                )
            }
        }

        val corrs = JSONArray()
        var maxC = afterCorrId
        db.rawQuery(
            "SELECT id,ts_ms,display_id,app_category,context_prev,raw_typed,proposed,final_word,outcome,is_accent,confidence FROM correction_events WHERE id > ? ORDER BY id ASC LIMIT ?",
            arrayOf(afterCorrId.toString(), limit.toString())
        ).use { c ->
            while (c.moveToNext()) {
                val id = c.getLong(0)
                if (id > maxC) maxC = id
                corrs.put(
                    JSONObject()
                        .put("id", id)
                        .put("ts_ms", c.getLong(1))
                        .put("display_id", c.getInt(2))
                        .put("app_category", c.getString(3))
                        .put("context_prev", c.getString(4))
                        .put("raw_typed", c.getString(5))
                        .put("proposed", c.getString(6))
                        .put("final_word", c.getString(7))
                        .put("outcome", c.getString(8))
                        .put("is_accent", c.getInt(9) == 1)
                        .put("confidence", c.getDouble(10))
                )
            }
        }

        val vocab = JSONArray()
        db.rawQuery("SELECT word,count,source,updated_ms FROM personal_vocab ORDER BY count DESC LIMIT 500", null).use { c ->
            while (c.moveToNext()) {
                vocab.put(
                    JSONObject()
                        .put("word", c.getString(0))
                        .put("count", c.getInt(1))
                        .put("source", c.getString(2))
                        .put("updated_ms", c.getLong(3))
                )
            }
        }
        return IncrementalBatch(touches, maxT, corrs, maxC, vocab)
    }

    fun wipeAll() {
        ioExecutor.execute {
            try {
                writableDatabase.delete("touch_events", null, null)
                writableDatabase.delete("correction_events", null, null)
            } catch (_: Exception) {
            }
        }
    }
}
