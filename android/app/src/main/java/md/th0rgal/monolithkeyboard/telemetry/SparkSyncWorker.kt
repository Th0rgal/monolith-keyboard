package md.th0rgal.monolithkeyboard.telemetry

import android.content.Context
import android.os.Build
import android.util.Log
import androidx.work.Constraints
import androidx.work.CoroutineWorker
import androidx.work.ExistingPeriodicWorkPolicy
import androidx.work.ExistingWorkPolicy
import androidx.work.NetworkType
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.PeriodicWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import md.th0rgal.monolithkeyboard.ime.MonolithImeService
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.TimeUnit

/**
 * Nightly WorkManager sync between Monolith Keyboard on Razr and Thomas's private DGX Spark
 * gateway (`https://memory.thomas.md`):
 * 1. Uploads incremental private touch/correction telemetry deltas (`POST /v1/keyboard/telemetry`).
 * 2. Checks `GET /v1/keyboard/artifacts/manifest` and atomically downloads updated spatial
 *    calibration, personal lexicon, shortcuts, or fine-tuned GGUF into `filesDir`.
 * 3. Bumps `KEY_ARTIFACTS_REVISION` in SharedPreferences so `MonolithImeService` hot-reloads
 *    in-place without ever restarting or losing IME focus to Gboard.
 */
class SparkSyncWorker(
    appContext: Context,
    params: WorkerParameters
) : CoroutineWorker(appContext, params) {

    override suspend fun doWork(): Result {
        val prefs = applicationContext.getSharedPreferences(MonolithImeService.PREFS_NAME, Context.MODE_PRIVATE)
        val enabled = prefs.getBoolean(KEY_SPARK_SYNC_ENABLED, true)
        val baseUrl = (prefs.getString(KEY_SPARK_URL, DEFAULT_SPARK_URL) ?: DEFAULT_SPARK_URL)
            .trim().trimEnd('/')
        val token = (prefs.getString(KEY_SPARK_TOKEN, "") ?: "").trim()

        if (!enabled || baseUrl.isEmpty() || token.isEmpty()) {
            return Result.success()
        }

        val db = TypingTelemetryDb(applicationContext)
        try {
            val deviceId = Build.MODEL?.lowercase(Locale.US)?.replace(" ", "-") ?: "razr60-ultra"
            var lastTouchId = prefs.getLong(KEY_LAST_SYNCED_TOUCH_ID, 0L)
            var lastCorrId = prefs.getLong(KEY_LAST_SYNCED_CORR_ID, 0L)
            var totalUploadedTouches = 0
            var totalUploadedCorrs = 0

            // 1. Incremental telemetry upload in bounded batches of 500
            for (round in 0 until 20) {
                val batch = db.readUnsyncedBatch(lastTouchId, lastCorrId, limit = 500)
                val nT = batch.touches.length()
                val nC = batch.corrections.length()
                if (nT == 0 && nC == 0 && (round > 0 || batch.vocab.length() == 0)) break

                val payload = JSONObject()
                    .put("device_id", deviceId)
                    .put("touch_events", batch.touches)
                    .put("correction_events", batch.corrections)
                    .put("personal_vocab", if (round == 0) batch.vocab else org.json.JSONArray())

                val respCode = postJson("$baseUrl/v1/keyboard/telemetry", token, payload.toString())
                if (respCode !in 200..299) {
                    val msg = "Upload HTTP $respCode"
                    prefs.edit().putString(KEY_LAST_SYNC_STATUS, msg).apply()
                    return Result.retry()
                }
                lastTouchId = batch.maxTouchId
                lastCorrId = batch.maxCorrectionId
                totalUploadedTouches += nT
                totalUploadedCorrs += nC
                prefs.edit()
                    .putLong(KEY_LAST_SYNCED_TOUCH_ID, lastTouchId)
                    .putLong(KEY_LAST_SYNCED_CORR_ID, lastCorrId)
                    .apply()
                if (nT < 500 && nC < 500) break
            }

            // 2. Check artifacts manifest and download updated files atomically
            val manifestBody = getText("$baseUrl/v1/keyboard/artifacts/manifest", token)
            var downloaded = 0
            if (manifestBody != null) {
                val manifest = JSONObject(manifestBody)
                val artifacts = manifest.optJSONObject("artifacts")
                if (artifacts != null) {
                    val keys = artifacts.keys()
                    while (keys.hasNext()) {
                        val name = keys.next()
                        if (name !in ALLOWED_ARTIFACTS) continue
                        val info = artifacts.optJSONObject(name) ?: continue
                        val remoteSha = info.optString("sha256", "")
                        val remoteUrl = info.optString("url", "")
                        if (remoteSha.isBlank() || remoteUrl.isBlank()) continue

                        val localFile = File(applicationContext.filesDir, name)
                        val knownSha = prefs.getString("artifact_sha_$name", "")
                        if (localFile.exists() && knownSha == remoteSha) continue

                        val fullUrl = if (remoteUrl.startsWith("http")) remoteUrl else "$baseUrl$remoteUrl"
                        if (downloadAtomicVerified(fullUrl, token, localFile, remoteSha)) {
                            prefs.edit().putString("artifact_sha_$name", remoteSha).apply()
                            downloaded++
                        }
                    }
                }
            }

            val ts = SimpleDateFormat("MMM d HH:mm", Locale.US).format(Date())
            val summary = "$ts · ↑${totalUploadedTouches}t/${totalUploadedCorrs}c · ↓$downloaded artefacts"
            val ed = prefs.edit().putString(KEY_LAST_SYNC_STATUS, summary)
            if (downloaded > 0) {
                // Triggers hot-reload inside live MonolithImeService without restarting the IME!
                ed.putLong(KEY_ARTIFACTS_REVISION, System.currentTimeMillis())
            }
            ed.apply()
            Log.i(TAG, "Spark sync complete: $summary")
            return Result.success()
        } catch (e: Exception) {
            Log.w(TAG, "Spark sync error: ${e.message}")
            prefs.edit().putString(KEY_LAST_SYNC_STATUS, "Erreur: ${e.message?.take(60)}").apply()
            return Result.retry()
        } finally {
            db.close()
        }
    }

    private fun postJson(urlStr: String, token: String, body: String): Int {
        val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            connectTimeout = 15_000
            readTimeout = 30_000
            doOutput = true
            setRequestProperty("Content-Type", "application/json")
            setRequestProperty("Accept", "application/json")
            setRequestProperty("Authorization", "Bearer $token")
        }
        return try {
            OutputStreamWriter(conn.outputStream, Charsets.UTF_8).use { it.write(body) }
            conn.responseCode
        } finally {
            conn.disconnect()
        }
    }

    private fun getText(urlStr: String, token: String): String? {
        val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
            requestMethod = "GET"
            connectTimeout = 15_000
            readTimeout = 30_000
            setRequestProperty("Accept", "application/json")
            setRequestProperty("Authorization", "Bearer $token")
        }
        return try {
            if (conn.responseCode in 200..299) {
                conn.inputStream.bufferedReader().use { it.readText() }
            } else {
                null
            }
        } finally {
            conn.disconnect()
        }
    }

    private fun downloadAtomicVerified(urlStr: String, token: String, dest: File, expectedSha: String): Boolean {
        val tmp = File(dest.parentFile, "${dest.name}.tmp")
        val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
            requestMethod = "GET"
            connectTimeout = 15_000
            readTimeout = 120_000
            setRequestProperty("Authorization", "Bearer $token")
        }
        try {
            if (conn.responseCode !in 200..299) return false
            val digest = MessageDigest.getInstance("SHA-256")
            conn.inputStream.use { inp ->
                FileOutputStream(tmp).use { out ->
                    val buf = ByteArray(64 * 1024)
                    while (true) {
                        val n = inp.read(buf)
                        if (n <= 0) break
                        digest.update(buf, 0, n)
                        out.write(buf, 0, n)
                    }
                }
            }
            val actualSha = digest.digest().joinToString("") { "%02x".format(it) }
            if (!actualSha.equals(expectedSha, ignoreCase = true)) {
                tmp.delete()
                return false
            }
            if (!tmp.renameTo(dest)) {
                tmp.copyTo(dest, overwrite = true)
                tmp.delete()
            }
            return true
        } catch (_: Exception) {
            tmp.delete()
            return false
        } finally {
            conn.disconnect()
        }
    }

    companion object {
        private const val TAG = "MonolithSparkSync"
        private const val UNIQUE_PERIODIC = "monolith_spark_nightly_sync"
        private const val UNIQUE_ONESHOT = "monolith_spark_sync_now"

        const val DEFAULT_SPARK_URL = "https://memory.thomas.md"
        const val KEY_SPARK_SYNC_ENABLED = "spark_sync_enabled"
        const val KEY_SPARK_URL = "spark_sync_url"
        const val KEY_SPARK_TOKEN = "spark_sync_token"
        const val KEY_LAST_SYNCED_TOUCH_ID = "spark_last_synced_touch_id"
        const val KEY_LAST_SYNCED_CORR_ID = "spark_last_synced_corr_id"
        const val KEY_LAST_SYNC_STATUS = "spark_last_sync_status"
        const val KEY_ARTIFACTS_REVISION = "spark_artifacts_revision"

        private val ALLOWED_ARTIFACTS = setOf(
            "spatial_cal_d0.json",
            "spatial_cal_d1.json",
            "personal_lexicon.tsv",
            "shortcuts.tsv",
            "monolith-bilingual-fr-en.gguf"
        )

        fun scheduleNightly(context: Context) {
            val constraints = Constraints.Builder()
                .setRequiredNetworkType(NetworkType.UNMETERED)
                .setRequiresCharging(true)
                .build()
            val req = PeriodicWorkRequestBuilder<SparkSyncWorker>(24, TimeUnit.HOURS)
                .setConstraints(constraints)
                .build()
            WorkManager.getInstance(context.applicationContext).enqueueUniquePeriodicWork(
                UNIQUE_PERIODIC,
                ExistingPeriodicWorkPolicy.KEEP,
                req
            )
        }

        fun runNow(context: Context) {
            val constraints = Constraints.Builder()
                .setRequiredNetworkType(NetworkType.CONNECTED)
                .build()
            val req = OneTimeWorkRequestBuilder<SparkSyncWorker>()
                .setConstraints(constraints)
                .build()
            WorkManager.getInstance(context.applicationContext).enqueueUniqueWork(
                UNIQUE_ONESHOT,
                ExistingWorkPolicy.REPLACE,
                req
            )
        }
    }
}
