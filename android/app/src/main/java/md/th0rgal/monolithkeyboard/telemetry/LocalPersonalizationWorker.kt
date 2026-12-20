package md.th0rgal.monolithkeyboard.telemetry

import android.app.job.JobInfo
import android.app.job.JobParameters
import android.app.job.JobScheduler
import android.app.job.JobService
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.PowerManager
import android.util.Log
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import md.th0rgal.monolithkeyboard.engine.NativeEngine
import md.th0rgal.monolithkeyboard.engine.OfflinePersonalizationResult
import md.th0rgal.monolithkeyboard.ime.MonolithImeService
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.atomic.AtomicReference

enum class PersonalizationAbortCode(val code: Int, val label: String) {
    NONE(0, "none"),
    OPT_IN_DISABLED(1, "opt_in_disabled"),
    UNPLUGGED(2, "unplugged"),
    USER_ACTIVE(3, "user_active"),
    THERMAL_HIGH(4, "thermal_high"),
    TIME_BUDGET_EXCEEDED(5, "time_budget_exceeded")
}

/**
 * Pure deterministic safety policy for C5 offline local personalization.
 */
object PersonalizationSafetyPolicy {
    const val MAX_BATTERY_TEMP_TENTHS_C = 375 // 37.5 C
    const val MAX_THERMAL_STATUS = PowerManager.THERMAL_STATUS_MODERATE // 2

    fun evaluate(
        optInEnabled: Boolean,
        isCharging: Boolean,
        isScreenInteractive: Boolean,
        isImeInputActive: Boolean,
        thermalStatus: Int,
        batteryTempTenthsC: Int,
        requireScreenIdle: Boolean
    ): PersonalizationAbortCode {
        if (!optInEnabled) return PersonalizationAbortCode.OPT_IN_DISABLED
        if (!isCharging) return PersonalizationAbortCode.UNPLUGGED
        if (isImeInputActive || (requireScreenIdle && isScreenInteractive)) {
            return PersonalizationAbortCode.USER_ACTIVE
        }
        if (thermalStatus >= MAX_THERMAL_STATUS || batteryTempTenthsC >= MAX_BATTERY_TEMP_TENTHS_C) {
            return PersonalizationAbortCode.THERMAL_HIGH
        }
        return PersonalizationAbortCode.NONE
    }
}

object DeviceSafetyMonitor {
    fun check(context: Context, requireScreenIdle: Boolean): PersonalizationAbortCode {
        val prefs = context.getSharedPreferences(MonolithImeService.PREFS_NAME, Context.MODE_PRIVATE)
        val optIn = prefs.getBoolean(LocalPersonalizationScheduler.KEY_PERSONALIZATION_OPT_IN, false)

        val batteryIntent = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val status = batteryIntent?.getIntExtra(BatteryManager.EXTRA_STATUS, -1) ?: -1
        val plugged = batteryIntent?.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) ?: 0
        val isCharging = plugged != 0 ||
            status == BatteryManager.BATTERY_STATUS_CHARGING ||
            status == BatteryManager.BATTERY_STATUS_FULL
        val batteryTemp = batteryIntent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 250) ?: 250

        val pm = context.getSystemService(Context.POWER_SERVICE) as? PowerManager
        val isInteractive = pm?.isInteractive ?: false
        val thermalStatus = pm?.currentThermalStatus ?: PowerManager.THERMAL_STATUS_NONE

        return PersonalizationSafetyPolicy.evaluate(
            optInEnabled = optIn,
            isCharging = isCharging,
            isScreenInteractive = isInteractive,
            isImeInputActive = MonolithImeService.isInputViewCurrentlyActive(),
            thermalStatus = thermalStatus,
            batteryTempTenthsC = batteryTemp,
            requireScreenIdle = requireScreenIdle
        )
    }
}

/**
 * Strictly offline, zero-egress C5 personalization scheduler & runner:
 * - Opt-in only (default false); zero network permissions or endpoints (`JobInfo.NETWORK_TYPE_NONE`).
 * - Trains per-display 2D spatial calibration, decayed personal vocabulary, and 17-param personal
 *   ranking head strictly on local device history, promoting atomically only if a chronological
 *   later local holdout improves with zero false-change or recovery regressions.
 */
object LocalPersonalizationScheduler {
    private const val TAG = "MonolithLocalC5"
    const val JOB_ID = 0x4D4C4335 // "MLC5"
    private const val PERIODIC_INTERVAL_MS = 6L * 60L * 60L * 1000L
    const val MAX_WALL_BUDGET_MS = 15000

    const val KEY_PERSONALIZATION_OPT_IN = "local_personalization_opt_in"
    const val KEY_LAST_PERSONALIZATION_STATUS = "local_personalization_status"
    const val KEY_ARTIFACTS_REVISION = "local_artifacts_revision"

    internal val activeRunnerEngine = AtomicReference<NativeEngine?>(null)

    fun isOptedIn(context: Context): Boolean {
        val prefs = context.getSharedPreferences(MonolithImeService.PREFS_NAME, Context.MODE_PRIVATE)
        return prefs.getBoolean(KEY_PERSONALIZATION_OPT_IN, false)
    }

    fun syncSchedule(context: Context) {
        val appCtx = context.applicationContext
        val js = appCtx.getSystemService(Context.JOB_SCHEDULER_SERVICE) as? JobScheduler ?: return
        if (!isOptedIn(appCtx)) {
            js.cancel(JOB_ID)
            return
        }
        val existing = js.allPendingJobs.firstOrNull { it.id == JOB_ID }
        if (existing != null && existing.intervalMillis == PERIODIC_INTERVAL_MS) return
        if (existing != null) js.cancel(JOB_ID)

        val job = JobInfo.Builder(JOB_ID, ComponentName(appCtx, LocalPersonalizationJobService::class.java))
            .setRequiresCharging(true)
            .setRequiresDeviceIdle(true)
            .setRequiredNetworkType(JobInfo.NETWORK_TYPE_NONE)
            .setPeriodic(PERIODIC_INTERVAL_MS)
            .build()
        js.schedule(job)
    }

    internal fun formatStatusLine(ts: String, res: OfflinePersonalizationResult): String = when (res.status) {
        "promoted" -> {
            val headLabel = if (res.personalHeadEnabled) "head=on" else "head=kept"
            "$ts · Promoted (vocab=${res.learnedVocabWords}, cal=${res.calibratedTouchesD0}/${res.calibratedTouchesD1}, " +
                "$headLabel, FC ${res.baseHoldoutFalseChanges}→${res.candHoldoutFalseChanges}, " +
                "rec ${res.baseHoldoutRecoveries}→${res.candHoldoutRecoveries})"
        }
        "rejected_by_holdout" ->
            "$ts · Holdout kept baseline (FC ${res.baseHoldoutFalseChanges}→${res.candHoldoutFalseChanges}, " +
                "rec ${res.baseHoldoutRecoveries}→${res.candHoldoutRecoveries})"
        "insufficient_evidence" ->
            "$ts · Insufficient history (${res.trainEvents + res.holdoutEvents} events)"
        "aborted" ->
            "$ts · Aborted (${res.abortReason})"
        else ->
            "$ts · ${res.summary}"
    }

    suspend fun runOfflineNow(
        context: Context,
        requireScreenIdle: Boolean
    ): OfflinePersonalizationResult {
        val appCtx = context.applicationContext
        val prefs = appCtx.getSharedPreferences(MonolithImeService.PREFS_NAME, Context.MODE_PRIVATE)

        val preflight = DeviceSafetyMonitor.check(appCtx, requireScreenIdle)
        if (preflight != PersonalizationAbortCode.NONE) {
            val ts = SimpleDateFormat("MMM d HH:mm", Locale.US).format(Date())
            val msg = "$ts · Skipped (${preflight.label})"
            prefs.edit().putString(KEY_LAST_PERSONALIZATION_STATUS, msg).apply()
            return OfflinePersonalizationResult(
                status = "aborted",
                abortReason = preflight.label,
                summary = msg,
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

        val db = TypingTelemetryDb(appCtx)
        val workerEngine = NativeEngine(ime = false)
        activeRunnerEngine.set(workerEngine)
        val watchdogScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val watchdogJob: Job = watchdogScope.launch {
            while (isActive) {
                delay(50L)
                val code = DeviceSafetyMonitor.check(appCtx, requireScreenIdle)
                if (code != PersonalizationAbortCode.NONE) {
                    workerEngine.setPersonalizationAbortFlag(code.code)
                    break
                }
            }
        }

        try {
            workerEngine.setPersonalizationAbortFlag(PersonalizationAbortCode.NONE.code)
            val snapshot = db.readPersonalizationSnapshot()
            val res = workerEngine.runOfflinePersonalization(
                context = appCtx,
                snapshot = snapshot,
                nowMs = System.currentTimeMillis(),
                maxWallMs = MAX_WALL_BUDGET_MS
            )
            val ts = SimpleDateFormat("MMM d HH:mm", Locale.US).format(Date())
            val statusLine = formatStatusLine(ts, res)
            val ed = prefs.edit().putString(KEY_LAST_PERSONALIZATION_STATUS, statusLine)
            if (res.status == "promoted") {
                ed.putLong(KEY_ARTIFACTS_REVISION, System.currentTimeMillis())
            }
            ed.apply()
            Log.i(TAG, "Offline C5 personalization finished: $statusLine")
            return res
        } finally {
            watchdogJob.cancel()
            watchdogScope.cancel()
            activeRunnerEngine.compareAndSet(workerEngine, null)
            workerEngine.setPersonalizationAbortFlag(PersonalizationAbortCode.NONE.code)
            workerEngine.destroy()
            db.close()
        }
    }

    fun rollbackLastGood(context: Context): Boolean {
        val appCtx = context.applicationContext
        val helper = NativeEngine(ime = false)
        val ok = try {
            helper.rollbackPersonalization(appCtx)
        } finally {
            helper.destroy()
        }
        val prefs = appCtx.getSharedPreferences(MonolithImeService.PREFS_NAME, Context.MODE_PRIVATE)
        val ts = SimpleDateFormat("MMM d HH:mm", Locale.US).format(Date())
        val ed = prefs.edit()
        if (ok) {
            ed.putString(KEY_LAST_PERSONALIZATION_STATUS, "$ts · Restored previous snapshot (atomic rollback)")
            ed.putLong(KEY_ARTIFACTS_REVISION, System.currentTimeMillis())
        } else {
            ed.putString(KEY_LAST_PERSONALIZATION_STATUS, "$ts · No previous snapshot to restore")
        }
        ed.apply()
        return ok
    }

    fun resetAllPersonalization(context: Context, telemetryDb: TypingTelemetryDb? = null) {
        val appCtx = context.applicationContext
        val js = appCtx.getSystemService(Context.JOB_SCHEDULER_SERVICE) as? JobScheduler
        js?.cancel(JOB_ID)

        activeRunnerEngine.get()?.setPersonalizationAbortFlag(PersonalizationAbortCode.OPT_IN_DISABLED.code)

        if (telemetryDb != null) {
            telemetryDb.wipeAllSync()
        } else {
            val db = TypingTelemetryDb(appCtx)
            try {
                db.wipeAllSync()
            } finally {
                db.close()
            }
        }

        val helper = NativeEngine(ime = false)
        try {
            helper.wipePersonalization(appCtx)
        } finally {
            helper.destroy()
        }

        val prefs = appCtx.getSharedPreferences(MonolithImeService.PREFS_NAME, Context.MODE_PRIVATE)
        val ts = SimpleDateFormat("MMM d HH:mm", Locale.US).format(Date())
        prefs.edit()
            .putBoolean(KEY_PERSONALIZATION_OPT_IN, false)
            .putBoolean(MonolithImeService.KEY_TELEMETRY_ENABLED, false)
            .putString(KEY_LAST_PERSONALIZATION_STATUS, "$ts · Réinitialisé (base locale & profils effacés)")
            .putLong(KEY_ARTIFACTS_REVISION, System.currentTimeMillis())
            .apply()
    }
}

class LocalPersonalizationJobService : JobService() {
    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private var runningJob: Job? = null

    override fun onStartJob(params: JobParameters?): Boolean {
        if (!LocalPersonalizationScheduler.isOptedIn(applicationContext)) {
            return false
        }
        runningJob = serviceScope.launch {
            val res = LocalPersonalizationScheduler.runOfflineNow(
                context = applicationContext,
                requireScreenIdle = true
            )
            val needsReschedule = res.status == "aborted" &&
                (res.abortReason == PersonalizationAbortCode.UNPLUGGED.label ||
                    res.abortReason == PersonalizationAbortCode.USER_ACTIVE.label ||
                    res.abortReason == PersonalizationAbortCode.THERMAL_HIGH.label)
            jobFinished(params, needsReschedule)
        }
        return true
    }

    override fun onStopJob(params: JobParameters?): Boolean {
        // OS revoked idle or charging constraints -> immediately signal C++ learner to abort cleanly
        LocalPersonalizationScheduler.activeRunnerEngine.get()
            ?.setPersonalizationAbortFlag(PersonalizationAbortCode.UNPLUGGED.code)
        runningJob?.cancel()
        return LocalPersonalizationScheduler.isOptedIn(applicationContext)
    }

    override fun onDestroy() {
        serviceScope.cancel()
        super.onDestroy()
    }
}
