package md.th0rgal.monolithkeyboard.canary

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.Bundle
import android.os.PowerManager
import android.os.Process
import android.os.SystemClock
import android.util.Log
import android.view.Gravity
import android.view.inputmethod.InputMethodManager
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import md.th0rgal.monolithkeyboard.engine.NativeEngine
import md.th0rgal.monolithkeyboard.telemetry.PersonalizationSnapshot
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.security.MessageDigest
import java.util.Locale

/**
 * Ordinary-app-UID on-device validation activity compiled exclusively into the side-by-side
 * `md.th0rgal.monolithkeyboard.canary` buildType. Leaves the primary installed keyboard
 * (`md.th0rgal.monolithkeyboard`) and user data completely untouched.
 */
class CanaryValidationActivity : AppCompatActivity() {

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var statusView: TextView
    private lateinit var syntheticField: EditText

    @Volatile private var latestImeVisible: Boolean = false
    @Volatile private var latestImeHeightPx: Int = 0
    @Volatile private var imeWaitSignal: CompletableDeferred<Pair<Boolean, Int>>? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.TOP
            setPadding(36, 48, 36, 36)
        }
        statusView = TextView(this).apply {
            text = "Monolith Canary Validation Running..."
            textSize = 13f
        }
        syntheticField = EditText(this).apply {
            setText(SYNTHETIC_PROBE_TEXT)
            setSelection(SYNTHETIC_CURSOR_INDEX)
            minLines = 2
        }
        root.addView(statusView)
        root.addView(syntheticField)
        setContentView(root)

        ViewCompat.setOnApplyWindowInsetsListener(root) { _, insets ->
            val vis = insets.isVisible(WindowInsetsCompat.Type.ime())
            val h = insets.getInsets(WindowInsetsCompat.Type.ime()).bottom
            latestImeVisible = vis
            latestImeHeightPx = h
            imeWaitSignal?.complete(vis to h)
            insets
        }

        val runImeCycles = intent?.getBooleanExtra("run_ime_cycles", true) ?: true
        val tagSuffix = intent?.getStringExtra("receipt_tag")?.trim().orEmpty()

        scope.launch {
            runValidationSuite(runImeCycles, tagSuffix)
        }
    }

    private suspend fun runValidationSuite(runImeCycles: Boolean, tagSuffix: String) {
        val dispId = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) (display?.displayId ?: 0) else 0
        val dm = resources.displayMetrics
        val receiptName = if (tagSuffix.isNotEmpty()) {
            "canary_validation_d${dispId}_$tagSuffix.json"
        } else {
            "canary_validation_d$dispId.json"
        }
        val outFile = File(filesDir, receiptName)
        outFile.delete()

        val batteryStart = readBatterySnapshot()
        val pm = getSystemService(Context.POWER_SERVICE) as? PowerManager
        val thermalStart = pm?.currentThermalStatus ?: -1

        // 1. Optional 6 synthetic EditText IME reopening cycles on the active display
        val imeCyclesJson = JSONArray()
        var imeAllPreserved = true
        if (runImeCycles) {
            syntheticField.requestFocus()
            syntheticField.setText(SYNTHETIC_PROBE_TEXT)
            syntheticField.setSelection(SYNTHETIC_CURSOR_INDEX)
            delay(180L)
            val imm = getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager
            imm.hideSoftInputFromWindow(syntheticField.windowToken, 0)
            delay(220L)

            for (cycle in 1..6) {
                val waitVis = CompletableDeferred<Pair<Boolean, Int>>()
                imeWaitSignal = waitVis
                val t0 = SystemClock.elapsedRealtimeNanos()
                imm.showSoftInput(syntheticField, 0)
                withTimeoutOrNull(1800L) {
                    while (!latestImeVisible) {
                        waitVis.await()
                        if (!latestImeVisible) {
                            val next = CompletableDeferred<Pair<Boolean, Int>>()
                            imeWaitSignal = next
                            next.await()
                        }
                    }
                }
                val showMs = (SystemClock.elapsedRealtimeNanos() - t0) / 1_000_000.0
                val visObserved = latestImeVisible
                val heightObserved = latestImeHeightPx
                delay(120L)

                val textOk = syntheticField.text?.toString() == SYNTHETIC_PROBE_TEXT
                val cursorOk = syntheticField.selectionStart == SYNTHETIC_CURSOR_INDEX &&
                    syntheticField.selectionEnd == SYNTHETIC_CURSOR_INDEX
                val focusOk = syntheticField.hasFocus()
                if (!textOk || !cursorOk || !focusOk) imeAllPreserved = false

                imeCyclesJson.put(
                    JSONObject()
                        .put("cycle", cycle)
                        .put("ime_visible", visObserved)
                        .put("ime_height_px", heightObserved)
                        .put("show_latency_ms", round2(showMs))
                        .put("text_preserved", textOk)
                        .put("cursor_preserved", cursorOk)
                        .put("focus_preserved", focusOk)
                )

                imm.hideSoftInputFromWindow(syntheticField.windowToken, 0)
                withTimeoutOrNull(1200L) {
                    while (latestImeVisible) delay(25L)
                }
                delay(120L)
            }
        }

        // 2. Native lean-infer v2 HQ8 + C3 + C5 + C6 ordinary-app-UID validation on IO/Default thread
        val engineReport = withContext(Dispatchers.Default) {
            runNativeAppUidChecks(dispId)
        }

        val batteryEnd = readBatterySnapshot()
        val thermalEnd = pm?.currentThermalStatus ?: -1

        val allPassed = imeAllPreserved && engineReport.optBoolean("all_native_checks_passed", false)
        val rootJson = JSONObject()
            .put("schema", "monolith-razr-canary-validation-v1")
            .put("all_passed", allPassed)
            .put("uid", Process.myUid())
            .put("pid", Process.myPid())
            .put("package_name", packageName)
            .put("device_model", Build.MODEL ?: "unknown")
            .put("sdk_int", Build.VERSION.SDK_INT)
            .put("display_id", dispId)
            .put("display_width_px", dm.widthPixels)
            .put("display_height_px", dm.heightPixels)
            .put("ime_reopen_cycles_ran", runImeCycles)
            .put("ime_all_preserved", imeAllPreserved)
            .put("ime_cycles", imeCyclesJson)
            .put("thermal_status_start", thermalStart)
            .put("thermal_status_end", thermalEnd)
            .put("battery_temp_start_c", batteryStart.first / 10.0)
            .put("battery_temp_end_c", batteryEnd.first / 10.0)
            .put("charge_counter_start_uah", batteryStart.second)
            .put("charge_counter_end_uah", batteryEnd.second)
            .put("charge_counter_delta_uah", batteryStart.second - batteryEnd.second)
            .put("native_validation", engineReport)

        withContext(Dispatchers.IO) {
            val tmp = File(filesDir, "$receiptName.tmp")
            tmp.writeText(rootJson.toString(2))
            tmp.renameTo(outFile)
        }

        statusView.text = "Monolith Canary d$dispId: all_passed=$allPassed\nSaved: ${outFile.name}"
        Log.i(TAG, "MONOLITH_CANARY_DONE display=$dispId all_passed=$allPassed file=${outFile.absolutePath}")
    }

    private fun runNativeAppUidChecks(displayId: Int): JSONObject {
        val checks = JSONArray()
        var failedCount = 0
        fun recordCheck(name: String, ok: Boolean, detail: String = "") {
            if (!ok) failedCount++
            checks.put(
                JSONObject()
                    .put("name", name)
                    .put("passed", ok)
                    .put("detail", detail)
            )
        }

        val eng = NativeEngine(ime = false)
        try {
            // Ensure clean filesDir before running
            eng.wipePersonalization(applicationContext)

            val tLoad0 = SystemClock.elapsedRealtimeNanos()
            eng.initializeAssets(applicationContext)
            val coldLoadMs = (SystemClock.elapsedRealtimeNanos() - tLoad0) / 1_000_000.0

            val linferFile = File(filesDir, NativeEngine.DEFAULT_LINFER_FILE_NAME)
            val tokFile = File(filesDir, NativeEngine.TOKENIZER_FILE_NAME)
            val linferSha = if (linferFile.isFile) sha256Hex(linferFile) else "missing"
            val tokSha = if (tokFile.isFile) sha256Hex(tokFile) else "missing"

            recordCheck(
                "linfer_v2_hq8_loaded_and_sha256_verified",
                eng.modelLoaded &&
                    linferSha == EXPECTED_HQ8_SHA256 &&
                    tokSha == EXPECTED_TOKENIZER_SHA256,
                "loaded=${eng.modelLoaded} linfer=${linferSha.take(16)} tok=${tokSha.take(16)}"
            )

            // Known-answer lean-infer candidate branch scoring
            val branchScores = eng.scoreCandidates(
                "je trouve le clavier beaucoup plus ",
                listOf("agréable", "ageable", "agressif"),
                200
            )
            recordCheck(
                "known_answer_score_candidates_fr",
                branchScores.size == 3 && branchScores[0] > branchScores[2] && branchScores[2] > branchScores[1],
                branchScores.joinToString(",") { String.format(Locale.US, "%.4f", it) }
            )

            // Known-answer 16,384-vocab nextLogits parity against PyTorch/Transformers golden_fp32.json (top-1 id == 15 ",")
            eng.resetLanguageModel()
            val logits = eng.nextLogits(intArrayOf(1, 1411, 1443, 2255, 15418, 10535), 200)
            var bestId = -1
            var bestVal = Float.NEGATIVE_INFINITY
            for (i in logits.indices) {
                if (logits[i] > bestVal) {
                    bestVal = logits[i]
                    bestId = i
                }
            }
            recordCheck(
                "known_answer_next_logits_top1_golden_id15",
                logits.size == 16384 && bestId == 15 && kotlin.math.abs(bestVal - 6.119f) < 0.35f,
                "size=${logits.size} bestId=$bestId bestLogit=${round2(bestVal.toDouble())}"
            )

            // Known-answer next-word prediction
            eng.resetLanguageModel()
            val nextFr = eng.predictNextWords("je trouve le clavier beaucoup plus ", 3)
            recordCheck(
                "known_answer_predict_next_words_fr",
                nextFr.isNotEmpty() && "simple" in nextFr,
                nextFr.joinToString(",")
            )

            // Known-answer end-to-end C3 ranker + lean-infer v2 HQ8 commit decisions
            val commitCases = listOf(
                Triple("je trouve le clavier beaucoup plus ", "ageable", "agréable"),
                Triple("this new keyboard is much ", "bettre", "better"),
                Triple("", "Etait", "Était"),
                Triple("non ", "n'hesite", "n'hésite"),
                Triple("Ok ceci est ", "ui", "qui"),
                Triple("Ok ceci est ", "UI", "UI"),
                Triple("visite ", "thomas.md", "thomas.md")
            )
            for ((ctx, raw, expected) in commitCases) {
                eng.resetLanguageModel()
                if (ctx.isNotBlank()) eng.predictNextWords(ctx, 3)
                val dec = eng.decideOnCommit(displayId, raw, emptyList(), ctx)
                recordCheck(
                    "commit_${raw}_to_${expected}",
                    dec.commitText == expected,
                    "got=${dec.commitText}"
                )
            }

            // C6 live unprivileged Snapdragon 8 Elite Hexagon CDSP FastRPC probe under ordinary app UID
            val hexLiveJson = JSONObject(eng.probeHexagonLab(0))
            val hexFaultJson = JSONObject(eng.probeHexagonLab(3))
            recordCheck(
                "c6_hexagon_unprivileged_probe_and_safe_cpu_fallback",
                hexLiveJson.optString("active_backend") == "lean-infer-arm64-cpu" &&
                    hexFaultJson.optString("active_backend") == "lean-infer-arm64-cpu",
                "live_stage=${hexLiveJson.optString("stage")} rc=${hexLiveJson.optInt("last_rpc_rc")}"
            )

            // Warm & cold commit latency benchmark on physical Razr display (N = 60 warm, N = 20 cold)
            val benchPrompts = listOf(
                "je trouve le clavier beaucoup plus " to "ageable",
                "this new keyboard is much " to "bettre",
                "je suis allé à la " to "maiosn",
                "j'ai push le fix sur " to "githbu",
                "c'est vraiment très " to "bein",
                "please send me the " to "fiel"
            )
            // Warmup 6 calls
            for ((ctx, raw) in benchPrompts) {
                eng.resetLanguageModel()
                eng.predictNextWords(ctx, 3)
                eng.decideOnCommit(displayId, raw, emptyList(), ctx)
            }
            val coldSamples = ArrayList<Double>(24)
            val warmSamples = ArrayList<Double>(60)
            for (round in 0 until 10) {
                for ((ctx, raw) in benchPrompts) {
                    eng.resetLanguageModel()
                    val tc0 = SystemClock.elapsedRealtimeNanos()
                    eng.predictNextWords(ctx, 3)
                    val cms = (SystemClock.elapsedRealtimeNanos() - tc0) / 1_000_000.0
                    if (round < 4) coldSamples.add(cms)

                    val tw0 = SystemClock.elapsedRealtimeNanos()
                    eng.decideOnCommit(displayId, raw, emptyList(), ctx)
                    val wms = (SystemClock.elapsedRealtimeNanos() - tw0) / 1_000_000.0
                    warmSamples.add(wms)
                }
            }
            coldSamples.sort()
            warmSamples.sort()
            val warmP50 = pct(warmSamples, 50)
            val warmP95 = pct(warmSamples, 95)
            val warmP99 = pct(warmSamples, 99)
            val coldP50 = pct(coldSamples, 50)
            val coldP95 = pct(coldSamples, 95)
            recordCheck(
                "warm_commit_p95_le_22ms",
                warmP95 <= 22.0,
                "p50=${round2(warmP50)}ms p95=${round2(warmP95)}ms p99=${round2(warmP99)}ms"
            )

            val (vmRssKb, vmHwmKb) = readProcMemoryKb()

            // Cancellation, missing/corrupt .linfer lexicon fallback, and reload
            val gen = eng.nextGeneration()
            eng.cancelLanguageModel(gen)
            val cancelledScores = eng.scoreCandidates("je préfère ", listOf("clavier", "télémétrie"), 200, gen)
            recordCheck("generation_cancel_discards_batch", cancelledScores.isEmpty(), "len=${cancelledScores.size}")

            val corruptFile = File(filesDir, "corrupt_probe.linfer").apply { writeBytes(ByteArray(256) { 0x47 }) }
            val badOpen = eng.openLanguageModel(corruptFile, tokFile)
            val unloadedAfterBadOpen = !eng.modelLoaded
            corruptFile.delete()
            val lexFallbackDec = eng.decideOnCommit(displayId, "keybaord", emptyList(), "this ")
            val restoredOpen = eng.openLanguageModel(linferFile, tokFile)
            recordCheck(
                "corrupt_model_fail_closed_lexicon_fallback_and_reload",
                !badOpen && unloadedAfterBadOpen &&
                    lexFallbackDec.commitText == "keyboard" && restoredOpen && eng.modelLoaded,
                "badOpen=$badOpen unloaded=$unloadedAfterBadOpen fallback=${lexFallbackDec.commitText} restored=$restoredOpen"
            )

            // C5 offline local personalization promotion + rollback + 1-tap wipe inside app UID
            val now = 1_800_000_000_000L
            val day = 86_400_000L
            val cTs = LongArray(20)
            val cDisp = IntArray(20)
            val cCtx = Array(20) { "" }
            val cRaw = Array(20) { "" }
            val cProp = Array(20) { "" }
            val cFin = Array(20) { "" }
            val cOut = Array(20) { "" }
            val cAcc = BooleanArray(20)
            for (i in 0 until 15) {
                cTs[i] = now - 2 * day + i * 10_000L
                cDisp[i] = displayId
                when (i % 3) {
                    0 -> {
                        cCtx[i] = "je travaille sur "; cRaw[i] = "omarch"; cProp[i] = "march"
                        cFin[i] = "omarch"; cOut[i] = "reverted_backspace"
                    }
                    1 -> {
                        cCtx[i] = "this "; cRaw[i] = "keybaord"; cProp[i] = "keyboard"
                        cFin[i] = "keyboard"; cOut[i] = "accepted"
                    }
                    else -> {
                        cCtx[i] = "un "; cRaw[i] = "clavir"; cProp[i] = "clavier"
                        cFin[i] = "clavier"; cOut[i] = "accepted"
                    }
                }
            }
            for (j in 0 until 5) {
                val idx = 15 + j
                cTs[idx] = now - day + j * 10_000L
                cDisp[idx] = displayId
                if (j < 3) {
                    cCtx[idx] = "je déploie "; cRaw[idx] = "omarch"; cProp[idx] = "march"
                    cFin[idx] = "omarch"; cOut[idx] = "reverted_backspace"
                } else {
                    cCtx[idx] = "this "; cRaw[idx] = "keybaord"; cProp[idx] = "keyboard"
                    cFin[idx] = "keyboard"; cOut[idx] = "accepted"
                }
            }
            val snap = PersonalizationSnapshot(
                touchTs = LongArray(0),
                touchDisplayId = IntArray(0),
                touchRawKey = ByteArray(0),
                touchCommittedChar = ByteArray(0),
                touchNormX = FloatArray(0),
                touchNormY = FloatArray(0),
                touchDtMs = IntArray(0),
                corrTs = cTs,
                corrDisplayId = cDisp,
                corrContextPrev = cCtx,
                corrRawTyped = cRaw,
                corrProposed = cProp,
                corrFinalWord = cFin,
                corrOutcome = cOut,
                corrIsAccent = cAcc,
                vocabWords = emptyArray(),
                vocabCounts = IntArray(0),
                vocabSources = emptyArray(),
                vocabUpdatedMs = LongArray(0)
            )
            val c5Res = eng.runOfflinePersonalization(applicationContext, snap, nowMs = now, maxWallMs = 5000)
            val rolledBack = eng.rollbackPersonalization(applicationContext)
            eng.wipePersonalization(applicationContext)
            val learnedFileAfterWipe = File(filesDir, NativeEngine.LEARNED_PERSONAL_LEXICON_FILE_NAME).exists()
            recordCheck(
                "c5_offline_personalization_promote_rollback_and_wipe",
                c5Res.status == "promoted" &&
                    c5Res.candHoldoutFalseChanges == 0 &&
                    rolledBack &&
                    !learnedFileAfterWipe,
                "status=${c5Res.status} fc=${c5Res.baseHoldoutFalseChanges}->${c5Res.candHoldoutFalseChanges} rollback=$rolledBack"
            )

            return JSONObject()
                .put("all_native_checks_passed", failedCount == 0)
                .put("failed_count", failedCount)
                .put("cold_load_ms", round2(coldLoadMs))
                .put("linfer_sha256", linferSha)
                .put("tokenizer_sha256", tokSha)
                .put("warm_commit_p50_ms", round2(warmP50))
                .put("warm_commit_p95_ms", round2(warmP95))
                .put("warm_commit_p99_ms", round2(warmP99))
                .put("cold_prefill_p50_ms", round2(coldP50))
                .put("cold_prefill_p95_ms", round2(coldP95))
                .put("vm_rss_kb", vmRssKb)
                .put("vm_hwm_kb", vmHwmKb)
                .put("hexagon_live_probe", hexLiveJson)
                .put("checks", checks)
        } finally {
            eng.destroy()
        }
    }

    private fun readBatterySnapshot(): Pair<Int, Long> {
        val intent = registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val tempTenths = intent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) ?: 0
        val bm = getSystemService(Context.BATTERY_SERVICE) as? BatteryManager
        val chargeUah = bm?.getLongProperty(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER) ?: 0L
        return tempTenths to chargeUah
    }

    private fun readProcMemoryKb(): Pair<Long, Long> {
        var rss = 0L
        var hwm = 0L
        try {
            File("/proc/self/status").forEachLine { line ->
                if (line.startsWith("VmRSS:")) {
                    rss = line.substringAfter(':').trim().split(Regex("\\s+")).firstOrNull()?.toLongOrNull() ?: 0L
                } else if (line.startsWith("VmHWM:")) {
                    hwm = line.substringAfter(':').trim().split(Regex("\\s+")).firstOrNull()?.toLongOrNull() ?: 0L
                }
            }
        } catch (_: Exception) {
        }
        return rss to hwm
    }

    private fun sha256Hex(f: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        f.inputStream().use { inp ->
            val buf = ByteArray(64 * 1024)
            while (true) {
                val n = inp.read(buf)
                if (n <= 0) break
                md.update(buf, 0, n)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }

    private fun pct(sorted: List<Double>, p: Int): Double {
        if (sorted.isEmpty()) return 0.0
        val idx = ((sorted.size * p + 99) / 100).coerceIn(1, sorted.size)
        return sorted[idx - 1]
    }

    private fun round2(v: Double): Double = kotlin.math.round(v * 100.0) / 100.0

    override fun onDestroy() {
        scope.cancel()
        super.onDestroy()
    }

    companion object {
        private const val TAG = "MonolithCanary"
        private const val SYNTHETIC_PROBE_TEXT = "Synthetic canary probe — cursor check"
        private const val SYNTHETIC_CURSOR_INDEX = 16
        private const val EXPECTED_HQ8_SHA256 =
            "e14ea2e8414df81276c2903df1505c81588f315d6490b2eb94153f351dc9759e"
        private const val EXPECTED_TOKENIZER_SHA256 =
            "8f704c735db3cd85ac7b0832fcb1440e337868c800c2bd0df032973ffbd090a9"
    }
}
