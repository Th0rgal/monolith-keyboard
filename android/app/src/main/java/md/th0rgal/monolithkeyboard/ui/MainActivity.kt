package md.th0rgal.monolithkeyboard.ui

import android.app.UiModeManager
import android.content.Context
import android.content.Intent
import android.content.res.Configuration
import android.text.InputType
import android.graphics.Rect
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.provider.Settings
import android.view.GestureDetector
import android.view.Gravity
import android.view.MotionEvent
import android.view.inputmethod.InputMethodManager
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.Switch
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import md.th0rgal.monolithkeyboard.engine.NativeEngine
import md.th0rgal.monolithkeyboard.ime.HapticFeedback
import md.th0rgal.monolithkeyboard.ime.MonolithImeService
import md.th0rgal.monolithkeyboard.telemetry.LocalPersonalizationScheduler
import md.th0rgal.monolithkeyboard.telemetry.TypingTelemetryDb
import java.io.File

/**
 * Companion Settings, Live Scratchpad, Subtlety Controls & Private Telemetry Inspector.
 * - Matches Android 15 Material You Dynamic Light & Dark palette (same as Gboard)
 * - Double-tap anywhere outside the scratchpad EditText hides the keyboard immediately
 * - Live haptic preview on slider & real-time SharedPreferences sync with MonolithImeService
 */
class MainActivity : AppCompatActivity() {

    private val uiScope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var telemetry: TypingTelemetryDb
    private lateinit var previewHaptics: HapticFeedback
    private lateinit var statsView: TextView
    private lateinit var modelStatusView: TextView
    private lateinit var recentView: TextView
    private lateinit var syncStatusView: TextView
    private lateinit var telemetrySwitch: Switch
    private lateinit var personalizeSwitch: Switch
    private lateinit var scratchpad: EditText
    private lateinit var doubleTapDetector: GestureDetector
    private lateinit var overlayStatusView: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        telemetry = TypingTelemetryDb(this)
        previewHaptics = HapticFeedback(this)
        val prefs = getSharedPreferences(MonolithImeService.PREFS_NAME, MODE_PRIVATE)

        doubleTapDetector = GestureDetector(this, object : GestureDetector.SimpleOnGestureListener() {
            override fun onDoubleTap(e: MotionEvent): Boolean {
                // Allow normal double-tap word selection inside the scratchpad itself;
                // double-tapping anywhere else on the app hides the keyboard cleanly!
                val r = Rect()
                scratchpad.getGlobalVisibleRect(r)
                if (!r.contains(e.rawX.toInt(), e.rawY.toInt())) {
                    hideKeyboard()
                    return true
                }
                return false
            }
        })

        val uiModeMgr = getSystemService(Context.UI_MODE_SERVICE) as? UiModeManager
        val isDark = when (uiModeMgr?.nightMode) {
            UiModeManager.MODE_NIGHT_YES -> true
            UiModeManager.MODE_NIGHT_NO -> false
            else -> (resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) ==
                Configuration.UI_MODE_NIGHT_YES
        }

        // Self-contained Subtle Warm Stone Light & Dark palette (no system RRO dependency)
        val bg = if (isDark) 0xFF1C1A18.toInt() else 0xFFF3EFEA.toInt()
        val cardBg = if (isDark) 0xFF312D2A.toInt() else 0xFFFFFFFF.toInt()
        val border = if (isDark) 0xFF47413D.toInt() else 0xFFDBD4CC.toInt()
        val fg = if (isDark) 0xFFF5F1EE.toInt() else 0xFF1E1B18.toInt()
        val muted = if (isDark) 0xFFA69E98.toInt() else 0xFF6B635C.toInt()
        val accent = 0xFFDFB99B.toInt()
        val accentText = 0xFF261C14.toInt()
        val btnSecBg = if (isDark) 0xFF362F2A.toInt() else 0xFFE6DDD4.toInt()

        val dp = resources.displayMetrics.density
        fun px(v: Int) = (v * dp).toInt()

        window.statusBarColor = bg
        window.navigationBarColor = bg

        val root = ScrollView(this).apply { setBackgroundColor(bg) }
        val col = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(px(18), px(24), px(18), px(36))
        }
        root.addView(col)

        fun card(): LinearLayout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(px(16), px(14), px(16), px(14))
            background = GradientDrawable().apply {
                setColor(cardBg)
                cornerRadius = 16f * dp
                setStroke(px(1), border)
            }
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = px(12) }
        }

        fun makeButton(label: String, primary: Boolean = false, onClick: () -> Unit): Button =
            Button(this).apply {
                text = label
                isAllCaps = false
                setTextColor(if (primary) accentText else fg)
                background = GradientDrawable().apply {
                    setColor(if (primary) accent else btnSecBg)
                    cornerRadius = 12f * dp
                }
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                ).apply { topMargin = px(8) }
                setOnClickListener { onClick() }
            }

        // Header
        col.addView(TextView(this).apply {
            text = "Monolith Keyboard"
            textSize = 24f
            typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
            setTextColor(fg)
        })
        col.addView(TextView(this).apply {
            text = "QWERTY bilingue FR / EN · Razr 60 Ultra · 100 % offline\nDouble-tape n'importe où sur l'app pour cacher le clavier"
            textSize = 12.5f
            setTextColor(muted)
            setPadding(0, px(3), 0, px(14))
        })

        // Setup card
        col.addView(card().apply {
            addView(TextView(this@MainActivity).apply {
                text = "Activation"
                textSize = 15f
                typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
                setTextColor(fg)
            })
            addView(makeButton("1. Activer Monolith dans Android", primary = true) {
                startActivity(Intent(Settings.ACTION_INPUT_METHOD_SETTINGS))
            })
            addView(makeButton("2. Sélectionner Monolith comme clavier actif") {
                val imm = getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager
                imm.showInputMethodPicker()
            })
            addView(makeButton("3. Autoriser l'aperçu au-dessus des apps") {
                try {
                    startActivity(
                        Intent(
                            Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                            android.net.Uri.parse("package:$packageName")
                        )
                    )
                } catch (_: Throwable) {
                    startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION))
                }
            })
            overlayStatusView = TextView(this@MainActivity).apply {
                textSize = 12.5f
                setTextColor(muted)
                setPadding(0, px(8), 0, 0)
            }
            addView(overlayStatusView)
        })

        // Live test scratchpad
        col.addView(card().apply {
            addView(TextView(this@MainActivity).apply {
                text = "Zone de test (FR / EN / accents appui long / Backspace undo)"
                textSize = 15f
                typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
                setTextColor(fg)
            })
            scratchpad = EditText(this@MainActivity).apply {
                hint = "Ex: cest deja beaucoup plus agreable, I dont think we need google..."
                setHintTextColor(muted)
                setTextColor(fg)
                minLines = 3
                gravity = Gravity.TOP
                setPadding(px(12), px(10), px(12), px(10))
                background = GradientDrawable().apply {
                    setColor(bg)
                    cornerRadius = 12f * dp
                    setStroke(px(1), border)
                }
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                ).apply { topMargin = px(10) }
            }
            addView(scratchpad)
        })

        // Subtlety preset card
        col.addView(card().apply {
            addView(TextView(this@MainActivity).apply {
                text = "Subtilité de l'autocorrection"
                textSize = 15f
                typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
                setTextColor(fg)
            })
            val presetNames = listOf("Ultra-Subtil", "iOS Équilibré", "Actif")
            val presetDescs = listOf(
                "Accents/apostrophes + fautes évidentes uniquement. Ne touche jamais un mot valide.",
                "Style iOS : corrige accents + fautes FR/EN nettes, protège les mots valides et le franglais.",
                "Plus proactif : corrige des fautes plus larges et désambiguïse davantage par le contexte LM."
            )
            val descView = TextView(this@MainActivity).apply {
                textSize = 12.5f
                setTextColor(muted)
                setPadding(0, px(8), 0, 0)
            }
            val presetRow = LinearLayout(this@MainActivity).apply {
                orientation = LinearLayout.HORIZONTAL
                setPadding(0, px(10), 0, px(2))
            }
            val buttons = ArrayList<Button>(3)
            fun stylePresetButtons(selected: Int) {
                for (i in buttons.indices) {
                    val active = (i == selected)
                    buttons[i].setTextColor(if (active) accentText else fg)
                    buttons[i].background = GradientDrawable().apply {
                        setColor(if (active) accent else btnSecBg)
                        cornerRadius = 10f * dp
                    }
                }
                descView.text = presetDescs.getOrElse(selected) { presetDescs[1] }
            }
            val currentPreset = prefs.getInt(MonolithImeService.KEY_SUBTLETY_PRESET, 1)
            for (i in presetNames.indices) {
                val b = Button(this@MainActivity).apply {
                    text = presetNames[i]
                    isAllCaps = false
                    textSize = 12.5f
                    layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                        if (i > 0) marginStart = px(6)
                    }
                    setOnClickListener {
                        prefs.edit().putInt(MonolithImeService.KEY_SUBTLETY_PRESET, i).apply()
                        stylePresetButtons(i)
                        previewHaptics.enabled = prefs.getBoolean(MonolithImeService.KEY_HAPTIC_ENABLED, true)
                        previewHaptics.strength = prefs.getFloat(MonolithImeService.KEY_HAPTIC_STRENGTH, 0.45f)
                        previewHaptics.trigger(HapticFeedback.Kind.LETTER)
                    }
                }
                buttons.add(b)
                presetRow.addView(b)
            }
            stylePresetButtons(currentPreset)
            addView(presetRow)
            addView(descView)
        })

        // Settings toggles & live haptic slider
        col.addView(card().apply {
            addView(TextView(this@MainActivity).apply {
                text = "Frappe & Haptique"
                textSize = 15f
                typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
                setTextColor(fg)
            })

            fun addToggle(title: String, key: String, defaultVal: Boolean) {
                val row = LinearLayout(this@MainActivity).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.CENTER_VERTICAL
                    setPadding(0, px(8), 0, px(4))
                }
                row.addView(TextView(this@MainActivity).apply {
                    text = title
                    textSize = 14f
                    setTextColor(fg)
                    layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
                })
                row.addView(Switch(this@MainActivity).apply {
                    isChecked = prefs.getBoolean(key, defaultVal)
                    setOnCheckedChangeListener { _, checked ->
                        prefs.edit().putBoolean(key, checked).apply()
                    }
                })
                addView(row)
            }

            addToggle("Autocorrection bilingue subtile", MonolithImeService.KEY_AUTOCORRECT_ENABLED, true)
            addToggle("Majuscule automatique", MonolithImeService.KEY_AUTO_CAP, true)
            addToggle("Double-espace = point", MonolithImeService.KEY_DOUBLE_SPACE_PERIOD, true)
            addToggle("Aperçu flottant des touches", MonolithImeService.KEY_KEY_PREVIEW, true)
            addToggle("Menu flottant de sélection (double-tap)", MonolithImeService.KEY_SELECTION_TOOLBAR, true)
            addToggle("Retour haptique", MonolithImeService.KEY_HAPTIC_ENABLED, true)

            val initPct = (prefs.getFloat(MonolithImeService.KEY_HAPTIC_STRENGTH, 0.45f) * 100).toInt()
            val hapticLabel = TextView(this@MainActivity).apply {
                text = "Intensité haptique : $initPct %"
                textSize = 13f
                setTextColor(muted)
                setPadding(0, px(10), 0, px(4))
            }
            addView(hapticLabel)
            addView(SeekBar(this@MainActivity).apply {
                max = 100
                progress = initPct
                setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                    override fun onProgressChanged(sb: SeekBar?, p: Int, fromUser: Boolean) {
                        if (fromUser) {
                            hapticLabel.text = "Intensité haptique : $p %"
                            prefs.edit().putFloat(MonolithImeService.KEY_HAPTIC_STRENGTH, p / 100f).apply()
                        }
                    }
                    override fun onStartTrackingTouch(sb: SeekBar?) = Unit
                    override fun onStopTrackingTouch(sb: SeekBar?) {
                        val p = sb?.progress ?: return
                        previewHaptics.enabled = true
                        previewHaptics.strength = p / 100f
                        previewHaptics.trigger(HapticFeedback.Kind.LETTER)
                    }
                })
            })
        })

        // Model & Private Local Telemetry card
        col.addView(card().apply {
            addView(TextView(this@MainActivity).apply {
                text = "Modèle local & Collecte personnelle (zéro réseau)"
                textSize = 15f
                typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
                setTextColor(fg)
            })

            modelStatusView = TextView(this@MainActivity).apply {
                textSize = 13f
                setTextColor(muted)
                setPadding(0, px(6), 0, px(4))
            }
            addView(modelStatusView)

            statsView = TextView(this@MainActivity).apply {
                textSize = 13f
                setTextColor(muted)
                setPadding(0, px(2), 0, px(8))
            }
            addView(statsView)

            val telRow = LinearLayout(this@MainActivity).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
            }
            telRow.addView(TextView(this@MainActivity).apply {
                text = "Opt-in : journaliser localement (hors mdp/banques/incognito)"
                textSize = 13.5f
                setTextColor(fg)
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
            })
            telemetrySwitch = Switch(this@MainActivity).apply {
                isChecked = prefs.getBoolean(MonolithImeService.KEY_TELEMETRY_ENABLED, false)
                setOnCheckedChangeListener { _, checked ->
                    prefs.edit().putBoolean(MonolithImeService.KEY_TELEMETRY_ENABLED, checked).apply()
                    telemetry.enabled = checked
                }
            }
            telRow.addView(telemetrySwitch)
            addView(telRow)

            addView(makeButton("Exporter logs JSONL locaux") {
                val outDir = File(getExternalFilesDir(null) ?: filesDir, "telemetry_export")
                val (tf, cf) = telemetry.exportToJsonl(outDir)
                Toast.makeText(
                    this@MainActivity,
                    "Exporté vers ${outDir.absolutePath}\n(${tf.length() / 1024} KiB + ${cf.length() / 1024} KiB)",
                    Toast.LENGTH_LONG
                ).show()
                refreshStats()
            })

            addView(makeButton("Effacer les logs locaux") {
                telemetry.wipeAllSync()
                Toast.makeText(this@MainActivity, "Logs locaux effacés.", Toast.LENGTH_SHORT).show()
                refreshStats()
            })

            recentView = TextView(this@MainActivity).apply {
                textSize = 12f
                typeface = Typeface.MONOSPACE
                setTextColor(muted)
                setPadding(0, px(10), 0, 0)
            }
            addView(recentView)
        })

        // C5 Strictly Offline Local Personalization Card (Zero Network Egress)
        col.addView(card().apply {
            addView(TextView(this@MainActivity).apply {
                text = "Personnalisation locale hors-ligne (zéro réseau)"
                textSize = 15f
                typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
                setTextColor(fg)
            })
            syncStatusView = TextView(this@MainActivity).apply {
                textSize = 12.5f
                setTextColor(muted)
                setPadding(0, px(4), 0, px(8))
            }
            addView(syncStatusView)

            val optInRow = LinearLayout(this@MainActivity).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
            }
            optInRow.addView(TextView(this@MainActivity).apply {
                text = "Opt-in : calibration & classement personnel (veille + en charge)"
                textSize = 13.5f
                setTextColor(fg)
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
            })
            personalizeSwitch = Switch(this@MainActivity).apply {
                isChecked = prefs.getBoolean(LocalPersonalizationScheduler.KEY_PERSONALIZATION_OPT_IN, false)
                setOnCheckedChangeListener { _, checked ->
                    val ed = prefs.edit()
                        .putBoolean(LocalPersonalizationScheduler.KEY_PERSONALIZATION_OPT_IN, checked)
                    if (checked && !prefs.getBoolean(MonolithImeService.KEY_TELEMETRY_ENABLED, false)) {
                        ed.putBoolean(MonolithImeService.KEY_TELEMETRY_ENABLED, true)
                        telemetry.enabled = true
                        telemetrySwitch.isChecked = true
                    }
                    ed.apply()
                    LocalPersonalizationScheduler.syncSchedule(applicationContext)
                    refreshStats()
                }
            }
            optInRow.addView(personalizeSwitch)
            addView(optInRow)

            addView(makeButton("Entraîner hors-ligne maintenant (en charge)", primary = true) {
                uiScope.launch {
                    val res = withContext(Dispatchers.Default) {
                        LocalPersonalizationScheduler.runOfflineNow(
                            context = applicationContext,
                            requireScreenIdle = false
                        )
                    }
                    Toast.makeText(this@MainActivity, res.summary, Toast.LENGTH_SHORT).show()
                    refreshStats()
                }
            })

            addView(makeButton("Restaurer l'état précédent (rollback atomique)") {
                val ok = LocalPersonalizationScheduler.rollbackLastGood(applicationContext)
                val msg = if (ok) "État précédent restauré." else "Aucun snapshot précédent disponible."
                Toast.makeText(this@MainActivity, msg, Toast.LENGTH_SHORT).show()
                refreshStats()
            })

            addView(makeButton("Réinitialiser toute la personnalisation (1-tap)") {
                LocalPersonalizationScheduler.resetAllPersonalization(applicationContext, telemetry)
                telemetrySwitch.isChecked = false
                personalizeSwitch.isChecked = false
                Toast.makeText(
                    this@MainActivity,
                    "Personnalisation et base locale intégralement effacées.",
                    Toast.LENGTH_SHORT
                ).show()
                refreshStats()
            })
        })

        setContentView(root)
        refreshStats()
        refreshOverlayStatus()
    }

    override fun dispatchTouchEvent(ev: MotionEvent): Boolean {
        doubleTapDetector.onTouchEvent(ev)
        return super.dispatchTouchEvent(ev)
    }

    private fun hideKeyboard() {
        val imm = getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager
        val token = currentFocus?.windowToken ?: window.decorView.windowToken
        imm.hideSoftInputFromWindow(token, 0)
        scratchpad.clearFocus()
    }

    override fun onResume() {
        super.onResume()
        refreshStats()
        refreshOverlayStatus()
    }

    /**
     * The floating key preview needs "Display over other apps". Without it the keyboard falls
     * back to an in-keyboard bubble, which is clipped by the keyboard window (i.e. under the finger).
     */
    private fun refreshOverlayStatus() {
        if (!::overlayStatusView.isInitialized) return
        val granted = try {
            Settings.canDrawOverlays(this)
        } catch (_: Throwable) {
            false
        }
        overlayStatusView.text = if (granted) {
            "Aperçu flottant : actif (bulle au-dessus de la touche, par-dessus l'app)"
        } else {
            "Aperçu flottant : permission manquante — la bulle reste dans le clavier, sous le doigt."
        }
    }

    override fun onDestroy() {
        uiScope.cancel()
        telemetry.close()
        super.onDestroy()
    }

    private fun refreshStats() {
        val personal = File(filesDir, "personal_lexicon.tsv")
        val learned = File(filesDir, NativeEngine.LEARNED_PERSONAL_LEXICON_FILE_NAME)
        val cal0 = File(filesDir, "spatial_cal_d0.json")
        val cal1 = File(filesDir, "spatial_cal_d1.json")

        val modelInfo = NativeEngine.imeStatus()
        val staticCount = if (personal.exists()) personal.readLines().count { it.isNotBlank() } else 0
        val learnedCount = if (learned.exists()) learned.readLines().count { it.isNotBlank() } else 0
        val totalPersonal = staticCount + learnedCount
        val persInfo = if (totalPersonal > 0) " · Dico perso : $totalPersonal mots" else ""
        val calInfo = " · Calib D0:${if (cal0.exists()) "✓" else "init"} D1:${if (cal1.exists()) "✓" else "init"}"
        modelStatusView.text = modelInfo + persInfo + calInfo

        val st = telemetry.getStats()
        statsView.text =
            "Touches : ${st.touchCount} · Corrections : ${st.correctionCount} " +
                "(✓ ${st.acceptedCount} / ↩ ${st.revertedCount}) · Vocab appris : ${st.personalVocabCount}"

        val recent = telemetry.getRecentCorrections(10)
        val prefs = getSharedPreferences(MonolithImeService.PREFS_NAME, MODE_PRIVATE)
        val pStatus = prefs.getString(LocalPersonalizationScheduler.KEY_LAST_PERSONALIZATION_STATUS, "") ?: ""
        val optedIn = prefs.getBoolean(LocalPersonalizationScheduler.KEY_PERSONALIZATION_OPT_IN, false)
        syncStatusView.text = when {
            pStatus.isNotBlank() -> "Dernier cycle : $pStatus"
            optedIn -> "Actif · entraînement local uniquement en veille + en charge (0 octet réseau)"
            else -> "Désactivé par défaut · aucune donnée ne quitte le téléphone"
        }
        recentView.text = if (recent.isEmpty()) {
            "Dernières corrections : aucune pour le moment."
        } else {
            buildString {
                appendLine("Dernières corrections observées :")
                for (r in recent) {
                    val mark = if (r.outcome.startsWith("reverted") || r.outcome == "tap_raw") "↩" else "✓"
                    appendLine("  $mark ${r.rawTyped} → ${r.finalWord} (${r.outcome})")
                }
            }.trimEnd()
        }
    }
}
