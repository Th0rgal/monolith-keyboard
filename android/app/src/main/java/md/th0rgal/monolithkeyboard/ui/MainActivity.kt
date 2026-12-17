package md.th0rgal.monolithkeyboard.ui

import android.app.UiModeManager
import android.content.Context
import android.content.Intent
import android.content.res.Configuration
import android.graphics.Color
import android.graphics.Rect
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Bundle
import android.provider.Settings
import android.view.GestureDetector
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.inputmethod.InputMethodManager
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.Switch
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.res.ResourcesCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import md.th0rgal.monolithkeyboard.R
import md.th0rgal.monolithkeyboard.engine.NativeEngine
import md.th0rgal.monolithkeyboard.ime.HapticFeedback
import md.th0rgal.monolithkeyboard.ime.MonolithFonts
import md.th0rgal.monolithkeyboard.ime.MonolithImeService
import md.th0rgal.monolithkeyboard.telemetry.LocalPersonalizationScheduler
import md.th0rgal.monolithkeyboard.telemetry.TypingTelemetryDb
import java.io.File

/**
 * Companion Settings, Live Scratchpad, Subtlety Controls & Offline Personalization Inspector.
 * - Unified with the Razr 60 Ultra Monolith design system:
 *   Obsidian (#141414) / Warm Paper (#FBFAF6), Michelangelus + IBM Plex Sans + Lilex,
 *   Folio-style floating frosted bottom pill island (Setup · Test · Stats),
 *   Razr UiModeManager dark-mode parity, and external cover-screen camera exclusion.
 * - Zero Compose dependency and zero network permissions to keep the lean-infer C++ IME APK lean.
 */
class MainActivity : AppCompatActivity() {

    private enum class Tab(val label: String) {
        SETUP("Setup"),
        TEST("Test"),
        STATS("Stats"),
    }

    private val uiScope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var telemetry: TypingTelemetryDb
    private lateinit var previewHaptics: HapticFeedback
    private lateinit var statsView: TextView
    private lateinit var modelStatusView: TextView
    private lateinit var recentView: TextView
    private lateinit var syncStatusView: TextView
    private lateinit var overlayStatusView: TextView
    private lateinit var telemetrySwitch: Switch
    private lateinit var personalizeSwitch: Switch
    private lateinit var scratchpad: EditText
    private lateinit var doubleTapDetector: GestureDetector

    private var activeTab: Tab = Tab.SETUP

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        WindowCompat.setDecorFitsSystemWindows(window, false)

        telemetry = TypingTelemetryDb(this)
        previewHaptics = HapticFeedback(this)
        val prefs = getSharedPreferences(MonolithImeService.PREFS_NAME, MODE_PRIVATE)
        if (prefs.contains("spark_sync_token") || prefs.contains("spark_sync_url")) {
            prefs.edit()
                .remove("spark_sync_token")
                .remove("spark_sync_url")
                .remove("spark_sync_enabled")
                .remove("spark_last_sync_status")
                .apply()
        }
        telemetry.enabled = prefs.getBoolean(MonolithImeService.KEY_TELEMETRY_ENABLED, false)

        doubleTapDetector = GestureDetector(this, object : GestureDetector.SimpleOnGestureListener() {
            override fun onDoubleTap(e: MotionEvent): Boolean {
                // Allow normal double-tap word selection inside the scratchpad itself;
                // double-tapping anywhere else on the app hides the keyboard cleanly!
                if (::scratchpad.isInitialized && scratchpad.isShown) {
                    val r = Rect()
                    scratchpad.getGlobalVisibleRect(r)
                    if (r.contains(e.rawX.toInt(), e.rawY.toInt())) {
                        return false
                    }
                }
                hideKeyboard()
                return true
            }
        })

        // Restore v0.2.8 Razr 60 Ultra UiModeManager dark-mode parity
        val uiModeMgr = getSystemService(Context.UI_MODE_SERVICE) as? UiModeManager
        val isDark = when (uiModeMgr?.nightMode) {
            UiModeManager.MODE_NIGHT_YES -> true
            UiModeManager.MODE_NIGHT_NO -> false
            else -> (resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) ==
                Configuration.UI_MODE_NIGHT_YES
        }
        val cfg = resources.configuration
        val isCoverScreen = cfg.screenHeightDp in 1..540 && cfg.screenWidthDp in 280..540

        // Canonical Razr / thomas.md Obsidian & Warm Paper palette
        val bg = if (isDark) 0xFF141414.toInt() else 0xFFFBFAF6.toInt()
        val cardBg = if (isDark) 0xFF1B1A19.toInt() else 0xFFF3F0EA.toInt()
        val inputBg = if (isDark) 0xFF141414.toInt() else 0xFFFBFAF6.toInt()
        val border = if (isDark) 0xFF2C2A27.toInt() else 0xFFE0DBD1.toInt()
        val fg = if (isDark) 0xFFF3F0EA.toInt() else 0xFF141414.toInt()
        val muted = if (isDark) 0xFF9C978E.toInt() else 0xFF5C574D.toInt()
        val primaryBg = fg
        val primaryFg = bg
        val btnSecBg = if (isDark) 0xFF252422.toInt() else 0xFFE9E5DC.toInt()

        val glassBg = if (isDark) 0xDC161413.toInt() else 0xE6FBFAF6.toInt()
        val glassBorder = if (isDark) 0x33EAE5DC else 0x1F171614
        val pillSelectedBg = if (isDark) 0x24EAE5DC else 0x14171614
        val pillSelectedBorder = if (isDark) 0x2EEAE5DC else 0x1A171614

        val fontSerif = MonolithFonts.serifRegular(this)
        val fontSans = MonolithFonts.sansRegular(this)
        val fontSansMed = MonolithFonts.sansMedium(this)
        val fontMono = MonolithFonts.monoRegular(this)

        val dp = resources.displayMetrics.density
        fun px(v: Int) = (v * dp).toInt()
        fun pxF(v: Float) = v * dp

        @Suppress("DEPRECATION")
        window.statusBarColor = Color.TRANSPARENT
        @Suppress("DEPRECATION")
        window.navigationBarColor = Color.TRANSPARENT
        WindowCompat.getInsetsController(window, window.decorView).apply {
            isAppearanceLightStatusBars = !isDark
            isAppearanceLightNavigationBars = !isDark
        }

        val frameRoot = FrameLayout(this).apply { setBackgroundColor(bg) }
        val scroll = ScrollView(this).apply {
            setBackgroundColor(bg)
            clipToPadding = false
        }
        val col = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(px(18), px(20), px(18), px(96))
        }
        scroll.addView(col)
        frameRoot.addView(
            scroll,
            FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT
            )
        )

        fun attachPressPhysics(v: View) {
            v.setOnTouchListener { view, event ->
                when (event.actionMasked) {
                    MotionEvent.ACTION_DOWN -> view.animate().scaleX(0.94f).scaleY(0.94f).setDuration(90).start()
                    MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL ->
                        view.animate().scaleX(1f).scaleY(1f).setDuration(140).start()
                }
                false
            }
        }

        fun card(): LinearLayout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(px(16), px(14), px(16), px(14))
            background = GradientDrawable().apply {
                setColor(cardBg)
                cornerRadius = pxF(14f)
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
                typeface = fontSansMed
                textSize = 13.5f
                stateListAnimator = null
                setTextColor(if (primary) primaryFg else fg)
                background = GradientDrawable().apply {
                    setColor(if (primary) primaryBg else btnSecBg)
                    cornerRadius = pxF(999f)
                    if (!primary) setStroke(px(1), border)
                }
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                ).apply { topMargin = px(8) }
                attachPressPhysics(this)
                setOnClickListener { onClick() }
            }

        // Editorial Michelangelus header with adaptive mechanical keycap SVG mark
        val headerRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, 0, 0, px(16))
        }
        headerRow.addView(ImageView(this).apply {
            setImageResource(if (isDark) R.drawable.ic_keycap_logo_dark else R.drawable.ic_keycap_logo)
            contentDescription = "Monolith keycap logo"
            layoutParams = LinearLayout.LayoutParams(px(44), px(44)).apply {
                marginEnd = px(13)
            }
        })
        val headerTextCol = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }
        headerTextCol.addView(TextView(this).apply {
            text = "Monolith Keyboard"
            textSize = 27f
            typeface = fontSerif
            setTextColor(fg)
        })
        headerTextCol.addView(TextView(this).apply {
            text = "Bilingual EN / FR QWERTY · Razr 60 Ultra · 100% offline"
            textSize = 11.5f
            typeface = fontMono
            setTextColor(muted)
            setPadding(0, px(2), 0, 0)
        })
        headerRow.addView(headerTextCol)
        col.addView(headerRow)

        // ---- TAB 1: SETUP & TUNING ----
        val setupSection = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }

        setupSection.addView(card().apply {
            addView(TextView(this@MainActivity).apply {
                text = "Activation"
                textSize = 15f
                typeface = fontSansMed
                setTextColor(fg)
            })
            addView(makeButton("1. Enable Monolith in Android", primary = true) {
                startActivity(Intent(Settings.ACTION_INPUT_METHOD_SETTINGS))
            })
            addView(makeButton("2. Select Monolith as active keyboard") {
                val imm = getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager
                imm.showInputMethodPicker()
            })
            addView(makeButton("3. Allow floating key preview over apps") {
                try {
                    startActivity(
                        Intent(
                            Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                            Uri.parse("package:$packageName")
                        )
                    )
                } catch (_: Throwable) {
                    startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION))
                }
            })
            overlayStatusView = TextView(this@MainActivity).apply {
                textSize = 12.5f
                typeface = fontSans
                setTextColor(muted)
                setPadding(0, px(8), 0, 0)
            }
            addView(overlayStatusView)
        })

        // Subtlety preset card
        setupSection.addView(card().apply {
            addView(TextView(this@MainActivity).apply {
                text = "Autocorrect Level"
                textSize = 15f
                typeface = fontSansMed
                setTextColor(fg)
            })
            val presetNames = listOf("Subtle", "Balanced", "Active")
            val presetDescs = listOf(
                "Accents, contractions, and clear single-key typos only. Never overrides valid words.",
                "iOS-like default: fixes accents and clean EN/FR slips while protecting valid words and code-switching.",
                "Proactive: rescues fast multi-key slips, missed spacebars, and contextual word errors via lean-infer."
            )
            val descView = TextView(this@MainActivity).apply {
                textSize = 12.5f
                typeface = fontSans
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
                    buttons[i].setTextColor(if (active) primaryFg else fg)
                    buttons[i].background = GradientDrawable().apply {
                        setColor(if (active) primaryBg else btnSecBg)
                        cornerRadius = pxF(999f)
                        if (!active) setStroke(px(1), border)
                    }
                }
                descView.text = presetDescs.getOrElse(selected) { presetDescs[1] }
            }
            val currentPreset = prefs.getInt(MonolithImeService.KEY_SUBTLETY_PRESET, 1)
            for (i in presetNames.indices) {
                val b = Button(this@MainActivity).apply {
                    text = presetNames[i]
                    isAllCaps = false
                    typeface = fontSansMed
                    textSize = 12f
                    stateListAnimator = null
                    layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                        if (i > 0) marginStart = px(6)
                    }
                    attachPressPhysics(this)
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

        // Settings toggles & live haptic slider (including v0.2.14 KEY_SELECTION_TOOLBAR parity)
        setupSection.addView(card().apply {
            addView(TextView(this@MainActivity).apply {
                text = "Typing & Haptics"
                textSize = 15f
                typeface = fontSansMed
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
                    typeface = fontSans
                    setTextColor(fg)
                    layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
                })
                row.addView(Switch(this@MainActivity).apply {
                    typeface = fontSans
                    setSwitchTypeface(fontSansMed)
                    isChecked = prefs.getBoolean(key, defaultVal)
                    setOnCheckedChangeListener { _, checked ->
                        prefs.edit().putBoolean(key, checked).apply()
                    }
                })
                addView(row)
            }

            addToggle("Bilingual autocorrect (EN / FR)", MonolithImeService.KEY_AUTOCORRECT_ENABLED, true)
            addToggle("Auto-capitalization", MonolithImeService.KEY_AUTO_CAP, true)
            addToggle("Double-space period", MonolithImeService.KEY_DOUBLE_SPACE_PERIOD, true)
            addToggle("Floating key preview", MonolithImeService.KEY_KEY_PREVIEW, true)
            addToggle("Floating selection menu (double-tap)", MonolithImeService.KEY_SELECTION_TOOLBAR, true)
            addToggle("Haptic feedback", MonolithImeService.KEY_HAPTIC_ENABLED, true)

            val initPct = (prefs.getFloat(MonolithImeService.KEY_HAPTIC_STRENGTH, 0.45f) * 100).toInt()
            val hapticLabel = TextView(this@MainActivity).apply {
                text = "Haptic strength: $initPct%"
                textSize = 12.5f
                typeface = fontMono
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
                            hapticLabel.text = "Haptic strength: $p%"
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

        // ---- TAB 2: LIVE SCRATCHPAD ----
        val testSection = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        testSection.addView(card().apply {
            addView(TextView(this@MainActivity).apply {
                text = "Live Scratchpad (EN / FR · long-press accents · Backspace undo)"
                textSize = 15f
                typeface = fontSansMed
                setTextColor(fg)
            })
            addView(TextView(this@MainActivity).apply {
                text = "Double-tap outside the field to dismiss the keyboard."
                textSize = 12f
                typeface = fontSans
                setTextColor(muted)
                setPadding(0, px(4), 0, 0)
            })
            scratchpad = EditText(this@MainActivity).apply {
                hint = "Try: I dont think we need cloud, cest deja beaucoup plus agreable..."
                setHintTextColor(muted)
                setTextColor(fg)
                typeface = fontSans
                textSize = 15f
                minLines = 5
                gravity = Gravity.TOP
                setPadding(px(12), px(10), px(12), px(10))
                background = GradientDrawable().apply {
                    setColor(inputBg)
                    cornerRadius = pxF(10f)
                    setStroke(px(1), border)
                }
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                ).apply { topMargin = px(10) }
            }
            addView(scratchpad)
        })

        // ---- TAB 3: MODEL STATUS & C5 OFFLINE PERSONALIZATION ----
        val statsSection = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        statsSection.addView(card().apply {
            addView(TextView(this@MainActivity).apply {
                text = "lean-infer Model & Local Telemetry (zero network)"
                textSize = 15f
                typeface = fontSansMed
                setTextColor(fg)
            })

            modelStatusView = TextView(this@MainActivity).apply {
                textSize = 12.5f
                typeface = fontMono
                setTextColor(muted)
                setPadding(0, px(8), 0, px(4))
            }
            addView(modelStatusView)

            statsView = TextView(this@MainActivity).apply {
                textSize = 12.5f
                typeface = fontMono
                setTextColor(muted)
                setPadding(0, px(2), 0, px(10))
            }
            addView(statsView)

            val telRow = LinearLayout(this@MainActivity).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
            }
            telRow.addView(TextView(this@MainActivity).apply {
                text = "Opt-in: local typing log (excludes passwords, banking, incognito)"
                textSize = 13.5f
                typeface = fontSans
                setTextColor(fg)
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
            })
            telemetrySwitch = Switch(this@MainActivity).apply {
                typeface = fontSans
                setSwitchTypeface(fontSansMed)
                isChecked = prefs.getBoolean(MonolithImeService.KEY_TELEMETRY_ENABLED, false)
                setOnCheckedChangeListener { _, checked ->
                    prefs.edit().putBoolean(MonolithImeService.KEY_TELEMETRY_ENABLED, checked).apply()
                    telemetry.enabled = checked
                }
            }
            telRow.addView(telemetrySwitch)
            addView(telRow)

            addView(makeButton("Export local JSONL logs") {
                val outDir = File(getExternalFilesDir(null) ?: filesDir, "telemetry_export")
                val (tf, cf) = telemetry.exportToJsonl(outDir)
                Toast.makeText(
                    this@MainActivity,
                    "Exported to ${outDir.absolutePath}\n(${tf.length() / 1024} KiB + ${cf.length() / 1024} KiB)",
                    Toast.LENGTH_LONG
                ).show()
                refreshStats()
            })

            addView(makeButton("Clear local logs") {
                telemetry.wipeAllSync()
                Toast.makeText(this@MainActivity, "Local logs cleared.", Toast.LENGTH_SHORT).show()
                refreshStats()
            })

            recentView = TextView(this@MainActivity).apply {
                textSize = 11.5f
                typeface = fontMono
                setTextColor(muted)
                setPadding(0, px(10), 0, 0)
            }
            addView(recentView)
        })

        // C5 Strictly Offline Local Personalization Card (Zero Network Egress)
        statsSection.addView(card().apply {
            addView(TextView(this@MainActivity).apply {
                text = "Offline Personalization (C5 · zero network)"
                textSize = 15f
                typeface = fontSansMed
                setTextColor(fg)
            })
            syncStatusView = TextView(this@MainActivity).apply {
                textSize = 12f
                typeface = fontMono
                setTextColor(muted)
                setPadding(0, px(6), 0, px(8))
            }
            addView(syncStatusView)

            val optInRow = LinearLayout(this@MainActivity).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
            }
            optInRow.addView(TextView(this@MainActivity).apply {
                text = "Opt-in: overnight calibration & personal ranking (idle + charging)"
                textSize = 13.5f
                typeface = fontSans
                setTextColor(fg)
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
            })
            personalizeSwitch = Switch(this@MainActivity).apply {
                typeface = fontSans
                setSwitchTypeface(fontSansMed)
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

            addView(makeButton("Train offline now (while charging)", primary = true) {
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

            addView(makeButton("Restore previous snapshot (atomic rollback)") {
                val ok = LocalPersonalizationScheduler.rollbackLastGood(applicationContext)
                val msg = if (ok) "Restored previous snapshot." else "No previous snapshot available."
                Toast.makeText(this@MainActivity, msg, Toast.LENGTH_SHORT).show()
                refreshStats()
            })

            addView(makeButton("Reset all personalization (1-tap)") {
                LocalPersonalizationScheduler.resetAllPersonalization(applicationContext, telemetry)
                telemetrySwitch.isChecked = false
                personalizeSwitch.isChecked = false
                Toast.makeText(
                    this@MainActivity,
                    "Personalization and local database wiped.",
                    Toast.LENGTH_SHORT
                ).show()
                refreshStats()
            })
        })

        col.addView(setupSection)
        col.addView(testSection)
        col.addView(statsSection)

        // ---- FLOATING FROSTED PILL NAVIGATION ISLAND (Razr cover-camera-aware) ----
        val pillBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(px(5), px(5), px(5), px(5))
            elevation = pxF(12f)
            background = GradientDrawable().apply {
                setColor(glassBg)
                cornerRadius = pxF(999f)
                setStroke(maxOf(1, (0.75f * dp).toInt()), glassBorder)
            }
        }

        val tabViews = LinkedHashMap<Tab, TextView>()
        fun updateTabs(selected: Tab) {
            activeTab = selected
            setupSection.visibility = if (selected == Tab.SETUP) View.VISIBLE else View.GONE
            testSection.visibility = if (selected == Tab.TEST) View.VISIBLE else View.GONE
            statsSection.visibility = if (selected == Tab.STATS) View.VISIBLE else View.GONE
            if (selected != Tab.TEST) hideKeyboard()
            if (selected == Tab.STATS) refreshStats()

            for ((tab, tv) in tabViews) {
                val isSel = tab == selected
                tv.setTextColor(if (isSel) fg else muted)
                tv.typeface = if (isSel) fontSansMed else fontSans
                tv.background = if (isSel) {
                    GradientDrawable().apply {
                        setColor(pillSelectedBg)
                        cornerRadius = pxF(999f)
                        setStroke(maxOf(1, (0.5f * dp).toInt()), pillSelectedBorder)
                    }
                } else {
                    null
                }
            }
        }

        for (tab in Tab.entries) {
            val tv = TextView(this).apply {
                text = tab.label
                textSize = 12.5f
                typeface = fontSansMed
                gravity = Gravity.CENTER
                setPadding(px(16), px(9), px(16), px(9))
                attachPressPhysics(this)
                setOnClickListener {
                    updateTabs(tab)
                    scroll.smoothScrollTo(0, 0)
                }
            }
            tabViews[tab] = tv
            pillBar.addView(tv)
        }

        val pillParams = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.WRAP_CONTENT,
            FrameLayout.LayoutParams.WRAP_CONTENT,
            if (isCoverScreen) (Gravity.BOTTOM or Gravity.START) else (Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL)
        ).apply {
            if (isCoverScreen) {
                marginStart = px(12)
                marginEnd = px(150)
                bottomMargin = px(12)
            } else {
                bottomMargin = px(16)
            }
        }
        frameRoot.addView(pillBar, pillParams)

        ViewCompat.setOnApplyWindowInsetsListener(frameRoot) { _, insets ->
            val sys = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.ime())
            col.setPadding(px(18), sys.top + px(16), px(18), sys.bottom + px(92))
            val lp = pillBar.layoutParams as FrameLayout.LayoutParams
            lp.bottomMargin = sys.bottom + px(if (isCoverScreen) 10 else 14)
            pillBar.layoutParams = lp
            insets
        }

        updateTabs(Tab.SETUP)
        setContentView(frameRoot)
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
        if (::scratchpad.isInitialized) {
            scratchpad.clearFocus()
        }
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
            "Floating key preview: active (rendered above the key, over host apps)"
        } else {
            "Floating key preview: permission not granted — preview stays inside the keyboard window."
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
        val persInfo = if (totalPersonal > 0) " · Personal dict: $totalPersonal words" else ""
        val calInfo = " · Calib D0:${if (cal0.exists()) "✓" else "init"} D1:${if (cal1.exists()) "✓" else "init"}"
        modelStatusView.text = modelInfo + persInfo + calInfo

        val st = telemetry.getStats()
        statsView.text =
            "Touches: ${st.touchCount} · Commits: ${st.correctionCount} " +
                "(✓ ${st.acceptedCount} / ↩ ${st.revertedCount}) · Learned vocab: ${st.personalVocabCount}"

        val recent = telemetry.getRecentCorrections(10)
        val prefs = getSharedPreferences(MonolithImeService.PREFS_NAME, MODE_PRIVATE)
        val pStatus = prefs.getString(LocalPersonalizationScheduler.KEY_LAST_PERSONALIZATION_STATUS, "") ?: ""
        val optedIn = prefs.getBoolean(LocalPersonalizationScheduler.KEY_PERSONALIZATION_OPT_IN, false)
        syncStatusView.text = when {
            pStatus.isNotBlank() -> "Last cycle: $pStatus"
            optedIn -> "Armed · runs locally only when idle + charging (0 network bytes)"
            else -> "Disabled by default · no typing data ever leaves the phone"
        }
        recentView.text = if (recent.isEmpty()) {
            "Recent corrections: none yet."
        } else {
            buildString {
                appendLine("Recent observed commits:")
                for (r in recent) {
                    val mark = if (r.outcome.startsWith("reverted") || r.outcome == "tap_raw") "↩" else "✓"
                    appendLine("  $mark ${r.rawTyped} → ${r.finalWord} (${r.outcome})")
                }
            }.trimEnd()
        }
    }
}
