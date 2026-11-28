package md.th0rgal.monolithkeyboard.ui

import android.content.Intent
import android.content.res.Configuration
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.provider.Settings
import android.view.Gravity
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
import md.th0rgal.monolithkeyboard.ime.MonolithImeService
import md.th0rgal.monolithkeyboard.telemetry.TypingTelemetryDb
import java.io.File

/**
 * Companion Settings, Live Scratchpad & Private Telemetry Export screen.
 * Designed in Thomas's Obsidian/Alabaster monochrome aesthetic with strict Light/Dark parity.
 */
class MainActivity : AppCompatActivity() {

    private lateinit var telemetry: TypingTelemetryDb
    private lateinit var statsView: TextView
    private lateinit var modelStatusView: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        telemetry = TypingTelemetryDb(this)
        val prefs = getSharedPreferences(MonolithImeService.PREFS_NAME, MODE_PRIVATE)

        val isDark = (resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) ==
            Configuration.UI_MODE_NIGHT_YES
        val bg = if (isDark) 0xFF141414.toInt() else 0xFFF5F6F8.toInt()
        val cardBg = if (isDark) 0xFF1C1C1F.toInt() else 0xFFFFFFFF.toInt()
        val border = if (isDark) 0xFF2B2B30.toInt() else 0xFFDCE0E6.toInt()
        val fg = if (isDark) 0xFFF4F4F5.toInt() else 0xFF111318.toInt()
        val muted = if (isDark) 0xFF9A9AA4.toInt() else 0xFF6B7280.toInt()
        val accent = if (isDark) 0xFF199E70.toInt() else 0xFF10855B.toInt()
        val dp = resources.displayMetrics.density
        fun px(v: Int) = (v * dp).toInt()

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
                cornerRadius = 14f * dp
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
                setTextColor(if (primary) 0xFFFFFFFF.toInt() else fg)
                background = GradientDrawable().apply {
                    setColor(if (primary) accent else if (isDark) 0xFF28282D.toInt() else 0xFFEAECEF.toInt())
                    cornerRadius = 10f * dp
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
            text = "QWERTY bilingue FR / EN · Razr 60 Ultra · 100 % offline"
            textSize = 13f
            setTextColor(muted)
            setPadding(0, px(2), 0, px(16))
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
        })

        // Live test scratchpad
        col.addView(card().apply {
            addView(TextView(this@MainActivity).apply {
                text = "Zone de test (bilingue FR / EN + accents appui long)"
                textSize = 15f
                typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
                setTextColor(fg)
            })
            addView(EditText(this@MainActivity).apply {
                hint = "Tape ici : cest deja beaucoup plus agreable, let's test the keyboard..."
                setHintTextColor(muted)
                setTextColor(fg)
                minLines = 3
                gravity = Gravity.TOP
                setPadding(px(12), px(10), px(12), px(10))
                background = GradientDrawable().apply {
                    setColor(bg)
                    cornerRadius = 10f * dp
                    setStroke(px(1), border)
                }
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                ).apply { topMargin = px(10) }
            })
        })

        // Settings toggles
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
            addToggle("Haptique Taptic (PRIMITIVE_CLICK)", MonolithImeService.KEY_HAPTIC_ENABLED, true)

            addView(TextView(this@MainActivity).apply {
                text = "Intensité haptique"
                textSize = 13f
                setTextColor(muted)
                setPadding(0, px(8), 0, px(2))
            })
            addView(SeekBar(this@MainActivity).apply {
                max = 100
                progress = (prefs.getFloat(MonolithImeService.KEY_HAPTIC_STRENGTH, 0.45f) * 100).toInt()
                setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                    override fun onProgressChanged(sb: SeekBar?, p: Int, fromUser: Boolean) {
                        if (fromUser) {
                            prefs.edit().putFloat(MonolithImeService.KEY_HAPTIC_STRENGTH, p / 100f).apply()
                        }
                    }
                    override fun onStartTrackingTouch(sb: SeekBar?) = Unit
                    override fun onStopTrackingTouch(sb: SeekBar?) = Unit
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
                text = "Logger localement frappes & corrections (hors mdp/banques)"
                textSize = 13.5f
                setTextColor(fg)
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
            })
            telRow.addView(Switch(this@MainActivity).apply {
                isChecked = prefs.getBoolean(MonolithImeService.KEY_TELEMETRY_ENABLED, true)
                setOnCheckedChangeListener { _, checked ->
                    prefs.edit().putBoolean(MonolithImeService.KEY_TELEMETRY_ENABLED, checked).apply()
                }
            })
            addView(telRow)

            addView(makeButton("Exporter logs JSONL (calibration / fine-tune)") {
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
                telemetry.wipeAll()
                Toast.makeText(this@MainActivity, "Logs locaux effacés.", Toast.LENGTH_SHORT).show()
                refreshStats()
            })
        })

        setContentView(root)
        refreshStats()
    }

    override fun onResume() {
        super.onResume()
        refreshStats()
    }

    override fun onDestroy() {
        telemetry.close()
        super.onDestroy()
    }

    private fun refreshStats() {
        val gguf = File(filesDir, "monolith-bilingual-fr-en.gguf")
        val personal = File(filesDir, "personal_lexicon.tsv")
        val ggufInfo = if (gguf.exists()) {
            "Transformer GGUF : chargé (${gguf.length() / (1024 * 1024)} MiB)"
        } else {
            "Transformer GGUF : mode lexique rapide (ajoute monolith-bilingual-fr-en.gguf dans files/)"
        }
        val persInfo = if (personal.exists()) " · Dico perso : ${personal.readLines().size} mots" else ""
        modelStatusView.text = ggufInfo + persInfo

        val st = telemetry.getStats()
        statsView.text =
            "Touches loggées : ${st.touchCount} · Corrections : ${st.correctionCount} " +
                "(acceptées : ${st.acceptedCount}, annulées Backspace : ${st.revertedCount}) · " +
                "Vocab appris : ${st.personalVocabCount}"
    }
}
