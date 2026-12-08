package md.th0rgal.monolithkeyboard.ime

import android.app.UiModeManager
import android.content.ClipDescription
import android.content.ClipboardManager
import android.content.Context
import android.content.SharedPreferences
import android.content.res.Configuration
import android.graphics.Color
import android.graphics.drawable.Icon
import android.inputmethodservice.InputMethodService
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.text.InputType
import android.util.Log
import android.util.Size
import android.view.Gravity
import android.view.KeyEvent
import android.view.View
import android.view.ViewGroup
import android.view.WindowInsets
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InlineSuggestionsRequest
import android.view.inputmethod.InlineSuggestionsResponse
import android.view.inputmethod.InputConnection
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.inline.InlinePresentationSpec
import androidx.autofill.inline.UiVersions
import androidx.autofill.inline.common.ImageViewStyle
import androidx.autofill.inline.common.TextViewStyle
import androidx.autofill.inline.common.ViewStyle
import androidx.autofill.inline.v1.InlineSuggestionUi
import java.util.concurrent.atomic.AtomicInteger
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import md.th0rgal.monolithkeyboard.R
import md.th0rgal.monolithkeyboard.engine.NativeEngine
import md.th0rgal.monolithkeyboard.engine.TouchSample
import md.th0rgal.monolithkeyboard.telemetry.PrivacyGuard
import md.th0rgal.monolithkeyboard.telemetry.SparkSyncWorker
import md.th0rgal.monolithkeyboard.telemetry.TypingTelemetryDb

/**
 * Monolith Keyboard IME Service:
 * - Zero third-party telemetry, 100% offline bilingual FR/EN subtle autocorrect
 * - Instant Backspace undo on autocorrections (exact iOS feel) + private personal feedback logging
 * - Hardware-aware dual-display geometry for Motorola Razr 60 Ultra (Display #0 & Display #1)
 */
class MonolithImeService : InputMethodService(), QwertyKeyboardView.Listener {

    private lateinit var engine: NativeEngine
    private lateinit var haptics: HapticFeedback
    private lateinit var telemetry: TypingTelemetryDb
    private lateinit var prefs: SharedPreferences
    private var keyboardView: QwertyKeyboardView? = null
    private var inlineStripScroll: HorizontalScrollView? = null
    private var inlineStripContainer: LinearLayout? = null
    private var inlineSuggestionsActive: Boolean = false
    private var pendingInlineResponse: InlineSuggestionsResponse? = null
    private var inlineResponsePackage: String? = null
    private var inlineResponseTimestampMs: Long = 0L
    private val inlineResponseSeq = AtomicInteger(0)

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val mainHandler = Handler(Looper.getMainLooper())
    private val prefListener = SharedPreferences.OnSharedPreferenceChangeListener { _, key ->
        if (key == SparkSyncWorker.KEY_ARTIFACTS_REVISION) {
            scope.launch(Dispatchers.IO) {
                engine.hotReloadArtifacts(applicationContext)
                mainHandler.post { updateSpacebarBadge() }
            }
        } else {
            mainHandler.post { applyPreferences() }
        }
    }

    private var currentDisplayId: Int = 0
    private var currentInputMode: InputFieldPolicy.InputMode = InputFieldPolicy.InputMode.TEXT
    private var loggingAllowed: Boolean = false
    private var appCategory: String = "other"
    private var autocorrectEnabled: Boolean = true
    private var doubleSpacePeriodEnabled: Boolean = true

    // Composing word buffer & spatial touch samples
    private val composing = StringBuilder()
    private val composingTouches = ArrayList<TouchSample>(24)

    // Instant Backspace undo state (right after an autocorrection + space/punct)
    private data class UndoState(
        val rawWord: String,
        val correctedWord: String,
        val trailingDelim: String,
        val contextBefore: String,
        val isAccent: Boolean,
        val confidence: Float
    )
    private var pendingUndo: UndoState? = null
    private var lastSpaceMs: Long = 0L
    private var committedWordsSinceSave: Int = 0

    // iOS-style Smart Paste + Contextual Selection + Bulk-Delete Undo state
    private var clipboardManager: ClipboardManager? = null
    private var recentClipText: String? = null
    private var recentClipSensitive: Boolean = false
    private var recentClipMs: Long = 0L
    private var recentClipConsumed: Boolean = false
    private var hasActiveSelection: Boolean = false
    private var pendingBulkUndoText: String? = null

    private val clipChangedListener = ClipboardManager.OnPrimaryClipChangedListener {
        refreshClipboardCache(forceFresh = true)
    }

    override fun onCreate() {
        super.onCreate()
        prefs = getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
        haptics = HapticFeedback(this)
        telemetry = TypingTelemetryDb(this)
        engine = NativeEngine()
        prefs.registerOnSharedPreferenceChangeListener(prefListener)
        applyPreferences()

        clipboardManager = getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
        try {
            clipboardManager?.addPrimaryClipChangedListener(clipChangedListener)
        } catch (_: Throwable) {
        }
        refreshClipboardCache(forceFresh = false)

        scope.launch {
            engine.initializeAssets(applicationContext)
            mainHandler.post { updateSpacebarBadge() }
        }
        SparkSyncWorker.scheduleNightly(applicationContext)
    }

    override fun onDestroy() {
        prefs.unregisterOnSharedPreferenceChangeListener(prefListener)
        try {
            clipboardManager?.removePrimaryClipChangedListener(clipChangedListener)
        } catch (_: Throwable) {
        }
        saveCalibrationAsync()
        scope.cancel()
        engine.destroy()
        telemetry.close()
        super.onDestroy()
    }

    override fun onCreateInputView(): View {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            )
        }

        val dp = resources.displayMetrics.density
        val stripContainer = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding((10 * dp).toInt(), (4 * dp).toInt(), (10 * dp).toInt(), (4 * dp).toInt())
        }
        val stripScroll = HorizontalScrollView(this).apply {
            isHorizontalScrollBarEnabled = false
            visibility = View.GONE
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                (46 * dp).toInt()
            )
            addView(
                stripContainer,
                ViewGroup.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                    ViewGroup.LayoutParams.MATCH_PARENT
                )
            )
        }
        inlineStripScroll = stripScroll
        inlineStripContainer = stripContainer
        root.addView(stripScroll)

        val view = QwertyKeyboardView(this, haptics, this)
        val profile = DisplayProfile.forContext(this, currentDisplay())
        currentDisplayId = profile.displayId
        view.updateProfile(profile)
        view.setOnApplyWindowInsetsListener { v, insets ->
            val navBottom = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                insets.getInsets(WindowInsets.Type.navigationBars() or WindowInsets.Type.displayCutout()).bottom
            } else {
                0
            }
            val updated = DisplayProfile.forContext(this, currentDisplay())
            currentDisplayId = updated.displayId
            (v as QwertyKeyboardView).updateProfile(updated, navBottom)
            insets
        }
        keyboardView = view
        root.addView(
            view,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            )
        )
        pendingInlineResponse?.let { queued ->
            pendingInlineResponse = null
            renderInlineSuggestionsResponse(queued)
        }
        return root
    }

    private fun isSystemDarkMode(): Boolean {
        val uiModeMgr = getSystemService(Context.UI_MODE_SERVICE) as? UiModeManager
        return when (uiModeMgr?.nightMode) {
            UiModeManager.MODE_NIGHT_YES -> true
            UiModeManager.MODE_NIGHT_NO -> false
            else -> (resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) ==
                Configuration.UI_MODE_NIGHT_YES
        }
    }

    private fun clearInlineSuggestions(reason: String = "unspecified") {
        if (inlineSuggestionsActive || pendingInlineResponse != null || inlineResponsePackage != null) {
            Log.d(TAG_INLINE, "clearInlineSuggestions($reason)")
        }
        inlineResponseSeq.incrementAndGet()
        inlineSuggestionsActive = false
        pendingInlineResponse = null
        inlineResponsePackage = null
        inlineResponseTimestampMs = 0L
        inlineStripContainer?.removeAllViews()
        inlineStripScroll?.visibility = View.GONE
        refreshTopBarState()
    }

    private fun refreshClipboardCache(forceFresh: Boolean) {
        try {
            val cm = clipboardManager ?: return
            val clip = cm.primaryClip ?: return
            if (clip.itemCount <= 0) return
            val text = clip.getItemAt(0)?.coerceToText(this)?.toString()?.trim().orEmpty()
            if (text.isEmpty() || text.length > 4000) return
            val isSensitive = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                clip.description?.extras?.getBoolean(ClipDescription.EXTRA_IS_SENSITIVE, false) == true
            } else {
                false
            }
            val changed = (text != recentClipText) || forceFresh
            if (changed) {
                recentClipText = text
                recentClipSensitive = isSensitive
                recentClipMs = System.currentTimeMillis()
                recentClipConsumed = false
            }
            mainHandler.post { refreshTopBarState() }
        } catch (_: Throwable) {
        }
    }

    private fun activeSmartPasteLabel(): String? {
        if (recentClipConsumed || composing.isNotEmpty() || hasActiveSelection) return null
        val text = recentClipText ?: return null
        if (System.currentTimeMillis() - recentClipMs > 120_000L) return null
        if (recentClipSensitive) return "Paste ••••••"
        val singleLine = text.replace(Regex("\\s+"), " ").trim()
        val preview = if (singleLine.length > 22) singleLine.take(21) + "…" else singleLine
        return "Paste \"$preview\""
    }

    private fun activeUndoEditLabel(): String? {
        val bulk = pendingBulkUndoText?.trim().orEmpty()
        if (bulk.isEmpty() || hasActiveSelection) return null
        val preview = if (bulk.length > 18) bulk.take(17) + "…" else bulk
        return "Undo \"$preview\""
    }

    private fun shouldShowTopBar(): Boolean {
        if (inlineSuggestionsActive) return false
        if (hasActiveSelection) return true
        if (activeUndoEditLabel() != null) return true
        if (activeSmartPasteLabel() != null) return true
        return (currentInputMode == InputFieldPolicy.InputMode.TEXT) && autocorrectEnabled
    }

    private fun refreshTopBarState() {
        val kv = keyboardView ?: return
        kv.setHasActiveSelection(hasActiveSelection)
        kv.setUndoEditLabel(activeUndoEditLabel())
        kv.setSmartPasteLabel(activeSmartPasteLabel())
        kv.setInputMode(currentInputMode, showBar = shouldShowTopBar())
    }

    private fun hasFreshInlineResponse(): Boolean {
        val ts = inlineResponseTimestampMs
        return ts > 0L && (System.currentTimeMillis() - ts) < INLINE_REBIND_GRACE_MS
    }

    override fun onCreateInlineSuggestionsRequest(uiExtras: Bundle): InlineSuggestionsRequest? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return null
        val dp = resources.displayMetrics.density
        val isDark = isSystemDarkMode()
        val titleFg = if (isDark) 0xFFF5F1EE.toInt() else 0xFF1E1B18.toInt()
        val subFg = if (isDark) 0xFFA69E98.toInt() else 0xFF6B635C.toInt()
        val chipBgIcon = Icon.createWithResource(
            this,
            if (isDark) R.drawable.inline_chip_bg_dark else R.drawable.inline_chip_bg_light
        )

        val stylesBuilder = UiVersions.newStylesBuilder()
        val style = InlineSuggestionUi.newStyleBuilder()
            .setSingleIconChipStyle(
                ViewStyle.Builder()
                    .setBackground(chipBgIcon)
                    .setPadding((10 * dp).toInt(), (4 * dp).toInt(), (10 * dp).toInt(), (4 * dp).toInt())
                    .build()
            )
            .setChipStyle(
                ViewStyle.Builder()
                    .setBackground(chipBgIcon)
                    .setPadding((12 * dp).toInt(), (4 * dp).toInt(), (12 * dp).toInt(), (4 * dp).toInt())
                    .build()
            )
            .setTitleStyle(
                TextViewStyle.Builder()
                    .setTextColor(titleFg)
                    .setTextSize(13f)
                    .build()
            )
            .setSubtitleStyle(
                TextViewStyle.Builder()
                    .setTextColor(subFg)
                    .setTextSize(11f)
                    .build()
            )
            .setStartIconStyle(
                ImageViewStyle.Builder()
                    .setLayoutMargin(0, 0, (6 * dp).toInt(), 0)
                    .build()
            )
            .build()
        stylesBuilder.addStyle(style)

        val minH = (32 * dp).toInt()
        val maxH = (44 * dp).toInt()
        val maxW = resources.displayMetrics.widthPixels.coerceAtLeast((320 * dp).toInt())
        val spec = InlinePresentationSpec.Builder(
            Size((32 * dp).toInt(), minH),
            Size(maxW, maxH)
        )
            .setStyle(stylesBuilder.build())
            .build()

        val specs = List(MAX_INLINE_SUGGESTIONS) { spec }
        Log.d(
            TAG_INLINE,
            "onCreateInlineSuggestionsRequest: specs=${specs.size} dark=$isDark minH=$minH maxH=$maxH pkg=${currentInputEditorInfo?.packageName}"
        )
        return InlineSuggestionsRequest.Builder(specs)
            .setMaxSuggestionCount(MAX_INLINE_SUGGESTIONS)
            .setSupportedLocales(resources.configuration.locales)
            .build()
    }

    override fun onInlineSuggestionsResponse(response: InlineSuggestionsResponse): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return false
        val count = response.inlineSuggestions.size
        val pkg = currentInputEditorInfo?.packageName
        Log.d(
            TAG_INLINE,
            "onInlineSuggestionsResponse: count=$count pkg=$pkg hasViews=${inlineStripContainer != null}"
        )
        if (count == 0) {
            val seq = inlineResponseSeq.incrementAndGet()
            val clearAction = {
                if (inlineResponseSeq.get() == seq) {
                    clearInlineSuggestions("empty_response")
                }
            }
            if (Looper.myLooper() == Looper.getMainLooper()) {
                clearAction()
            } else {
                mainHandler.post(clearAction)
            }
            return true
        }
        inlineResponsePackage = pkg
        inlineResponseTimestampMs = System.currentTimeMillis()
        if (inlineStripContainer == null || inlineStripScroll == null) {
            pendingInlineResponse = response
            return true
        }
        return renderInlineSuggestionsResponse(response)
    }

    private fun renderInlineSuggestionsResponse(response: InlineSuggestionsResponse): Boolean {
        val suggestions = response.inlineSuggestions
        val container = inlineStripContainer ?: return false
        val scroll = inlineStripScroll ?: return false

        pendingInlineResponse = null
        val seq = inlineResponseSeq.incrementAndGet()
        if (suggestions.isEmpty()) {
            if (Looper.myLooper() == Looper.getMainLooper()) {
                clearInlineSuggestions("empty_render")
            } else {
                mainHandler.post {
                    if (inlineResponseSeq.get() == seq) clearInlineSuggestions("empty_render")
                }
            }
            return true
        }

        val dp = resources.displayMetrics.density
        val isDark = isSystemDarkMode()
        val stripBg = if (isDark) 0xFF1C1A18.toInt() else 0xFFF3EFEA.toInt()
        val chipH = (38 * dp).toInt()

        val renderAction = {
            if (inlineResponseSeq.get() == seq) {
                container.removeAllViews()
                scroll.setBackgroundColor(stripBg)
                var added = 0
                for (suggestion in suggestions) {
                    try {
                        suggestion.inflate(
                            this,
                            Size(ViewGroup.LayoutParams.WRAP_CONTENT, chipH),
                            mainExecutor
                        ) { inlineView ->
                            if (inlineView == null) {
                                Log.w(TAG_INLINE, "inflate returned null (seq=$seq)")
                                return@inflate
                            }
                            if (inlineResponseSeq.get() != seq) {
                                Log.d(TAG_INLINE, "inflate ignored stale seq=$seq cur=${inlineResponseSeq.get()}")
                                return@inflate
                            }
                            inlineView.isZOrderedOnTop = true
                            val lp = LinearLayout.LayoutParams(
                                ViewGroup.LayoutParams.WRAP_CONTENT,
                                chipH
                            ).apply {
                                marginEnd = (8 * dp).toInt()
                            }
                            container.addView(inlineView, lp)
                            if (added == 0) {
                                inlineSuggestionsActive = true
                                scroll.visibility = View.VISIBLE
                                // Hide duplicate text suggestion bar while Bitwarden/Passkey chips occupy top strip
                                refreshTopBarState()
                            }
                            added++
                            Log.d(TAG_INLINE, "inflated chip #$added (pinned=${suggestion.info.isPinned})")
                        }
                    } catch (e: Exception) {
                        Log.w(TAG_INLINE, "suggestion.inflate failed", e)
                    }
                }
            }
        }
        if (Looper.myLooper() == Looper.getMainLooper()) {
            renderAction()
        } else {
            mainHandler.post(renderAction)
        }
        return true
    }

    override fun onStartInput(attribute: EditorInfo?, restarting: Boolean) {
        super.onStartInput(attribute, restarting)
        val nextPkg = attribute?.packageName
        if (inlineResponsePackage == null && (inlineSuggestionsActive || pendingInlineResponse != null)) {
            inlineResponsePackage = nextPkg
        }
        // Only clear inline suggestions when switching to a genuinely different app outside the
        // fresh-response grace window. Within the same app (e.g. Jetpack Compose virtual EditTexts
        // in Santander calling restartInput with updated inputType/imeOptions), Android Autofill
        // explicitly sends an empty InlineSuggestionsResponse when focus leaves the field.
        val switchedPackage = nextPkg != null && inlineResponsePackage != null && nextPkg != inlineResponsePackage
        val shouldClearInline = switchedPackage && !hasFreshInlineResponse()
        configureForEditorInfo(attribute, clearInline = shouldClearInline)
    }

    override fun onStartInputView(info: EditorInfo?, restarting: Boolean) {
        super.onStartInputView(info, restarting)
        // Never wipe Bitwarden/Passkey inline suggestions when the input view opens or rebinds
        configureForEditorInfo(info, clearInline = false)
        pendingInlineResponse?.let { queued ->
            if (inlineStripContainer != null && inlineStripScroll != null) {
                pendingInlineResponse = null
                renderInlineSuggestionsResponse(queued)
            }
        }
    }

    override fun onUpdateSelection(
        oldSelStart: Int, oldSelEnd: Int,
        newSelStart: Int, newSelEnd: Int,
        candidatesStart: Int, candidatesEnd: Int
    ) {
        super.onUpdateSelection(oldSelStart, oldSelEnd, newSelStart, newSelEnd, candidatesStart, candidatesEnd)
        val nowSelected = (newSelStart >= 0 && newSelEnd >= 0 && newSelStart != newSelEnd)
        if (nowSelected != hasActiveSelection) {
            hasActiveSelection = nowSelected
            refreshTopBarState()
        }
        if (composing.isNotEmpty() && (newSelStart != candidatesEnd || newSelEnd != candidatesEnd)) {
            currentInputConnection?.finishComposingText()
            clearComposingState()
        }
        if (composing.isEmpty()) {
            updateAutoCapitalization()
        }
    }

    private fun configureForEditorInfo(attribute: EditorInfo?, clearInline: Boolean = false) {
        currentInputMode = InputFieldPolicy.resolveInputMode(attribute)
        applyPreferences()
        clearComposingState()
        pendingUndo = null
        pendingBulkUndoText = null
        hasActiveSelection = attribute != null &&
            attribute.initialSelStart >= 0 &&
            attribute.initialSelEnd >= 0 &&
            attribute.initialSelStart != attribute.initialSelEnd

        loggingAllowed = PrivacyGuard.isSafeToLog(attribute) && prefs.getBoolean(KEY_TELEMETRY_ENABLED, true)
        appCategory = PrivacyGuard.categorizePackage(attribute?.packageName)
        autocorrectEnabled = InputFieldPolicy.supportsAutocorrect(currentInputMode, attribute) &&
            prefs.getBoolean(KEY_AUTOCORRECT_ENABLED, true)

        val profile = DisplayProfile.forContext(this, currentDisplay())
        currentDisplayId = profile.displayId
        if (clearInline) {
            clearInlineSuggestions("package_switch")
        }
        refreshClipboardCache(forceFresh = false)
        val showBar = shouldShowTopBar()
        keyboardView?.let { kv ->
            kv.updateProfile(profile)
            kv.setHasActiveSelection(hasActiveSelection)
            kv.setUndoEditLabel(activeUndoEditLabel())
            kv.setSmartPasteLabel(activeSmartPasteLabel())
            kv.setInputMode(currentInputMode, showBar = showBar)
            kv.setEnterLabel(enterLabelFor(attribute))
            updateSpacebarBadge()
            updateAutoCapitalization(attribute, resetCapsLock = true)
            if (showBar && currentInputMode == InputFieldPolicy.InputMode.TEXT && autocorrectEnabled) {
                val ctx = getContextBeforeCursor()
                val next = engine.predictNextWords(ctx, 3)
                kv.setSuggestions(next, highlightCenter = false)
            } else {
                kv.setSuggestions(emptyList(), highlightCenter = false)
            }
        }
    }

    override fun onFinishInput() {
        super.onFinishInput()
        hasActiveSelection = false
        pendingBulkUndoText = null
        clearComposingState()
        // Android calls onFinishInput() right before onStartInput(restarting=false) during
        // Jetpack Compose / WebView input rebinds; preserve fresh or pending inline autofill
        // responses across that transition and clear when the IME window actually hides.
        if (!hasFreshInlineResponse() && pendingInlineResponse == null) {
            clearInlineSuggestions("finish_input")
        }
        pendingUndo = null
        if (committedWordsSinceSave >= 15) {
            committedWordsSinceSave = 0
            saveCalibrationAsync()
        }
    }

    override fun onWindowHidden() {
        super.onWindowHidden()
        if (!hasFreshInlineResponse()) {
            clearInlineSuggestions("window_hidden")
        }
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        val profile = DisplayProfile.forContext(this, currentDisplay())
        currentDisplayId = profile.displayId
        keyboardView?.updateProfile(profile)
    }

    private fun applyPreferences() {
        haptics.enabled = prefs.getBoolean(KEY_HAPTIC_ENABLED, true)
        haptics.strength = prefs.getFloat(KEY_HAPTIC_STRENGTH, 0.45f)
        telemetry.enabled = prefs.getBoolean(KEY_TELEMETRY_ENABLED, true)
        doubleSpacePeriodEnabled = prefs.getBoolean(KEY_DOUBLE_SPACE_PERIOD, true)
        autocorrectEnabled = InputFieldPolicy.supportsAutocorrect(currentInputMode, currentInputEditorInfo) &&
            prefs.getBoolean(KEY_AUTOCORRECT_ENABLED, true)
        engine.setSubtletyPreset(prefs.getInt(KEY_SUBTLETY_PRESET, 1))
        keyboardView?.setShowKeyPreview(prefs.getBoolean(KEY_KEY_PREVIEW, true))
        updateSpacebarBadge()
    }

    private fun updateSpacebarBadge() {
        keyboardView?.setStatusBadge("FR · EN")
    }

    private fun currentDisplay() = try {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) display else null
    } catch (_: Exception) {
        null
    }

    private fun isMultiLineField(info: EditorInfo?): Boolean {
        val inputType = info?.inputType ?: 0
        val cls = inputType and InputType.TYPE_MASK_CLASS
        return cls == InputType.TYPE_CLASS_TEXT &&
            (inputType and InputType.TYPE_TEXT_FLAG_MULTI_LINE) != 0
    }

    private fun enterLabelFor(info: EditorInfo?): String {
        val imeOptions = info?.imeOptions ?: 0
        if ((imeOptions and EditorInfo.IME_FLAG_NO_ENTER_ACTION) != 0) {
            return "return"
        }
        val action = imeOptions and EditorInfo.IME_MASK_ACTION
        return when (action) {
            EditorInfo.IME_ACTION_SEARCH -> "search"
            EditorInfo.IME_ACTION_SEND -> "send"
            EditorInfo.IME_ACTION_GO -> "go"
            EditorInfo.IME_ACTION_NEXT -> "next"
            EditorInfo.IME_ACTION_DONE -> "done"
            else -> "return"
        }
    }

    private fun getContextBeforeCursor(): String {
        val ic = currentInputConnection ?: return ""
        return ic.getTextBeforeCursor(160, 0)?.toString().orEmpty()
    }

    private fun updateAutoCapitalization(
        info: EditorInfo? = currentInputEditorInfo,
        resetCapsLock: Boolean = false
    ) {
        val kv = keyboardView ?: return
        if (!resetCapsLock && kv.getShiftState() == QwertyKeyboardView.ShiftState.CAPS_LOCK) return

        val mode = InputFieldPolicy.resolveInputMode(info)
        val autoCapPref = prefs.getBoolean(KEY_AUTO_CAP, true)
        if (!autoCapPref || !InputFieldPolicy.supportsAutoCap(mode, info)) {
            kv.setShiftState(QwertyKeyboardView.ShiftState.OFF)
            return
        }

        val ic = currentInputConnection
        val capsFlags = InputFieldPolicy.effectiveCapsFlags(mode, info)
        val cursorCaps = if (ic != null && capsFlags != 0) ic.getCursorCapsMode(capsFlags) else 0
        val before = ic?.getTextBeforeCursor(6, 0)?.toString().orEmpty()
        val nextState = InputFieldPolicy.resolveShiftState(
            mode = mode,
            inputType = info?.inputType ?: 0,
            autoCapEnabled = autoCapPref,
            textBeforeCursor = before,
            cursorCapsModeFromIc = cursorCaps
        )
        kv.setShiftState(nextState)
    }

    private fun clearComposingState() {
        composing.setLength(0)
        composingTouches.clear()
    }

    private fun flushPendingUndoAsAccepted() {
        val u = pendingUndo ?: return
        pendingUndo = null
        if (loggingAllowed) {
            telemetry.logCorrection(
                displayId = currentDisplayId,
                appCategory = appCategory,
                contextPrev = u.contextBefore,
                rawTyped = u.rawWord,
                proposed = u.correctedWord,
                finalWord = u.correctedWord,
                outcome = "accepted",
                isAccent = u.isAccent,
                confidence = u.confidence
            )
        }
    }

    override fun onLetterTap(char: Char, normX: Float, normY: Float, dtMs: Int) {
        val ic = currentInputConnection ?: return
        flushPendingUndoAsAccepted()
        if (pendingBulkUndoText != null || !recentClipConsumed) {
            pendingBulkUndoText = null
            recentClipConsumed = true
            refreshTopBarState()
        }
        lastSpaceMs = 0L

        composing.append(char)
        composingTouches.add(TouchSample(normX, normY, char.lowercaseChar(), dtMs))
        ic.setComposingText(composing.toString(), 1)
        updateLiveSuggestions()
    }

    override fun onDirectText(text: String) {
        val ic = currentInputConnection ?: return
        flushPendingUndoAsAccepted()
        if (pendingBulkUndoText != null || !recentClipConsumed) {
            pendingBulkUndoText = null
            recentClipConsumed = true
            refreshTopBarState()
        }
        lastSpaceMs = 0L

        val isWordChar = text.length == 1 && (text[0].isLetter() || text[0] == '\'')
        if (isWordChar) {
            composing.append(text)
            ic.setComposingText(composing.toString(), 1)
            updateLiveSuggestions()
            return
        }

        // Punctuation boundary: commit current word with subtle autocorrect, then append punctuation
        if (composing.isNotEmpty()) {
            commitComposingWord(ic, trailingDelim = text)
        } else {
            // Smart iOS punctuation spacing: pull back auto-trailing space before , . ! ? ; : )
            val isPullbackPunct = text.length == 1 && text[0] in ",.!?;:)"
            if (isPullbackPunct && lastSpaceMs > 0L) {
                val before = ic.getTextBeforeCursor(2, 0)?.toString().orEmpty()
                if (before.length == 2 && before[1] == ' ' && before[0].isLetterOrDigit()) {
                    ic.deleteSurroundingText(1, 0)
                    ic.commitText("$text ", 1)
                    updateAutoCapitalization()
                    return
                }
            }
            ic.commitText(text, 1)
        }
        updateAutoCapitalization()
    }

    override fun onSpace() {
        val ic = currentInputConnection ?: return
        val now = System.currentTimeMillis()

        if (composing.isNotEmpty()) {
            commitComposingWord(ic, trailingDelim = " ")
            lastSpaceMs = now
            updateAutoCapitalization()
            return
        }

        // Optional iOS double-space period
        if (doubleSpacePeriodEnabled && lastSpaceMs > 0L && (now - lastSpaceMs) < 360L) {
            val before = ic.getTextBeforeCursor(3, 0)?.toString().orEmpty()
            if (before.length >= 2 && before.endsWith(" ") && before[before.length - 2].isLetterOrDigit()) {
                ic.deleteSurroundingText(1, 0)
                ic.commitText(". ", 1)
                lastSpaceMs = 0L
                updateAutoCapitalization()
                return
            }
        }

        flushPendingUndoAsAccepted()
        ic.commitText(" ", 1)
        lastSpaceMs = now
        updateAutoCapitalization()
        if (autocorrectEnabled) {
            val preds = engine.predictNextWords(getContextBeforeCursor(), 3)
            keyboardView?.setSuggestions(preds, highlightCenter = false)
        }
    }

    private fun commitComposingWord(ic: InputConnection, trailingDelim: String) {
        val raw = composing.toString()
        val touches = ArrayList(composingTouches)
        clearComposingState()

        val fullBefore = getContextBeforeCursor()
        val contextBefore = if (fullBefore.endsWith(raw)) {
            fullBefore.dropLast(raw.length)
        } else {
            fullBefore
        }

        // If the composing text is glued directly to a preceding letter/digit (e.g. mid-word
        // edit or after backspacing into a word like "j'espè" + "re" or "To" + "ut"), never
        // autocorrect the suffix as a standalone word.
        val isMidWordFragment = contextBefore.lastOrNull()?.isLetterOrDigit() == true
        if (!autocorrectEnabled || isMidWordFragment) {
            ic.commitText(raw + trailingDelim, 1)
            pendingUndo = null
            return
        }

        val dec = engine.decideOnCommit(currentDisplayId, raw, touches, contextBefore)

        if (dec.wasAutocorrected && dec.commitText != raw) {
            // Atomically replace composing text (even if the editor stripped the composing span)
            replaceTextBeforeCursorAtomic(ic, raw, dec.commitText + trailingDelim)

            pendingUndo = UndoState(
                rawWord = raw,
                correctedWord = dec.commitText,
                trailingDelim = trailingDelim,
                contextBefore = contextBefore,
                isAccent = dec.isAccentOnly,
                confidence = dec.confidence
            )
            // Show raw word in left slot so tapping it also reverts cleanly
            val bar = ArrayList<String>(3)
            bar.add("\"$raw\"")
            dec.suggestions.filter { it != raw }.take(2).forEach { bar.add(it) }
            keyboardView?.setSuggestions(bar, highlightCenter = false)
        } else {
            ic.commitText(raw + trailingDelim, 1)
            pendingUndo = null

            // Online personal spatial calibration + private log
            if (touches.size == raw.length) {
                engine.recordAccepted(currentDisplayId, raw, touches)
                committedWordsSinceSave++
                if (loggingAllowed) {
                    logTouches(raw, touches)
                }
            }
            if (loggingAllowed && raw.length >= 3) {
                telemetry.logCorrection(
                    displayId = currentDisplayId,
                    appCategory = appCategory,
                    contextPrev = contextBefore,
                    rawTyped = raw,
                    proposed = dec.suggestions.firstOrNull() ?: raw,
                    finalWord = raw,
                    outcome = "kept_raw",
                    isAccent = false,
                    confidence = dec.confidence
                )
            }
            val next = engine.predictNextWords(contextBefore + raw + trailingDelim, 3)
            keyboardView?.setSuggestions(next, highlightCenter = false)
        }
    }

    override fun onBackspace() {
        val ic = currentInputConnection ?: return
        lastSpaceMs = 0L

        // 1. Instant iOS-style undo if Backspace is pressed right after an autocorrection!
        val undo = pendingUndo
        if (undo != null && composing.isEmpty()) {
            val expectedSuffix = undo.correctedWord + undo.trailingDelim
            val tail = ic.getTextBeforeCursor(expectedSuffix.length, 0)?.toString().orEmpty()
            if (tail == expectedSuffix) {
                ic.deleteSurroundingText(expectedSuffix.length, 0)
                ic.commitText(undo.rawWord + undo.trailingDelim, 1)
                pendingUndo = null
                engine.recordReverted(undo.rawWord, undo.correctedWord)
                if (loggingAllowed) {
                    telemetry.logCorrection(
                        displayId = currentDisplayId,
                        appCategory = appCategory,
                        contextPrev = undo.contextBefore,
                        rawTyped = undo.rawWord,
                        proposed = undo.correctedWord,
                        finalWord = undo.rawWord,
                        outcome = "reverted_backspace",
                        isAccent = undo.isAccent,
                        confidence = undo.confidence
                    )
                    telemetry.recordPersonalVocab(undo.rawWord, "reverted_protect")
                }
                keyboardView?.setSuggestions(listOf(undo.rawWord, undo.correctedWord), highlightCenter = false)
                return
            }
            pendingUndo = null
        }

        // 2. Delete inside current composing word
        if (composing.isNotEmpty()) {
            composing.deleteCharAt(composing.length - 1)
            if (composingTouches.isNotEmpty()) {
                composingTouches.removeAt(composingTouches.lastIndex)
            }
            if (composing.isEmpty()) {
                ic.commitText("", 1)
                keyboardView?.setSuggestions(emptyList(), highlightCenter = false)
            } else {
                ic.setComposingText(composing.toString(), 1)
                updateLiveSuggestions()
            }
            updateAutoCapitalization()
            return
        }

        // 3. Normal delete before cursor (respects selection if any)
        val selected = ic.getSelectedText(0)
        if (!selected.isNullOrEmpty()) {
            ic.commitText("", 1)
        } else {
            ic.deleteSurroundingText(1, 0)
        }
        updateAutoCapitalization()
    }

    override fun onDeleteWord() {
        val ic = currentInputConnection ?: return
        pendingUndo = null
        if (composing.isNotEmpty()) {
            val removed = composing.toString()
            clearComposingState()
            ic.commitText("", 1)
            pendingBulkUndoText = removed + (pendingBulkUndoText ?: "")
            keyboardView?.setSuggestions(emptyList(), highlightCenter = false)
            refreshTopBarState()
            return
        }
        val before = ic.getTextBeforeCursor(48, 0)?.toString().orEmpty()
        if (before.isEmpty()) return
        var i = before.length - 1
        while (i >= 0 && before[i].isWhitespace()) i--
        while (i >= 0 && !before[i].isWhitespace()) i--
        val delCount = before.length - (i + 1)
        if (delCount > 0) {
            val removed = before.substring(before.length - delCount)
            ic.deleteSurroundingText(delCount, 0)
            pendingBulkUndoText = removed + (pendingBulkUndoText ?: "")
            refreshTopBarState()
        }
        updateAutoCapitalization()
    }

    override fun onEnter() {
        val ic = currentInputConnection ?: return
        flushPendingUndoAsAccepted()
        if (composing.isNotEmpty()) {
            commitComposingWord(ic, trailingDelim = "")
        }
        val info = currentInputEditorInfo
        val imeOptions = info?.imeOptions ?: 0
        val action = imeOptions and EditorInfo.IME_MASK_ACTION
        val noEnterAction = (imeOptions and EditorInfo.IME_FLAG_NO_ENTER_ACTION) != 0
        if (!noEnterAction && action != EditorInfo.IME_ACTION_NONE && action != EditorInfo.IME_ACTION_UNSPECIFIED) {
            ic.performEditorAction(action)
        } else if (isMultiLineField(info) || noEnterAction) {
            // Direct newline commit avoids messaging apps (e.g. WhatsApp) intercepting KEYCODE_ENTER as Send.
            ic.commitText("\n", 1)
        } else {
            sendDownUpKeyEvents(KeyEvent.KEYCODE_ENTER)
        }
        updateAutoCapitalization()
    }

    override fun onMoveCursor(dx: Int, dy: Int, selecting: Boolean) {
        val ic = currentInputConnection ?: return
        if (composing.isNotEmpty()) {
            ic.finishComposingText()
            clearComposingState()
        }
        pendingUndo = null
        pendingBulkUndoText = null

        fun sendNavKey(keyCode: Int, count: Int) {
            val steps = kotlin.math.abs(count).coerceAtMost(8)
            if (steps == 0) return
            if (!selecting) {
                repeat(steps) { sendDownUpKeyEvents(keyCode) }
            } else {
                val now = android.os.SystemClock.uptimeMillis()
                repeat(steps) {
                    ic.sendKeyEvent(
                        KeyEvent(
                            now, now, KeyEvent.ACTION_DOWN, keyCode, 0,
                            KeyEvent.META_SHIFT_ON or KeyEvent.META_SHIFT_LEFT_ON
                        )
                    )
                    ic.sendKeyEvent(
                        KeyEvent(
                            now, now, KeyEvent.ACTION_UP, keyCode, 0,
                            KeyEvent.META_SHIFT_ON or KeyEvent.META_SHIFT_LEFT_ON
                        )
                    )
                }
            }
        }

        if (dx != 0) {
            sendNavKey(if (dx < 0) KeyEvent.KEYCODE_DPAD_LEFT else KeyEvent.KEYCODE_DPAD_RIGHT, dx)
        }
        if (dy != 0) {
            sendNavKey(if (dy < 0) KeyEvent.KEYCODE_DPAD_UP else KeyEvent.KEYCODE_DPAD_DOWN, dy)
        }
    }

    override fun onEditAction(action: QwertyKeyboardView.EditAction) {
        val ic = currentInputConnection ?: return
        when (action) {
            QwertyKeyboardView.EditAction.CUT -> {
                val selected = ic.getSelectedText(0)?.toString()
                if (ic.performContextMenuAction(android.R.id.cut)) {
                    if (!selected.isNullOrEmpty()) pendingBulkUndoText = selected
                    hasActiveSelection = false
                    refreshTopBarState()
                }
            }
            QwertyKeyboardView.EditAction.COPY -> {
                ic.performContextMenuAction(android.R.id.copy)
                hasActiveSelection = false
                refreshClipboardCache(forceFresh = true)
            }
            QwertyKeyboardView.EditAction.PASTE -> {
                if (!ic.performContextMenuAction(android.R.id.paste)) {
                    recentClipText?.let { ic.commitText(it, 1) }
                }
                recentClipConsumed = true
                hasActiveSelection = false
                pendingBulkUndoText = null
                refreshTopBarState()
            }
            QwertyKeyboardView.EditAction.SELECT_ALL -> {
                if (composing.isNotEmpty()) {
                    ic.finishComposingText()
                    clearComposingState()
                }
                ic.performContextMenuAction(android.R.id.selectAll)
                hasActiveSelection = true
                refreshTopBarState()
            }
            QwertyKeyboardView.EditAction.UNDO_EDIT -> {
                val restore = pendingBulkUndoText ?: return
                pendingBulkUndoText = null
                ic.commitText(restore, 1)
                refreshTopBarState()
                updateAutoCapitalization()
            }
        }
    }

    override fun onSmartPasteTap() {
        val ic = currentInputConnection ?: return
        val clip = recentClipText ?: return
        if (composing.isNotEmpty()) {
            ic.finishComposingText()
            clearComposingState()
        }
        if (!ic.performContextMenuAction(android.R.id.paste)) {
            ic.commitText(clip, 1)
        }
        recentClipConsumed = true
        pendingBulkUndoText = null
        refreshTopBarState()
        updateAutoCapitalization()
    }

    override fun onSuggestionTap(index: Int, text: String) {
        val ic = currentInputConnection ?: return
        val clean = text.removePrefix("\"").removeSuffix("\"")

        // 1. Tap any chip in the post-autocorrect bar (either quoted raw word to revert,
        //    or an alternative suggestion to replace the autocorrected word)
        val undo = pendingUndo
        if (undo != null && composing.isEmpty()) {
            val expectedSuffix = undo.correctedWord + undo.trailingDelim
            val tail = ic.getTextBeforeCursor(expectedSuffix.length, 0)?.toString().orEmpty()
            if (tail == expectedSuffix) {
                ic.beginBatchEdit()
                try {
                    ic.deleteSurroundingText(expectedSuffix.length, 0)
                    ic.commitText(clean + undo.trailingDelim, 1)
                } finally {
                    ic.endBatchEdit()
                }
                pendingUndo = null
                if (clean == undo.rawWord) {
                    engine.recordReverted(undo.rawWord, undo.correctedWord)
                }
                if (loggingAllowed) {
                    telemetry.logCorrection(
                        displayId = currentDisplayId,
                        appCategory = appCategory,
                        contextPrev = undo.contextBefore,
                        rawTyped = undo.rawWord,
                        proposed = undo.correctedWord,
                        finalWord = clean,
                        outcome = if (clean == undo.rawWord) "tap_raw" else "tap_alt",
                        isAccent = undo.isAccent,
                        confidence = undo.confidence
                    )
                    if (clean == undo.rawWord) {
                        telemetry.recordPersonalVocab(undo.rawWord, "reverted_protect")
                    }
                }
                updateAutoCapitalization()
                val next = engine.predictNextWords(getContextBeforeCursor(), 3)
                keyboardView?.setSuggestions(next, highlightCenter = false)
                return
            }
            pendingUndo = null
        }

        // 2. Active composing word: atomically replace even if editor dropped composing span
        if (composing.isNotEmpty()) {
            val raw = composing.toString()
            val ctx = getContextBeforeCursor().removeSuffix(raw)
            clearComposingState()
            replaceTextBeforeCursorAtomic(ic, raw, "$clean ")
            if (loggingAllowed) {
                telemetry.logCorrection(
                    displayId = currentDisplayId,
                    appCategory = appCategory,
                    contextPrev = ctx,
                    rawTyped = raw,
                    proposed = clean,
                    finalWord = clean,
                    outcome = "tap_suggestion",
                    isAccent = false,
                    confidence = 1f
                )
            }
        } else {
            // 3. Composing was cleared by onUpdateSelection while cursor is still attached to
            //    the misspelled word (no trailing whitespace): replace that word instead of appending!
            val before = ic.getTextBeforeCursor(40, 0)?.toString().orEmpty()
            val trailingLen = trailingWordLength(before)
            if (trailingLen > 0) {
                val trailingWord = before.substring(before.length - trailingLen)
                replaceTextBeforeCursorAtomic(ic, trailingWord, "$clean ")
            } else {
                ic.commitText("$clean ", 1)
            }
        }
        updateAutoCapitalization()
        val next = engine.predictNextWords(getContextBeforeCursor(), 3)
        keyboardView?.setSuggestions(next, highlightCenter = false)
    }

    private fun replaceTextBeforeCursorAtomic(
        ic: android.view.inputmethod.InputConnection,
        expectedBefore: String,
        replacement: String,
    ) {
        ic.beginBatchEdit()
        try {
            ic.finishComposingText()
            if (expectedBefore.isNotEmpty()) {
                val tail = ic.getTextBeforeCursor(expectedBefore.length, 0)?.toString().orEmpty()
                if (tail == expectedBefore) {
                    ic.deleteSurroundingText(expectedBefore.length, 0)
                } else {
                    val window = ic.getTextBeforeCursor(expectedBefore.length + 8, 0)?.toString().orEmpty()
                    val trailingLen = trailingWordLength(window)
                    if (trailingLen > 0) {
                        val trailing = window.substring(window.length - trailingLen)
                        if (trailing.equals(expectedBefore, ignoreCase = true) ||
                            expectedBefore.startsWith(trailing, ignoreCase = true)
                        ) {
                            ic.deleteSurroundingText(trailingLen, 0)
                        }
                    }
                }
            }
            ic.commitText(replacement, 1)
        } finally {
            ic.endBatchEdit()
        }
    }

    private fun trailingWordLength(beforeCursor: String): Int {
        if (beforeCursor.isEmpty()) return 0
        var i = beforeCursor.length - 1
        while (i >= 0) {
            val ch = beforeCursor[i]
            if (ch.isLetterOrDigit() || ch == '\'' || ch == '\u2019' || ch == '-') {
                i--
            } else {
                break
            }
        }
        return beforeCursor.length - (i + 1)
    }

    override fun onNextIme() {
        switchToNextInputMethod(false)
    }

    private fun updateLiveSuggestions() {
        val kv = keyboardView ?: return
        val raw = composing.toString()
        if (!autocorrectEnabled || raw.isEmpty()) {
            kv.setSuggestions(emptyList(), highlightCenter = false)
            return
        }
        val ctx = getContextBeforeCursor().removeSuffix(raw)
        val suggs = engine.suggestWhileTyping(currentDisplayId, raw, composingTouches, ctx)
        // iOS-style bar: [ "raw" | best_candidate | alt_candidate ]
        val bar = ArrayList<String>(3)
        val top = suggs.firstOrNull()
        if (top != null && top != raw) {
            bar.add("\"$raw\"")
            bar.add(top)
            suggs.drop(1).firstOrNull { it != raw && it != top }?.let { bar.add(it) }
            kv.setSuggestions(bar, highlightCenter = true)
        } else {
            suggs.take(3).forEach { bar.add(it) }
            kv.setSuggestions(bar, highlightCenter = false)
        }
    }

    private fun logTouches(word: String, touches: List<TouchSample>) {
        val n = touches.size
        val ks = CharArray(n) { touches[it].key }
        val xs = FloatArray(n) { touches[it].x }
        val ys = FloatArray(n) { touches[it].y }
        val dts = IntArray(n) { touches[it].dtMs }
        telemetry.logTouchBatch(currentDisplayId, word, ks, xs, ys, dts)
    }

    private fun saveCalibrationAsync() {
        scope.launch {
            try {
                engine.saveCalibration(applicationContext, 0)
                engine.saveCalibration(applicationContext, 1)
            } catch (_: Exception) {
            }
        }
    }

    companion object {
        private const val TAG_INLINE = "MonolithInline"
        private const val MAX_INLINE_SUGGESTIONS = 6
        private const val INLINE_REBIND_GRACE_MS = 1500L
        const val PREFS_NAME = "monolith_keyboard_prefs"
        const val KEY_AUTOCORRECT_ENABLED = "autocorrect_enabled"
        const val KEY_AUTO_CAP = "auto_cap"
        const val KEY_DOUBLE_SPACE_PERIOD = "double_space_period"
        const val KEY_HAPTIC_ENABLED = "haptic_enabled"
        const val KEY_HAPTIC_STRENGTH = "haptic_strength"
        const val KEY_KEY_PREVIEW = "key_preview"
        const val KEY_TELEMETRY_ENABLED = "local_telemetry_enabled"
        const val KEY_SUBTLETY_PRESET = "subtlety_preset"
    }
}
