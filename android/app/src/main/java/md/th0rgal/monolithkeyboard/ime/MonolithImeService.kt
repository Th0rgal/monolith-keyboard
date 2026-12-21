package md.th0rgal.monolithkeyboard.ime

import android.app.UiModeManager
import android.content.ClipData
import android.content.ClipDescription
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.SharedPreferences
import android.content.res.Configuration
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.RectF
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
import android.view.inputmethod.CursorAnchorInfo
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InlineSuggestionsRequest
import android.view.inputmethod.InlineSuggestionsResponse
import android.view.inputmethod.InputConnection
import android.widget.HorizontalScrollView
import android.widget.Button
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
import kotlin.math.max
import md.th0rgal.monolithkeyboard.R
import md.th0rgal.monolithkeyboard.engine.NativeEngine
import md.th0rgal.monolithkeyboard.engine.TouchSample
import md.th0rgal.monolithkeyboard.telemetry.LocalPersonalizationScheduler
import md.th0rgal.monolithkeyboard.telemetry.PersonalizationAbortCode
import md.th0rgal.monolithkeyboard.telemetry.PrivacyGuard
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
    private var previewHeadroom: View? = null
    private var inputRoot: View? = null
    private val insetLoc = IntArray(2)
    private var inlineStripScroll: HorizontalScrollView? = null
    private var inlineStripContainer: LinearLayout? = null
    private var passwordActions: LinearLayout? = null
    private var inlineSuggestionsActive: Boolean = false
    private var pendingInlineResponse: InlineSuggestionsResponse? = null
    private var inlineResponsePackage: String? = null
    private var inlineResponseTimestampMs: Long = 0L
    private val inlineResponseSeq = AtomicInteger(0)

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val mainHandler = Handler(Looper.getMainLooper())
    private val prefListener = SharedPreferences.OnSharedPreferenceChangeListener { _, key ->
        if (key == LocalPersonalizationScheduler.KEY_ARTIFACTS_REVISION) {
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
    private var fieldAllowsLearning = false
    private val loggingAllowed: Boolean get() = fieldAllowsLearning && telemetry.enabled
    private var appCategory: String = "other"
    private var autocorrectEnabled: Boolean = true
    private var doubleSpacePeriodEnabled: Boolean = true

    // Composing word buffer & spatial touch samples
    private val composing = StringBuilder()
    private val composingTouches = ArrayList<TouchSample>(24)
    private var composingTarget: EditTarget? = null
    private var suggestionTarget: EditTarget? = null
    private var offeredSuggestions: List<String> = emptyList()

    // Instant Backspace undo state (right after an autocorrection + space/punct)
    private data class UndoState(
        val target: EditTarget,
        val rawWord: String,
        val correctedWord: String,
        val trailingDelim: String,
        val contextBefore: String,
        val isAccent: Boolean,
        val confidence: Float
    )
    private var pendingUndo: UndoState? = null
    private var lastSpaceMs: Long = 0L
    private var spaceTarget: EditTarget? = null
    private var committedWordsSinceSave: Int = 0

    // iOS-style Smart Paste + Contextual Selection + Bulk-Delete Undo state
    private var clipboardManager: ClipboardManager? = null
    private var recentClipText: String? = null
    private var recentClipSensitive: Boolean = false
    private var recentClipMs: Long = 0L
    private var recentClipConsumed: Boolean = false
    private var hasActiveSelection: Boolean = false
    private class BulkUndo(val target: EditTarget, val text: String)
    private var pendingBulkUndo: BulkUndo? = null

    // iOS-style floating edit menu anchored to the current selection (double-tap on a word).
    private var selectionToolbar: SelectionToolbarOverlay? = null
    private var selectionToolbarEnabled: Boolean = true
    private var lastCursorAnchor: CursorAnchorInfo? = null
    private var selStart: Int = -1
    private var selEnd: Int = -1
    private var cursorUpdatesRequested: Boolean = false
    private val toolbarShowRunnable = Runnable { showSelectionToolbarNow() }
    private val toolbarHideRunnable = Runnable { hideSelectionToolbar() }
    private var toolbarAnchorRetries: Int = 0

    private val clipChangedListener = ClipboardManager.OnPrimaryClipChangedListener {
        refreshClipboardCache(forceFresh = true)
    }

    override fun onCreate() {
        super.onCreate()
        prefs = getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
        haptics = HapticFeedback(this)
        telemetry = TypingTelemetryDb(this)
        engine = NativeEngine(ime = true)
        prefs.registerOnSharedPreferenceChangeListener(prefListener)
        applyPreferences()

        clipboardManager = getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
        selectionToolbar = SelectionToolbarOverlay(this)
        try {
            clipboardManager?.addPrimaryClipChangedListener(clipChangedListener)
        } catch (_: Throwable) {
        }
        refreshClipboardCache(forceFresh = false)

        scope.launch {
            engine.initializeAssets(applicationContext)
            mainHandler.post { updateSpacebarBadge() }
        }
        LocalPersonalizationScheduler.syncSchedule(applicationContext)
    }

    override fun onDestroy() {
        inputViewActive = false
        keyboardView?.dismissKeyPreviews()
        hideSelectionToolbar()
        selectionToolbar = null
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
        val root = ImeRootLayout(this).apply {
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
        // Created early so the transparent preview strip can sit above everything else.
        val view = QwertyKeyboardView(this, haptics, this)
        val headroom = PreviewHeadroomView(this, view)
        view.headroomView = headroom
        root.keyboard = view
        previewHeadroom = headroom
        inputRoot = root
        root.addView(
            headroom,
            LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT)
        )
        root.addView(stripScroll)
        val vault = packageManager.getLaunchIntentForPackage(BITWARDEN_PACKAGE)
        passwordActions = vault?.let { intent ->
            LinearLayout(this).apply {
                visibility = View.GONE
                addView(Button(context).apply {
                    setText(R.string.request_autofill)
                    isAllCaps = false
                    setOnClickListener { currentInputConnection?.performContextMenuAction(android.R.id.autofill) }
                }, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1f))
                addView(Button(context).apply {
                    setText(R.string.open_bitwarden)
                    isAllCaps = false
                    setOnClickListener { startActivity(intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)) }
                }, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1f))
                root.addView(this, LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, (48 * dp).toInt()
                ))
            }
        }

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

    /**
     * The transparent preview strip at the top of the input view (PreviewHeadroomView) is not
     * part of the keyboard for the app: it is left out of the content/visible insets (the app
     * is not pushed up by it) and out of the touchable region (taps there reach the app).
     */
    override fun onComputeInsets(outInsets: InputMethodService.Insets) {
        super.onComputeInsets(outInsets)
        val headroom = previewHeadroom ?: return
        val root = inputRoot ?: return
        if (isFullscreenMode || !headroom.isShown || headroom.height <= 0 || !root.isShown) return
        val extra = headroom.height
        outInsets.contentTopInsets += extra
        outInsets.visibleTopInsets += extra
        root.getLocationInWindow(insetLoc)
        val decor = window?.window?.decorView
        val right = max(root.width, decor?.width ?: 0)
        val bottom = max(insetLoc[1] + root.height, decor?.height ?: 0)
        outInsets.touchableInsets = InputMethodService.Insets.TOUCHABLE_INSETS_REGION
        outInsets.touchableRegion.set(0, insetLoc[1] + extra, right, bottom)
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
        val bulk = pendingBulkUndo?.text?.trim().orEmpty()
        if (bulk.isEmpty() || hasActiveSelection) return null
        val preview = if (bulk.codePointCount(0, bulk.length) > 18) bulk.take(bulk.offsetByCodePoints(0, 17)) + "…" else bulk
        return "Undo \"$preview\""
    }

    private fun shouldShowTopBar(): Boolean {
        if (inlineSuggestionsActive || PrivacyGuard.isPasswordField(currentInputEditorInfo)) return false
        if (hasActiveSelection) return true
        if (activeUndoEditLabel() != null) return true
        if (activeSmartPasteLabel() != null) return true
        return (currentInputMode == InputFieldPolicy.InputMode.TEXT) && autocorrectEnabled
    }

    private fun refreshTopBarState() {
        updatePasswordActions(currentInputEditorInfo)
        val kv = keyboardView ?: return
        kv.setHasActiveSelection(hasActiveSelection)
        kv.setUndoEditLabel(activeUndoEditLabel())
        kv.setSmartPasteLabel(activeSmartPasteLabel())
        kv.setInputMode(currentInputMode, showBar = shouldShowTopBar())
    }

    private fun updatePasswordActions(info: EditorInfo?) {
        passwordActions?.visibility = if (!inlineSuggestionsActive && PrivacyGuard.isPasswordField(info)
            && info?.packageName != BITWARDEN_PACKAGE) View.VISIBLE else View.GONE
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
                    .apply {
                        if (MonolithFonts.hasUnreadableSystemFont()) {
                            setTypeface(MonolithFonts.SAFE_SYSTEM_FALLBACK_FAMILY, android.graphics.Typeface.NORMAL)
                        }
                    }
                    .build()
            )
            .setSubtitleStyle(
                TextViewStyle.Builder()
                    .setTextColor(subFg)
                    .setTextSize(11f)
                    .apply {
                        if (MonolithFonts.hasUnreadableSystemFont()) {
                            setTypeface(MonolithFonts.SAFE_SYSTEM_FALLBACK_FAMILY, android.graphics.Typeface.NORMAL)
                        }
                    }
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

        val renderAction = {
            if (inlineResponseSeq.get() == seq) {
                container.removeAllViews()
                inlineSuggestionsActive = false
                scroll.visibility = View.GONE
                refreshTopBarState()
                scroll.setBackgroundColor(stripBg)
                var added = 0
                for (suggestion in suggestions) {
                    try {
                        val spec = suggestion.info.inlinePresentationSpec
                        val chipH = (38 * dp).toInt().coerceIn(spec.minSize.height, spec.maxSize.height)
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
                            val existingLp = inlineView.layoutParams
                            val chipW = existingLp?.width?.takeIf { it > 0 } ?: ViewGroup.LayoutParams.WRAP_CONTENT
                            val chipHeight = existingLp?.height?.takeIf { it > 0 } ?: chipH
                            val lp = LinearLayout.LayoutParams(
                                chipW,
                                chipHeight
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
                            Log.d(TAG_INLINE, "inflated chip #$added (pinned=${suggestion.info.isPinned} size=${chipW}x${chipHeight})")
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
        // Clear inline suggestions when switching apps. Within the same app (e.g. Jetpack Compose virtual EditTexts
        // in Santander calling restartInput with updated inputType/imeOptions), Android Autofill
        // explicitly sends an empty InlineSuggestionsResponse when focus leaves the field.
        val switchedPackage = nextPkg != null && inlineResponsePackage != null && nextPkg != inlineResponsePackage
        hideSelectionToolbar()
        lastCursorAnchor = null
        cursorUpdatesRequested = false
        selStart = -1
        selEnd = -1
        if (!restarting || switchedPackage || !PrivacyGuard.isSafeToLog(attribute)) {
            scope.launch(Dispatchers.Default) { engine.resetLanguageModel() }
        }
        configureForEditorInfo(attribute, clearInline = switchedPackage)
    }

    override fun onStartInputView(info: EditorInfo?, restarting: Boolean) {
        super.onStartInputView(info, restarting)
        inputViewActive = true
        LocalPersonalizationScheduler.activeRunnerEngine.get()
            ?.setPersonalizationAbortFlag(PersonalizationAbortCode.USER_ACTIVE.code)
        // Never wipe Bitwarden/Passkey inline suggestions when the input view opens or rebinds
        configureForEditorInfo(info, clearInline = false)
        requestCursorAnchorUpdates()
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
        val rangeChanged = (newSelStart != selStart) || (newSelEnd != selEnd)
        selStart = newSelStart
        selEnd = newSelEnd
        if (pendingUndo?.target?.acceptsSelection(newSelStart, newSelEnd) == false) pendingUndo = null
        if (spaceTarget?.acceptsSelection(newSelStart, newSelEnd) == false) spaceTarget = null
        if (pendingBulkUndo?.target?.acceptsSelection(newSelStart, newSelEnd) == false) {
            pendingBulkUndo = null
            refreshTopBarState()
        }
        if (suggestionTarget?.acceptsSelection(newSelStart, newSelEnd) == false) clearSuggestions()
        if (nowSelected != hasActiveSelection) {
            hasActiveSelection = nowSelected
            refreshTopBarState()
        }
        if (composing.isNotEmpty() && (nowSelected || newSelStart < 0 ||
                (newSelStart != candidatesEnd && composingTarget?.end != newSelStart &&
                    composingTarget?.matches(currentInputConnection?.cursorWindow()) != true))) {
            currentInputConnection?.finishComposingText()
            clearComposingState()
            clearSuggestions()
        }
        if (composing.isEmpty()) {
            updateAutoCapitalization()
        }
        if (nowSelected) {
            // Double-tap on a word (or drag of a selection handle) -> iOS-style floating menu.
            if (!cursorUpdatesRequested) requestCursorAnchorUpdates()
            if (rangeChanged) scheduleSelectionToolbar(SELECTION_TOOLBAR_SHOW_DELAY_MS)
        } else {
            hideSelectionToolbar()
        }
    }

    override fun onUpdateCursorAnchorInfo(cursorAnchorInfo: CursorAnchorInfo) {
        super.onUpdateCursorAnchorInfo(cursorAnchorInfo)
        lastCursorAnchor = cursorAnchorInfo
        // Only follow the selection handles while the menu is already up; never pop it here.
        if (hasActiveSelection && selectionToolbar?.isShowing() == true) {
            scheduleSelectionToolbar(SELECTION_TOOLBAR_REPOSITION_DELAY_MS)
        }
    }

    private fun requestCursorAnchorUpdates() {
        val ic = currentInputConnection ?: return
        cursorUpdatesRequested = try {
            ic.requestCursorUpdates(
                InputConnection.CURSOR_UPDATE_IMMEDIATE or InputConnection.CURSOR_UPDATE_MONITOR
            )
        } catch (_: Throwable) {
            false
        }
    }

    private fun scheduleSelectionToolbar(delayMs: Long) {
        toolbarAnchorRetries = 0
        mainHandler.removeCallbacks(toolbarShowRunnable)
        mainHandler.postDelayed(toolbarShowRunnable, delayMs)
        mainHandler.removeCallbacks(toolbarHideRunnable)
        mainHandler.postDelayed(toolbarHideRunnable, SELECTION_TOOLBAR_TIMEOUT_MS)
    }

    private fun hideSelectionToolbar() {
        mainHandler.removeCallbacks(toolbarShowRunnable)
        mainHandler.removeCallbacks(toolbarHideRunnable)
        toolbarAnchorRetries = 0
        selectionToolbar?.hide()
    }

    private fun showSelectionToolbarNow() {
        val toolbar = selectionToolbar ?: return
        if (!selectionToolbarEnabled || !hasActiveSelection) {
            toolbar.hide()
            return
        }
        if (selStart < 0 || selEnd < 0 || selStart == selEnd) {
            toolbar.hide()
            return
        }
        if (composing.isNotEmpty() || !isInputViewShown) {
            toolbar.hide()
            return
        }
        val anchorView = keyboardView ?: return
        if (!anchorView.isAttachedToWindow) return
        if (!toolbar.isAvailable()) return
        if (lastCursorAnchor == null && toolbarAnchorRetries < MAX_ANCHOR_RETRIES) {
            // Editors publish cursor anchor info asynchronously: give it a few chances.
            toolbarAnchorRetries++
            mainHandler.postDelayed(toolbarShowRunnable, SELECTION_TOOLBAR_ANCHOR_RETRY_MS)
            return
        }
        val rect = selectionRectOnScreen()
        if (rect == null) {
            // No usable anchor bounds from this editor: keep the keyboard's own edit bar.
            toolbar.hide()
            return
        }

        val density = resources.displayMetrics.density
        val isDark = isSystemDarkMode()
        val style = SelectionToolbarOverlay.Style(
            bg = if (isDark) 0xFF463E38.toInt() else 0xFFFFFFFF.toInt(),
            border = if (isDark) 0xFF5E554F.toInt() else 0xFFDBD4CC.toInt(),
            divider = if (isDark) 0xFF5E554F.toInt() else 0xFFE4DED7.toInt(),
            text = if (isDark) 0xFFF5F1EE.toInt() else 0xFF1E1B18.toInt(),
            pressedBg = if (isDark) 0xFF5E554F.toInt() else 0xFFEFE8E0.toInt(),
            textSizePx = 14.5f * density,
            cornerPx = 10f * density,
            strokePx = 1.2f * density,
            shadowPx = 3f * density
        )
        val labels = listOf(
            getString(R.string.selection_toolbar_cut),
            getString(R.string.selection_toolbar_copy),
            getString(R.string.selection_toolbar_paste),
            getString(R.string.selection_toolbar_select_all)
        )
        toolbar.show(anchorView, rect, style, labels) { action -> onSelectionToolbarAction(action) }
    }

    /**
     * Display-space bounds of the current selection, from the editor's cursor anchor info.
     *
     * [CursorAnchorInfo] publishes character bounds and the insertion marker in the editor's
     * *local* coordinates, so [CursorAnchorInfo.getMatrix] is applied to reach screen coordinates
     * (the overlay window is positioned in display coordinates).
     *
     * Stock `TextView` only publishes character bounds for the *composing* text, so a plain
     * double-tap selection is normally anchored on the insertion marker (which `TextView` reports
     * at `selectionStart`) with an estimated selection width.
     */
    private fun selectionRectOnScreen(): Rect? {
        val info = lastCursorAnchor ?: return null
        val start = minOf(selStart, selEnd)
        val end = maxOf(selStart, selEnd)
        if (end <= start) return null

        val matrix: Matrix? = try {
            info.matrix
        } catch (_: Throwable) {
            null
        }

        val first = info.getCharacterBounds(start)?.let { toScreenRectF(it, matrix) }
        val last = info.getCharacterBounds(end - 1)?.let { toScreenRectF(it, matrix) }
        if (first != null && last != null) {
            val sameLine = kotlin.math.abs(first.bottom - last.bottom) <= (first.height() * 0.5f)
            return if (sameLine) {
                rectOnScreen(
                    minOf(first.left, last.left),
                    minOf(first.top, last.top),
                    maxOf(first.right, last.right),
                    maxOf(first.bottom, last.bottom)
                )
            } else {
                // Multi-line selection: anchor on the first line so the menu never covers the rest.
                rectOnScreen(first.left, first.top, maxOf(first.right, last.right), first.bottom)
            }
        }
        if (first != null) return rectOnScreen(first)
        if (last != null) return rectOnScreen(last)

        // Only the caret marker is available: estimate the selection width from the line height.
        val markerX = info.insertionMarkerHorizontal
        val markerTop = info.insertionMarkerTop
        val markerBottom = info.insertionMarkerBottom
        if (markerX.isNaN() || markerTop.isNaN() || markerBottom.isNaN()) return null
        if (markerBottom <= markerTop) return null
        val marker = toScreenRectF(RectF(markerX, markerTop, markerX, markerBottom), matrix)
        val lineHeight = marker.height()
        if (lineHeight <= 0f) return null
        val charWidth = lineHeight * APPROX_CHAR_WIDTH_RATIO
        val approxWidth = (charWidth * (end - start).coerceAtMost(MAX_APPROX_CHARS))
            .coerceAtLeast(charWidth * 2f)
        val left = if (selStart <= selEnd) marker.left else marker.right - approxWidth
        return rectOnScreen(left, marker.top, left + approxWidth, marker.bottom)
    }

    /** Maps an editor-local [RectF] to screen coordinates in place (no-op without a matrix). */
    private fun toScreenRectF(rect: RectF, matrix: Matrix?): RectF {
        if (matrix != null) {
            try {
                matrix.mapRect(rect)
            } catch (_: Throwable) {
            }
        }
        return rect
    }

    private fun rectOnScreen(r: RectF): Rect =
        rectOnScreen(r.left, r.top, r.right, r.bottom)

    private fun rectOnScreen(left: Float, top: Float, right: Float, bottom: Float): Rect = Rect(
        kotlin.math.floor(left).toInt(),
        kotlin.math.floor(top).toInt(),
        kotlin.math.ceil(right).toInt(),
        kotlin.math.ceil(bottom).toInt()
    )

    private fun onSelectionToolbarAction(action: SelectionToolbarOverlay.Action) {
        when (action) {
            SelectionToolbarOverlay.Action.CUT -> {
                onEditAction(QwertyKeyboardView.EditAction.CUT)
                hideSelectionToolbar()
            }
            SelectionToolbarOverlay.Action.COPY -> {
                onEditAction(QwertyKeyboardView.EditAction.COPY)
                hideSelectionToolbar()
            }
            SelectionToolbarOverlay.Action.PASTE -> {
                onEditAction(QwertyKeyboardView.EditAction.PASTE)
                hideSelectionToolbar()
            }
            SelectionToolbarOverlay.Action.SELECT_ALL -> {
                onEditAction(QwertyKeyboardView.EditAction.SELECT_ALL)
                // Keep the menu up next to the freshly selected text.
                scheduleSelectionToolbar(SELECTION_TOOLBAR_SHOW_DELAY_MS)
            }
        }
    }

    private fun setClipboardText(text: String) {
        try {
            val cm = clipboardManager ?: return
            cm.setPrimaryClip(ClipData.newPlainText("Monolith", text))
            refreshClipboardCache(forceFresh = true)
        } catch (_: Throwable) {
        }
    }

    private fun readClipboardText(): String? {
        return try {
            val cm = clipboardManager ?: return null
            val clip = cm.primaryClip ?: return null
            if (clip.itemCount <= 0) return null
            clip.getItemAt(0)?.coerceToText(this)?.toString()?.takeIf { it.isNotEmpty() }
        } catch (_: Throwable) {
            null
        }
    }

    private fun configureForEditorInfo(attribute: EditorInfo?, clearInline: Boolean = false) {
        currentInputMode = InputFieldPolicy.resolveInputMode(attribute)
        spaceTarget = null
        clearSuggestions()
        applyPreferences()
        clearComposingState()
        pendingUndo = null
        pendingBulkUndo = null
        hasActiveSelection = attribute != null &&
            attribute.initialSelStart >= 0 &&
            attribute.initialSelEnd >= 0 &&
            attribute.initialSelStart != attribute.initialSelEnd

        fieldAllowsLearning = PrivacyGuard.isSafeToLog(attribute)
        appCategory = PrivacyGuard.categorizePackage(attribute?.packageName)
        autocorrectEnabled = InputFieldPolicy.supportsAutocorrect(currentInputMode, attribute) &&
            prefs.getBoolean(KEY_AUTOCORRECT_ENABLED, true)

        val profile = DisplayProfile.forContext(this, currentDisplay())
        currentDisplayId = profile.displayId
        if (clearInline) {
            clearInlineSuggestions("package_switch")
        }
        updatePasswordActions(attribute)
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
                showSuggestions(next, currentInputConnection?.cursorWindow()?.target(""))
            } else {
                kv.setSuggestions(emptyList(), highlightCenter = false)
            }
        }
    }

    override fun onFinishInput() {
        fieldAllowsLearning = false
        spaceTarget = null
        clearSuggestions()
        scope.launch(Dispatchers.Default) { engine.resetLanguageModel() }
        super.onFinishInput()
        hasActiveSelection = false
        pendingBulkUndo = null
        clearComposingState()
        hideSelectionToolbar()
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
        inputViewActive = false
        keyboardView?.dismissKeyPreviews()
        hideSelectionToolbar()
        if (!hasFreshInlineResponse()) {
            clearInlineSuggestions("window_hidden")
        }
    }

    override fun onFinishInputView(finishingInput: Boolean) {
        super.onFinishInputView(finishingInput)
        inputViewActive = false
        keyboardView?.dismissKeyPreviews()
        hideSelectionToolbar()
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        scope.launch(Dispatchers.Default) { engine.resetLanguageModel() }
        val profile = DisplayProfile.forContext(this, currentDisplay())
        currentDisplayId = profile.displayId
        keyboardView?.updateProfile(profile)
    }

    private fun applyPreferences() {
        haptics.enabled = prefs.getBoolean(KEY_HAPTIC_ENABLED, true)
        haptics.strength = prefs.getFloat(KEY_HAPTIC_STRENGTH, 0.45f)
        telemetry.enabled = prefs.getBoolean(KEY_TELEMETRY_ENABLED, false)
        doubleSpacePeriodEnabled = prefs.getBoolean(KEY_DOUBLE_SPACE_PERIOD, true)
        autocorrectEnabled = InputFieldPolicy.supportsAutocorrect(currentInputMode, currentInputEditorInfo) &&
            prefs.getBoolean(KEY_AUTOCORRECT_ENABLED, true)
        engine.setSubtletyPreset(prefs.getInt(KEY_SUBTLETY_PRESET, 1))
        keyboardView?.setShowKeyPreview(prefs.getBoolean(KEY_KEY_PREVIEW, true))
        selectionToolbarEnabled = prefs.getBoolean(KEY_SELECTION_TOOLBAR, true)
        if (!selectionToolbarEnabled) hideSelectionToolbar()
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
        composingTarget = null
        composing.setLength(0)
        composingTouches.clear()
    }

    private fun showSuggestions(items: List<String>, target: EditTarget?, highlight: Boolean = false) {
        suggestionTarget = target
        offeredSuggestions = if (target == null) emptyList() else items.take(3)
        keyboardView?.setSuggestions(offeredSuggestions, highlightCenter = highlight)
    }

    private fun clearSuggestions() = showSuggestions(emptyList(), null)

    private fun appendLetter(ic: InputConnection, text: String, touch: TouchSample?) {
        val previous = composingTarget
        clearSuggestions()
        ic.beginBatchEdit()
        try {
            if (composing.isNotEmpty() && !ic.finishComposingText()) return
            if (!autocorrectEnabled || previous == null) clearComposingState()
            if (!autocorrectEnabled) {
                ic.commitText(text, 1)
                return
            }
            if (!ic.setComposingText(text, 1)) {
                clearComposingState()
                return
            }
        } finally {
            ic.endBatchEdit()
        }
        val window = ic.cursorWindow()
        if (previous != null && !previous.replacedBy(previous.suffix + text).matches(window)) clearComposingState()
        composing.append(text)
        if (touch != null) composingTouches.add(touch) else composingTouches.clear()
        updateLiveSuggestions(window)
    }

    private fun flushPendingUndoAsAccepted() {
        val u = pendingUndo ?: return
        pendingUndo = null
        if (loggingAllowed && u.target.matches(currentInputConnection?.cursorWindow())) {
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
        hideSelectionToolbar()
        flushPendingUndoAsAccepted()
        if (pendingBulkUndo != null || !recentClipConsumed) {
            pendingBulkUndo = null
            recentClipConsumed = true
            refreshTopBarState()
        }
        spaceTarget = null

        appendLetter(ic, char.toString(), TouchSample(normX, normY, char.lowercaseChar(), dtMs))
    }

    override fun onDirectText(text: String) {
        val ic = currentInputConnection ?: return
        hideSelectionToolbar()
        flushPendingUndoAsAccepted()
        if (pendingBulkUndo != null || !recentClipConsumed) {
            pendingBulkUndo = null
            recentClipConsumed = true
            refreshTopBarState()
        }
        spaceTarget = null

        if (isWordInput(text, composing.isNotEmpty())) {
            appendLetter(ic, text, null)
            return
        }

        // Punctuation boundary: commit current word with subtle autocorrect, then append punctuation
        if (composing.isNotEmpty()) {
            commitComposingWord(ic, trailingDelim = text)
        } else {
            clearSuggestions()
            ic.commitText(text, 1)
        }
        updateAutoCapitalization()
    }

    override fun onSpace() {
        val ic = currentInputConnection ?: return
        hideSelectionToolbar()
        val now = android.os.SystemClock.uptimeMillis()
        val previousSpace = spaceTarget
        spaceTarget = null

        if (composing.isNotEmpty()) {
            commitComposingWord(ic, trailingDelim = " ")
            if (autocorrectEnabled && doubleSpacePeriodEnabled) spaceTarget = ic.cursorWindow()?.spaceAfterWord()
            lastSpaceMs = now
            updateAutoCapitalization()
            return
        }

        flushPendingUndoAsAccepted()
        clearSuggestions()
        // Optional iOS double-space period
        if (autocorrectEnabled && doubleSpacePeriodEnabled && previousSpace != null &&
            now - lastSpaceMs in 0L..359L && previousSpace.matches(ic.cursorWindow())) {
            if (!ic.replaceSuffix(previousSpace, ". ") && previousSpace.matches(ic.cursorWindow())) ic.commitText(" ", 1)
            updateAutoCapitalization()
            return
        }

        if (!ic.commitText(" ", 1)) return
        lastSpaceMs = now
        updateAutoCapitalization()
        if (autocorrectEnabled) {
            val window = ic.cursorWindow() ?: return
            if (doubleSpacePeriodEnabled) spaceTarget = window.spaceAfterWord()
            val preds = engine.predictNextWords(window.before, 3)
            showSuggestions(preds, window.target(""))
        }
    }

    private fun commitComposingWord(ic: InputConnection, trailingDelim: String) {
        val raw = composing.toString()
        val touches = ArrayList(composingTouches)
        val target = composingTarget
        clearComposingState()
        clearSuggestions()
        pendingUndo = null

        fun keepRaw(): Boolean {
            if (!ic.finishComposingText() || hasActiveSelection || !ic.getSelectedText(0).isNullOrEmpty()) return false
            return trailingDelim.isEmpty() || ic.commitText(trailingDelim, 1)
        }
        val window = if (autocorrectEnabled) ic.cursorWindow() else null
        if (window == null || target == null || !target.matches(window) || !window.standalone(raw)) {
            keepRaw()
            return
        }
        val contextBefore = contextTail(window.before.dropLast(raw.length))
        val dec = engine.decideOnCommit(currentDisplayId, raw, touches, contextBefore)

        if (dec.wasAutocorrected && dec.commitText != raw) {
            val replacement = dec.commitText + trailingDelim
            if (!ic.replaceSuffix(target, replacement)) {
                if (target.matches(ic.cursorWindow())) keepRaw()
                return
            }
            val corrected = target.replacedBy(replacement)

            pendingUndo = UndoState(
                target = corrected,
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
            showSuggestions(bar, corrected)
        } else {
            if (!target.matches(ic.cursorWindow()) || !keepRaw()) return
            if (!target.replacedBy(raw + trailingDelim).matches(ic.cursorWindow())) return

            // Online personal spatial calibration + private log
            if (loggingAllowed && touches.size == raw.length) {
                engine.recordAccepted(currentDisplayId, raw, touches)
                committedWordsSinceSave++
                logTouches(raw, touches)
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
            showSuggestions(next, ic.cursorWindow()?.target(""))
        }
    }

    override fun onBackspace() {
        val ic = currentInputConnection ?: return
        hideSelectionToolbar()
        clearSuggestions()
        spaceTarget = null
        if (!ic.getSelectedText(0).isNullOrEmpty()) {
            pendingUndo = null
            clearComposingState()
            if (ic.finishComposingText()) ic.commitText("", 1)
            return
        }

        // 1. Instant iOS-style undo if Backspace is pressed right after an autocorrection!
        val undo = pendingUndo
        if (undo != null && composing.isEmpty()) {
            pendingUndo = null
            if (undo.target.matches(ic.cursorWindow())) {
                if (!ic.replaceSuffix(undo.target, undo.rawWord + undo.trailingDelim)) return
                if (loggingAllowed) {
                    engine.recordReverted(undo.rawWord, undo.correctedWord)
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
                return
            }
        }

        // 2. Delete inside current composing word
        if (composing.isNotEmpty()) {
            val target = composingTarget
            val remaining = composing.substring(0, previousCodePointStart(composing))
            if (target != null && target.matches(ic.cursorWindow())) {
                if (!ic.replaceSuffix(target, remaining, remaining.isNotEmpty())) return
                composing.setLength(remaining.length)
                if (composingTouches.isNotEmpty()) composingTouches.removeAt(composingTouches.lastIndex)
                if (remaining.isEmpty()) clearComposingState() else updateLiveSuggestions(ic.cursorWindow())
                updateAutoCapitalization()
                return
            }
            clearComposingState()
            if (!ic.finishComposingText()) return
        }

        // 3. Normal delete before cursor (respects selection if any)
        if (!hasActiveSelection) ic.deleteSurroundingTextInCodePoints(1, 0)
        updateAutoCapitalization()
    }

    override fun onDeleteWord() {
        val ic = currentInputConnection ?: return
        hideSelectionToolbar()
        pendingUndo = null
        clearSuggestions()
        if (currentInputMode == InputFieldPolicy.InputMode.PASSWORD) return
        if (hasActiveSelection || !ic.getSelectedText(0).isNullOrEmpty()) return
        val window = ic.cursorWindow() ?: return
        val previous = pendingBulkUndo?.takeIf { it.target.matches(window) }?.text.orEmpty()
        pendingBulkUndo = null
        if (composing.isNotEmpty()) {
            val removed = composing.toString()
            val target = composingTarget
            clearComposingState()
            if (target == null || !ic.replaceSuffix(target, "")) {
                ic.finishComposingText()
                return
            }
            if (fieldAllowsLearning) pendingBulkUndo = BulkUndo(target.replacedBy(""), removed + previous)
            refreshTopBarState()
            return
        }
        val before = window.before
        val delCount = wordDeleteLength(before, 160)
        if (delCount > 0) {
            val removed = before.substring(before.length - delCount)
            val target = window.target(removed) ?: return
            if (!ic.replaceSuffix(target, "")) return
            if (fieldAllowsLearning) pendingBulkUndo = BulkUndo(target.replacedBy(""), removed + previous)
            refreshTopBarState()
        }
        updateAutoCapitalization()
    }

    override fun onEnter() {
        val ic = currentInputConnection ?: return
        hideSelectionToolbar()
        flushPendingUndoAsAccepted()
        if (composing.isNotEmpty()) {
            commitComposingWord(ic, trailingDelim = "")
        }
        pendingUndo = null
        clearSuggestions()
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
        clearSuggestions()
        hideSelectionToolbar()
        if (composing.isNotEmpty()) {
            ic.finishComposingText()
            clearComposingState()
        }
        pendingUndo = null
        pendingBulkUndo = null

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
        pendingUndo = null
        spaceTarget = null
        clearSuggestions()
        if (composing.isNotEmpty()) {
            if (!ic.finishComposingText()) return
            clearComposingState()
        }
        when (action) {
            QwertyKeyboardView.EditAction.CUT -> {
                val selected = ic.getSelectedText(0)?.toString()
                val target = if (selected.isNullOrEmpty() || !fieldAllowsLearning) null else {
                    ic.getSurroundingText(8, 8, 0)?.let {
                        CursorWindow.afterCut(it.text.toString(), it.selectionStart, it.selectionEnd, it.offset, selected)
                    }
                }
                pendingBulkUndo = null
                if (!ic.performContextMenuAction(android.R.id.cut) && !selected.isNullOrEmpty()) {
                    // Editors that ignore the context-menu action: copy ourselves, then delete.
                    if (!ic.finishComposingText() || ic.getSelectedText(0)?.toString() != selected) return
                    setClipboardText(selected)
                    if (!ic.commitText("", 1)) return
                }
                if (target != null && selected != null && target.matches(ic.cursorWindow())) {
                    pendingBulkUndo = BulkUndo(target, selected)
                }
                hasActiveSelection = false
                refreshTopBarState()
            }
            QwertyKeyboardView.EditAction.COPY -> {
                val selected = ic.getSelectedText(0)?.toString()
                if (!ic.performContextMenuAction(android.R.id.copy) && !selected.isNullOrEmpty()) {
                    setClipboardText(selected)
                }
                hasActiveSelection = false
                refreshClipboardCache(forceFresh = true)
            }
            QwertyKeyboardView.EditAction.PASTE -> {
                if (!ic.performContextMenuAction(android.R.id.paste)) {
                    val clip = readClipboardText() ?: recentClipText
                    if (!clip.isNullOrEmpty()) ic.commitText(clip, 1)
                }
                recentClipConsumed = true
                hasActiveSelection = false
                pendingBulkUndo = null
                refreshTopBarState()
            }
            QwertyKeyboardView.EditAction.SELECT_ALL -> {
                if (!ic.performContextMenuAction(android.R.id.selectAll)) {
                    val before = ic.getTextBeforeCursor(MAX_SELECTION_SCAN, 0)?.length ?: 0
                    val after = ic.getTextAfterCursor(MAX_SELECTION_SCAN, 0)?.length ?: 0
                    if (before + after > 0) ic.setSelection(0, before + after)
                }
                hasActiveSelection = true
                refreshTopBarState()
            }
            QwertyKeyboardView.EditAction.UNDO_EDIT -> {
                val restore = pendingBulkUndo ?: return
                pendingBulkUndo = null
                if (!hasActiveSelection && composing.isEmpty() && restore.target.matches(ic.cursorWindow())) {
                    ic.commitText(restore.text, 1)
                }
                refreshTopBarState()
                updateAutoCapitalization()
            }
        }
    }

    override fun onSmartPasteTap() {
        val ic = currentInputConnection ?: return
        pendingUndo = null
        spaceTarget = null
        clearSuggestions()
        hideSelectionToolbar()
        val clip = recentClipText ?: return
        if (composing.isNotEmpty()) {
            if (!ic.finishComposingText()) return
            clearComposingState()
        }
        if (!ic.performContextMenuAction(android.R.id.paste)) {
            ic.commitText(clip, 1)
        }
        recentClipConsumed = true
        pendingBulkUndo = null
        refreshTopBarState()
        updateAutoCapitalization()
    }

    override fun onSuggestionTap(index: Int, text: String) {
        val ic = currentInputConnection ?: return
        val target = suggestionTarget ?: return
        if (!autocorrectEnabled) return
        val original = pendingUndo?.rawWord ?: composing.toString()
        val clean = suggestionValue(offeredSuggestions, index, text, original) ?: return
        clearSuggestions()
        val window = ic.cursorWindow()
        if (hasActiveSelection || window == null || !target.matches(window)) {
            pendingUndo = null
            return
        }

        // 1. Tap any chip in the post-autocorrect bar (either quoted raw word to revert,
        //    or an alternative suggestion to replace the autocorrected word)
        val undo = pendingUndo
        if (undo != null && composing.isEmpty()) {
            pendingUndo = null
            if (target == undo.target && ic.replaceSuffix(target, clean + undo.trailingDelim)) {
                if (loggingAllowed && clean == undo.rawWord) {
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
                showSuggestions(next, ic.cursorWindow()?.target(""))
            }
            return
        }

        if (composing.isNotEmpty()) {
            val raw = composing.toString()
            if (target != composingTarget || !window.standalone(raw)) return
            val ctx = window.before.dropLast(raw.length)
            if (!ic.replaceSuffix(target, "$clean ")) return
            clearComposingState()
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
            if (target.suffix.isNotEmpty() || !window.standalone("") || !ic.commitText("$clean ", 1)) return
        }
        updateAutoCapitalization()
        val next = engine.predictNextWords(getContextBeforeCursor(), 3)
        showSuggestions(next, ic.cursorWindow()?.target(""))
    }

    override fun onNextIme() {
        switchToNextInputMethod(false)
    }

    override fun onDismissKeyboard() {
        requestHideSelf(0)
    }

    private fun updateLiveSuggestions(window: CursorWindow?) {
        val raw = composing.toString()
        composingTarget = window?.target(raw)
        if (!autocorrectEnabled || window == null || raw.isEmpty() || !window.standalone(raw)) {
            clearSuggestions()
            return
        }
        val ctx = contextTail(window.before.dropLast(raw.length))
        val suggs = engine.suggestWhileTyping(currentDisplayId, raw, composingTouches, ctx)
        // iOS-style bar: [ "raw" | best_candidate | alt_candidate ]
        val bar = ArrayList<String>(3)
        val top = suggs.firstOrNull()
        if (top != null && top != raw) {
            bar.add("\"$raw\"")
            bar.add(top)
            suggs.drop(1).firstOrNull { it != raw && it != top }?.let { bar.add(it) }
            showSuggestions(bar, composingTarget, highlight = true)
        } else {
            suggs.take(3).forEach { bar.add(it) }
            showSuggestions(bar, composingTarget)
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
        if (!prefs.getBoolean(LocalPersonalizationScheduler.KEY_PERSONALIZATION_OPT_IN, false) ||
            !prefs.getBoolean(KEY_TELEMETRY_ENABLED, false)
        ) {
            return
        }
        scope.launch {
            try {
                engine.saveCalibration(applicationContext, 0)
                engine.saveCalibration(applicationContext, 1)
            } catch (_: Exception) {
            }
        }
    }

    companion object {
        @Volatile private var inputViewActive: Boolean = false
        fun isInputViewCurrentlyActive(): Boolean = inputViewActive

        private const val TAG_INLINE = "MonolithInline"
        private const val BITWARDEN_PACKAGE = "com.x8bit.bitwarden"
        private const val MAX_INLINE_SUGGESTIONS = 6
        private const val INLINE_REBIND_GRACE_MS = 1500L
        private const val SELECTION_TOOLBAR_SHOW_DELAY_MS = 140L
        private const val SELECTION_TOOLBAR_REPOSITION_DELAY_MS = 60L
        private const val SELECTION_TOOLBAR_ANCHOR_RETRY_MS = 90L
        private const val MAX_ANCHOR_RETRIES = 4
        private const val SELECTION_TOOLBAR_TIMEOUT_MS = 12_000L
        private const val MAX_SELECTION_SCAN = 100_000
        // Selection width estimate when the editor only publishes the caret marker:
        // average Latin advance is ~0.5 of the line height.
        private const val APPROX_CHAR_WIDTH_RATIO = 0.5f
        private const val MAX_APPROX_CHARS = 24
        const val PREFS_NAME = "monolith_keyboard_prefs"
        const val KEY_AUTOCORRECT_ENABLED = "autocorrect_enabled"
        const val KEY_AUTO_CAP = "auto_cap"
        const val KEY_DOUBLE_SPACE_PERIOD = "double_space_period"
        const val KEY_HAPTIC_ENABLED = "haptic_enabled"
        const val KEY_HAPTIC_STRENGTH = "haptic_strength"
        const val KEY_KEY_PREVIEW = "key_preview"
        const val KEY_SELECTION_TOOLBAR = "selection_toolbar"
        const val KEY_TELEMETRY_ENABLED = "local_telemetry_enabled"
        const val KEY_SUBTLETY_PRESET = "subtlety_preset"
    }
}
