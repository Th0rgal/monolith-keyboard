package md.th0rgal.monolithkeyboard.ime

import android.app.UiModeManager
import android.content.Context
import android.content.res.Configuration
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Typeface
import android.os.Handler
import android.os.Looper
import android.util.TypedValue
import android.view.MotionEvent
import android.view.View
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Custom Canvas-rendered QWERTY keyboard engineered specifically for the Motorola Razr 60 Ultra:
 * - Zero Compose recomposition overhead (sub-frame latency at 120/165 Hz OLED)
 * - Exact iOS proportions, Light (Alabaster) & Dark (Obsidian) strict parity
 * - Multi-touch rollover for fast 2-thumb typing
 * - iOS-style long-press accent popup (French accents prioritized first)
 * - Spacebar trackpad cursor glide + Backspace hold-repeat & swipe-left word delete
 * - Clean 3-slot subtle suggestion strip
 */
class QwertyKeyboardView(
    context: Context,
    private val haptics: HapticFeedback,
    private val listener: Listener
) : View(context) {

    enum class EditAction { CUT, COPY, PASTE, SELECT_ALL, UNDO_EDIT }

    interface Listener {
        fun onLetterTap(char: Char, normX: Float, normY: Float, dtMs: Int)
        fun onDirectText(text: String)
        fun onSpace()
        fun onBackspace()
        fun onDeleteWord()
        fun onEnter()
        fun onMoveCursor(dx: Int, dy: Int, selecting: Boolean)
        fun onSuggestionTap(index: Int, text: String)
        fun onEditAction(action: EditAction)
        fun onSmartPasteTap()
        fun onNextIme()
        fun onDismissKeyboard()
    }

    enum class Layer { LETTERS, SYMBOLS_1, SYMBOLS_2, EMOJI }
    enum class ShiftState { OFF, ONCE, CAPS_LOCK }

    private data class KeyBox(
        val code: String,
        val label: String,
        val rect: RectF,
        val isFunctional: Boolean = false,
        val isPrimaryAccent: Boolean = false
    )

    private data class Palette(
        val bg: Int,
        val barBg: Int,
        val barDivider: Int,
        val keyBg: Int,
        val keyPressed: Int,
        val funcBg: Int,
        val funcPressed: Int,
        val keyShadow: Int,
        val keyText: Int,
        val funcText: Int,
        val hintText: Int,
        val accent: Int,
        val accentText: Int,
        val popupBg: Int,
        val popupBorder: Int
    )

    // Self-contained Subtle Warm Stone Light & Dark palettes (toned down from raw #AB662F, zero RRO dependency)
    private val darkPalette = Palette(
        bg = 0xFF1C1A18.toInt(),
        barBg = 0xFF1C1A18.toInt(),
        barDivider = 0xFF312D2A.toInt(),
        keyBg = 0xFF312D2A.toInt(),
        keyPressed = 0xFF47413D.toInt(),
        funcBg = 0xFF362F2A.toInt(),
        funcPressed = 0xFF4C433C.toInt(),
        keyShadow = 0x00000000,
        keyText = 0xFFF5F1EE.toInt(),
        funcText = 0xFFE5DFDA.toInt(),
        hintText = 0xFFA69E98.toInt(),
        accent = 0xFFDFB99B.toInt(),
        accentText = 0xFF261C14.toInt(),
        popupBg = 0xFF463E38.toInt(),
        popupBorder = 0xFF5E554F.toInt()
    )

    private val lightPalette = Palette(
        bg = 0xFFF3EFEA.toInt(),
        barBg = 0xFFF3EFEA.toInt(),
        barDivider = 0xFFDBD4CC.toInt(),
        keyBg = 0xFFFFFFFF.toInt(),
        keyPressed = 0xFFE8DFD5.toInt(),
        funcBg = 0xFFE6DDD4.toInt(),
        funcPressed = 0xFFD6C9BC.toInt(),
        keyShadow = 0x18000000,
        keyText = 0xFF1E1B18.toInt(),
        funcText = 0xFF332E2A.toInt(),
        hintText = 0xFF6B635C.toInt(),
        accent = 0xFFDFB99B.toInt(),
        accentText = 0xFF261C14.toInt(),
        popupBg = 0xFFFFFFFF.toInt(),
        popupBorder = 0xFFDBD4CC.toInt()
    )

    private var profile: DisplayProfile = DisplayProfile.forContext(context, null)
    private var inputMode: InputFieldPolicy.InputMode = InputFieldPolicy.InputMode.TEXT
    private var showSuggestionBar: Boolean = true
    private var layer: Layer = Layer.LETTERS
    private var shiftState: ShiftState = ShiftState.ONCE
    private var enterLabel: String = "return"
    private var suggestions: List<String> = emptyList()
    private var highlightCenterSuggestion: Boolean = false
    private var statusBadge: String = "FR · EN"
    private var bottomInsetPx: Int = 0
    private var showKeyPreview: Boolean = true

    // Floating preview bubble drawn in a system overlay window (above the IME, over the app).
    // Pointers currently rendered by the overlay are skipped by the in-keyboard fallback.
    private val previewOverlay = KeyPreviewOverlay(context)
    private val overlayPointerIds = HashSet<Int>()

    /**
     * Transparent, non-touchable strip above the keyboard inside the IME window (see
     * [ImeRootLayout] and MonolithImeService.onComputeInsets). When the parent is an
     * [ImeRootLayout], it draws the key preview and accent popup over everything via
     * [drawFloating], so they can extend above the keys into that strip.
     */
    var headroomView: View? = null

    private fun parentDrawsFloating(): Boolean = parent is ImeRootLayout

    /** Height of the transparent strip above the keyboard. */
    fun previewHeadroomPx(): Int {
        if (profile.isCoverScreen) return 0
        val keyPreview = dp(profile.keyHeightDp) * 1.18f + dp(8f)
        val accentPopup = dp(46f) + dp(10f)
        return max(keyPreview, accentPopup).toInt()
    }

    /** Vertical space above this view, inside the IME window, that floating elements may use. */
    private fun roomAbovePx(): Float = if (parentDrawsFloating()) max(0, top).toFloat() else 0f

    override fun invalidate() {
        super.invalidate()
        // The floating layer is drawn by the parent: refresh its display list too.
        (parent as? ImeRootLayout)?.invalidate()
    }

    private val keys = ArrayList<KeyBox>(40)
    private val suggestionRects = ArrayList<RectF>(3)
    private val letterGridRect = RectF()

    // Active multi-touch state: pointerId -> active KeyBox
    private val activePointers = HashMap<Int, KeyBox>()
    private var lastLetterTapMs: Long = 0L
    private var lastShiftTapMs: Long = 0L

    // Long-press accent popup state
    private var accentHostKey: KeyBox? = null
    private var accentChoices: List<String> = emptyList()
    private var accentSelectedIndex: Int = 0
    private var accentPointerId: Int = -1
    private val accentPopupRect = RectF()
    private val accentItemRects = ArrayList<RectF>()

    // Spacebar 2D trackpad + 2nd-finger selection state
    private var trackpadActive = false
    private var trackpadSelecting = false
    private var trackpadPointerId = -1
    private var trackpadLastX = 0f
    private var trackpadLastY = 0f

    // Contextual top-bar modes (selection actions, smart paste pill, bulk-delete undo)
    private var hasActiveSelection = false
    private var smartPasteLabel: String? = null
    private var undoEditLabel: String? = null
    private val editActionRects = ArrayList<RectF>(4)
    private val smartPasteRect = RectF()

    // Backspace repeat & continuous swipe-left word-delete state
    private var backspacePointerId = -1
    private var backspaceStartX = 0f
    private var backspaceLastStepX = 0f
    private var backspaceSwipedWord = false
    private var backspaceRepeating = false

    // Top suggestion-bar tap vs deliberate swipe-down-to-dismiss state
    private var barPointerId = -1
    private var barStartX = 0f
    private var barStartY = 0f
    private var barSwipedDismiss = false

    private val handler = Handler(Looper.getMainLooper())
    private var pendingLongPress: Runnable? = null
    private val backspaceRepeatRunnable = object : Runnable {
        override fun run() {
            if (backspacePointerId != -1 && !backspaceSwipedWord) {
                backspaceRepeating = true
                haptics.trigger(HapticFeedback.Kind.BACKSPACE)
                listener.onBackspace()
                handler.postDelayed(this, 58L)
            }
        }
    }

    private val density = resources.displayMetrics.density

    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.2f * density
    }
    private val iconStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.85f * density
        strokeJoin = Paint.Join.ROUND
        strokeCap = Paint.Cap.ROUND
    }
    private val iconFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL_AND_STROKE
        strokeWidth = 0.8f * density
        strokeJoin = Paint.Join.ROUND
        strokeCap = Paint.Cap.ROUND
    }
    private val iconPath = Path()
    private val keyTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = MonolithFonts.sansRegular(context)
    }
    private val funcTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = MonolithFonts.sansMedium(context)
    }
    private val suggestionPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = MonolithFonts.sansRegular(context)
    }
    private val suggestionBoldPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = MonolithFonts.sansMedium(context)
    }
    private val hintPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = MonolithFonts.sansRegular(context)
        textSize = sp(10.5f)
    }

    private fun dp(v: Float): Float = v * density
    private fun sp(v: Float): Float =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, v, resources.displayMetrics)

    private fun currentPalette(): Palette {
        val uiModeMgr = context.getSystemService(Context.UI_MODE_SERVICE) as? UiModeManager
        val night = when (uiModeMgr?.nightMode) {
            UiModeManager.MODE_NIGHT_YES -> true
            UiModeManager.MODE_NIGHT_NO -> false
            else -> (resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) ==
                Configuration.UI_MODE_NIGHT_YES
        }
        return if (night) darkPalette else lightPalette
    }

    fun updateProfile(newProfile: DisplayProfile, bottomInset: Int = bottomInsetPx) {
        profile = newProfile
        bottomInsetPx = bottomInset
        requestLayout()
        headroomView?.requestLayout()
        if (width > 0) {
            rebuildKeys(width)
            invalidate()
        }
    }

    fun setShiftState(state: ShiftState) {
        if (shiftState != state) {
            shiftState = state
            if (width > 0) rebuildKeys(width)
            invalidate()
        }
    }

    fun getShiftState(): ShiftState = shiftState

    fun setEnterLabel(label: String) {
        enterLabel = label
        if (width > 0) rebuildKeys(width)
        invalidate()
    }

    fun setSuggestions(items: List<String>, highlightCenter: Boolean = false) {
        suggestions = items.take(3)
        highlightCenterSuggestion = highlightCenter
        invalidate()
    }

    fun setHasActiveSelection(active: Boolean) {
        if (hasActiveSelection != active) {
            hasActiveSelection = active
            invalidate()
        }
    }

    fun setSmartPasteLabel(label: String?) {
        if (smartPasteLabel != label) {
            smartPasteLabel = label
            invalidate()
        }
    }

    fun setUndoEditLabel(label: String?) {
        if (undoEditLabel != label) {
            undoEditLabel = label
            invalidate()
        }
    }

    fun setStatusBadge(badge: String) {
        statusBadge = badge
        invalidate()
    }

    fun setShowKeyPreview(enabled: Boolean) {
        if (showKeyPreview != enabled) headroomView?.requestLayout()
        showKeyPreview = enabled
        if (!enabled) dismissKeyPreviews()
    }

    private fun previewEnabled(): Boolean =
        showKeyPreview && !profile.isCoverScreen && !isNumericPad()

    /**
     * Shows the floating preview for [pointerId] above [key] in a system overlay window so it
     * floats over the app instead of being clipped by the keyboard. Falls back to the
     * in-keyboard bubble (drawn by [drawKeyPreview]) when the overlay is unavailable or when
     * there is no headroom above the key on this display.
     */
    private fun updateKeyPreview(pointerId: Int, key: KeyBox?) {
        if (!previewEnabled() || key == null || key.isFunctional || key.code == "SPACE") {
            dismissKeyPreview(pointerId)
            return
        }
        if (showOverlayBubble(pointerId, key)) {
            overlayPointerIds.add(pointerId)
        } else {
            dismissKeyPreview(pointerId)
        }
    }

    private fun showOverlayBubble(pointerId: Int, key: KeyBox): Boolean {
        if (!isAttachedToWindow || !previewOverlay.isAvailable()) return false

        val pal = currentPalette()
        val popW = key.rect.width() * 1.28f
        val popH = key.rect.height() * 1.18f
        val minCx = popW / 2f + dp(4f)
        val maxCx = max(minCx, width - popW / 2f - dp(4f))
        val cx = key.rect.centerX().coerceIn(minCx, maxCx)

        val loc = IntArray(2)
        getLocationOnScreen(loc)
        val left = (loc[0] + cx - popW / 2f).toInt()
        val top = (loc[1] + key.rect.top - dp(4f) - popH).toInt()
        // Never slide the bubble under the finger: without headroom, use the in-keyboard fallback.
        if (top < dp(2f)) return false

        val style = KeyPreviewOverlay.Style(
            bg = pal.popupBg,
            border = pal.popupBorder,
            text = pal.keyText,
            textSizePx = sp(profile.keyTextSizeSp * 1.22f),
            cornerPx = dp(8f),
            strokePx = 1.2f * density,
            shadowPx = dp(2f)
        )
        return previewOverlay.show(this, pointerId, key.label, left, top, popW.toInt(), popH.toInt(), style)
    }

    private fun dismissKeyPreview(pointerId: Int) {
        overlayPointerIds.remove(pointerId)
        previewOverlay.hide(pointerId)
    }

    /** Removes every floating preview bubble (key release, window hide, detach). */
    fun dismissKeyPreviews() {
        overlayPointerIds.clear()
        previewOverlay.hideAll()
    }

    override fun onDetachedFromWindow() {
        dismissKeyPreviews()
        super.onDetachedFromWindow()
    }


    fun setInputMode(mode: InputFieldPolicy.InputMode, showBar: Boolean) {
        val barChanged = (showSuggestionBar != showBar)
        val modeChanged = (inputMode != mode)
        inputMode = mode
        showSuggestionBar = showBar
        if (modeChanged || layer != Layer.LETTERS) {
            layer = Layer.LETTERS
        }
        if (barChanged) {
            requestLayout()
        }
        if (width > 0) {
            rebuildKeys(width)
            invalidate()
        }
    }

    private fun isNumericPad(): Boolean =
        inputMode == InputFieldPolicy.InputMode.NUMBER ||
            inputMode == InputFieldPolicy.InputMode.DATETIME ||
            inputMode == InputFieldPolicy.InputMode.PHONE

    private fun activeBarHeightPx(): Float =
        if (showSuggestionBar) dp(profile.suggestionBarHeightDp) else 0f

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val w = MeasureSpec.getSize(widthMeasureSpec)
        val totalHeight = (
            activeBarHeightPx() +
                dp(profile.topPaddingDp) +
                4f * dp(profile.keyHeightDp) +
                3f * dp(profile.rowGapDp) +
                dp(profile.bottomPaddingDp) +
                bottomInsetPx
            ).toInt()
        setMeasuredDimension(w, totalHeight)
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        rebuildKeys(w)
    }

    private fun rebuildKeys(viewWidth: Int) {
        keys.clear()
        suggestionRects.clear()
        if (viewWidth <= 0) return

        val barH = activeBarHeightPx()
        if (showSuggestionBar) {
            val slotW = viewWidth / 3f
            for (i in 0 until 3) {
                suggestionRects.add(RectF(i * slotW, 0f, (i + 1) * slotW, barH))
            }
        }

        val padX = dp(profile.horizontalPaddingDp)
        val gapX = dp(profile.keyGapDp)
        val gapY = dp(profile.rowGapDp)
        val keyH = dp(profile.keyHeightDp)
        val usableW = viewWidth - 2f * padX
        val row0Top = barH + dp(profile.topPaddingDp)

        if (isNumericPad()) {
            letterGridRect.set(padX, row0Top, viewWidth - padX, row0Top + 4f * keyH + 3f * gapY)
            buildNumericPad(padX, row0Top, usableW, keyH, gapX, gapY)
            return
        }

        val unitW = (usableW - 9f * gapX) / 10f
        letterGridRect.set(padX, row0Top, viewWidth - padX, row0Top + 3f * keyH + 2f * gapY)

        when (layer) {
            Layer.LETTERS -> buildLetterRows(padX, row0Top, usableW, unitW, keyH, gapX, gapY)
            Layer.SYMBOLS_1 -> buildSymbolRows(
                padX, row0Top, usableW, unitW, keyH, gapX, gapY,
                row0 = listOf("1", "2", "3", "4", "5", "6", "7", "8", "9", "0"),
                row1 = listOf("-", "/", ":", ";", "(", ")", "€", "&", "@", "\""),
                row2 = listOf(".", ",", "?", "!", "'"),
                toggleCode = "SYM2",
                toggleLabel = "#+="
            )
            Layer.SYMBOLS_2 -> buildSymbolRows(
                padX, row0Top, usableW, unitW, keyH, gapX, gapY,
                row0 = listOf("[", "]", "{", "}", "#", "%", "^", "*", "+", "="),
                row1 = listOf("_", "\\", "|", "~", "<", ">", "$", "£", "¥", "•"),
                row2 = listOf(".", ",", "?", "!", "'"),
                toggleCode = "SYM1",
                toggleLabel = "123"
            )
            Layer.EMOJI -> buildSymbolRows(
                padX, row0Top, usableW, unitW, keyH, gapX, gapY,
                row0 = listOf("😂", "❤️", "👍", "🔥", "🙏", "😊", "😅", "🤔", "👀", "✨"),
                row1 = listOf("🚀", "🎉", "💯", "🙌", "😎", "🤝", "👌", "🤯", "😢", "💪"),
                row2 = listOf("⚡", "🧠", "✅", "❌", "🇫🇷"),
                toggleCode = "ABC",
                toggleLabel = "ABC"
            )
        }

        // Bottom Row (Row 3): [123/ABC] [, or / or @] [   space   ] [.] [return]
        val r3Top = row0Top + 3f * (keyH + gapY)
        val r3Bottom = r3Top + keyH
        val leftSwitchCode = if (layer == Layer.LETTERS) "SYM1" else "ABC"
        val leftSwitchLabel = if (layer == Layer.LETTERS) "123" else "ABC"
        val leftPunct = when (inputMode) {
            InputFieldPolicy.InputMode.URL -> "/"
            InputFieldPolicy.InputMode.EMAIL -> "@"
            else -> ","
        }

        val wSwitch = unitW * 1.65f
        val wPunct = unitW * 1.00f
        val wEnter = unitW * 2.00f
        val wSpace = usableW - (wSwitch + 2f * wPunct + wEnter + 4f * gapX)

        var x = padX
        keys.add(KeyBox(leftSwitchCode, leftSwitchLabel, RectF(x, r3Top, x + wSwitch, r3Bottom), isFunctional = true))
        x += wSwitch + gapX
        keys.add(KeyBox(leftPunct, leftPunct, RectF(x, r3Top, x + wPunct, r3Bottom), isFunctional = true))
        x += wPunct + gapX
        keys.add(KeyBox("SPACE", statusBadge, RectF(x, r3Top, x + wSpace, r3Bottom), isFunctional = false))
        x += wSpace + gapX
        keys.add(KeyBox(".", ".", RectF(x, r3Top, x + wPunct, r3Bottom), isFunctional = true))
        x += wPunct + gapX
        keys.add(
            KeyBox(
                "ENTER", enterLabel, RectF(x, r3Top, padX + usableW, r3Bottom),
                isFunctional = true, isPrimaryAccent = true
            )
        )
    }

    private fun buildNumericPad(
        padX: Float, row0Top: Float, usableW: Float, keyH: Float, gapX: Float, gapY: Float
    ) {
        val colGap = gapX * 1.35f
        val colW = (usableW - 3f * colGap) / 4f

        val rows: List<List<Triple<String, String, Boolean>>> = when (inputMode) {
            InputFieldPolicy.InputMode.PHONE -> listOf(
                listOf(Triple("SYM:1", "1", false), Triple("SYM:2", "2", false), Triple("SYM:3", "3", false), Triple("SYM:-", "-", true)),
                listOf(Triple("SYM:4", "4", false), Triple("SYM:5", "5", false), Triple("SYM:6", "6", false), Triple("SYM:+", "+", true)),
                listOf(Triple("SYM:7", "7", false), Triple("SYM:8", "8", false), Triple("SYM:9", "9", false), Triple("BACKSPACE", "⌫", true)),
                listOf(Triple("SYM:*", "*", true), Triple("SYM:0", "0", false), Triple("SYM:#", "#", true), Triple("ENTER", enterLabel, true))
            )
            InputFieldPolicy.InputMode.DATETIME -> listOf(
                listOf(Triple("SYM:1", "1", false), Triple("SYM:2", "2", false), Triple("SYM:3", "3", false), Triple("SYM:/", "/", true)),
                listOf(Triple("SYM:4", "4", false), Triple("SYM:5", "5", false), Triple("SYM:6", "6", false), Triple("SYM::", ":", true)),
                listOf(Triple("SYM:7", "7", false), Triple("SYM:8", "8", false), Triple("SYM:9", "9", false), Triple("BACKSPACE", "⌫", true)),
                listOf(Triple("SYM:-", "-", true), Triple("SYM:0", "0", false), Triple("SYM:.", ".", true), Triple("ENTER", enterLabel, true))
            )
            else -> listOf(
                listOf(Triple("SYM:1", "1", false), Triple("SYM:2", "2", false), Triple("SYM:3", "3", false), Triple("SYM:-", "-", true)),
                listOf(Triple("SYM:4", "4", false), Triple("SYM:5", "5", false), Triple("SYM:6", "6", false), Triple("SYM:,", ",", true)),
                listOf(Triple("SYM:7", "7", false), Triple("SYM:8", "8", false), Triple("SYM:9", "9", false), Triple("BACKSPACE", "⌫", true)),
                listOf(Triple("SYM:.", ".", true), Triple("SYM:0", "0", false), Triple("SPACE", "␣", true), Triple("ENTER", enterLabel, true))
            )
        }

        for (r in rows.indices) {
            val top = row0Top + r * (keyH + gapY)
            val bottom = top + keyH
            for (c in 0 until 4) {
                val (code, label, isFunc) = rows[r][c]
                val left = padX + c * (colW + colGap)
                val right = if (c == 3) padX + usableW else left + colW
                keys.add(
                    KeyBox(
                        code = code,
                        label = label,
                        rect = RectF(left, top, right, bottom),
                        isFunctional = isFunc,
                        isPrimaryAccent = (code == "ENTER")
                    )
                )
            }
        }
    }

    private fun buildLetterRows(
        padX: Float, row0Top: Float, usableW: Float, unitW: Float, keyH: Float, gapX: Float, gapY: Float
    ) {
        val upper = shiftState != ShiftState.OFF
        val r0 = "qwertyuiop"
        val r1 = "asdfghjkl"
        val r2 = "zxcvbnm"

        // Row 0 (10 keys)
        for (i in r0.indices) {
            val left = padX + i * (unitW + gapX)
            val ch = if (upper) r0[i].uppercaseChar() else r0[i]
            keys.add(KeyBox(r0[i].toString(), ch.toString(), RectF(left, row0Top, left + unitW, row0Top + keyH)))
        }

        // Row 1 (10 keys: a..l + apostrophe right of 'l', directly above Backspace)
        val r1Top = row0Top + keyH + gapY
        for (i in r1.indices) {
            val left = padX + i * (unitW + gapX)
            val ch = if (upper) r1[i].uppercaseChar() else r1[i]
            keys.add(KeyBox(r1[i].toString(), ch.toString(), RectF(left, r1Top, left + unitW, r1Top + keyH)))
        }
        val aposLeft = padX + 9 * (unitW + gapX)
        keys.add(KeyBox("'", "'", RectF(aposLeft, r1Top, aposLeft + unitW, r1Top + keyH)))

        // Row 2: [Shift] + 7 letters + [Backspace]
        val r2Top = r1Top + keyH + gapY
        val r2LettersW = 7f * unitW + 6f * gapX
        val r2SideW = (usableW - r2LettersW - 2f * gapX * 1.45f) / 2f
        val shiftLabel = when (shiftState) {
            ShiftState.OFF -> "⇧"
            ShiftState.ONCE -> "⬆"
            ShiftState.CAPS_LOCK -> "⇪"
        }
        keys.add(
            KeyBox(
                "SHIFT", shiftLabel,
                RectF(padX, r2Top, padX + r2SideW, r2Top + keyH),
                isFunctional = true,
                isPrimaryAccent = (shiftState != ShiftState.OFF)
            )
        )
        val r2Start = padX + (usableW - r2LettersW) / 2f
        for (i in r2.indices) {
            val left = r2Start + i * (unitW + gapX)
            val ch = if (upper) r2[i].uppercaseChar() else r2[i]
            keys.add(KeyBox(r2[i].toString(), ch.toString(), RectF(left, r2Top, left + unitW, r2Top + keyH)))
        }
        keys.add(
            KeyBox(
                "BACKSPACE", "⌫",
                RectF(padX + usableW - r2SideW, r2Top, padX + usableW, r2Top + keyH),
                isFunctional = true
            )
        )
    }

    private fun buildSymbolRows(
        padX: Float, row0Top: Float, usableW: Float, unitW: Float, keyH: Float, gapX: Float, gapY: Float,
        row0: List<String>, row1: List<String>, row2: List<String>,
        toggleCode: String, toggleLabel: String
    ) {
        for (i in row0.indices) {
            val left = padX + i * (unitW + gapX)
            keys.add(KeyBox("SYM:${row0[i]}", row0[i], RectF(left, row0Top, left + unitW, row0Top + keyH)))
        }
        val r1Top = row0Top + keyH + gapY
        for (i in row1.indices) {
            val left = padX + i * (unitW + gapX)
            keys.add(KeyBox("SYM:${row1[i]}", row1[i], RectF(left, r1Top, left + unitW, r1Top + keyH)))
        }
        val r2Top = r1Top + keyH + gapY
        val sideW = unitW * 1.45f
        val innerGap = gapX * 1.4f
        val midTotalW = usableW - 2f * sideW - 2f * innerGap
        val midKeyW = (midTotalW - (row2.size - 1) * gapX) / row2.size

        keys.add(KeyBox(toggleCode, toggleLabel, RectF(padX, r2Top, padX + sideW, r2Top + keyH), isFunctional = true))
        var x = padX + sideW + innerGap
        for (s in row2) {
            keys.add(KeyBox("SYM:$s", s, RectF(x, r2Top, x + midKeyW, r2Top + keyH)))
            x += midKeyW + gapX
        }
        keys.add(
            KeyBox(
                "BACKSPACE", "⌫",
                RectF(padX + usableW - sideW, r2Top, padX + usableW, r2Top + keyH),
                isFunctional = true
            )
        )
    }

    override fun onDraw(canvas: Canvas) {
        val pal = currentPalette()
        val r = dp(profile.cornerRadiusDp)

        // Backdrop
        fillPaint.color = pal.bg
        canvas.drawRect(0f, 0f, width.toFloat(), height.toFloat(), fillPaint)

        // Subtle suggestion bar (hidden on numeric/phone/password/url/email modes)
        if (showSuggestionBar) {
            drawSuggestionBar(canvas, pal)
        }

        // Keys
        keyTextPaint.textSize = sp(profile.keyTextSizeSp)
        funcTextPaint.textSize = sp(profile.funcTextSizeSp)

        val pressedKeys = activePointers.values.toSet()

        for (k in keys) {
            val isPressed = k in pressedKeys
            val keyRad = if (k.code == "ENTER" || k.code == "SYM1" || k.code == "ABC") {
                k.rect.height() / 2f  // Pill-shaped Gboard action/Enter/123 keys
            } else {
                r
            }
            // Subtle shadow only on Light theme (Gboard Material You flat style on Dark)
            if (pal.keyShadow != 0) {
                fillPaint.color = pal.keyShadow
                val shadowRect = RectF(k.rect.left, k.rect.top + dp(1.0f), k.rect.right, k.rect.bottom + dp(1.0f))
                canvas.drawRoundRect(shadowRect, keyRad, keyRad, fillPaint)
            }

            // Keycap fill
            fillPaint.color = when {
                k.isPrimaryAccent && (k.code == "ENTER" || k.code == "SHIFT") ->
                    if (isPressed) pal.keyPressed else pal.accent
                k.isFunctional -> if (isPressed) pal.funcPressed else pal.funcBg
                else -> if (isPressed) pal.keyPressed else pal.keyBg
            }
            canvas.drawRoundRect(k.rect, keyRad, keyRad, fillPaint)

            // Label or crisp native Canvas vector icon
            when (k.code) {
                "SHIFT" -> {
                    val iconColor = if (k.isPrimaryAccent) pal.accentText else pal.funcText
                    drawShiftIcon(canvas, k.rect, iconColor, shiftState)
                }
                "BACKSPACE" -> {
                    drawBackspaceIcon(canvas, k.rect, pal.funcText)
                }
                "ENTER" -> {
                    drawEnterIcon(canvas, k.rect, pal.accentText, enterLabel)
                }
                else -> {
                    val paint = if (k.isFunctional || k.code == "SPACE") funcTextPaint else keyTextPaint
                    paint.color = when {
                        k.code == "SPACE" -> pal.hintText
                        k.isFunctional -> pal.funcText
                        else -> pal.keyText
                    }
                    if (k.code == "SPACE") {
                        paint.textSize = sp(if (isNumericPad()) 18f else if (trackpadActive) 12.5f else 12f)
                    } else if (k.isFunctional) {
                        paint.textSize = sp(if (isNumericPad()) profile.funcTextSizeSp * 1.12f else profile.funcTextSizeSp)
                    } else {
                        paint.textSize = sp(if (isNumericPad()) profile.keyTextSizeSp * 1.15f else profile.keyTextSizeSp)
                    }

                    val label = if (k.code == "SPACE" && trackpadActive && !isNumericPad()) "◀   cursor   ▶" else k.label
                    val baseline = k.rect.centerY() - (paint.descent() + paint.ascent()) / 2f
                    canvas.drawText(label, k.rect.centerX(), baseline, paint)
                }
            }

            // Tiny corner accent dot indicator for primary accented letters (very subtle)
            if (!isNumericPad() && layer == Layer.LETTERS && k.code.length == 1 && k.code[0] in "eaoiucn") {
                fillPaint.color = pal.hintText
                fillPaint.alpha = 110
                canvas.drawCircle(k.rect.right - dp(5f), k.rect.top + dp(5f), dp(1.3f), fillPaint)
                fillPaint.alpha = 255
            }
        }

        // Inside an ImeRootLayout the parent draws the floating layer over everything (so it
        // can rise above the keys); otherwise draw it here, clipped to the keyboard.
        if (!parentDrawsFloating()) drawFloating(canvas)
    }

    /**
     * Key preview bubbles and the long-press accent popup, in this view's coordinates.
     * They may extend above y = 0 by up to [roomAbovePx].
     */
    fun drawFloating(canvas: Canvas) {
        val pal = currentPalette()
        // Floating key preview bubble on single letter tap (when accent popup is not active).
        // Keys already shown by the overlay window are skipped so a bubble is never duplicated.
        if (showKeyPreview && accentHostKey == null && !profile.isCoverScreen && !isNumericPad()) {
            for ((pid, k) in activePointers) {
                if (pid in overlayPointerIds) continue
                if (!k.isFunctional && k.code != "SPACE") {
                    drawKeyPreview(canvas, k, pal)
                }
            }
        }

        // Long-press accent popup pill (iOS style)
        if (accentHostKey != null && accentChoices.isNotEmpty()) {
            drawAccentPopup(canvas, pal)
        }
    }

    private fun drawShiftIcon(canvas: Canvas, rect: RectF, color: Int, state: ShiftState) {
        val cx = rect.centerX()
        val cy = rect.centerY() - if (state == ShiftState.CAPS_LOCK) dp(1.5f) else 0f
        val s = min(rect.width(), rect.height()) * 0.21f

        iconPath.reset()
        iconPath.moveTo(cx, cy - s * 1.02f)
        iconPath.lineTo(cx - s * 1.02f, cy + s * 0.08f)
        iconPath.lineTo(cx - s * 0.44f, cy + s * 0.08f)
        iconPath.lineTo(cx - s * 0.44f, cy + s * 0.86f)
        iconPath.lineTo(cx + s * 0.44f, cy + s * 0.86f)
        iconPath.lineTo(cx + s * 0.44f, cy + s * 0.08f)
        iconPath.lineTo(cx + s * 1.02f, cy + s * 0.08f)
        iconPath.close()

        if (state == ShiftState.OFF) {
            iconStrokePaint.color = color
            iconStrokePaint.strokeWidth = dp(1.85f)
            canvas.drawPath(iconPath, iconStrokePaint)
        } else {
            iconFillPaint.color = color
            canvas.drawPath(iconPath, iconFillPaint)
            if (state == ShiftState.CAPS_LOCK) {
                val barY = cy + s * 1.24f
                iconStrokePaint.color = color
                iconStrokePaint.strokeWidth = dp(2.1f)
                canvas.drawLine(cx - s * 0.56f, barY, cx + s * 0.56f, barY, iconStrokePaint)
            }
        }
    }

    private fun drawBackspaceIcon(canvas: Canvas, rect: RectF, color: Int) {
        val cx = rect.centerX()
        val cy = rect.centerY()
        val s = min(rect.width(), rect.height()) * 0.20f
        val w = s * 1.22f
        val h = s * 0.80f

        iconPath.reset()
        iconPath.moveTo(cx - w, cy)
        iconPath.lineTo(cx - w * 0.38f, cy - h)
        iconPath.lineTo(cx + w, cy - h)
        iconPath.lineTo(cx + w, cy + h)
        iconPath.lineTo(cx - w * 0.38f, cy + h)
        iconPath.close()

        iconStrokePaint.color = color
        iconStrokePaint.strokeWidth = dp(1.75f)
        canvas.drawPath(iconPath, iconStrokePaint)

        // Crisp '×' centered in the right body of the key
        val xCx = cx + w * 0.24f
        val xr = h * 0.40f
        canvas.drawLine(xCx - xr, cy - xr, xCx + xr, cy + xr, iconStrokePaint)
        canvas.drawLine(xCx - xr, cy + xr, xCx + xr, cy - xr, iconStrokePaint)
    }

    private fun drawEnterIcon(canvas: Canvas, rect: RectF, color: Int, actionLabel: String) {
        val cx = rect.centerX()
        val cy = rect.centerY()
        val s = min(rect.width(), rect.height()) * 0.20f
        iconStrokePaint.color = color
        iconStrokePaint.strokeWidth = dp(2.0f)

        when (actionLabel) {
            "search" -> {
                val r = s * 0.68f
                val ox = cx - s * 0.18f
                val oy = cy - s * 0.18f
                canvas.drawCircle(ox, oy, r, iconStrokePaint)
                canvas.drawLine(ox + r * 0.72f, oy + r * 0.72f, ox + r * 1.48f, oy + r * 1.48f, iconStrokePaint)
            }
            "done" -> {
                iconPath.reset()
                iconPath.moveTo(cx - s * 0.85f, cy + s * 0.05f)
                iconPath.lineTo(cx - s * 0.22f, cy + s * 0.68f)
                iconPath.lineTo(cx + s * 0.92f, cy - s * 0.58f)
                canvas.drawPath(iconPath, iconStrokePaint)
            }
            "send" -> {
                iconPath.reset()
                iconPath.moveTo(cx - s * 0.92f, cy - s * 0.78f)
                iconPath.lineTo(cx + s * 0.98f, cy)
                iconPath.lineTo(cx - s * 0.92f, cy + s * 0.78f)
                iconPath.lineTo(cx - s * 0.52f, cy)
                iconPath.close()
                iconFillPaint.color = color
                canvas.drawPath(iconPath, iconFillPaint)
            }
            "next", "go" -> {
                val left = cx - s * 0.85f
                val right = cx + s * 0.85f
                canvas.drawLine(left, cy, right, cy, iconStrokePaint)
                iconPath.reset()
                iconPath.moveTo(right - s * 0.55f, cy - s * 0.55f)
                iconPath.lineTo(right, cy)
                iconPath.lineTo(right - s * 0.55f, cy + s * 0.55f)
                canvas.drawPath(iconPath, iconStrokePaint)
            }
            else -> {
                // Classic bent return arrow ↵
                val right = cx + s * 0.88f
                val left = cx - s * 0.86f
                val top = cy - s * 0.55f
                val midY = cy + s * 0.22f
                iconPath.reset()
                iconPath.moveTo(right, top)
                iconPath.lineTo(right, midY)
                iconPath.lineTo(left, midY)
                canvas.drawPath(iconPath, iconStrokePaint)

                iconPath.reset()
                iconPath.moveTo(left + s * 0.50f, midY - s * 0.48f)
                iconPath.lineTo(left, midY)
                iconPath.lineTo(left + s * 0.50f, midY + s * 0.48f)
                canvas.drawPath(iconPath, iconStrokePaint)
            }
        }
    }

    private fun drawSuggestionBar(canvas: Canvas, pal: Palette) {
        val barH = dp(profile.suggestionBarHeightDp)
        fillPaint.color = pal.barBg
        canvas.drawRect(0f, 0f, width.toFloat(), barH, fillPaint)

        suggestionPaint.textSize = sp(profile.suggestionTextSizeSp)
        suggestionBoldPaint.textSize = sp(profile.suggestionTextSizeSp)

        // 1. Trackpad mode banner
        if (trackpadActive) {
            val msg = if (trackpadSelecting) "SELECTING · DRAG TO EXTEND" else "TRACKPAD · TAP 2ND FINGER TO SELECT"
            suggestionBoldPaint.color = if (trackpadSelecting) pal.accent else pal.hintText
            suggestionBoldPaint.textSize = sp(11.5f)
            val baseline = barH / 2f - (suggestionBoldPaint.descent() + suggestionBoldPaint.ascent()) / 2f
            canvas.drawText(msg, width / 2f, baseline, suggestionBoldPaint)
            return
        }

        // 2. Contextual Selection Edit Bar: Cut | Copy | Paste | All
        if (hasActiveSelection) {
            val labels = arrayOf("Cut", "Copy", "Paste", "All")
            val slotW = width.toFloat() / labels.size
            editActionRects.clear()
            val divPad = dp(9f)
            for (i in labels.indices) {
                val r = RectF(i * slotW, 0f, (i + 1) * slotW, barH)
                editActionRects.add(r)
                if (i > 0) {
                    fillPaint.color = pal.barDivider
                    canvas.drawRect(r.left - dp(0.5f), divPad, r.left + dp(0.5f), barH - divPad, fillPaint)
                }
                val p = if (i == 1) suggestionBoldPaint else suggestionPaint
                p.color = if (i == 1) pal.accent else pal.keyText
                val baseline = r.centerY() - (p.descent() + p.ascent()) / 2f
                canvas.drawText(labels[i], r.centerX(), baseline, p)
            }
            return
        }

        // 3. Bulk-delete / cut Undo chip
        val undoLabel = undoEditLabel
        if (undoLabel != null) {
            val padH = dp(14f)
            val padV = dp(5f)
            val textW = suggestionBoldPaint.measureText(undoLabel)
            val pillW = (textW + dp(28f)).coerceAtMost(width - padH * 2)
            val cx = width / 2f
            smartPasteRect.set(cx - pillW / 2f, padV, cx + pillW / 2f, barH - padV)
            fillPaint.color = pal.keyBg
            canvas.drawRoundRect(smartPasteRect, dp(16f), dp(16f), fillPaint)
            strokePaint.color = pal.barDivider
            canvas.drawRoundRect(smartPasteRect, dp(16f), dp(16f), strokePaint)
            suggestionBoldPaint.color = pal.accent
            val baseline = smartPasteRect.centerY() - (suggestionBoldPaint.descent() + suggestionBoldPaint.ascent()) / 2f
            canvas.drawText(undoLabel, smartPasteRect.centerX(), baseline, suggestionBoldPaint)
            return
        }

        // 4. 1-Tap Smart Paste Pill (when clipboard has a recent clip)
        val pasteLabel = smartPasteLabel
        if (pasteLabel != null) {
            val padH = dp(14f)
            val padV = dp(5f)
            val textW = suggestionPaint.measureText(pasteLabel)
            val pillW = (textW + dp(28f)).coerceAtMost(width - padH * 2)
            val cx = width / 2f
            smartPasteRect.set(cx - pillW / 2f, padV, cx + pillW / 2f, barH - padV)
            fillPaint.color = pal.keyBg
            canvas.drawRoundRect(smartPasteRect, dp(16f), dp(16f), fillPaint)
            strokePaint.color = pal.barDivider
            canvas.drawRoundRect(smartPasteRect, dp(16f), dp(16f), strokePaint)
            suggestionPaint.color = pal.keyText
            val baseline = smartPasteRect.centerY() - (suggestionPaint.descent() + suggestionPaint.ascent()) / 2f
            canvas.drawText(pasteLabel, smartPasteRect.centerX(), baseline, suggestionPaint)
            return
        }

        // 5. Normal 3-slot autocorrect / next-word suggestions
        fillPaint.color = pal.barDivider
        val divPad = dp(8f)
        if (suggestionRects.size == 3) {
            canvas.drawRect(suggestionRects[0].right - dp(0.5f), divPad, suggestionRects[0].right + dp(0.5f), barH - divPad, fillPaint)
            canvas.drawRect(suggestionRects[1].right - dp(0.5f), divPad, suggestionRects[1].right + dp(0.5f), barH - divPad, fillPaint)
        }

        for (i in 0 until min(3, suggestions.size)) {
            val rect = suggestionRects[i]
            val text = suggestions[i]
            val isHighlighted = (i == 1 && highlightCenterSuggestion)
            val p = if (isHighlighted) suggestionBoldPaint else suggestionPaint
            p.color = if (isHighlighted) pal.accent else pal.keyText
            val baseline = rect.centerY() - (p.descent() + p.ascent()) / 2f
            canvas.drawText(text, rect.centerX(), baseline, p)
        }
    }

    private fun drawKeyPreview(canvas: Canvas, k: KeyBox, pal: Palette) {
        val popW = k.rect.width() * 1.28f
        val popH = k.rect.height() * 1.18f
        val cx = k.rect.centerX().coerceIn(popW / 2f + dp(4f), width - popW / 2f - dp(4f))
        val gap = dp(4f)
        val above = k.rect.top - gap - popH
        // The transparent headroom strip above the keyboard (roomAbovePx) keeps the bubble
        // above the finger for the top row. Only without it does it flip below the key.
        val top = if (above >= dp(2f) - roomAbovePx()) above else k.rect.bottom + gap
        val rect = RectF(cx - popW / 2f, top, cx + popW / 2f, top + popH)
        val rad = dp(8f)

        fillPaint.color = pal.popupBg
        canvas.drawRoundRect(rect, rad, rad, fillPaint)
        strokePaint.color = pal.popupBorder
        canvas.drawRoundRect(rect, rad, rad, strokePaint)

        keyTextPaint.color = pal.keyText
        keyTextPaint.textSize = sp(profile.keyTextSizeSp * 1.22f)
        val baseline = rect.centerY() - (keyTextPaint.descent() + keyTextPaint.ascent()) / 2f
        canvas.drawText(k.label, rect.centerX(), baseline, keyTextPaint)
    }

    private fun drawAccentPopup(canvas: Canvas, pal: Palette) {
        val rad = dp(10f)
        fillPaint.color = pal.popupBg
        canvas.drawRoundRect(accentPopupRect, rad, rad, fillPaint)
        strokePaint.color = pal.popupBorder
        canvas.drawRoundRect(accentPopupRect, rad, rad, strokePaint)

        val hasMultiChar = accentChoices.any { it.length > 1 }
        keyTextPaint.textSize = if (hasMultiChar) sp(14f) else sp(profile.keyTextSizeSp * 0.96f)
        for (i in accentChoices.indices) {
            val itemRect = accentItemRects[i]
            val selected = (i == accentSelectedIndex)
            if (selected) {
                fillPaint.color = pal.accent
                val hiRect = RectF(itemRect.left + dp(2f), itemRect.top + dp(3f), itemRect.right - dp(2f), itemRect.bottom - dp(3f))
                canvas.drawRoundRect(hiRect, dp(7f), dp(7f), fillPaint)
            }
            keyTextPaint.color = if (selected) pal.accentText else pal.keyText
            val baseline = itemRect.centerY() - (keyTextPaint.descent() + keyTextPaint.ascent()) / 2f
            canvas.drawText(accentChoices[i], itemRect.centerX(), baseline, keyTextPaint)
        }
    }

    private fun resolveLongPressChoices(host: KeyBox): List<String>? {
        if (host.code == "." && (inputMode == InputFieldPolicy.InputMode.URL || inputMode == InputFieldPolicy.InputMode.EMAIL)) {
            return DOMAIN_TLDS
        }
        if (inputMode == InputFieldPolicy.InputMode.PHONE) {
            return when (host.code) {
                "SYM:0" -> listOf("+")
                "SYM:*" -> listOf("(", ")", ",", ";")
                else -> null
            }
        }
        if (host.code.length == 1) {
            return ACCENTS_MAP[host.code[0]]
        }
        return null
    }

    private fun openAccentPopup(host: KeyBox, pointerId: Int) {
        val rawAccents = resolveLongPressChoices(host) ?: return
        dismissKeyPreview(pointerId)  // The accent pill replaces the single-key bubble
        val upper = shiftState != ShiftState.OFF && host.code.length == 1 && host.code[0] in 'a'..'z'
        accentChoices = if (upper) rawAccents.map { it.uppercase() } else rawAccents
        accentHostKey = host
        accentPointerId = pointerId
        accentSelectedIndex = 0  // Most frequent French accent (or .com for URL/Email) pre-selected

        val isWideChip = accentChoices.any { it.length > 1 }
        val maxPopupW = max(dp(120f), width - dp(16f))
        val preferredItemW = if (isWideChip) dp(52f) else dp(38f)
        val itemW = min(preferredItemW, (maxPopupW - dp(8f)) / accentChoices.size)
        val itemH = dp(46f)
        val totalW = itemW * accentChoices.size + dp(8f)
        val left = (host.rect.centerX() - totalW / 2f).coerceIn(dp(4f), max(dp(4f), width - totalW - dp(4f)))
        val bottom = host.rect.top - dp(6f)
        val top = max(dp(2f) - roomAbovePx(), bottom - itemH)
        accentPopupRect.set(left, top, left + totalW, top + itemH)

        accentItemRects.clear()
        for (i in accentChoices.indices) {
            val l = left + dp(4f) + i * itemW
            accentItemRects.add(RectF(l, top, l + itemW, top + itemH))
        }

        haptics.trigger(HapticFeedback.Kind.ACCENT_POPUP)
        invalidate()
    }

    private fun closeAccentPopup() {
        accentHostKey = null
        accentChoices = emptyList()
        accentPointerId = -1
        accentItemRects.clear()
    }

    private fun findKeyAt(x: Float, y: Float): KeyBox? {
        for (k in keys) {
            if (k.rect.contains(x, y)) return k
        }
        // Forgiving nearest-key lookup inside keyboard area (prevents dead gaps between keys!)
        if (y < activeBarHeightPx()) return null
        var best: KeyBox? = null
        var bestDist = Float.MAX_VALUE
        for (k in keys) {
            val cx = x.coerceIn(k.rect.left, k.rect.right)
            val cy = y.coerceIn(k.rect.top, k.rect.bottom)
            val dx = x - cx
            val dy = y - cy
            val d2 = dx * dx + dy * dy
            if (d2 < bestDist) {
                bestDist = d2
                best = k
            }
        }
        val bottomRowTop = keys.maxOfOrNull { it.rect.top } ?: 0f
        val maxDistPx = if (y >= bottomRowTop) dp(44f) else dp(24f)
        return if (bestDist <= maxDistPx * maxDistPx) best else null
    }

    override fun onLayout(changed: Boolean, left: Int, top: Int, right: Int, bottom: Int) {
        super.onLayout(changed, left, top, right, bottom)
        if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.Q) {
            val w = right - left
            val h = bottom - top
            if (w > 0 && h > 0) {
                val edgeW = dp(36f).toInt().coerceAtMost(w / 4)
                val exclH = dp(160f).toInt().coerceAtMost(h)
                val exclTop = (h - exclH).coerceAtLeast(0)
                systemGestureExclusionRects = listOf(
                    android.graphics.Rect(0, exclTop, edgeW, h),
                    android.graphics.Rect(w - edgeW, exclTop, w, h)
                )
            }
        }
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        val action = event.actionMasked
        val idx = event.actionIndex
        val pid = event.getPointerId(idx)
        val x = event.getX(idx)
        val y = event.getY(idx)

        when (action) {
            MotionEvent.ACTION_DOWN, MotionEvent.ACTION_POINTER_DOWN -> {
                // iOS 2nd-finger tap while in Spacebar Trackpad toggles selection mode!
                if (trackpadActive && action == MotionEvent.ACTION_POINTER_DOWN && pid != trackpadPointerId) {
                    trackpadSelecting = !trackpadSelecting
                    haptics.trigger(HapticFeedback.Kind.ACCENT_POPUP)
                    invalidate()
                    return true
                }

                // Top bar gesture: tap selects suggestion/edit action; deliberate swipe-down dismisses keyboard
                if (showSuggestionBar && y < activeBarHeightPx() && action == MotionEvent.ACTION_DOWN) {
                    barPointerId = pid
                    barStartX = x
                    barStartY = y
                    barSwipedDismiss = false
                    return true
                }

                // Multi-touch rollover: if another letter pointer is still down, commit it immediately!
                if (activePointers.isNotEmpty() && accentHostKey == null && !trackpadActive) {
                    val toCommit = activePointers.entries.toList()
                    for ((oldPid, oldKey) in toCommit) {
                        if (oldKey.code.length == 1 && oldKey.code[0] in 'a'..'z') {
                            cancelPendingLongPress()
                            dismissKeyPreview(oldPid)
                            activePointers.remove(oldPid)
                            commitKey(oldKey, oldKey.rect.centerX(), oldKey.rect.centerY())
                        }
                    }
                }

                val key = findKeyAt(x, y) ?: return true
                activePointers[pid] = key
                cancelPendingLongPress()
                updateKeyPreview(pid, key)

                when (key.code) {
                    "BACKSPACE" -> {
                        backspacePointerId = pid
                        backspaceStartX = x
                        backspaceLastStepX = x
                        backspaceSwipedWord = false
                        backspaceRepeating = false
                        haptics.trigger(HapticFeedback.Kind.BACKSPACE)
                        handler.postDelayed(backspaceRepeatRunnable, 340L)
                    }
                    "SPACE" -> {
                        haptics.trigger(HapticFeedback.Kind.SPACE_OR_ENTER)
                        if (!isNumericPad()) {
                            val r = Runnable {
                                if (activePointers[pid]?.code == "SPACE") {
                                    trackpadActive = true
                                    trackpadSelecting = false
                                    trackpadPointerId = pid
                                    trackpadLastX = x
                                    trackpadLastY = y
                                    haptics.trigger(HapticFeedback.Kind.ACCENT_POPUP)
                                    invalidate()
                                }
                            }
                            pendingLongPress = r
                            handler.postDelayed(r, 220L)
                        }
                    }
                    "SHIFT" -> {
                        haptics.trigger(HapticFeedback.Kind.LETTER)
                        val now = System.currentTimeMillis()
                        if (now - lastShiftTapMs < 320L && shiftState == ShiftState.ONCE) {
                            setShiftState(ShiftState.CAPS_LOCK)
                        } else {
                            setShiftState(if (shiftState == ShiftState.OFF) ShiftState.ONCE else ShiftState.OFF)
                        }
                        lastShiftTapMs = now
                    }
                    "ABC" -> {
                        // Switch back to letters immediately on ACTION_DOWN so edge gestures or
                        // fast thumb rollovers never drop the bottom-left ABC tap.
                        haptics.trigger(HapticFeedback.Kind.LETTER)
                        activePointers.remove(pid)
                        layer = Layer.LETTERS
                        rebuildKeys(width)
                    }
                    else -> {
                        haptics.trigger(
                            if (key.code == "ENTER") HapticFeedback.Kind.SPACE_OR_ENTER else HapticFeedback.Kind.LETTER
                        )
                        // Long-press 123 opens minimalist offline Emoji layer (420ms so deliberate
                        // corner taps on 123 never accidentally trigger Emoji)
                        if (key.code == "SYM1") {
                            val r = Runnable {
                                if (activePointers[pid] == key) {
                                    dismissKeyPreview(pid)
                                    activePointers.remove(pid)
                                    haptics.trigger(HapticFeedback.Kind.ACCENT_POPUP)
                                    layer = Layer.EMOJI
                                    rebuildKeys(width)
                                    invalidate()
                                }
                            }
                            pendingLongPress = r
                            handler.postDelayed(r, 420L)
                        }
                        // Schedule long-press accent / domain / phone popup
                        if (resolveLongPressChoices(key) != null) {
                            val r = Runnable {
                                if (activePointers[pid] == key) {
                                    openAccentPopup(key, pid)
                                }
                            }
                            pendingLongPress = r
                            handler.postDelayed(r, 225L)
                        }
                    }
                }
                invalidate()
                return true
            }

            MotionEvent.ACTION_MOVE -> {
                // 0. Top-bar deliberate downward swipe -> dismiss keyboard
                if (barPointerId != -1) {
                    val pi = event.findPointerIndex(barPointerId)
                    if (pi >= 0 && !barSwipedDismiss) {
                        val dx = event.getX(pi) - barStartX
                        val dy = event.getY(pi) - barStartY
                        if (isTopBarDismissSwipe(dx, dy, dp(32f))) {
                            barSwipedDismiss = true
                            barPointerId = -1
                            haptics.trigger(HapticFeedback.Kind.SPACE_OR_ENTER)
                            listener.onDismissKeyboard()
                        }
                    }
                    return true
                }

                // 1. 2D Trackpad cursor & selection glide (horizontal = chars, vertical = lines)
                if (trackpadActive && trackpadPointerId != -1) {
                    val pi = event.findPointerIndex(trackpadPointerId)
                    if (pi >= 0) {
                        val cx = event.getX(pi)
                        val cy = event.getY(pi)
                        val dx = cx - trackpadLastX
                        val dy = cy - trackpadLastY
                        val stepPx = dp(10f)
                        val stepPy = dp(24f)
                        var moved = false
                        var stepsX = 0
                        var stepsY = 0
                        if (abs(dx) >= stepPx) {
                            stepsX = (dx / stepPx).toInt()
                            trackpadLastX += stepsX * stepPx
                            moved = true
                        }
                        if (abs(dy) >= stepPy) {
                            stepsY = (dy / stepPy).toInt()
                            trackpadLastY += stepsY * stepPy
                            moved = true
                        }
                        if (moved) {
                            haptics.trigger(HapticFeedback.Kind.TRACKPAD_TICK)
                            listener.onMoveCursor(stepsX, stepsY, trackpadSelecting)
                        }
                    }
                    return true
                }

                // 2. Accent popup slide selection
                if (accentHostKey != null && accentPointerId != -1) {
                    val pi = event.findPointerIndex(accentPointerId)
                    if (pi >= 0) {
                        val cx = event.getX(pi)
                        var newIdx = accentSelectedIndex
                        for (i in accentItemRects.indices) {
                            if (cx >= accentItemRects[i].left && cx <= accentItemRects[i].right) {
                                newIdx = i
                                break
                            }
                        }
                        if (cx < accentItemRects.first().left) newIdx = 0
                        if (cx > accentItemRects.last().right) newIdx = accentItemRects.lastIndex
                        if (newIdx != accentSelectedIndex) {
                            accentSelectedIndex = newIdx
                            haptics.trigger(HapticFeedback.Kind.TRACKPAD_TICK)
                            invalidate()
                        }
                    }
                    return true
                }

                // 3. Backspace continuous swipe-left to delete words (with haptic per word)
                if (backspacePointerId != -1) {
                    val pi = event.findPointerIndex(backspacePointerId)
                    if (pi >= 0) {
                        val cx = event.getX(pi)
                        if (!backspaceSwipedWord) {
                            if (cx - backspaceStartX < -dp(36f)) {
                                backspaceSwipedWord = true
                                backspaceLastStepX = cx
                                handler.removeCallbacks(backspaceRepeatRunnable)
                                haptics.trigger(HapticFeedback.Kind.ACCENT_POPUP)
                                listener.onDeleteWord()
                            }
                        } else if (cx - backspaceLastStepX < -dp(28f)) {
                            backspaceLastStepX = cx
                            haptics.trigger(HapticFeedback.Kind.TRACKPAD_TICK)
                            listener.onDeleteWord()
                        }
                    }
                    return true
                }

                return true
            }

            MotionEvent.ACTION_UP, MotionEvent.ACTION_POINTER_UP -> {
                if (pid == barPointerId) {
                    barPointerId = -1
                    val wasSwiped = barSwipedDismiss
                    barSwipedDismiss = false
                    if (!wasSwiped && y <= activeBarHeightPx() + dp(24f)) {
                        handleTopBarTap(barStartX, barStartY)
                    }
                    return true
                }

                cancelPendingLongPress()
                dismissKeyPreview(pid)

                if (pid == trackpadPointerId) {
                    trackpadActive = false
                    trackpadSelecting = false
                    trackpadPointerId = -1
                    activePointers.remove(pid)
                    invalidate()
                    return true
                }

                if (pid == accentPointerId && accentHostKey != null) {
                    val chosen = accentChoices.getOrNull(accentSelectedIndex)
                    closeAccentPopup()
                    activePointers.remove(pid)
                    if (chosen != null) {
                        listener.onDirectText(chosen)
                        if (shiftState == ShiftState.ONCE) setShiftState(ShiftState.OFF)
                    }
                    invalidate()
                    return true
                }

                if (pid == backspacePointerId) {
                    handler.removeCallbacks(backspaceRepeatRunnable)
                    val didSwipeOrRepeat = backspaceSwipedWord || backspaceRepeating
                    backspacePointerId = -1
                    backspaceSwipedWord = false
                    backspaceRepeating = false
                    activePointers.remove(pid)
                    if (!didSwipeOrRepeat) {
                        listener.onBackspace()
                    }
                    invalidate()
                    return true
                }

                val key = activePointers.remove(pid)
                if (key != null && key.code != "SHIFT") {
                    commitKey(key, x, y)
                }
                invalidate()
                return true
            }

            MotionEvent.ACTION_CANCEL -> {
                cancelPendingLongPress()
                handler.removeCallbacks(backspaceRepeatRunnable)
                closeAccentPopup()
                dismissKeyPreviews()
                trackpadActive = false
                trackpadSelecting = false
                trackpadPointerId = -1
                backspacePointerId = -1
                barPointerId = -1
                barSwipedDismiss = false
                activePointers.clear()
                invalidate()
                return true
            }
        }
        return super.onTouchEvent(event)
    }

    private fun handleTopBarTap(x: Float, y: Float) {
        if (hasActiveSelection && editActionRects.size == 4) {
            val actions = arrayOf(
                EditAction.CUT,
                EditAction.COPY,
                EditAction.PASTE,
                EditAction.SELECT_ALL
            )
            for (i in editActionRects.indices) {
                if (editActionRects[i].contains(x, y)) {
                    haptics.trigger(HapticFeedback.Kind.LETTER)
                    listener.onEditAction(actions[i])
                    return
                }
            }
            return
        }
        if (undoEditLabel != null) {
            if (smartPasteRect.contains(x, y)) {
                haptics.trigger(HapticFeedback.Kind.LETTER)
                listener.onEditAction(EditAction.UNDO_EDIT)
            }
            return
        }
        if (smartPasteLabel != null) {
            if (smartPasteRect.contains(x, y)) {
                haptics.trigger(HapticFeedback.Kind.LETTER)
                listener.onSmartPasteTap()
            }
            return
        }
        for (i in suggestionRects.indices) {
            if (suggestionRects[i].contains(x, y) && i < suggestions.size) {
                haptics.trigger(HapticFeedback.Kind.LETTER)
                listener.onSuggestionTap(i, suggestions[i])
                return
            }
        }
    }

    private fun cancelPendingLongPress() {
        pendingLongPress?.let { handler.removeCallbacks(it) }
        pendingLongPress = null
    }

    private fun commitKey(key: KeyBox, touchX: Float, touchY: Float) {
        when {
            key.code == "SPACE" -> listener.onSpace()
            key.code == "ENTER" -> listener.onEnter()
            key.code == "SYM1" -> {
                layer = Layer.SYMBOLS_1
                rebuildKeys(width)
            }
            key.code == "SYM2" -> {
                layer = Layer.SYMBOLS_2
                rebuildKeys(width)
            }
            key.code == "ABC" -> {
                layer = Layer.LETTERS
                rebuildKeys(width)
            }
            key.code.startsWith("SYM:") -> {
                val txt = key.code.removePrefix("SYM:")
                listener.onDirectText(txt)
            }
            key.code == "," || key.code == "." || key.code == "'" || key.code == "/" || key.code == "@" -> {
                listener.onDirectText(key.code)
            }
            key.code.length == 1 && key.code[0] in 'a'..'z' -> {
                val now = System.currentTimeMillis()
                val dt = if (lastLetterTapMs == 0L) 0 else (now - lastLetterTapMs).coerceIn(0L, 5000L).toInt()
                lastLetterTapMs = now
                val normX = ((touchX - letterGridRect.left) / max(1f, letterGridRect.width())).coerceIn(0f, 1f)
                val normY = ((touchY - letterGridRect.top) / max(1f, letterGridRect.height())).coerceIn(0f, 1f)
                val ch = if (shiftState != ShiftState.OFF) key.code[0].uppercaseChar() else key.code[0]
                listener.onLetterTap(ch, normX, normY, dt)
                if (shiftState == ShiftState.ONCE) {
                    setShiftState(ShiftState.OFF)
                }
            }
        }
    }

    companion object {
        internal fun isTopBarDismissSwipe(dx: Float, dy: Float, minDownPx: Float): Boolean =
            dy >= minDownPx && dy > abs(dx) * 1.4f

        private val DOMAIN_TLDS: List<String> = listOf(".com", ".fr", ".md", ".io", ".dev", ".org", ".net")

        // Long-press accents: French daily frequency first (pre-selected), plus Portuguese,
        // Spanish, German, Italian, Nordic & Central European diacritics.
        private val ACCENTS_MAP: Map<Char, List<String>> = mapOf(
            'e' to listOf("é", "è", "ê", "ë", "ę", "ě", "ē", "€"),
            'a' to listOf("à", "â", "ã", "á", "ä", "å", "æ", "ā"),
            'o' to listOf("ô", "õ", "ó", "ò", "ö", "œ", "ø", "ō"),
            'u' to listOf("ù", "û", "ú", "ü", "ū"),
            'i' to listOf("î", "ï", "í", "ì", "ī", "į"),
            'c' to listOf("ç", "ć", "č"),
            'n' to listOf("ñ", "ń", "ň"),
            'y' to listOf("ÿ", "ý"),
            's' to listOf("ß", "ś", "š", "$"),
            'z' to listOf("ž", "ź", "ż"),
            'l' to listOf("ł"),
            'r' to listOf("ř"),
            'd' to listOf("đ", "ď"),
            't' to listOf("ť", "þ"),
            '.' to listOf("…", "?", "!", "¿", "¡", "\""),
            ',' to listOf(";", ":", "«", "»", "-", "_"),
            '\'' to listOf("’", "\"", "«", "»", "`")
        )
    }
}
