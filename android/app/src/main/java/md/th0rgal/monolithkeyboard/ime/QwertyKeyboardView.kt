package md.th0rgal.monolithkeyboard.ime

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

    interface Listener {
        fun onLetterTap(char: Char, normX: Float, normY: Float, dtMs: Int)
        fun onDirectText(text: String)
        fun onSpace()
        fun onBackspace()
        fun onDeleteWord()
        fun onEnter()
        fun onMoveCursor(delta: Int)
        fun onSuggestionTap(index: Int, text: String)
        fun onNextIme()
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

    private val darkPalette = Palette(
        bg = 0xFF141416.toInt(),
        barBg = 0xFF141416.toInt(),
        barDivider = 0xFF26262A.toInt(),
        keyBg = 0xFF343438.toInt(),
        keyPressed = 0xFF525258.toInt(),
        funcBg = 0xFF232327.toInt(),
        funcPressed = 0xFF3A3A40.toInt(),
        keyShadow = 0xFF0A0A0C.toInt(),
        keyText = 0xFFF4F4F5.toInt(),
        funcText = 0xFFD4D4D8.toInt(),
        hintText = 0xFF8A8A94.toInt(),
        accent = 0xFF199E70.toInt(),
        accentText = 0xFFFFFFFF.toInt(),
        popupBg = 0xFF2B2B30.toInt(),
        popupBorder = 0xFF45454C.toInt()
    )

    private val lightPalette = Palette(
        bg = 0xFFD5D8DE.toInt(),
        barBg = 0xFFD5D8DE.toInt(),
        barDivider = 0xFFBEC3CC.toInt(),
        keyBg = 0xFFFFFFFF.toInt(),
        keyPressed = 0xFFE5E7EC.toInt(),
        funcBg = 0xFFB5BAC4.toInt(),
        funcPressed = 0xFF9EA5B2.toInt(),
        keyShadow = 0xFF8C919C.toInt(),
        keyText = 0xFF111318.toInt(),
        funcText = 0xFF1E222B.toInt(),
        hintText = 0xFF6B7280.toInt(),
        accent = 0xFF10855B.toInt(),
        accentText = 0xFFFFFFFF.toInt(),
        popupBg = 0xFFFFFFFF.toInt(),
        popupBorder = 0xFFCBD0D8.toInt()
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

    // Spacebar trackpad state
    private var trackpadActive = false
    private var trackpadPointerId = -1
    private var trackpadLastX = 0f

    // Backspace repeat & swipe-left word-delete state
    private var backspacePointerId = -1
    private var backspaceStartX = 0f
    private var backspaceSwipedWord = false
    private var backspaceRepeating = false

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
        typeface = Typeface.create("sans-serif", Typeface.NORMAL)
    }
    private val funcTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
    }
    private val suggestionPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create("sans-serif", Typeface.NORMAL)
    }
    private val suggestionBoldPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
    }
    private val hintPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create("sans-serif", Typeface.NORMAL)
        textSize = sp(10.5f)
    }

    private fun dp(v: Float): Float = v * density
    private fun sp(v: Float): Float =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, v, resources.displayMetrics)

    private fun currentPalette(): Palette {
        val night = (resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) ==
            Configuration.UI_MODE_NIGHT_YES

        // Exact Gboard Material You Dynamic Light & Dark palette on Android 12–15 (API 31+)
        return try {
            fun sysColor(resId: Int): Int = resources.getColor(resId, context.theme)
            if (night) {
                Palette(
                    bg = sysColor(android.R.color.system_neutral1_900),
                    barBg = sysColor(android.R.color.system_neutral1_900),
                    barDivider = sysColor(android.R.color.system_neutral2_800),
                    keyBg = sysColor(android.R.color.system_neutral2_800),
                    keyPressed = sysColor(android.R.color.system_neutral2_700),
                    funcBg = sysColor(android.R.color.system_accent2_800),
                    funcPressed = sysColor(android.R.color.system_accent2_700),
                    keyShadow = 0x00000000,
                    keyText = sysColor(android.R.color.system_neutral1_50),
                    funcText = sysColor(android.R.color.system_neutral1_100),
                    hintText = sysColor(android.R.color.system_neutral2_300),
                    accent = sysColor(android.R.color.system_accent1_200),
                    accentText = sysColor(android.R.color.system_accent1_900),
                    popupBg = sysColor(android.R.color.system_accent2_700),
                    popupBorder = sysColor(android.R.color.system_neutral2_600)
                )
            } else {
                Palette(
                    bg = sysColor(android.R.color.system_neutral2_50),
                    barBg = sysColor(android.R.color.system_neutral2_50),
                    barDivider = sysColor(android.R.color.system_neutral2_200),
                    keyBg = 0xFFFFFFFF.toInt(),
                    keyPressed = sysColor(android.R.color.system_accent2_100),
                    funcBg = sysColor(android.R.color.system_accent2_100),
                    funcPressed = sysColor(android.R.color.system_accent2_200),
                    keyShadow = 0x18000000,
                    keyText = sysColor(android.R.color.system_neutral1_900),
                    funcText = sysColor(android.R.color.system_neutral1_800),
                    hintText = sysColor(android.R.color.system_neutral2_600),
                    accent = sysColor(android.R.color.system_accent1_200),
                    accentText = sysColor(android.R.color.system_accent1_900),
                    popupBg = 0xFFFFFFFF.toInt(),
                    popupBorder = sysColor(android.R.color.system_neutral2_200)
                )
            }
        } catch (_: Exception) {
            if (night) darkPalette else lightPalette
        }
    }

    fun updateProfile(newProfile: DisplayProfile, bottomInset: Int = bottomInsetPx) {
        profile = newProfile
        bottomInsetPx = bottomInset
        requestLayout()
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

    fun setStatusBadge(badge: String) {
        statusBadge = badge
        invalidate()
    }

    fun setShowKeyPreview(enabled: Boolean) {
        showKeyPreview = enabled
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

        val wSwitch = unitW * 1.50f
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

        // Floating key preview bubble on single letter tap (when accent popup is not active)
        if (showKeyPreview && accentHostKey == null && !profile.isCoverScreen && !isNumericPad()) {
            for (k in pressedKeys) {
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

        // Subtle vertical separators between the 3 slots
        fillPaint.color = pal.barDivider
        val divPad = dp(8f)
        if (suggestionRects.size == 3) {
            canvas.drawRect(suggestionRects[0].right - dp(0.5f), divPad, suggestionRects[0].right + dp(0.5f), barH - divPad, fillPaint)
            canvas.drawRect(suggestionRects[1].right - dp(0.5f), divPad, suggestionRects[1].right + dp(0.5f), barH - divPad, fillPaint)
        }

        suggestionPaint.textSize = sp(profile.suggestionTextSizeSp)
        suggestionBoldPaint.textSize = sp(profile.suggestionTextSizeSp)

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
        val bottom = k.rect.top - dp(4f)
        val top = max(dp(2f), bottom - popH)
        val rect = RectF(cx - popW / 2f, top, cx + popW / 2f, bottom)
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
        val top = max(dp(2f), bottom - itemH)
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
        return if (bestDist <= dp(22f) * dp(22f)) best else null
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        val action = event.actionMasked
        val idx = event.actionIndex
        val pid = event.getPointerId(idx)
        val x = event.getX(idx)
        val y = event.getY(idx)

        when (action) {
            MotionEvent.ACTION_DOWN, MotionEvent.ACTION_POINTER_DOWN -> {
                // Suggestion bar tap?
                if (showSuggestionBar && y < activeBarHeightPx() && action == MotionEvent.ACTION_DOWN) {
                    for (i in suggestionRects.indices) {
                        if (suggestionRects[i].contains(x, y) && i < suggestions.size) {
                            haptics.trigger(HapticFeedback.Kind.LETTER)
                            listener.onSuggestionTap(i, suggestions[i])
                            return true
                        }
                    }
                    return true
                }

                // Multi-touch rollover: if another letter pointer is still down, commit it immediately!
                if (activePointers.isNotEmpty() && accentHostKey == null && !trackpadActive) {
                    val toCommit = activePointers.entries.toList()
                    for ((oldPid, oldKey) in toCommit) {
                        if (oldKey.code.length == 1 && oldKey.code[0] in 'a'..'z') {
                            cancelPendingLongPress()
                            activePointers.remove(oldPid)
                            commitKey(oldKey, oldKey.rect.centerX(), oldKey.rect.centerY())
                        }
                    }
                }

                val key = findKeyAt(x, y) ?: return true
                activePointers[pid] = key
                cancelPendingLongPress()

                when (key.code) {
                    "BACKSPACE" -> {
                        backspacePointerId = pid
                        backspaceStartX = x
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
                                    trackpadPointerId = pid
                                    trackpadLastX = x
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
                    else -> {
                        haptics.trigger(
                            if (key.code == "ENTER") HapticFeedback.Kind.SPACE_OR_ENTER else HapticFeedback.Kind.LETTER
                        )
                        // Long-press 123 opens minimalist offline Emoji layer
                        if (key.code == "SYM1") {
                            val r = Runnable {
                                if (activePointers[pid] == key) {
                                    activePointers.remove(pid)
                                    haptics.trigger(HapticFeedback.Kind.ACCENT_POPUP)
                                    layer = Layer.EMOJI
                                    rebuildKeys(width)
                                    invalidate()
                                }
                            }
                            pendingLongPress = r
                            handler.postDelayed(r, 240L)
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
                // 1. Trackpad cursor glide
                if (trackpadActive && trackpadPointerId != -1) {
                    val pi = event.findPointerIndex(trackpadPointerId)
                    if (pi >= 0) {
                        val cx = event.getX(pi)
                        val dx = cx - trackpadLastX
                        val stepPx = dp(11f)
                        if (abs(dx) >= stepPx) {
                            val steps = (dx / stepPx).toInt()
                            trackpadLastX += steps * stepPx
                            haptics.trigger(HapticFeedback.Kind.TRACKPAD_TICK)
                            listener.onMoveCursor(steps)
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

                // 3. Backspace swipe-left to delete whole word
                if (backspacePointerId != -1 && !backspaceSwipedWord) {
                    val pi = event.findPointerIndex(backspacePointerId)
                    if (pi >= 0) {
                        val dx = event.getX(pi) - backspaceStartX
                        if (dx < -dp(42f)) {
                            backspaceSwipedWord = true
                            handler.removeCallbacks(backspaceRepeatRunnable)
                            haptics.trigger(HapticFeedback.Kind.ACCENT_POPUP)
                            listener.onDeleteWord()
                        }
                    }
                    return true
                }

                return true
            }

            MotionEvent.ACTION_UP, MotionEvent.ACTION_POINTER_UP -> {
                cancelPendingLongPress()

                if (pid == trackpadPointerId) {
                    trackpadActive = false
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
                trackpadActive = false
                trackpadPointerId = -1
                backspacePointerId = -1
                activePointers.clear()
                invalidate()
                return true
            }
        }
        return super.onTouchEvent(event)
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
