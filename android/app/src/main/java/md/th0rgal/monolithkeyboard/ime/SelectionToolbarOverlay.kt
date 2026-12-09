package md.th0rgal.monolithkeyboard.ime

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Typeface
import android.os.Build
import android.provider.Settings
import android.util.Log
import android.view.Display
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager

/**
 * iOS-style floating edit menu shown next to the current text selection, over the app.
 *
 * Android only exposes selection *offsets* to an IME, so this menu appears when the editor
 * reports a selection (which is exactly what a double-tap on a word does) and is positioned with
 * the display-space character bounds published through
 * [android.view.inputmethod.CursorAnchorInfo].
 *
 * The window is touchable but not focusable: taps land on the menu while the editor keeps input
 * focus and the IME keeps its input connection. Requires `SYSTEM_ALERT_WINDOW`; when that is not
 * granted, [show] returns false and the caller simply keeps the keyboard's own edit bar.
 */
class SelectionToolbarOverlay(private val context: Context) {

    enum class Action { CUT, COPY, PASTE, SELECT_ALL }

    data class Style(
        val bg: Int,
        val border: Int,
        val divider: Int,
        val text: Int,
        val pressedBg: Int,
        val textSizePx: Float,
        val cornerPx: Float,
        val strokePx: Float,
        val shadowPx: Float
    )

    private class ToolbarView(context: Context) : View(context) {

        var labels: List<String> = emptyList()
        var style: Style? = null
        var onAction: ((Action) -> Unit)? = null

        private val shadowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
        private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
        private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
        private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            textAlign = Paint.Align.CENTER
            typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
        }
        private val rect = RectF()
        private val shadowRect = RectF()
        private val itemRect = RectF()
        private val itemWidths = ArrayList<Float>(4)
        private var itemHeight: Float = 0f
        private var padH: Float = 0f
        private var padV: Float = 0f
        private var shadow: Float = 0f
        private var contentW: Int = 0
        private var contentH: Int = 0
        private var pressedIndex: Int = -1

        private val density = resources.displayMetrics.density
        private fun dp(v: Float) = v * density

        /** Recomputes the intrinsic size from the current labels + style. */
        fun layoutContent() {
            val s = style ?: return
            textPaint.textSize = s.textSizePx
            padH = dp(6f)
            padV = dp(7f)
            shadow = s.shadowPx
            val itemPadH = dp(13f)
            itemWidths.clear()
            var total = padH * 2f + shadow * 2f
            for (label in labels) {
                val w = textPaint.measureText(label) + itemPadH * 2f
                itemWidths.add(w)
                total += w
            }
            val fm = textPaint.fontMetrics
            itemHeight = (fm.descent - fm.ascent) + padV * 2f
            contentW = total.toInt()
            contentH = (itemHeight + shadow * 2f).toInt()
        }

        override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
            layoutContent()
            setMeasuredDimension(contentW, contentH)
        }

        private fun indexAt(x: Float): Int {
            var left = padH + shadow
            for (i in itemWidths.indices) {
                val right = left + itemWidths[i]
                if (x >= left && x <= right) return i
                left = right
            }
            return -1
        }

        override fun onDraw(canvas: Canvas) {
            val s = style ?: return
            if (itemWidths.isEmpty()) return
            val left = shadow
            val top = shadow
            val right = width - shadow
            val bottom = height - shadow
            rect.set(left, top, right, bottom)

            if (s.shadowPx > 0f) {
                shadowPaint.color = 0x40000000
                shadowRect.set(
                    rect.left - s.shadowPx * 0.35f,
                    rect.top + s.shadowPx,
                    rect.right + s.shadowPx * 0.35f,
                    rect.bottom + s.shadowPx
                )
                canvas.drawRoundRect(shadowRect, s.cornerPx, s.cornerPx, shadowPaint)
            }

            fillPaint.color = s.bg
            canvas.drawRoundRect(rect, s.cornerPx, s.cornerPx, fillPaint)

            strokePaint.color = s.border
            strokePaint.strokeWidth = s.strokePx
            canvas.drawRoundRect(rect, s.cornerPx, s.cornerPx, strokePaint)

            textPaint.color = s.text
            textPaint.textSize = s.textSizePx
            val fm = textPaint.fontMetrics
            val baseline = rect.centerY() - (fm.descent + fm.ascent) / 2f

            var x = padH + shadow
            for (i in itemWidths.indices) {
                val w = itemWidths[i]
                if (i == pressedIndex) {
                    itemRect.set(x, rect.top + dp(3f), x + w, rect.bottom - dp(3f))
                    fillPaint.color = s.pressedBg
                    canvas.drawRoundRect(itemRect, s.cornerPx * 0.6f, s.cornerPx * 0.6f, fillPaint)
                }
                if (i > 0) {
                    strokePaint.color = s.divider
                    strokePaint.strokeWidth = maxOf(1f, s.strokePx * 0.75f)
                    canvas.drawLine(x, rect.top + dp(7f), x, rect.bottom - dp(7f), strokePaint)
                }
                canvas.drawText(labels[i], x + w / 2f, baseline, textPaint)
                x += w
            }
        }

        override fun onTouchEvent(event: MotionEvent): Boolean {
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    pressedIndex = indexAt(event.x)
                    invalidate()
                    return true
                }
                MotionEvent.ACTION_UP -> {
                    val hit = indexAt(event.x)
                    val fire = pressedIndex
                    pressedIndex = -1
                    invalidate()
                    if (fire >= 0 && fire == hit && fire < labels.size) {
                        performClick()
                        onAction?.invoke(Action.values()[fire])
                    }
                    return true
                }
                MotionEvent.ACTION_CANCEL -> {
                    pressedIndex = -1
                    invalidate()
                    return true
                }
            }
            return super.onTouchEvent(event)
        }

        override fun performClick(): Boolean = super.performClick()
    }

    private var toolbar: ToolbarView? = null
    private var windowManager: WindowManager? = null
    private var displayContext: Context? = null
    private var displayContextId: Int = -1
    private var permissionCheckedAtMs: Long = 0L
    private var permissionGranted: Boolean = false

    /** True when the app may draw over other apps (cached for a couple of seconds). */
    fun isAvailable(): Boolean {
        val now = System.currentTimeMillis()
        if (now - permissionCheckedAtMs > 2_000L) {
            permissionCheckedAtMs = now
            permissionGranted = try {
                Settings.canDrawOverlays(context)
            } catch (_: Throwable) {
                false
            }
        }
        return permissionGranted
    }

    fun isShowing(): Boolean = toolbar != null

    /**
     * Shows (or repositions) the menu next to [selection], which must be in display coordinates.
     * Returns false when the overlay cannot be used, so the caller can keep its own fallback.
     */
    fun show(
        anchor: View,
        selection: Rect,
        style: Style,
        labels: List<String>,
        onAction: (Action) -> Unit
    ): Boolean {
        if (!isAvailable()) return false
        if (labels.size != Action.values().size) return false
        val ctx = resolveDisplayContext(anchor) ?: return false
        val wm = ctx.getSystemService(WindowManager::class.java) ?: return false

        val view = toolbar ?: ToolbarView(ctx).also { created ->
            created.labels = labels
            created.style = style
            created.onAction = onAction
            created.measure(
                View.MeasureSpec.makeMeasureSpec(0, View.MeasureSpec.UNSPECIFIED),
                View.MeasureSpec.makeMeasureSpec(0, View.MeasureSpec.UNSPECIFIED)
            )
        }
        view.labels = labels
        view.style = style
        view.onAction = onAction
        view.measure(
            View.MeasureSpec.makeMeasureSpec(0, View.MeasureSpec.UNSPECIFIED),
            View.MeasureSpec.makeMeasureSpec(0, View.MeasureSpec.UNSPECIFIED)
        )
        val w = view.measuredWidth
        val h = view.measuredHeight
        if (w <= 0 || h <= 0) return false

        val bounds = screenBounds(ctx, wm)
        val margin = (8 * ctx.resources.displayMetrics.density).toInt()
        val gap = (10 * ctx.resources.displayMetrics.density).toInt()

        val x = (selection.centerX() - w / 2)
            .coerceIn(bounds.left + margin, maxOf(bounds.left + margin, bounds.right - w - margin))
        val above = selection.top - h - gap
        val below = selection.bottom + gap
        val y = when {
            above >= bounds.top + margin -> above
            below + h <= bounds.bottom - margin -> below
            else -> maxOf(bounds.top + margin, minOf(above, bounds.bottom - h - margin))
        }

        val params = WindowManager.LayoutParams(
            w,
            h,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE
                or WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN
                or WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS
                or WindowManager.LayoutParams.FLAG_HARDWARE_ACCELERATED,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            this.x = x
            this.y = y
            layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS
            title = "MonolithSelectionToolbar"
        }

        return try {
            if (view.isAttachedToWindow) {
                wm.updateViewLayout(view, params)
            } else {
                wm.addView(view, params)
                toolbar = view
            }
            windowManager = wm
            view.invalidate()
            true
        } catch (t: Throwable) {
            Log.w(TAG, "selection toolbar show failed: ${t.message}")
            if (!view.isAttachedToWindow) toolbar = null
            false
        }
    }

    fun hide() {
        val view = toolbar ?: return
        toolbar = null
        try {
            windowManager?.removeView(view)
        } catch (_: Throwable) {
        }
    }

    private fun screenBounds(ctx: Context, wm: WindowManager): Rect {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            try {
                return Rect(wm.currentWindowMetrics.bounds)
            } catch (_: Throwable) {
            }
        }
        val dm = ctx.resources.displayMetrics
        return Rect(0, 0, dm.widthPixels, dm.heightPixels)
    }

    /**
     * Context bound to the display the selection lives on (the Razr has two of them). Both the
     * [WindowManager] and the menu view must come from it, otherwise the window ends up on the
     * wrong display.
     */
    private fun resolveDisplayContext(anchor: View): Context? {
        val display = try {
            anchor.display
        } catch (_: Throwable) {
            null
        }
        val displayId = display?.displayId ?: Display.DEFAULT_DISPLAY
        if (displayContext != null && displayId == displayContextId) return displayContext
        return try {
            val ctx = if (display != null) context.createDisplayContext(display) else context
            displayContext = ctx
            displayContextId = displayId
            ctx
        } catch (t: Throwable) {
            Log.w(TAG, "display context unavailable: ${t.message}")
            null
        }
    }

    private companion object {
        const val TAG = "MonolithSelection"
    }
}
