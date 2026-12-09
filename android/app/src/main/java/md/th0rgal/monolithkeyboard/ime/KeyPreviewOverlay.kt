package md.th0rgal.monolithkeyboard.ime

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.RectF
import android.graphics.Typeface
import android.provider.Settings
import android.util.Log
import android.view.Gravity
import android.view.Display
import android.view.View
import android.view.WindowManager

/**
 * Floating key-preview bubble rendered in its own system overlay window.
 *
 * The IME window is clipped to the keyboard's own bounds, so a preview anchored above a
 * top-row key can never be drawn over the app from inside [QwertyKeyboardView] — it has to
 * flip below the key (i.e. under the finger). This class renders the bubble in a small
 * [WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY] window positioned in display
 * coordinates: it floats above both the IME and the app, and it never intercepts touches
 * (FLAG_NOT_TOUCHABLE) so key handling stays 100% inside the keyboard view.
 *
 * Requires `android.permission.SYSTEM_ALERT_WINDOW` ("Display over other apps").
 * When that is not granted, [show] returns false and the caller falls back to the
 * in-keyboard preview.
 */
class KeyPreviewOverlay(private val context: Context) {

    data class Style(
        val bg: Int,
        val border: Int,
        val text: Int,
        val textSizePx: Float,
        val cornerPx: Float,
        val strokePx: Float,
        val shadowPx: Float
    )

    private class BubbleView(context: Context) : View(context) {

        var label: String = ""
        var style: Style? = null
        var pad: Float = 0f

        private val shadowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
        private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
        private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
        private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            textAlign = Paint.Align.CENTER
            typeface = Typeface.create("sans-serif", Typeface.NORMAL)
        }
        private val rect = RectF()
        private val shadowRect = RectF()

        override fun onDraw(canvas: Canvas) {
            val s = style ?: return
            val inset = s.strokePx / 2f
            rect.set(pad + inset, pad + inset, width - pad - inset, height - pad - inset)

            // Soft contact shadow so the bubble stays legible over any app background
            if (s.shadowPx > 0f) {
                shadowPaint.color = 0x38000000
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
            val baseline = rect.centerY() - (textPaint.descent() + textPaint.ascent()) / 2f
            canvas.drawText(label, rect.centerX(), baseline, textPaint)
        }
    }

    private val bubbles = HashMap<Int, BubbleView>()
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

    fun hasActive(): Boolean = bubbles.isNotEmpty()

    /**
     * Shows (or moves) the bubble for [id] at display coordinates ([x], [y]) with size [w] x [h].
     * Returns false when the overlay cannot be used, so the caller can fall back.
     */
    fun show(anchor: View, id: Int, label: String, x: Int, y: Int, w: Int, h: Int, style: Style): Boolean {
        if (!isAvailable()) return false
        if (w <= 0 || h <= 0) return false
        val ctx = resolveDisplayContext(anchor) ?: return false
        val wm = ctx.getSystemService(WindowManager::class.java) ?: return false
        windowManager = wm

        val pad = style.shadowPx + style.strokePx
        val params = WindowManager.LayoutParams(
            (w + pad * 2f).toInt(),
            (h + pad * 2f).toInt(),
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE
                or WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE
                or WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN
                or WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS
                or WindowManager.LayoutParams.FLAG_HARDWARE_ACCELERATED,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            this.x = (x - pad).toInt()
            this.y = (y - pad).toInt()
            layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS
            title = "MonolithKeyPreview"
        }

        val existing = bubbles[id]
        return try {
            if (existing == null) {
                val bubble = BubbleView(ctx).apply {
                    this.label = label
                    this.style = style
                    this.pad = pad
                }
                wm.addView(bubble, params)
                bubbles[id] = bubble
            } else {
                existing.label = label
                existing.style = style
                existing.pad = pad
                existing.invalidate()
                wm.updateViewLayout(existing, params)
            }
            true
        } catch (t: Throwable) {
            Log.w(TAG, "overlay show failed: ${t.message}")
            if (existing != null) {
                bubbles.remove(id)
                try {
                    wm.removeView(existing)
                } catch (_: Throwable) {
                }
            }
            false
        }
    }

    fun hide(id: Int) {
        val bubble = bubbles.remove(id) ?: return
        try {
            windowManager?.removeView(bubble)
        } catch (_: Throwable) {
        }
    }

    fun hideAll() {
        val current = bubbles.keys.toList()
        for (id in current) hide(id)
    }

    /**
     * Context bound to the display the keyboard is currently on (the Razr has two of them).
     * Both the [WindowManager] and the bubble views must come from it, otherwise the window
     * ends up on the wrong display.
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
        const val TAG = "MonolithPreview"
    }
}
