package md.th0rgal.monolithkeyboard.ime

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Canvas
import android.view.View
import android.widget.LinearLayout

/**
 * Root of the IME input view.
 *
 * The IME window is clipped to its own content, so a top-row key preview used to flip below
 * the key (under the finger) whenever the "Display over other apps" overlay was unavailable.
 * The root therefore starts with a transparent [PreviewHeadroomView] strip and draws the
 * keyboard's floating elements (key preview, accent popup) over all of its children, so they
 * can extend above the keys. The strip is excluded from the content and touchable insets
 * (MonolithImeService.onComputeInsets): the app is laid out and receives touches as if it
 * were not there.
 */
class ImeRootLayout(context: Context) : LinearLayout(context) {

    var keyboard: QwertyKeyboardView? = null

    init {
        orientation = VERTICAL
        setWillNotDraw(true)
    }

    override fun dispatchDraw(canvas: Canvas) {
        super.dispatchDraw(canvas)
        val kv = keyboard ?: return
        if (kv.visibility != View.VISIBLE || kv.parent !== this) return
        val save = canvas.save()
        canvas.translate(kv.left.toFloat(), kv.top.toFloat())
        kv.drawFloating(canvas)
        canvas.restoreToCount(save)
    }
}

/** Transparent, non-touchable strip above the keyboard that previews may be drawn into. */
@SuppressLint("ViewConstructor")
class PreviewHeadroomView(
    context: Context,
    private val keyboard: QwertyKeyboardView
) : View(context) {

    init {
        isClickable = false
        isFocusable = false
        importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        setMeasuredDimension(MeasureSpec.getSize(widthMeasureSpec), keyboard.previewHeadroomPx())
    }
}
