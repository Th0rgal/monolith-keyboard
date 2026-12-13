package md.th0rgal.monolithkeyboard.ime

import android.view.inputmethod.InputConnection

internal fun InputConnection.cursorWindow(): CursorWindow? {
    val window = getSurroundingText(160, 8, 0) ?: return null
    return CursorWindow.read(window.text.toString(), window.selectionStart, window.selectionEnd, window.offset)
}

internal fun InputConnection.replaceSuffix(target: EditTarget, replacement: String, composing: Boolean = false): Boolean {
    val editor = object : SuffixEditor {
        override fun snapshot() = cursorWindow()
        override fun region(start: Int, end: Int) = setComposingRegion(start, end)
        override fun commit(text: String) = if (composing) setComposingText(text, 1) else commitText(text, 1)
        override fun finish() = finishComposingText()
    }
    beginBatchEdit()
    val submitted = try {
        editor.replace(target, replacement)
    } finally {
        endBatchEdit()
    }
    return submitted && target.replacedBy(replacement).matches(cursorWindow())
}
