package md.th0rgal.monolithkeyboard.ime

import android.view.inputmethod.InputConnection

internal fun InputConnection.cursorWindow(): CursorWindow? {
    val window = getSurroundingText(RELATIVE_BEFORE_LIMIT, RELATIVE_AFTER_LIMIT, 0)
    if (window != null) {
        val text = window.text.toString()
        return if (window.offset >= 0) {
            CursorWindow.read(text, window.selectionStart, window.selectionEnd, window.offset)
        } else {
            CursorWindow.readRelative(text, window.selectionStart, window.selectionEnd, RELATIVE_BEFORE_LIMIT)
        }
    }
    if (!getSelectedText(0).isNullOrEmpty()) return null
    val before = getTextBeforeCursor(RELATIVE_BEFORE_LIMIT, 0)?.toString() ?: return null
    val after = getTextAfterCursor(RELATIVE_AFTER_LIMIT, 0)?.toString() ?: return null
    return CursorWindow.readBeforeAfter(before, after, RELATIVE_BEFORE_LIMIT)
}

internal fun InputConnection.replaceSuffix(target: EditTarget, replacement: String, composing: Boolean = false): Boolean {
    if (target.relativeMode) {
        if (target.suffix.isEmpty()) return false
        var submitted = false
        beginBatchEdit()
        try {
            if (target.matches(cursorWindow())) {
                finishComposingText()
                if (deleteSurroundingText(target.suffix.length, 0)) {
                    submitted = if (composing) setComposingText(replacement, 1) else commitText(replacement, 1)
                }
            }
        } finally {
            endBatchEdit()
        }
        return submitted && target.replacedBy(replacement).matches(cursorWindow())
    }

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
