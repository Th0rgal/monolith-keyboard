package md.th0rgal.monolithkeyboard.ime

internal data class EditTarget(
    val end: Int,
    val suffix: String,
    private val left: String,
    private val right: String
) {
    val start: Int get() = end - suffix.length

    override fun toString() = "EditTarget(redacted)"

    fun matches(window: CursorWindow?): Boolean = window?.target(suffix) == this

    fun replacedBy(text: String): EditTarget = EditTarget(start + text.length, text, left, right)

    fun acceptsSelection(selectionStart: Int, selectionEnd: Int): Boolean =
        selectionStart == end && selectionEnd == end
}

internal class CursorWindow private constructor(val before: String, val after: String, val cursor: Int) {
    fun target(suffix: String): EditTarget? {
        if (!before.endsWith(suffix) || suffix.firstOrNull()?.isLowSurrogate() == true) return null
        val prefix = before.dropLast(suffix.length)
        if (prefix.isEmpty() && cursor > suffix.length) return null
        return EditTarget(cursor, suffix, prefix.takeLast(8), after.take(8))
    }

    fun standalone(raw: String): Boolean {
        if (target(raw) == null) return false
        val prefix = before.dropLast(raw.length)
        return (prefix.isEmpty() || !wordPart(prefix.codePointBefore(prefix.length))) &&
            (after.isEmpty() || !wordPart(after.codePointAt(0)))
    }

    fun spaceAfterWord(): EditTarget? {
        if (before.length < 2 || !before.endsWith(' ')) return null
        if (!Character.isLetterOrDigit(before.codePointBefore(before.lastIndex))) return null
        if (after.isNotEmpty() && wordPart(after.codePointAt(0))) return null
        return target(" ")
    }

    companion object {
        fun afterCut(text: String, start: Int, end: Int, offset: Int, selected: String): EditTarget? {
            val first = minOf(start, end)
            val last = maxOf(start, end)
            if (first < 0 || last > text.length || first == last || text.substring(first, last) != selected) return null
            if (read(text, first, first, offset) == null || read(text, last, last, offset) == null) return null
            return read(text.removeRange(first, last), first, first, offset)?.target("")
        }

        fun read(text: String, start: Int, end: Int, offset: Int): CursorWindow? {
            if (start != end || start !in 0..text.length || offset < 0 || offset > Int.MAX_VALUE - text.length) return null
            if (text.getOrNull(start)?.isLowSurrogate() == true || text.getOrNull(start - 1)?.isHighSurrogate() == true) return null
            return CursorWindow(text.substring(0, start), text.substring(start), offset + start)
        }

        private val wordTypes = setOf(Character.SURROGATE.toInt(), Character.NON_SPACING_MARK.toInt(), Character.COMBINING_SPACING_MARK.toInt(),
            Character.ENCLOSING_MARK.toInt(), Character.CONNECTOR_PUNCTUATION.toInt())

        private fun wordPart(code: Int): Boolean = Character.isLetterOrDigit(code) || Character.getType(code) in wordTypes ||
            code == '\''.code || code == '’'.code || code == '-'.code
    }
}

internal interface SuffixEditor {
    fun snapshot(): CursorWindow?
    fun region(start: Int, end: Int): Boolean
    fun commit(text: String): Boolean
    fun finish(): Boolean
}

internal fun SuffixEditor.replace(target: EditTarget, text: String): Boolean {
    if (target.suffix.isEmpty() || !target.matches(snapshot())) return false
    if (!region(target.start, target.end)) return false
    var submitted = false
    try {
        if (!target.matches(snapshot())) return false
        submitted = commit(text)
        return submitted
    } finally {
        if (!submitted) finish()
    }
}

internal fun previousCodePointStart(text: CharSequence): Int =
    if (text.isEmpty()) 0 else Character.offsetByCodePoints(text, text.length, -1)

internal fun isWordInput(text: String, continuing: Boolean): Boolean {
    if (text == "'" || text == "’") return true
    if (text.isEmpty()) return false
    val first = text.codePointAt(0)
    var index = if (Character.isLetter(first)) Character.charCount(first) else if (continuing) 0 else return false
    while (index < text.length) {
        val code = text.codePointAt(index)
        when (Character.getType(code)) {
            Character.NON_SPACING_MARK.toInt(), Character.COMBINING_SPACING_MARK.toInt(),
            Character.ENCLOSING_MARK.toInt() -> index += Character.charCount(code)
            else -> return false
        }
    }
    return true
}

internal fun suggestionValue(items: List<String>, index: Int, label: String, raw: String): String? {
    if (items.getOrNull(index) != label || label.isEmpty()) return null
    return if (index == 0 && raw.isNotEmpty() && label == "\"$raw\"") raw else label
}

internal fun wordDeleteLength(before: String, limit: Int): Int {
    var start = before.length
    while (start > 0 && before[start - 1].isWhitespace()) start--
    while (start > 0 && !before[start - 1].isWhitespace()) start--
    if (start == 0 && (before.length >= limit || before.firstOrNull()?.isLowSurrogate() == true)) return 0
    return before.length - start
}
