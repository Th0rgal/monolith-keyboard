package md.th0rgal.monolithkeyboard.ime

import org.junit.Assert.*
import org.junit.Test

class EditBoundaryTest {
    private fun window(before: String, after: String = "", offset: Int = 0) =
        requireNotNull(CursorWindow.read(before + after, before.length, before.length, offset))

    private class Buffer(var text: String, var cursor: Int = text.length) : SuffixEditor {
        var failRegion = false
        var failCommit = false
        var afterRegion: Buffer.() -> Unit = {}
        var readable = true
        var snapshotFailure: RuntimeException? = null
        var calls = 0
        var active: IntRange? = null
        override fun snapshot(): CursorWindow? {
            snapshotFailure?.let { throw it }
            return if (readable) CursorWindow.read(text, cursor, cursor, 0) else null
        }
        override fun region(start: Int, end: Int): Boolean {
            calls++
            if (failRegion) return false
            active = start until end
            afterRegion()
            return true
        }
        override fun commit(text: String): Boolean {
            calls++
            if (failCommit) return false
            val range = requireNotNull(active)
            this.text = this.text.replaceRange(range, text)
            cursor = range.first + text.length
            active = null
            return true
        }
        override fun finish(): Boolean {
            active = null
            return true
        }
    }

    @Test fun correctionAndUndoPreserveExactRawAndDelimiter() {
        for (prefix in listOf("", "🙂 ", "déjà dit : ", "\uD801\uDC00 ")) {
            for (raw in listOf("cafe\u0301", "café", "Etait", "n'hesite", "\uD801\uDC00mot")) {
                for (delimiter in listOf(" ", "!", "", "🙂")) {
                    val buffer = Buffer(prefix + raw + " fin", prefix.length + raw.length)
                    val target = requireNotNull(buffer.snapshot()?.target(raw))
                    val replacement = "corrigé" + delimiter
                    assertTrue(buffer.replace(target, replacement))
                    assertEquals(prefix + replacement + " fin", buffer.text)
                    assertTrue(buffer.replace(target.replacedBy(replacement), raw + delimiter))
                    assertEquals(prefix + raw + delimiter + " fin", buffer.text)
                    assertEquals(prefix.length + raw.length + delimiter.length, buffer.cursor)
                }
            }
        }
    }

    @Test fun staleTargetsNeverRemoveOrAppendAnything() {
        val expected = requireNotNull(window("ici café ", "fin").target("café "))
        for (before in listOf("ici ca", "ici CAFE ", "ici cafe\u0301 ", "xyz café ", "ici café ici café ", "ici café!")) {
            val buffer = Buffer(before + "fin", before.length)
            assertFalse(buffer.replace(expected, "raw "))
            assertEquals(0, buffer.calls)
            assertEquals(before + "fin", buffer.text)
        }
        assertFalse(expected.matches(window("ici café ", "autre")))
        assertFalse(expected.matches(window("ici café ", "fin", 3)))
        assertFalse(expected.matches(null))
        assertFalse(expected.acceptsSelection(expected.end, expected.end + 1))
        assertFalse(expected.acceptsSelection(expected.end - 1, expected.end - 1))
        assertTrue(expected.acceptsSelection(expected.end, expected.end))
    }

    @Test fun unknownTruncatedSelectedOrSplitRangesFailClosed() {
        assertNull(CursorWindow.read("abc", 1, 2, 0))
        assertNull(CursorWindow.read("abc", 2, 1, 0))
        assertNull(CursorWindow.read("abc", 3, 3, -1))
        assertNull(CursorWindow.read("abc", 4, 4, 0))
        assertNull(CursorWindow.read("abc", 1, 1, Int.MAX_VALUE))
        assertNull(CursorWindow.read("🙂", 1, 1, 0))
        assertNull(window("café", offset = 50).target("café"))
        assertNull(window("🙂").target("\ude42"))
        assertNull(window("cafe\u0301").target("café"))
        val target = requireNotNull(window("🙂 café", offset = 50).target("café"))
        assertEquals(53, target.start)
        assertEquals(57, target.end)
    }

    @Test fun failedEditorCallsNeverDeleteBeforeCommit() {
        for (failFirst in listOf(true, false)) {
            val buffer = Buffer("word")
            buffer.failRegion = failFirst
            buffer.failCommit = !failFirst
            assertFalse(buffer.replace(requireNotNull(window("word").target("word")), "new"))
            assertEquals("word", buffer.text)
            assertNull(buffer.active)
            assertEquals(if (failFirst) 1 else 2, buffer.calls)
        }
    }

    @Test fun changesAfterRegionCancelBeforeWriting() {
        val changes = listOf<Buffer.() -> Unit>(
            { cursor = 0 },
            { text = "ici autre!" },
            { text = "ici café?" },
            { text = "ici cafe\u0301!"; cursor++ },
            { readable = false }
        )
        for (change in changes) {
            val buffer = Buffer("ici café!", 8)
            val target = requireNotNull(buffer.snapshot()?.target("café"))
            buffer.afterRegion = change
            val expected = Buffer(buffer.text, buffer.cursor).apply(change)
            assertFalse(buffer.replace(target, "coffee"))
            assertEquals(expected.text, buffer.text)
            assertEquals(expected.cursor, buffer.cursor)
            assertEquals(1, buffer.calls)
            assertNull(buffer.active)
        }
    }

    @Test fun failedSecondReadReleasesRegionWithoutSwallowingException() {
        val buffer = Buffer("word")
        val target = requireNotNull(buffer.snapshot()?.target("word"))
        val failure = IllegalStateException("synthetic failure")
        buffer.afterRegion = { snapshotFailure = failure }
        assertSame(failure, assertThrows(IllegalStateException::class.java) { buffer.replace(target, "new") })
        assertNull(buffer.active)
        assertEquals(1, buffer.calls)
        assertEquals("word", buffer.text)
    }

    @Test fun completionCannotConsumeAnUnrelatedWord() {
        val buffer = Buffer("new ")
        assertFalse(buffer.replace(requireNotNull(window("new ").target("")), "old "))
        assertEquals(0, buffer.calls)
        assertTrue(window("new ").standalone(""))
        assertFalse(window("new").standalone(""))
        assertFalse(window("new ", "word").standalone(""))
    }

    @Test fun onlyOriginalQuotedChipIsUnwrapped() {
        val chips = listOf("\"cafe\u0301\"", "\"quote\"", "other")
        assertEquals("cafe\u0301", suggestionValue(chips, 0, chips.first(), "cafe\u0301"))
        assertEquals(chips[1], suggestionValue(chips, 1, chips[1], "quote"))
        assertNull(suggestionValue(chips, 1, "stale", ""))
        assertNull(suggestionValue(chips, -1, "stale", ""))
    }

    @Test fun wordBoundariesUseBothSidesAndCodePoints() {
        assertFalse(window("\uDC00mot", offset = 1).standalone("mot"))
        assertFalse(window("mot", "\uD801").standalone("mot"))
        assertTrue(window("\uDC00 mot", " \uD801", 1).standalone("mot"))
        for (part in listOf("x", "7", "\u0301", "_", "’", "'", "-", "\uD801\uDC00")) {
            assertFalse(window(part + "mot").standalone("mot"))
            assertFalse(window("mot", part).standalone("mot"))
        }
        assertTrue(window("🙂 mot", ".").standalone("mot"))
        assertTrue(window("n'hesite").standalone("n'hesite"))
    }

    @Test fun deletionDoesNotSplitSurrogatesOrTruncatedWords() {
        assertEquals(1, previousCodePointStart("a🙂"))
        assertEquals(0, previousCodePointStart("🙂"))
        assertEquals(4, previousCodePointStart("cafe\u0301"))
        assertEquals(0, wordDeleteLength("\ude42text", 160))
        assertEquals(0, wordDeleteLength("abcde", 5))
        assertEquals(5, wordDeleteLength("hey 🙂ab ", 160))
    }

    @Test fun bulkUndoRequiresVerifiedDeletionAndUnchangedInsertionPoint() {
        val original = "🙂 café ici"
        for ((start, end) in listOf(3 to 7, 7 to 3)) {
            val restore = requireNotNull(CursorWindow.afterCut(original, start, end, 0, "café"))
            assertTrue(restore.matches(window("🙂 ", " ici")))
            assertFalse(restore.matches(window("🙂 ", "café ici")))
            assertFalse(restore.matches(window("🙂 ", " ici", offset = 1)))
            assertFalse(restore.matches(window("🙂 ", " autre")))
        }
        assertNull(CursorWindow.afterCut(original, 3, 7, 0, "cafe\u0301"))
        assertNull(CursorWindow.afterCut(original, 1, 2, 0, "\ude42"))
        assertNull(CursorWindow.afterCut(original, 3, 7, -1, "café"))
        val word = requireNotNull(window("ici café ").target("café "))
        assertTrue(word.replacedBy("").matches(window("ici ")))
    }

    @Test fun appendedLetterMustExtendTheSameRange() {
        val target = requireNotNull(window("ici ab", " !").target("ab"))
        val extended = target.replacedBy("ab🙂")
        assertTrue(extended.matches(window("ici ab🙂", " !")))
        assertFalse(extended.matches(window("ici abab🙂", " !")))
        assertFalse(extended.matches(window("ici ab🙂", " !", 9)))
    }

    @Test fun decomposedInputDoesNotTriggerPrematureCommit() {
        for (text in listOf("é", "e\u0301", "\uD801\uDC00\u0301", "’")) assertTrue(isWordInput(text, false))
        assertTrue(isWordInput("\u0301", true))
        for (text in listOf("", "\u0301", "🙂", "!", "ab", "e ", "\uD801")) assertFalse(isWordInput(text, false))
        assertFalse(isWordInput("!", true))
    }

    @Test fun ambiguousCommitCannotAuthorizeAnotherDelimiterOrLearning() {
        val original = requireNotNull(window("ici cafe\u0301").target("cafe\u0301"))
        val expected = original.replacedBy("café ")
        assertFalse(original.matches(window("ici café ")))
        assertFalse(expected.matches(window("ici cafe\u0301 ")))
        assertFalse(expected.matches(window("ici café  ")))
        assertTrue(expected.matches(window("ici café ")))
        assertFalse(original.toString().contains("cafe"))
    }

    @Test fun doubleSpaceRequiresTheOriginalSpaceAfterAWord() {
        val target = requireNotNull(window("mot ").spaceAfterWord())
        assertFalse(target.matches(window("ici mot ")))
        assertFalse(target.matches(window("mot ", "avant")))
        assertNull(window("mot ", "avant").spaceAfterWord())
        assertNull(window("mot ", "\uD801").spaceAfterWord())
        assertNull(window("mot  ").spaceAfterWord())
        assertNull(window("! ").spaceAfterWord())
        assertNotNull(window("\uD801\uDC00 ").spaceAfterWord())
        val buffer = Buffer("mot ")
        assertTrue(buffer.replace(target, ". "))
        assertEquals("mot. ", buffer.text)
    }

    @Test fun relativeWindowSupportsComposeAndWebViewOffsetMinusOne() {
        // Simulate Jetpack Compose / WebView SurroundingText(offset = -1) typing "Ceci est ub gezt"
        val w1 = requireNotNull(CursorWindow.readRelative("Ceci est ub", 11, 11))
        assertTrue(w1.relativeMode)
        assertTrue(w1.standalone("ub"))
        val t1 = requireNotNull(w1.target("ub"))
        assertTrue(t1.acceptsSelection(11, 11))
        val afterUn = requireNotNull(CursorWindow.readRelative("Ceci est un ", 12, 12))
        assertTrue(t1.replacedBy("un ").matches(afterUn))

        val w2 = requireNotNull(CursorWindow.readBeforeAfter("Ceci est un gezt", ""))
        assertTrue(w2.standalone("gezt"))
        val t2 = requireNotNull(w2.target("gezt"))
        val afterTest = requireNotNull(CursorWindow.readBeforeAfter("Ceci est un test ", ""))
        assertTrue(t2.replacedBy("test ").matches(afterTest))
        assertFalse(t2.replacedBy("test ").matches(CursorWindow.readBeforeAfter("Ceci est un get ", "")))

        // Long (> RELATIVE_BEFORE_LIMIT) truncated window still matches context-addressed suffix safely
        val longPrefix = "a".repeat(RELATIVE_BEFORE_LIMIT - 4) + "gezt"
        val wLong = requireNotNull(CursorWindow.readBeforeAfter(longPrefix, " fin", RELATIVE_BEFORE_LIMIT))
        assertTrue(wLong.truncatedBefore)
        val tLong = requireNotNull(wLong.target("gezt"))
        assertTrue(tLong.acceptsSelection(9500, 9500))
        val afterLong = requireNotNull(
            CursorWindow.readBeforeAfter(("a".repeat(RELATIVE_BEFORE_LIMIT - 4) + "test ").takeLast(RELATIVE_BEFORE_LIMIT), " fin", RELATIVE_BEFORE_LIMIT)
        )
        assertTrue(tLong.replacedBy("test ").matches(afterLong))
        assertEquals("🙂 ok", contextTail("x".repeat(300) + "🙂 ok", 5))
    }
}
