package md.th0rgal.monolithkeyboard.ime

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files

class MonolithFontsTest {

    @Test
    fun `safe system fallback never uses sans-serif theme family`() {
        assertNotEquals("sans-serif", MonolithFonts.SAFE_SYSTEM_FALLBACK_FAMILY)
        assertNotEquals("sans-serif-medium", MonolithFonts.SAFE_SYSTEM_FALLBACK_FAMILY)
        assertEquals("monospace", MonolithFonts.SAFE_SYSTEM_FALLBACK_FAMILY)
    }

    @Test
    fun `findUnreadableFontPaths flags missing or detached product font files`() {
        val dir = Files.createTempDirectory("monolith-fonts-test").toFile()
        try {
            val readable = File(dir, "Roboto-Regular.ttf").apply {
                writeBytes(byteArrayOf(0x00, 0x01, 0x00, 0x00))
            }
            val detachedOverlay = File(dir, "IBMPlexSans-Regular.ttf") // non-existent / ENOENT

            val bad = MonolithFonts.findUnreadableFontPaths(listOf(readable, detachedOverlay))
            assertEquals(listOf(detachedOverlay.path), bad)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun `pickReadableFallbackFile skips missing or empty files and selects first readable font`() {
        val dir = Files.createTempDirectory("monolith-fallback-test").toFile()
        try {
            val missing = File(dir, "missing.ttf")
            val empty = File(dir, "empty.ttf").apply { writeBytes(ByteArray(0)) }
            val valid = File(dir, "RobotoStatic-Regular.ttf").apply {
                writeBytes(byteArrayOf(0x00, 0x01, 0x00, 0x00))
            }

            assertNull(MonolithFonts.pickReadableFallbackFile(listOf(missing, empty)))
            val chosen = MonolithFonts.pickReadableFallbackFile(listOf(missing, empty, valid))
            assertTrue(chosen != null && chosen.path == valid.path)
        } finally {
            dir.deleteRecursively()
        }
    }
}
