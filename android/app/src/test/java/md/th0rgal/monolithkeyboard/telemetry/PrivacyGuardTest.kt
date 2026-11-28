package md.th0rgal.monolithkeyboard.telemetry

import android.text.InputType
import android.view.inputmethod.EditorInfo
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class PrivacyGuardTest {

    private fun editor(pkg: String, inputType: Int, imeOptions: Int = 0): EditorInfo =
        EditorInfo().apply {
            packageName = pkg
            this.inputType = inputType
            this.imeOptions = imeOptions
        }

    @Test
    fun blocksAllPasswordAndOtpFields() {
        assertFalse(PrivacyGuard.isSafeToLog(editor("org.telegram.messenger", InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD)))
        assertFalse(PrivacyGuard.isSafeToLog(editor("org.telegram.messenger", InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD)))
        assertFalse(PrivacyGuard.isSafeToLog(editor("com.android.chrome", InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD)))
        assertFalse(PrivacyGuard.isSafeToLog(editor("com.android.chrome", InputType.TYPE_CLASS_NUMBER)))
        assertTrue(PrivacyGuard.isPasswordField(editor("any", InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD)))
    }

    @Test
    fun blocksIncognitoAndSensitiveApps() {
        assertFalse(
            PrivacyGuard.isSafeToLog(
                editor(
                    "org.telegram.messenger",
                    InputType.TYPE_CLASS_TEXT,
                    EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING
                )
            )
        )
        assertFalse(PrivacyGuard.isSafeToLog(editor("com.x8bit.bitwarden", InputType.TYPE_CLASS_TEXT)))
        assertFalse(PrivacyGuard.isSafeToLog(editor("com.revolut.revolut", InputType.TYPE_CLASS_TEXT)))
        assertFalse(PrivacyGuard.isSafeToLog(editor("com.google.android.apps.walletnfcrel", InputType.TYPE_CLASS_TEXT)))
        assertFalse(PrivacyGuard.isSafeToLog(editor("fr.mybank.mobile", InputType.TYPE_CLASS_TEXT)))
    }

    @Test
    fun allowsNormalChatAndDevFields() {
        assertTrue(PrivacyGuard.isSafeToLog(editor("org.telegram.messenger", InputType.TYPE_CLASS_TEXT)))
        assertTrue(PrivacyGuard.isSafeToLog(editor("org.thoughtcrime.securesms", InputType.TYPE_CLASS_TEXT)))
        assertTrue(PrivacyGuard.isSafeToLog(editor("md.th0rgal.orb", InputType.TYPE_CLASS_TEXT)))
        assertEquals("chat", PrivacyGuard.categorizePackage("org.telegram.messenger"))
        assertEquals("dev", PrivacyGuard.categorizePackage("md.th0rgal.sidesystem"))
    }
}
