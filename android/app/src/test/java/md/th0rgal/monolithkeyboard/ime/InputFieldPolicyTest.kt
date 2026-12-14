package md.th0rgal.monolithkeyboard.ime

import android.text.InputType
import android.view.inputmethod.EditorInfo
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class InputFieldPolicyTest {

    private fun editor(inputType: Int): EditorInfo = EditorInfo().apply {
        this.inputType = inputType
        this.packageName = "com.example.chat"
    }

    @Test
    fun refusesUnknownOrNoSuggestionEditors() {
        val mode = InputFieldPolicy.InputMode.TEXT
        assertFalse(InputFieldPolicy.supportsAutocorrect(mode, null))
        assertFalse(InputFieldPolicy.supportsAutocorrect(mode, editor(InputType.TYPE_NULL)))
        assertFalse(InputFieldPolicy.supportsAutocorrect(mode,
            editor(InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS)))
    }

    @Test
    fun resolvesModesByInputType() {
        assertEquals(
            InputFieldPolicy.InputMode.TEXT,
            InputFieldPolicy.resolveInputMode(editor(InputType.TYPE_CLASS_TEXT))
        )
        assertEquals(
            InputFieldPolicy.InputMode.URL,
            InputFieldPolicy.resolveInputMode(editor(InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI))
        )
        assertEquals(
            InputFieldPolicy.InputMode.EMAIL,
            InputFieldPolicy.resolveInputMode(editor(InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_EMAIL_ADDRESS))
        )
        assertEquals(
            InputFieldPolicy.InputMode.EMAIL,
            InputFieldPolicy.resolveInputMode(editor(InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_WEB_EMAIL_ADDRESS))
        )
        assertEquals(
            InputFieldPolicy.InputMode.PASSWORD,
            InputFieldPolicy.resolveInputMode(editor(InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD))
        )
        assertEquals(
            InputFieldPolicy.InputMode.NUMBER,
            InputFieldPolicy.resolveInputMode(editor(InputType.TYPE_CLASS_NUMBER))
        )
        assertEquals(
            InputFieldPolicy.InputMode.NUMBER,
            InputFieldPolicy.resolveInputMode(editor(InputType.TYPE_CLASS_NUMBER or InputType.TYPE_NUMBER_VARIATION_PASSWORD))
        )
        assertEquals(
            InputFieldPolicy.InputMode.DATETIME,
            InputFieldPolicy.resolveInputMode(editor(InputType.TYPE_CLASS_DATETIME))
        )
        assertEquals(
            InputFieldPolicy.InputMode.PHONE,
            InputFieldPolicy.resolveInputMode(editor(InputType.TYPE_CLASS_PHONE))
        )
    }

    @Test
    fun textFieldsStartUppercaseEvenWithoutCapSentencesFlag() {
        assertEquals(
            QwertyKeyboardView.ShiftState.ONCE,
            InputFieldPolicy.resolveShiftState(
                mode = InputFieldPolicy.InputMode.TEXT,
                inputType = InputType.TYPE_CLASS_TEXT,
                autoCapEnabled = true,
                textBeforeCursor = ""
            )
        )
        assertEquals(
            QwertyKeyboardView.ShiftState.ONCE,
            InputFieldPolicy.resolveShiftState(
                mode = InputFieldPolicy.InputMode.TEXT,
                inputType = InputType.TYPE_CLASS_TEXT,
                autoCapEnabled = true,
                textBeforeCursor = "Bonjour. "
            )
        )
        assertEquals(
            QwertyKeyboardView.ShiftState.ONCE,
            InputFieldPolicy.resolveShiftState(
                mode = InputFieldPolicy.InputMode.TEXT,
                inputType = InputType.TYPE_CLASS_TEXT,
                autoCapEnabled = true,
                textBeforeCursor = "Ligne 1\n"
            )
        )
        assertEquals(
            QwertyKeyboardView.ShiftState.OFF,
            InputFieldPolicy.resolveShiftState(
                mode = InputFieldPolicy.InputMode.TEXT,
                inputType = InputType.TYPE_CLASS_TEXT,
                autoCapEnabled = true,
                textBeforeCursor = "Bonjour "
            )
        )
    }

    @Test
    fun technicalFieldsStayLowercaseAndDisableAutocorrect() {
        val url = editor(InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI)
        val email = editor(InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_EMAIL_ADDRESS)
        val pwd = editor(InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD)
        val filter = editor(InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_FILTER)

        assertFalse(InputFieldPolicy.supportsAutoCap(InputFieldPolicy.InputMode.URL, url))
        assertFalse(InputFieldPolicy.supportsAutocorrect(InputFieldPolicy.InputMode.URL, url))
        assertFalse(InputFieldPolicy.supportsAutoCap(InputFieldPolicy.InputMode.EMAIL, email))
        assertFalse(InputFieldPolicy.supportsAutocorrect(InputFieldPolicy.InputMode.EMAIL, email))
        assertFalse(InputFieldPolicy.supportsAutoCap(InputFieldPolicy.InputMode.PASSWORD, pwd))
        assertFalse(InputFieldPolicy.supportsAutocorrect(InputFieldPolicy.InputMode.PASSWORD, pwd))
        assertFalse(InputFieldPolicy.supportsAutoCap(InputFieldPolicy.InputMode.TEXT, filter))
        assertFalse(InputFieldPolicy.supportsAutocorrect(InputFieldPolicy.InputMode.TEXT, filter))

        assertEquals(
            QwertyKeyboardView.ShiftState.OFF,
            InputFieldPolicy.resolveShiftState(
                mode = InputFieldPolicy.InputMode.URL,
                inputType = url.inputType,
                autoCapEnabled = true,
                textBeforeCursor = ""
            )
        )
    }

    @Test
    fun respectsCapWordsAndCapCharacters() {
        assertEquals(
            QwertyKeyboardView.ShiftState.CAPS_LOCK,
            InputFieldPolicy.resolveShiftState(
                mode = InputFieldPolicy.InputMode.TEXT,
                inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_CAP_CHARACTERS,
                autoCapEnabled = true,
                textBeforeCursor = "AB"
            )
        )
        assertEquals(
            QwertyKeyboardView.ShiftState.ONCE,
            InputFieldPolicy.resolveShiftState(
                mode = InputFieldPolicy.InputMode.TEXT,
                inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_CAP_WORDS,
                autoCapEnabled = true,
                textBeforeCursor = "Thomas "
            )
        )
        assertTrue(InputFieldPolicy.supportsAutocorrect(InputFieldPolicy.InputMode.TEXT, editor(InputType.TYPE_CLASS_TEXT)))
    }
}
