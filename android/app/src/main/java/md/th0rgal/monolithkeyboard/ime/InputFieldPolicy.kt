package md.th0rgal.monolithkeyboard.ime

import android.text.InputType
import android.view.inputmethod.EditorInfo
import md.th0rgal.monolithkeyboard.telemetry.PrivacyGuard

/**
 * Context-aware keyboard mode & auto-capitalization policy derived from Android EditorInfo.
 * Ensures Monolith adapts its visual layout (QWERTY / URL / Email / Numpad / DateTime / Phone / Password)
 * and defaults to Uppercase at sentence/field start for general text (matching iOS behavior),
 * while staying lowercase for technical fields (URLs, emails, passwords, filters).
 */
object InputFieldPolicy {

    enum class InputMode {
        TEXT,
        URL,
        EMAIL,
        PASSWORD,
        NUMBER,
        DATETIME,
        PHONE
    }

    fun resolveInputMode(info: EditorInfo?): InputMode {
        if (info == null) return InputMode.TEXT
        val inputType = info.inputType
        val inputClass = inputType and InputType.TYPE_MASK_CLASS
        val variation = inputType and InputType.TYPE_MASK_VARIATION

        return when (inputClass) {
            InputType.TYPE_CLASS_PHONE -> InputMode.PHONE
            InputType.TYPE_CLASS_NUMBER -> InputMode.NUMBER
            InputType.TYPE_CLASS_DATETIME -> InputMode.DATETIME
            InputType.TYPE_CLASS_TEXT -> when (variation) {
                InputType.TYPE_TEXT_VARIATION_PASSWORD,
                InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD,
                InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD -> InputMode.PASSWORD
                InputType.TYPE_TEXT_VARIATION_URI -> InputMode.URL
                InputType.TYPE_TEXT_VARIATION_EMAIL_ADDRESS,
                InputType.TYPE_TEXT_VARIATION_WEB_EMAIL_ADDRESS -> InputMode.EMAIL
                else -> InputMode.TEXT
            }
            else -> if (PrivacyGuard.isPasswordField(info)) InputMode.PASSWORD else InputMode.TEXT
        }
    }

    fun supportsAutocorrect(mode: InputMode, info: EditorInfo?): Boolean {
        if (mode != InputMode.TEXT) return false
        if (PrivacyGuard.isPasswordField(info)) return false
        val inputType = info?.inputType ?: return false
        if ((inputType and InputType.TYPE_MASK_CLASS) != InputType.TYPE_CLASS_TEXT ||
            (inputType and InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS) != 0) return false
        val variation = inputType and InputType.TYPE_MASK_VARIATION
        if (variation == InputType.TYPE_TEXT_VARIATION_FILTER) return false
        return true
    }

    fun supportsAutoCap(mode: InputMode, info: EditorInfo?): Boolean {
        if (mode != InputMode.TEXT) return false
        if (PrivacyGuard.isPasswordField(info)) return false
        val inputType = info?.inputType ?: return true
        val variation = inputType and InputType.TYPE_MASK_VARIATION
        if (variation == InputType.TYPE_TEXT_VARIATION_FILTER) return false
        return true
    }

    /**
     * Pure shift-state resolver testable without Android InputConnection mocks.
     * - Starts Uppercase (ONCE) at start of field, after newline, or after ". " / "! " / "? ".
     * - Respects explicit CAP_CHARACTERS (CAPS_LOCK) and CAP_WORDS (ONCE after whitespace).
     * - Defaults to sentence auto-cap for general text even when apps omit TYPE_TEXT_FLAG_CAP_SENTENCES.
     */
    fun resolveShiftState(
        mode: InputMode,
        inputType: Int,
        autoCapEnabled: Boolean,
        textBeforeCursor: String,
        cursorCapsModeFromIc: Int = 0
    ): QwertyKeyboardView.ShiftState {
        if (!autoCapEnabled || mode != InputMode.TEXT) {
            return QwertyKeyboardView.ShiftState.OFF
        }
        val variation = inputType and InputType.TYPE_MASK_VARIATION
        if (variation == InputType.TYPE_TEXT_VARIATION_FILTER ||
            variation == InputType.TYPE_TEXT_VARIATION_PASSWORD ||
            variation == InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD ||
            variation == InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD ||
            variation == InputType.TYPE_TEXT_VARIATION_URI ||
            variation == InputType.TYPE_TEXT_VARIATION_EMAIL_ADDRESS ||
            variation == InputType.TYPE_TEXT_VARIATION_WEB_EMAIL_ADDRESS
        ) {
            return QwertyKeyboardView.ShiftState.OFF
        }

        if ((inputType and InputType.TYPE_TEXT_FLAG_CAP_CHARACTERS) != 0) {
            return QwertyKeyboardView.ShiftState.CAPS_LOCK
        }

        if (cursorCapsModeFromIc != 0) {
            return QwertyKeyboardView.ShiftState.ONCE
        }

        // Fallback text inspection: handles apps/WebViews/Compose fields that omit CAP_SENTENCES
        if (textBeforeCursor.isEmpty()) {
            return QwertyKeyboardView.ShiftState.ONCE
        }

        // CAP_WORDS (e.g. contact names, titles)
        if ((inputType and InputType.TYPE_TEXT_FLAG_CAP_WORDS) != 0) {
            val last = textBeforeCursor.last()
            if (last.isWhitespace() || last == '-' || last == '(' || last == '"') {
                return QwertyKeyboardView.ShiftState.ONCE
            }
            return QwertyKeyboardView.ShiftState.OFF
        }

        // Default sentence capitalization: after newline or after [.!?] + whitespace
        val last = textBeforeCursor.last()
        if (last == '\n' || last == '\r') {
            return QwertyKeyboardView.ShiftState.ONCE
        }
        if (last == ' ' || last == '\t') {
            var i = textBeforeCursor.length - 1
            while (i >= 0 && (textBeforeCursor[i] == ' ' || textBeforeCursor[i] == '\t')) {
                i--
            }
            if (i < 0) return QwertyKeyboardView.ShiftState.ONCE
            val prev = textBeforeCursor[i]
            if (prev == '.' || prev == '!' || prev == '?' || prev == '\n' || prev == '\r' || prev == '…') {
                return QwertyKeyboardView.ShiftState.ONCE
            }
        }
        return QwertyKeyboardView.ShiftState.OFF
    }

    /**
     * Effective flags to pass into InputConnection.getCursorCapsMode() so sentence auto-cap
     * works natively even on apps that only set TYPE_CLASS_TEXT.
     */
    fun effectiveCapsFlags(mode: InputMode, info: EditorInfo?): Int {
        if (!supportsAutoCap(mode, info)) return 0
        val raw = info?.inputType ?: InputType.TYPE_CLASS_TEXT
        val explicitCaps = raw and (
            InputType.TYPE_TEXT_FLAG_CAP_CHARACTERS or
                InputType.TYPE_TEXT_FLAG_CAP_WORDS or
                InputType.TYPE_TEXT_FLAG_CAP_SENTENCES
            )
        return if (explicitCaps != 0) raw else (raw or InputType.TYPE_TEXT_FLAG_CAP_SENTENCES)
    }
}
