package md.th0rgal.monolithkeyboard.telemetry

import android.text.InputType
import android.view.inputmethod.EditorInfo
import java.text.Normalizer

/**
 * Strict local-privacy guardrails: NEVER log keystrokes, coordinates, or text inside passwords,
 * OTP/PIN fields, incognito windows, password managers, authenticators, or banking/wallet apps,
 * and NEVER admit digits, OTPs, emails, URLs, or secret-like tokens into personalization storage.
 */
object PrivacyGuard {
    private val SENSITIVE_PACKAGES = setOf(
        "com.x8bit.bitwarden",
        "com.bitwarden.authenticator",
        "com.google.android.apps.authenticator2",
        "com.authy.authy",
        "com.beemdevelopment.aegis",
        "org.shadowice.flocke.andotp",
        "com.proton.android.authenticator",
        "com.google.android.apps.walletnfcrel",
        "com.google.android.gms",
        "com.android.settings",
        "com.onepassword.android",
        "keepass2android.keepass2android",
        "com.revolut.revolut",
        "com.ledger.live",
        "com.binance.dev",
        "co.mona.android",
        "com.curve.app"
    )

    private val SENSITIVE_PKG_TOKENS = listOf(
        "bank",
        "wallet",
        "pass",
        "vault",
        "auth",
        "otp",
        "totp",
        "crypto",
        "keychain"
    )

    fun isSafeToLog(info: EditorInfo?): Boolean {
        if (info == null) return false
        return isSafeEditorFields(
            packageName = info.packageName,
            inputType = info.inputType,
            imeOptions = info.imeOptions
        )
    }

    /**
     * Pure JVM-testable field policy helper used by [isSafeToLog] and unit tests.
     */
    fun isSafeEditorFields(
        packageName: String?,
        inputType: Int,
        imeOptions: Int
    ): Boolean {
        // Respect IME incognito / no-personalized-learning flag
        if ((imeOptions and EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING) != 0) {
            return false
        }

        val pkg = packageName.orEmpty().lowercase()
        if (pkg.isBlank() || pkg in SENSITIVE_PACKAGES || SENSITIVE_PKG_TOKENS.any { pkg.contains(it) }) {
            return false
        }

        val inputClass = inputType and InputType.TYPE_MASK_CLASS
        val variation = inputType and InputType.TYPE_MASK_VARIATION

        if (inputClass != InputType.TYPE_CLASS_TEXT ||
            (inputType and InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS) != 0
        ) {
            return false
        }
        return when (variation) {
            InputType.TYPE_TEXT_VARIATION_NORMAL,
            InputType.TYPE_TEXT_VARIATION_SHORT_MESSAGE,
            InputType.TYPE_TEXT_VARIATION_LONG_MESSAGE,
            InputType.TYPE_TEXT_VARIATION_WEB_EDIT_TEXT -> true
            else -> false
        }
    }

    /**
     * Content-level privacy guardrail matching C++ `LocalPersonalizer::isSafeWordForLearning`:
     * rejects digits/PINs/OTPs, emails, URLs, underscores/identifiers, long all-caps codes, and multi-hump tokens.
     */
    fun isSafeWordForLearning(raw: String): Boolean {
        if (raw.isEmpty() || raw.length > 64) return false
        val s = Normalizer.normalize(raw, Normalizer.Form.NFC)
        var cpCount = 0
        var alphaCount = 0
        var upperCount = 0
        var internalUpper = 0
        var offset = 0
        while (offset < s.length) {
            val isFirst = (cpCount == 0)
            val cp = s.codePointAt(offset)
            offset += Character.charCount(cp)
            val isLast = (offset >= s.length)

            if (Character.isDigit(cp)) return false
            val isAposOrHyphen = (cp == '\''.code || cp == 0x2019 || cp == '-'.code)
            if (isAposOrHyphen) {
                if (isFirst || isLast) return false
            } else if (Character.isLetter(cp)) {
                alphaCount++
                if (Character.isUpperCase(cp) || Character.isTitleCase(cp)) {
                    upperCount++
                    if (!isFirst) internalUpper++
                }
            } else {
                return false
            }
            cpCount++
        }
        if (cpCount < 2 || cpCount > 28 || alphaCount < 2) return false
        if (upperCount == alphaCount && alphaCount >= 5) return false
        if (internalUpper >= 2) return false
        return true
    }

    /**
     * Scrubs preceding context before local SQLite persistence so stray numbers, emails, URLs,
     * or secret-like tokens typed earlier in a normal chat line are never written to disk.
     */
    fun sanitizeContextForLocalStore(contextPrev: String, maxChars: Int = 60): String {
        if (contextPrev.isBlank()) return ""
        val tail = if (contextPrev.length > maxChars * 2) contextPrev.takeLast(maxChars * 2) else contextPrev
        val trailingSpace = tail.endsWith(' ')
        val cleaned = tail.trim().split(Regex("\\s+")).mapNotNull { tok ->
            val stripped = tok.trim(',', '.', ';', '!', '?')
            if (stripped.length == 1 && stripped[0].isLetter()) {
                tok
            } else if (isSafeWordForLearning(stripped)) {
                tok
            } else {
                null
            }
        }.joinToString(" ")
        if (cleaned.isEmpty()) return ""
        val out = if (trailingSpace) "$cleaned " else cleaned
        return if (out.length > maxChars) out.takeLast(maxChars) else out
    }

    fun isPasswordField(info: EditorInfo?): Boolean {
        if (info == null) return false
        val inputClass = info.inputType and InputType.TYPE_MASK_CLASS
        val variation = info.inputType and InputType.TYPE_MASK_VARIATION
        return (inputClass == InputType.TYPE_CLASS_NUMBER &&
            variation == InputType.TYPE_NUMBER_VARIATION_PASSWORD) ||
            (inputClass == InputType.TYPE_CLASS_TEXT && (
                variation == InputType.TYPE_TEXT_VARIATION_PASSWORD ||
                    variation == InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD ||
                    variation == InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD
                ))
    }

    fun categorizePackage(pkg: String?): String {
        val p = pkg.orEmpty().lowercase()
        return when {
            p.contains("telegram") || p.contains("signal") || p.contains("whatsapp") || p.contains("messaging") -> "chat"
            p.contains("twitter") || p.contains("reddit") -> "social"
            p.contains("mail") || p.contains("gmail") -> "email"
            p.contains("term") || p.contains("code") || p.contains("orb") || p.contains("sidesystem") -> "dev"
            p.contains("browser") || p.contains("chrome") || p.contains("firefox") || p.contains("helium") -> "web"
            else -> "other"
        }
    }
}
