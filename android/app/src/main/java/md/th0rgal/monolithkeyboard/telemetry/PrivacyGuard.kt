package md.th0rgal.monolithkeyboard.telemetry

import android.text.InputType
import android.view.inputmethod.EditorInfo

/**
 * Strict local-privacy guardrails: NEVER log keystrokes, coordinates, or text inside passwords,
 * OTP/PIN fields, incognito windows, password managers, or banking/wallet apps.
 */
object PrivacyGuard {
    private val SENSITIVE_PACKAGES = setOf(
        "com.x8bit.bitwarden",
        "com.bitwarden.authenticator",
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

    fun isSafeToLog(info: EditorInfo?): Boolean {
        if (info == null) return false

        // Respect IME incognito / no-personalized-learning flag
        if ((info.imeOptions and EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING) != 0) {
            return false
        }

        val pkg = info.packageName.orEmpty().lowercase()
        if (pkg.isBlank() || pkg in SENSITIVE_PACKAGES || pkg.contains("bank") || pkg.contains("wallet") || pkg.contains("pass")) {
            return false
        }

        val inputClass = info.inputType and InputType.TYPE_MASK_CLASS
        val variation = info.inputType and InputType.TYPE_MASK_VARIATION

        if (inputClass != InputType.TYPE_CLASS_TEXT || (info.inputType and InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS) != 0) {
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
