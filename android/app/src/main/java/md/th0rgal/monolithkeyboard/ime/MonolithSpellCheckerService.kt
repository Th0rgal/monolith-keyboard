package md.th0rgal.monolithkeyboard.ime

import android.service.textservice.SpellCheckerService
import android.view.textservice.SuggestionsInfo
import android.view.textservice.TextInfo
import md.th0rgal.monolithkeyboard.engine.NativeEngine

/**
 * Bilingual FR + EN + Personal offline Android SpellCheckerService backed by Monolith's lexicon.
 * Replaces Android's single-language English spell checker so valid French words ("ceci", "agréable",
 * "clavier") and tech/personal words are never underlined in red.
 */
class MonolithSpellCheckerService : SpellCheckerService() {

    private var engine: NativeEngine? = null

    override fun onCreate() {
        super.onCreate()
        val eng = NativeEngine()
        // Lightweight lexicon + personal dict only (<3 MiB RAM, sub-millisecond lookups, no GGUF)
        eng.initializeLexiconOnly(applicationContext)
        engine = eng
    }

    override fun onDestroy() {
        engine?.destroy()
        engine = null
        super.onDestroy()
    }

    override fun createSession(): Session = object : Session() {
        override fun onCreate() = Unit

        override fun onGetSuggestions(textInfo: TextInfo?, suggestionsLimit: Int): SuggestionsInfo {
            val word = textInfo?.text?.trim().orEmpty()
            val eng = engine
            if (word.length <= 1 || eng == null || isIgnoredToken(word)) {
                return SuggestionsInfo(SuggestionsInfo.RESULT_ATTR_IN_THE_DICTIONARY, emptyArray())
            }
            if (isKnownBilingualWord(eng, word)) {
                return SuggestionsInfo(SuggestionsInfo.RESULT_ATTR_IN_THE_DICTIONARY, emptyArray())
            }
            val suggs = eng.suggestWhileTyping(0, word, emptyList(), "")
                .take(suggestionsLimit.coerceIn(1, 5))
                .toTypedArray()
            val attrs = if (suggs.isNotEmpty()) {
                SuggestionsInfo.RESULT_ATTR_LOOKS_LIKE_TYPO or SuggestionsInfo.RESULT_ATTR_HAS_RECOMMENDED_SUGGESTIONS
            } else {
                SuggestionsInfo.RESULT_ATTR_LOOKS_LIKE_TYPO
            }
            return SuggestionsInfo(attrs, suggs)
        }

        private fun isKnownBilingualWord(eng: NativeEngine, word: String): Boolean {
            if (eng.isValidWord(word)) return true
            // Normalize curly apostrophe and allow standard French elisions (l'application, d'accord, qu'est...)
            val normalized = word.replace('’', '\'')
            if (normalized != word && eng.isValidWord(normalized)) return true
            val apos = normalized.indexOf('\'')
            if (apos in 1 until normalized.length - 1) {
                val prefix = normalized.substring(0, apos).lowercase()
                val stem = normalized.substring(apos + 1)
                if (prefix in FRENCH_ELISIONS && eng.isValidWord(stem)) {
                    return true
                }
            }
            return false
        }

        private fun isIgnoredToken(word: String): Boolean {
            var upperCount = 0
            var alphaCount = 0
            for (c in word) {
                if (c.isDigit() || c in "_/\\@.:#$+-") return true
                if (c.isUpperCase()) { upperCount++; alphaCount++ }
                else if (c.isLetter()) alphaCount++
            }
            return alphaCount >= 2 && upperCount == alphaCount
        }
    }

    companion object {
        private val FRENCH_ELISIONS = setOf("l", "d", "c", "j", "n", "s", "m", "t", "qu", "jusqu", "lorsqu", "puisqu")
    }
}
