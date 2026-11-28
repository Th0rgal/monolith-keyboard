#include "autocorrect_engine.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <sstream>

namespace monolith {

AutocorrectEngine::AutocorrectEngine() = default;

bool AutocorrectEngine::loadLexicon(const std::string& bin_path) {
    return lexicon_.loadBinaryFile(bin_path);
}

size_t AutocorrectEngine::loadPersonalDictionary(const std::string& path) {
    return lexicon_.loadPersonalWords(path);
}

bool AutocorrectEngine::loadLanguageModel(const std::string& gguf_path, int n_threads) {
    return reranker_.loadModel(gguf_path, n_threads, /*n_ctx=*/128);
}

bool AutocorrectEngine::loadSpatialCalibration(int display_id, const std::string& json_text) {
    return spatialFor(display_id).loadCalibrationJson(json_text);
}

std::string AutocorrectEngine::exportSpatialCalibration(int display_id) const {
    return spatialFor(display_id).exportCalibrationJson();
}

void AutocorrectEngine::addPersonalWord(const std::string& word) {
    lexicon_.addPersonalWord(word);
}

bool AutocorrectEngine::shouldNeverAutocorrect(const std::string& raw) {
    if (raw.size() <= 1) return true;
    // Never touch tokens with digits, URLs, paths, code identifiers, emails, handles
    int upper_count = 0;
    int alpha_count = 0;
    for (unsigned char c : raw) {
        if (std::isdigit(c) || c == '_' || c == '/' || c == '\\' || c == '@' ||
            c == '.' || c == ':' || c == '#' || c == '$' || c == '-' || c == '+') {
            return true;
        }
        if (c >= 'A' && c <= 'Z') {
            ++upper_count;
            ++alpha_count;
        } else if ((c >= 'a' && c <= 'z') || c >= 0xC0) {
            ++alpha_count;
        }
    }
    // Protect ALL-CAPS acronyms (API, SSH, APK, NDK, CI, PR, etc.) and CamelCase code identifiers
    if (alpha_count >= 2 && upper_count == alpha_count) return true;
    if (raw.size() >= 3 && upper_count >= 2) return true;
    return false;
}

std::string AutocorrectEngine::matchCasing(const std::string& raw_typed, const std::string& candidate) {
    if (raw_typed.empty() || candidate.empty()) return candidate;
    // Preserve explicit proper-noun / English "I" / "I'm" capitalization from lexicon
    if (candidate[0] >= 'A' && candidate[0] <= 'Z') return candidate;

    // If raw started with an uppercase ASCII letter, capitalize candidate's first letter
    unsigned char c0 = static_cast<unsigned char>(raw_typed[0]);
    if (c0 >= 'A' && c0 <= 'Z') {
        std::string out = candidate;
        unsigned char k0 = static_cast<unsigned char>(out[0]);
        if (k0 >= 'a' && k0 <= 'z') {
            out[0] = static_cast<char>(k0 - 'a' + 'A');
        } else if (out.size() >= 2 && static_cast<unsigned char>(out[0]) == 0xC3) {
            // UTF-8 Latin-1 Supplement lowercase (0xA0..0xBE) -> uppercase (-0x20)
            unsigned char b1 = static_cast<unsigned char>(out[1]);
            if (b1 >= 0xA0 && b1 <= 0xBE && b1 != 0xB7) {
                out[1] = static_cast<char>(b1 - 0x20);
            }
        }
        return out;
    }
    return candidate;
}

void AutocorrectEngine::updateLanguageAffinity(const std::string& context_before) {
    if (context_before.empty()) return;
    // Scan last 6 tokens in context to estimate smooth FR vs EN affinity in [-1, +1]
    std::vector<std::string> words;
    std::string cur;
    for (char ch : context_before) {
        if (ch == ' ' || ch == '\n' || ch == '\t' || ch == ',' || ch == '.' || ch == '!' || ch == '?') {
            if (!cur.empty()) {
                words.push_back(cur);
                cur.clear();
            }
        } else {
            cur.push_back(ch);
        }
    }
    if (!cur.empty()) words.push_back(cur);

    float score = 0.0f;
    float weight = 1.0f;
    int seen = 0;
    for (int i = static_cast<int>(words.size()) - 1; i >= 0 && seen < 6; --i) {
        uint8_t flags = 0;
        if (lexicon_.isExactWord(words[i], &flags, nullptr)) {
            bool is_fr = (flags & kLangFr) != 0;
            bool is_en = (flags & kLangEn) != 0;
            if (is_fr && !is_en) score += weight;
            else if (is_en && !is_fr) score -= weight;
            weight *= 0.82f;
            ++seen;
        }
    }
    if (seen > 0) {
        float instant = std::clamp(score / 2.2f, -1.0f, 1.0f);
        fr_affinity_ = 0.35f * fr_affinity_ + 0.65f * instant;
    }
}

std::vector<std::string> AutocorrectEngine::suggestWhileTyping(
    int display_id,
    const std::string& raw_typed,
    const std::vector<TouchPoint>& touches,
    const std::string& context_before) {
    updateLanguageAffinity(context_before);
    std::vector<std::string> out;
    if (raw_typed.empty()) return out;

    const auto& sp = spatialFor(display_id);
    auto cands = lexicon_.generateCandidates(raw_typed, touches, sp, fr_affinity_, 6);

    // Slot 0: raw typed (verbatim escape hatch, iOS style) if not already top
    // Actually on iOS: center slot = best correction/completion, left = verbatim quoted or 2nd, right = 3rd.
    // Here we return ordered [best_1, best_2, best_3] and let UI lay out [raw | best | alt].
    for (const auto& c : cands) {
        std::string w = matchCasing(raw_typed, c.word);
        if (std::find(out.begin(), out.end(), w) == out.end()) {
            out.push_back(std::move(w));
            if (out.size() >= 3) break;
        }
    }

    if (out.size() < 3 && raw_typed.size() >= 2) {
        auto prefs = lexicon_.prefixCompletions(raw_typed, fr_affinity_, 3);
        for (const auto& p : prefs) {
            std::string w = matchCasing(raw_typed, p.word);
            if (std::find(out.begin(), out.end(), w) == out.end()) {
                out.push_back(std::move(w));
                if (out.size() >= 3) break;
            }
        }
    }
    return out;
}

CommitDecision AutocorrectEngine::decideOnCommit(
    int display_id,
    const std::string& raw_typed,
    const std::vector<TouchPoint>& touches,
    const std::string& context_before) {
    CommitDecision dec;
    dec.raw_text = raw_typed;
    dec.commit_text = raw_typed;
    dec.was_autocorrected = false;

    if (raw_typed.empty()) return dec;
    updateLanguageAffinity(context_before);

    if (shouldNeverAutocorrect(raw_typed)) {
        dec.suggestions.push_back(raw_typed);
        return dec;
    }

    // Special subtle single-word rules: English standalone "i" -> "I" when in EN context
    if (raw_typed == "i" && fr_affinity_ < 0.15f) {
        dec.commit_text = "I";
        dec.was_autocorrected = true;
        dec.confidence = 0.95f;
        dec.suggestions = {"I", "i"};
        return dec;
    }

    const auto& sp = spatialFor(display_id);
    auto cands = lexicon_.generateCandidates(raw_typed, touches, sp, fr_affinity_, 12);
    if (cands.empty()) {
        dec.suggestions.push_back(raw_typed);
        return dec;
    }

    uint8_t raw_flags = 0;
    float raw_unigram = -15.0f;
    const bool raw_is_exact = lexicon_.isExactWord(raw_typed, &raw_flags, &raw_unigram);
    const std::string raw_lower = Lexicon::toLowerUtf8(raw_typed);

    // Optional on-device bilingual Transformer reranking
    if (reranker_.isLoaded()) {
        std::vector<std::string> cand_words;
        cand_words.reserve(cands.size());
        for (const auto& c : cands) cand_words.push_back(matchCasing(raw_typed, c.word));
        auto lm_scores = reranker_.scoreCandidates(context_before, cand_words, cfg_.lm_budget_ms);
        if (lm_scores.size() == cands.size()) {
            for (size_t i = 0; i < cands.size(); ++i) {
                cands[i].lm_logp = lm_scores[i];
                // Combine spatial likelihood + Transformer contextual LM + light unigram prior
                cands[i].total_score =
                    1.30f * cands[i].spatial_logp +
                    cfg_.lm_weight * cands[i].lm_logp +
                    0.22f * cands[i].unigram_logp +
                    ((cands[i].flags & kLangPersonal) ? 0.65f : 0.0f);
            }
            std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) {
                return a.total_score > b.total_score;
            });
        }
    }

    // Populate top-3 suggestion bar items
    for (const auto& c : cands) {
        std::string w = matchCasing(raw_typed, c.word);
        if (std::find(dec.suggestions.begin(), dec.suggestions.end(), w) == dec.suggestions.end()) {
            dec.suggestions.push_back(std::move(w));
            if (dec.suggestions.size() >= 3) break;
        }
    }

    const Candidate& best = cands[0];
    std::string best_cased = matchCasing(raw_typed, best.word);
    if (Lexicon::toLowerUtf8(best_cased) == raw_lower && best_cased == raw_typed) {
        // Already exact!
        dec.commit_text = raw_typed;
        dec.was_autocorrected = false;
        dec.confidence = 1.0f;
        return dec;
    }

    // Case 1: Accent or apostrophe restoration (folded(best) == folded(raw), e.g. "agreable"->"agréable", "cest"->"c'est")
    if (best.is_exact_folded && (best.flags & kFlagAccentOrApos)) {
        // If raw is ALSO an exact valid word (e.g. "a" vs "à", "ou" vs "où", "sur" vs "sûr", "ca" vs "ça"),
        // be extra careful! Only replace if LM is loaded and strongly prefers the accented variant,
        // OR for "ca" in French context where "ca" is almost never a French word.
        if (raw_is_exact) {
            // Find raw candidate score
            float raw_score = -1e9f;
            for (const auto& c : cands) {
                if (c.is_exact_raw) { raw_score = c.total_score; break; }
            }
            float margin = best.total_score - raw_score;
            bool allow_replace = false;
            if (reranker_.isLoaded() && margin >= 1.6f) {
                allow_replace = true;
            } else if (raw_lower == "ca" && fr_affinity_ > 0.25f) {
                allow_replace = true;
            }
            if (allow_replace) {
                dec.commit_text = best_cased;
                dec.was_autocorrected = true;
                dec.is_accent_only = true;
                dec.confidence = std::clamp(0.5f + 0.15f * margin, 0.55f, 0.99f);
            }
            return dec;
        } else {
            // Raw without accent/apostrophe is NOT a valid word (e.g. "deja", "agreable", "cest", "francais", "dont")
            // Restore accent/apostrophe smoothly!
            if (best.unigram_logp > -12.5f) {
                dec.commit_text = best_cased;
                dec.was_autocorrected = true;
                dec.is_accent_only = true;
                dec.confidence = 0.92f;
            }
            return dec;
        }
    }

    // Case 2: Raw is ALREADY a valid dictionary word (in FR, EN, or personal/tech)!
    // Subtle iOS rule: NEVER hijack a valid word unless contextual LM + spatial evidence is overwhelming!
    if (raw_is_exact) {
        if (raw_flags & (kLangPersonal | kLangTech)) {
            return dec;  // Sacred: never overwrite personal or tech vocabulary
        }
        if (raw_typed.size() <= 3) {
            return dec;  // Short valid words ("son", "ton", "car", "bar", "for", "far", "put", "but") stay untouched
        }
        if (!reranker_.isLoaded()) {
            return dec;  // Without neural context, never replace a valid word
        }
        float raw_score = -1e9f;
        for (const auto& c : cands) {
            if (c.is_exact_raw) { raw_score = c.total_score; break; }
        }
        float gap = best.total_score - raw_score;
        if (best.edit_distance == 1 && gap >= cfg_.valid_word_min_lm_gap && best.spatial_logp > -2.5f) {
            dec.commit_text = best_cased;
            dec.was_autocorrected = true;
            dec.confidence = std::clamp(0.5f + 0.1f * (gap - cfg_.valid_word_min_lm_gap), 0.6f, 0.95f);
        }
        return dec;
    }

    // Case 3: Raw is NOT a valid word (genuine typo, e.g. "frnaçais", "beaucopu", "keybaord", "teh")
    // Auto-correct cleanly when spatial alignment is plausible and word is reasonably common
    if (raw_typed.size() >= 3) {
        bool plausible_spatial = (best.edit_distance == 1 && best.spatial_logp > -4.6f) ||
                                 (best.edit_distance == 2 && raw_typed.size() >= 5 && best.spatial_logp > -6.5f);
        float min_freq = (best.edit_distance == 1) ? -14.8f : -12.5f;
        bool common_enough = (best.unigram_logp > min_freq) || ((best.flags & kLangPersonal) != 0);
        if (plausible_spatial && common_enough) {
            dec.commit_text = best_cased;
            dec.was_autocorrected = true;
            dec.confidence = std::clamp(0.88f + 0.05f * best.spatial_logp, 0.55f, 0.96f);
        }
    }
    return dec;
}

std::vector<std::string> AutocorrectEngine::predictNextWords(const std::string& context_before, int top_k) {
    updateLanguageAffinity(context_before);
    if (reranker_.isLoaded()) {
        auto preds = reranker_.predictNextWords(context_before, top_k);
        std::vector<std::string> out;
        out.reserve(preds.size());
        for (auto& p : preds) out.push_back(std::move(p.first));
        if (!out.empty()) return out;
    }
    // Lightweight bilingual fallback when no GGUF loaded yet
    if (fr_affinity_ >= 0.0f) {
        return {"de", "je", "c'est"};
    }
    return {"I", "the", "to"};
}

void AutocorrectEngine::recordAcceptedWord(
    int display_id,
    const std::string& word,
    const std::vector<TouchPoint>& touches) {
    std::string folded = Lexicon::foldAscii(word);
    if (folded.size() != touches.size()) return;
    auto& sp = spatialFor(display_id);
    for (size_t i = 0; i < folded.size(); ++i) {
        sp.observeConfirmedTouch(folded[i], touches[i].x, touches[i].y, 0.015f);
    }
}

void AutocorrectEngine::recordRevertedCorrection(
    const std::string& raw_typed,
    const std::string& rejected_correction) {
    (void)rejected_correction;
    // Immediately protect raw_typed in-session so the keyboard doesn't fight the user twice!
    if (raw_typed.size() >= 2 && !shouldNeverAutocorrect(raw_typed)) {
        lexicon_.addPersonalWord(raw_typed, -5.2f);
    }
}

}  // namespace monolith
