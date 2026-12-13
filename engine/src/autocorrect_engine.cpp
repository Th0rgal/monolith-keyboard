#include "autocorrect_engine.h"
#include "normalization.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <sstream>

namespace monolith {

AutocorrectEngine::AutocorrectEngine() = default;

bool AutocorrectEngine::loadLexicon(const std::string& bin_path) {
    return lexicon_.loadBinaryFile(bin_path);
}

size_t AutocorrectEngine::loadPersonalDictionary(const std::string& path) {
    return lexicon_.loadPersonalWords(path);
}

void AutocorrectEngine::addShortcut(const std::string& trigger, const std::string& expansion) {
    if (trigger.empty() || expansion.empty()) return;
    shortcuts_[Lexicon::toLowerUtf8(trigger)] = expansion;
}

size_t AutocorrectEngine::loadShortcuts(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return 0;
    size_t count = 0;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        while (!line.empty() && line.back() == '\r') line.pop_back();
        auto tab = line.find('\t');
        if (tab == std::string::npos) continue;
        std::string trig = line.substr(0, tab);
        std::string exp = line.substr(tab + 1);
        if (!trig.empty() && !exp.empty()) {
            addShortcut(trig, exp);
            ++count;
        }
    }
    return count;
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
    if (raw.size() <= 1 || raw.find_first_of("<>") != std::string::npos) return true;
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
    if (alpha_count >= 2 && upper_count == alpha_count) return true;
    if (raw.size() >= 3 && upper_count >= 2) return true;
    return false;
}

std::string AutocorrectEngine::matchCasing(const std::string& raw_typed, const std::string& candidate) {
    if (raw_typed.empty() || candidate.empty()) return candidate;
    if (candidate[0] >= 'A' && candidate[0] <= 'Z') return candidate;

    unsigned char c0 = static_cast<unsigned char>(raw_typed[0]);
    if (c0 >= 'A' && c0 <= 'Z') {
        std::string out = candidate;
        unsigned char k0 = static_cast<unsigned char>(out[0]);
        if (k0 >= 'a' && k0 <= 'z') {
            out[0] = static_cast<char>(k0 - 'a' + 'A');
        } else if (out.size() >= 2 && static_cast<unsigned char>(out[0]) == 0xC3) {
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
        fr_affinity_ = 0.25f * fr_affinity_ + 0.75f * instant;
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

    // Show personal shortcut preview first if exact trigger matches
    auto sit = shortcuts_.find(Lexicon::toLowerUtf8(raw_typed));
    if (sit != shortcuts_.end()) {
        out.push_back(sit->second);
    }

    // Single-letter French accent/cedilla live suggestions ("a" -> "à", "c" -> "ç", "ca" -> "ça")
    const std::string raw_low = Lexicon::toLowerUtf8(raw_typed);
    if (raw_low == "a" && fr_affinity_ >= -0.15f) {
        out.push_back(raw_typed == "A" ? "À" : "à");
        out.push_back(raw_typed);
        return out;
    }
    if (raw_low == "c" && fr_affinity_ >= -0.15f) {
        out.push_back(raw_typed == "C" ? "Ç" : "ç");
        out.push_back(raw_typed == "C" ? "Ça" : "ça");
        out.push_back(raw_typed);
        return out;
    }
    if (raw_low == "ca" && fr_affinity_ >= -0.15f) {
        out.push_back(matchCasing(raw_typed, "ça"));
    }

    // French elision prefix handling (l', d', n', j', m', t', s', c', qu', jusqu', lorsqu', puisqu')
    {
        auto apos = raw_typed.find('\'');
        if (apos != std::string::npos && apos >= 1 && apos <= 6 && apos + 2 <= raw_typed.size() &&
            !lexicon_.isExactWord(raw_typed)) {
            std::string pfx_low = Lexicon::toLowerUtf8(raw_typed.substr(0, apos + 1));
            if (pfx_low == "l'" || pfx_low == "d'" || pfx_low == "n'" || pfx_low == "j'" ||
                pfx_low == "m'" || pfx_low == "t'" || pfx_low == "s'" || pfx_low == "c'" ||
                pfx_low == "qu'" || pfx_low == "jusqu'" || pfx_low == "lorsqu'" || pfx_low == "puisqu'") {
                std::string orig_pfx = raw_typed.substr(0, apos + 1);
                std::string stem = raw_typed.substr(apos + 1);
                std::vector<TouchPoint> stem_touches;
                if (touches.size() == raw_typed.size()) {
                    stem_touches.assign(touches.begin() + static_cast<ptrdiff_t>(apos + 1), touches.end());
                }
                auto stem_sugs = suggestWhileTyping(display_id, stem, stem_touches, context_before + " de ");
                for (const auto& s : stem_sugs) {
                    std::string full = orig_pfx + s;
                    if (std::find(out.begin(), out.end(), full) == out.end()) {
                        out.push_back(std::move(full));
                        if (out.size() >= 3) break;
                    }
                }
                if (!out.empty()) return out;
            }
        }
    }

    const auto& sp = spatialFor(display_id);
    auto cands = lexicon_.generateCandidates(raw_typed, touches, sp, fr_affinity_, 6);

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

    // 0. Personal Text Replacement shortcuts (from iPhone TextReplacements.db or user config)
    const std::string raw_lower = Lexicon::toLowerUtf8(raw_typed);
    auto sit = shortcuts_.find(raw_lower);
    if (sit != shortcuts_.end()) {
        dec.commit_text = sit->second;
        dec.was_autocorrected = true;
        dec.is_shortcut = true;
        dec.confidence = 1.0f;
        dec.suggestions = {sit->second, raw_typed};
        return dec;
    }

    uint8_t raw_flags = 0;
    float raw_unigram = -15.0f;
    const bool raw_is_exact = lexicon_.isExactWord(raw_typed, &raw_flags, &raw_unigram);
    if (raw_is_exact && (raw_flags & kLangPersonal)) {
        dec.suggestions.push_back(raw_typed);
        return dec;
    }

    // Helper to extract the last word before cursor (lowercased, trailing punctuation stripped)
    auto lastContextWord = [&]() -> std::string {
        int i = static_cast<int>(context_before.size()) - 1;
        while (i >= 0 && (context_before[i] == ' ' || context_before[i] == '\n' ||
                          context_before[i] == '\t' || context_before[i] == ',' ||
                          context_before[i] == '.' || context_before[i] == '!' ||
                          context_before[i] == '?' || context_before[i] == ':' ||
                          context_before[i] == ';')) {
            --i;
        }
        int end = i + 1;
        while (i >= 0 && context_before[i] != ' ' && context_before[i] != '\n' &&
               context_before[i] != '\t' && context_before[i] != ',' &&
               context_before[i] != '.' && context_before[i] != '!' &&
               context_before[i] != '?' && context_before[i] != ':' &&
               context_before[i] != ';') {
            --i;
        }
        if (end <= i + 1) return "";
        return Lexicon::toLowerUtf8(context_before.substr(static_cast<size_t>(i + 1), static_cast<size_t>(end - (i + 1))));
    };

    // 1. Standalone 1-letter contextual inference BEFORE shouldNeverAutocorrect()
    //    - English "i" -> "I" when in EN context
    //    - French "a"/"A" -> "à"/"À" when in FR context and NOT the verb "avoir" ("il a", "elle a", "on a", "il y a", "ça a")
    if (raw_typed == "i" && fr_affinity_ < 0.15f) {
        dec.commit_text = "I";
        dec.was_autocorrected = true;
        dec.confidence = 0.95f;
        dec.suggestions = {"I", "i"};
        return dec;
    }
    if (raw_typed == "a" || raw_typed == "A") {
        const std::string accented = (raw_typed == "A") ? "À" : "à";
        const std::string prev = lastContextWord();
        auto isAvoirSubject = [](const std::string& w) -> bool {
            if (w.empty()) return false;
            static const char* const kAvoirPrev[] = {
                "il", "elle", "on", "qui", "y", "ca", "ça", "cela", "ceci",
                "ne", "en", "qu'il", "qu'elle", "qu'on", "personne", "quelqu'un",
                "chacun", "m'a", "t'a", "l'a", "n'a", "s'a", "m'", "t'", "l'", "n'", "s'"
            };
            for (const char* p : kAvoirPrev) {
                if (w == p) return true;
            }
            return false;
        };
        auto isStrongFrenchPrepositionCue = [](const std::string& w) -> bool {
            if (w.empty()) return false;
            static const char* const kFrCue[] = {
                "vais", "vas", "va", "allons", "allez", "vont", "aller",
                "suis", "es", "est", "sommes", "êtes", "etes", "sont", "être", "etre",
                "pense", "penses", "pensez", "penser", "retour", "retourner",
                "arrive", "arrives", "arriver", "grâce", "grace", "face", "quant",
                "prêt", "pret", "prête", "prete", "jusqu", "parler", "parle",
                "dire", "dit", "dis", "donner", "donne", "envoyer", "envoie",
                "demander", "demande", "répondre", "repondre", "réponds", "reponds",
                "aider", "aide", "commencer", "commence", "continuer", "continue",
                "chercher", "cherche", "jouer", "joue", "travailler", "travaille",
                "habiter", "habite", "rester", "reste", "partir", "pars", "part",
                "venir", "viens", "vient", "rdv", "rendez-vous", "dispo", "disponible",
                "tout", "peu", "tour", "petit", "pas", "rien", "bon", "facile",
                "difficile", "merci", "bienvenue", "salut", "coucou", "oui", "non",
                "mais", "ou", "et", "donc", "c'est", "tu", "je", "nous", "vous",
                "ils", "elles", "ici", "là", "la", "de", "retrouver", "envie",
                "besoin", "droit", "mal", "peur", "hâte", "hate", "tard", "tôt", "tot"
            };
            for (const char* p : kFrCue) {
                if (w == p) return true;
            }
            return false;
        };

        bool should_accent_a = false;
        if (reranker_.isLoaded() && fr_affinity_ >= -0.05f && !isAvoirSubject(prev)) {
            auto scores = reranker_.scoreCandidates(context_before, {raw_typed, accented}, cfg_.lm_budget_ms,
                                                    &dec.score_outcome);
            if (scores.size() == 2 && scores[1] > scores[0] + 0.35f) {
                should_accent_a = true;
            }
        }
        if (!should_accent_a && !isAvoirSubject(prev)) {
            if (isStrongFrenchPrepositionCue(prev) && fr_affinity_ >= -0.10f) {
                should_accent_a = true;
            } else if (fr_affinity_ > 0.12f && !prev.empty()) {
                should_accent_a = true;
            } else if (fr_affinity_ > 0.35f && prev.empty()) {
                should_accent_a = true;
            }
        }

        if (should_accent_a) {
            dec.commit_text = accented;
            dec.was_autocorrected = true;
            dec.is_accent_only = true;
            dec.confidence = 0.88f;
            dec.suggestions = {accented, raw_typed};
            return dec;
        }
        if (fr_affinity_ >= -0.15f) {
            dec.suggestions = {raw_typed, accented};
        } else {
            dec.suggestions = {raw_typed};
        }
        return dec;
    }

    if (shouldNeverAutocorrect(raw_typed)) {
        dec.suggestions.push_back(raw_typed);
        return dec;
    }

    // French elision prefix handling: split "j'espere" -> "j'" + "espere", "l'interfsce" -> "l'" + "interfsce"
    {
        auto apos = raw_typed.find('\'');
        if (apos != std::string::npos && apos >= 1 && apos <= 6 && apos + 2 <= raw_typed.size() &&
            !lexicon_.isExactWord(raw_typed)) {
            std::string pfx_low = Lexicon::toLowerUtf8(raw_typed.substr(0, apos + 1));
            if (pfx_low == "l'" || pfx_low == "d'" || pfx_low == "n'" || pfx_low == "j'" ||
                pfx_low == "m'" || pfx_low == "t'" || pfx_low == "s'" || pfx_low == "c'" ||
                pfx_low == "qu'" || pfx_low == "jusqu'" || pfx_low == "lorsqu'" || pfx_low == "puisqu'") {
                std::string orig_pfx = raw_typed.substr(0, apos + 1);
                std::string stem = raw_typed.substr(apos + 1);
                std::vector<TouchPoint> stem_touches;
                if (touches.size() == raw_typed.size()) {
                    stem_touches.assign(touches.begin() + static_cast<ptrdiff_t>(apos + 1), touches.end());
                }
                CommitDecision sub = decideOnCommit(display_id, stem, stem_touches, context_before + orig_pfx);
                dec.score_outcome = sub.score_outcome;
                dec.commit_text = orig_pfx + sub.commit_text;
                dec.was_autocorrected = sub.was_autocorrected;
                dec.is_accent_only = sub.is_accent_only;
                dec.confidence = sub.confidence;
                for (const auto& s : sub.suggestions) {
                    dec.suggestions.push_back(orig_pfx + s);
                }
                return dec;
            }
        }
    }

    const auto& sp = spatialFor(display_id);
    auto cands = lexicon_.generateCandidates(raw_typed, touches, sp, fr_affinity_, 12);
    if (cands.empty()) {
        dec.suggestions.push_back(raw_typed);
        return dec;
    }

    const bool has_raw = std::any_of(cands.begin(), cands.end(), [](const Candidate& candidate) {
        return candidate.is_exact_raw;
    });
    if (raw_is_exact && !has_raw) return dec;
    bool scored = false;
    if (reranker_.isLoaded() && context_before.find_first_not_of(" \t\r\n") != std::string::npos &&
        Lexicon::foldAscii(raw_typed).size() > 2) {
        std::vector<std::string> cand_words;
        cand_words.reserve(cands.size());
        for (const auto& c : cands) cand_words.push_back(matchCasing(raw_typed, c.word));
        auto lm_scores = reranker_.scoreCandidates(context_before, cand_words, cfg_.lm_budget_ms, &dec.score_outcome);
        if (lm_scores.size() == cands.size()) {
            scored = true;
            for (size_t i = 0; i < cands.size(); ++i) {
                cands[i].lm_logp = lm_scores[i];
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

    for (const auto& c : cands) {
        std::string w = matchCasing(raw_typed, c.word);
        if (std::find(dec.suggestions.begin(), dec.suggestions.end(), w) == dec.suggestions.end()) {
            dec.suggestions.push_back(std::move(w));
            if (dec.suggestions.size() >= 3) break;
        }
    }

    // Promote French accented/cedilla exact-folded sibling when the unaccented form only won
    // due to the raw-exact bonus (e.g. "ca" -> "ça", "facade" -> "façade", "francais" -> "français", "deja" -> "déjà").
    size_t best_idx = 0;
    if (cands[0].is_exact_raw) {
        bool raw_is_en_only = ((raw_flags & kLangEn) != 0) && ((raw_flags & kLangFr) == 0);
        for (size_t i = 1; i < cands.size(); ++i) {
            const auto& cand = cands[i];
            if (!cand.is_exact_folded || !(cand.flags & kFlagAccentOrApos)) continue;
            bool cand_is_fr = (cand.flags & kLangFr) != 0;
            bool has_cedilla_or_grave_a =
                (cand.word.find("\xC3\xA7") != std::string::npos) ||  // ç
                (cand.word.find("\xC3\x87") != std::string::npos) ||  // Ç
                (cand.word.find("\xC3\xA0") != std::string::npos) ||  // à
                (cand.word.find("\xC3\x80") != std::string::npos);    // À
            if (raw_lower == "ca" && cand.word == "ça" && fr_affinity_ >= -0.15f) {
                best_idx = i;
                break;
            }
            if (cand_is_fr && fr_affinity_ > 0.05f &&
                !(raw_flags & (kLangPersonal | kLangTech)) &&
                (raw_is_en_only || has_cedilla_or_grave_a || cand.unigram_logp >= raw_unigram - 0.5f)) {
                best_idx = i;
                break;
            }
        }
    }

    const Candidate& best = cands[best_idx];
    std::string best_cased = matchCasing(raw_typed, best.word);
    if (normalizeNfc(best_cased) == normalizeNfc(raw_typed)) {
        dec.commit_text = raw_typed;
        dec.was_autocorrected = false;
        dec.confidence = 1.0f;
        return dec;
    }

    // Case 1: Accent or apostrophe restoration (folded(best) == folded(raw))
    if (best.is_exact_folded && (best.flags & kFlagAccentOrApos)) {
        if (raw_is_exact) {
            float raw_score = -1e9f;
            for (const auto& c : cands) {
                if (c.is_exact_raw) { raw_score = c.total_score; break; }
            }
            float margin = best.total_score - raw_score;
            bool allow_replace = false;
            bool raw_is_en_only = ((raw_flags & kLangEn) != 0) && ((raw_flags & kLangFr) == 0);
            bool best_is_fr = (best.flags & kLangFr) != 0;
            bool has_cedilla_or_grave_a =
                (best.word.find("\xC3\xA7") != std::string::npos) ||  // ç
                (best.word.find("\xC3\x87") != std::string::npos) ||  // Ç
                (best.word.find("\xC3\xA0") != std::string::npos) ||  // à
                (best.word.find("\xC3\x80") != std::string::npos);    // À
            if (scored && margin >= 1.2f) {
                allow_replace = true;
            } else if (raw_lower == "ca" && best.word == "ça" && fr_affinity_ >= -0.15f) {
                allow_replace = true;
            } else if (raw_lower == "dont" && fr_affinity_ < -0.15f && best.word == "don't") {
                // Bilingual smart disambiguation: "dont" stays French in FR, becomes "don't" in EN!
                allow_replace = true;
            } else if (best_is_fr && fr_affinity_ > 0.05f &&
                       !(raw_flags & (kLangPersonal | kLangTech)) &&
                       ((has_cedilla_or_grave_a && raw_typed.size() >= 3) ||
                        (raw_typed.size() >= 4 && (raw_is_en_only || best.unigram_logp >= raw_unigram - 0.4f)))) {
                // French context accent/cedilla restoration (e.g. "debut"->"début", "facade"->"façade", "francais"->"français", "recu"->"reçu", "deja"->"déjà")
                allow_replace = true;
            }
            if (allow_replace) {
                dec.commit_text = best_cased;
                dec.was_autocorrected = true;
                dec.is_accent_only = true;
                dec.confidence = std::clamp(0.65f + 0.12f * std::max(0.0f, margin), 0.65f, 0.99f);
            }
            return dec;
        } else {
            if (best.unigram_logp > -15.5f || (best.flags & kLangPersonal) != 0) {
                dec.commit_text = best_cased;
                dec.was_autocorrected = true;
                dec.is_accent_only = true;
                dec.confidence = 0.92f;
            }
            return dec;
        }
    }

    // Case 2: Raw is ALREADY a valid dictionary word (in FR, EN, or personal/tech)!
    if (raw_is_exact) {
        if (!cfg_.allow_valid_word_override) {
            return dec;
        }
        if (raw_flags & (kLangPersonal | kLangTech)) {
            return dec;
        }
        if (raw_typed.size() <= 2) {
            return dec;
        }
        float raw_score = -1e9f;
        for (const auto& c : cands) {
            if (c.is_exact_raw) { raw_score = c.total_score; break; }
        }
        float gap = best.total_score - raw_score;
        if (scored) {
            if (best.edit_distance == 1 && gap >= cfg_.valid_word_min_lm_gap && best.spatial_logp > -3.2f) {
                dec.commit_text = best_cased;
                dec.was_autocorrected = true;
                dec.confidence = std::clamp(0.55f + 0.1f * (gap - cfg_.valid_word_min_lm_gap), 0.6f, 0.95f);
            }
            return dec;
        }
        // Cross-language false-positive rescue without LM: e.g. typing in FR and hitting
        // "maid" (EN-only) -> "mais" (top FR), "Dams" -> "Dans", "pad" -> "pas".
        bool wrong_lang_fr = (fr_affinity_ > 0.30f && !(raw_flags & kLangFr) && (best.flags & kLangFr));
        bool wrong_lang_en = (fr_affinity_ < -0.30f && !(raw_flags & kLangEn) && (best.flags & kLangEn));
        if ((wrong_lang_fr || wrong_lang_en) &&
            best.edit_distance == 1 &&
            best.spatial_logp > -2.8f &&
            best.unigram_logp > raw_unigram + 2.2f) {
            dec.commit_text = best_cased;
            dec.was_autocorrected = true;
            dec.confidence = std::clamp(0.75f + 0.05f * best.spatial_logp, 0.65f, 0.94f);
        }
        return dec;
    }

    // Case 3: Genuine OOV typo (including clear 2-letter typos like "ui" -> "oui"/"un", "jr" -> "je")
    if (raw_typed.size() == 2) {
        bool tight_spatial = (best.edit_distance == 1 && best.spatial_logp > -4.6f);
        bool very_common = (best.unigram_logp > -8.6f);
        if (tight_spatial && very_common) {
            dec.commit_text = best_cased;
            dec.was_autocorrected = true;
            dec.confidence = std::clamp(0.84f + 0.05f * best.spatial_logp, 0.55f, 0.94f);
        }
    } else if (raw_typed.size() >= 3) {
        bool plausible_spatial =
            (best.edit_distance == 1 && best.spatial_logp > cfg_.max_oov_spatial_penalty_ed1) ||
            (cfg_.allow_ed2_autocorrect && best.edit_distance == 2 && raw_typed.size() >= 4 &&
             best.spatial_logp > cfg_.max_oov_spatial_penalty_ed2);
        float min_freq = (best.edit_distance == 1)
            ? -15.2f
            : (raw_typed.size() == 4 ? -11.5f : -13.5f);
        bool common_enough = (best.unigram_logp > min_freq) || ((best.flags & kLangPersonal) != 0);
        if (plausible_spatial && common_enough) {
            dec.commit_text = best_cased;
            dec.was_autocorrected = true;
            dec.confidence = std::clamp(0.88f + 0.04f * best.spatial_logp, 0.55f, 0.96f);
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
    if (raw_typed.size() >= 2 && !shouldNeverAutocorrect(raw_typed)) {
        lexicon_.addPersonalWord(raw_typed, -5.2f);
    }
}

}  // namespace monolith
