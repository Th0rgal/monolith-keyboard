#include "autocorrect_engine.h"
#include "normalization.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <optional>
#include <sstream>
#include <unicode/uchar.h>
#include <unicode/utf8.h>

namespace monolith {

namespace {

struct WordShape {
    int32_t length = 0;
    bool capitalized = false;
    bool protected_word = false;

    explicit WordShape(const std::string& raw) {
        const auto normalized = normalizeNfc(raw);
        if (normalized.size() > INT32_MAX) {
            protected_word = true;
            return;
        }
        protected_word = normalized.find_first_of("<>_/\\@.:#$-+") != std::string::npos;
        const auto bytes = static_cast<int32_t>(normalized.size());
        int32_t capitals = 0;
        for (int32_t offset = 0; offset < bytes;) {
            UChar32 code;
            U8_NEXT(normalized.data(), offset, bytes, code);
            if (code < 0 || u_isdigit(code)) protected_word = true;
            if (u_isupper(code) || u_istitle(code)) {
                if (length == 0) capitalized = true;
                ++capitals;
            }
            ++length;
        }
        if (length <= 1 || capitals >= 2) protected_word = true;
    }

    std::string matchCasing(const std::string& candidate) const {
        if (!capitalized || candidate.empty() || candidate.size() > INT32_MAX) return candidate;
        int32_t offset = 0;
        UChar32 initial;
        U8_NEXT(candidate.data(), offset, static_cast<int32_t>(candidate.size()), initial);
        if (initial < 0) return candidate;
        const auto upper = u_toupper(initial);
        if (upper == initial) return candidate;
        char buffer[U8_MAX_LENGTH];
        int32_t written = 0;
        U8_APPEND_UNSAFE(buffer, written, upper);
        return std::string(buffer, written) + candidate.substr(offset);
    }
};

struct Elision {
    std::string prefix;
    std::string stem;
    std::vector<TouchPoint> touches;
};

std::optional<Elision> splitElision(const Lexicon& lexicon, const std::string& raw,
                                    const std::vector<TouchPoint>& touches) {
    const auto position = std::min(raw.find('\''), raw.find("’"));
    if (position == 0 || position > 6) return std::nullopt;
    const auto start = position + (raw[position] == '\'' ? 1 : 3);
    if (start >= raw.size() || lexicon.isExactWord(raw)) return std::nullopt;
    const auto prefix = Lexicon::toLowerUtf8(raw.substr(0, position));
    if (prefix != "l" && prefix != "d" && prefix != "n" && prefix != "j" && prefix != "m" &&
        prefix != "t" && prefix != "s" && prefix != "c" && prefix != "qu" && prefix != "jusqu" &&
        prefix != "lorsqu" && prefix != "puisqu") return std::nullopt;
    Elision result{raw.substr(0, start), raw.substr(start), {}};
    if (touches.empty()) return result;
    const auto folded = Lexicon::foldAscii(result.stem);
    if (touches.size() != folded.size() && touches.size() != position + 1 + folded.size()) return result;
    const auto first = touches.end() - static_cast<ptrdiff_t>(folded.size());
    if (std::equal(first, touches.end(), folded.begin(), [](const TouchPoint& point, char key) {
            return point.key == key;
        })) {
        result.touches.assign(first, touches.end());
    }
    return result;
}

}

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

bool AutocorrectEngine::openLanguageModel(
    const std::string& linfer_path,
    const std::string& tokenizer_path,
    int n_threads,
    int max_ctx) {
    return scorer_.open(linfer_path, tokenizer_path, n_threads, max_ctx);
}

void AutocorrectEngine::resetLanguageModel() {
    scorer_.reset();
    fr_affinity_ = 0.0f;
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
    const WordShape shape(raw_typed);
    if (raw_low == "ca" && fr_affinity_ >= -0.15f) {
        out.push_back(shape.matchCasing("ça"));
    }

    if (auto part = splitElision(lexicon_, raw_typed, touches)) {
        auto suggestions = suggestWhileTyping(display_id, part->stem, part->touches, context_before + part->prefix);
        for (const auto& suggestion : suggestions) {
            std::string full = part->prefix + suggestion;
            if (std::find(out.begin(), out.end(), full) == out.end()) {
                out.push_back(std::move(full));
                if (out.size() >= 3) break;
            }
        }
        if (!out.empty()) return out;
    }

    auto hasAsciiVowel = [](const std::string& f) -> bool {
        for (char ch : f) {
            if (ch == 'a' || ch == 'e' || ch == 'i' || ch == 'o' || ch == 'u' || ch == 'y') return true;
        }
        return false;
    };

    const auto& sp = spatialFor(display_id);
    auto cands = lexicon_.generateCandidates(raw_typed, touches, sp, fr_affinity_, 10);
    cands.erase(
        std::remove_if(cands.begin(), cands.end(), [&](const Candidate& c) {
            return !c.is_exact_raw && c.edit_distance > 0 && (c.flags & kLangPersonal) != 0 &&
                   c.folded.size() >= 3 && !hasAsciiVowel(c.folded);
        }),
        cands.end());

    const std::string raw_folded = Lexicon::foldAscii(raw_typed);
    if (!cands.empty() && scorer_.isLoaded() && raw_folded.size() >= 2 &&
        context_before.find_first_not_of(" \t\r\n") != std::string::npos) {
        std::vector<std::string> cand_words;
        cand_words.reserve(cands.size());
        for (const auto& c : cands) {
            cand_words.push_back(c.is_exact_raw ? raw_typed : shape.matchCasing(c.word));
        }
        auto lm_scores = scorer_.scoreCandidates(context_before, cand_words, std::min(14, cfg_.lm_budget_ms));
        if (lm_scores.size() == cands.size()) {
            const int32_t wlen = static_cast<int32_t>(raw_folded.size());
            for (size_t i = 0; i < cands.size(); ++i) {
                auto& c = cands[i];
                c.lm_logp = lm_scores[i];
                const bool c_fr = (c.flags & kLangFr) != 0;
                const bool c_en = (c.flags & kLangEn) != 0;
                float lang_adj = 0.0f;
                if (c_fr && !c_en) {
                    lang_adj = (fr_affinity_ < -0.40f) ? (1.65f * fr_affinity_) : (1.05f * fr_affinity_);
                } else if (c_en && !c_fr) {
                    lang_adj = (fr_affinity_ > 0.40f) ? (-1.65f * fr_affinity_) : (-1.05f * fr_affinity_);
                } else if (c_fr && c_en) {
                    lang_adj = 0.25f * std::fabs(fr_affinity_);
                }
                const float len_bonus = (static_cast<int32_t>(c.folded.size()) == wlen) ? 0.65f : 0.0f;
                const float exact_bonus = c.is_exact_raw ? 0.60f : 0.0f;
                c.total_score = 1.15f * c.spatial_logp + 1.00f * c.lm_logp + 0.24f * c.unigram_logp +
                                lang_adj + len_bonus + exact_bonus;
            }
            std::stable_sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) {
                return a.total_score > b.total_score;
            });
        }
    }

    for (const auto& c : cands) {
        std::string w = shape.matchCasing(c.word);
        if (std::find(out.begin(), out.end(), w) == out.end()) {
            out.push_back(std::move(w));
            if (out.size() >= 3) break;
        }
    }

    if (out.size() < 3 && shape.length >= 2) {
        auto prefs = lexicon_.prefixCompletions(raw_typed, fr_affinity_, 3);
        for (const auto& p : prefs) {
            std::string w = shape.matchCasing(p.word);
            if (std::find(out.begin(), out.end(), w) == out.end()) {
                out.push_back(std::move(w));
                if (out.size() >= 3) break;
            }
        }
    }
    return out;
}

CommitCandidateGroup AutocorrectEngine::inspectCommitCandidates(
    int display_id,
    const std::string& raw_typed,
    const std::vector<TouchPoint>& touches,
    const std::string& context_before) {
    CommitCandidateGroup grp;
    CommitDecision& dec = grp.deterministic_decision;
    dec.raw_text = raw_typed;
    dec.commit_text = raw_typed;
    dec.was_autocorrected = false;

    if (raw_typed.empty()) {
        grp.handled_deterministically = true;
        return grp;
    }

    const std::string raw_lower = Lexicon::toLowerUtf8(raw_typed);
    auto sit = shortcuts_.find(raw_lower);
    if (sit != shortcuts_.end()) {
        dec.commit_text = sit->second;
        dec.was_autocorrected = true;
        dec.is_shortcut = true;
        dec.confidence = 1.0f;
        dec.suggestions = {sit->second, raw_typed};
        grp.handled_deterministically = true;
        return grp;
    }

    const WordShape pre_shape(raw_typed);
    if (!pre_shape.protected_word) {
        if (auto part = splitElision(lexicon_, raw_typed, touches)) {
            auto sub = inspectCommitCandidates(display_id, part->stem, part->touches, context_before + part->prefix);
            sub.deterministic_decision.raw_text = raw_typed;
            if (sub.handled_deterministically) {
                sub.deterministic_decision.commit_text = part->prefix + sub.deterministic_decision.commit_text;
                for (auto& s : sub.deterministic_decision.suggestions) {
                    s = part->prefix + s;
                }
                return sub;
            }
            sub.prefix = part->prefix + sub.prefix;
            return sub;
        }
    }

    updateLanguageAffinity(context_before);

    uint8_t raw_flags = 0;
    float raw_unigram = -15.5f;
    const bool raw_is_exact = lexicon_.isExactWord(raw_typed, &raw_flags, &raw_unigram);
    if (raw_is_exact && (raw_flags & kLangPersonal)) {
        dec.suggestions.push_back(raw_typed);
        grp.handled_deterministically = true;
        return grp;
    }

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
        return Lexicon::toLowerUtf8(
            context_before.substr(static_cast<size_t>(i + 1), static_cast<size_t>(end - (i + 1))));
    };

    if (raw_typed == "i" && fr_affinity_ < 0.15f) {
        dec.commit_text = "I";
        dec.was_autocorrected = true;
        dec.confidence = 0.95f;
        dec.suggestions = {"I", "i"};
        grp.handled_deterministically = true;
        return grp;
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
        if (scorer_.isLoaded() && fr_affinity_ >= -0.05f && !isAvoirSubject(prev)) {
            auto scores = scorer_.scoreCandidates(context_before, {raw_typed, accented}, cfg_.lm_budget_ms,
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
        } else if (fr_affinity_ >= -0.15f) {
            dec.suggestions = {raw_typed, accented};
        } else {
            dec.suggestions = {raw_typed};
        }
        grp.score_outcome = dec.score_outcome;
        grp.handled_deterministically = true;
        return grp;
    }

    const WordShape shape(raw_typed);
    if (shape.protected_word) {
        dec.suggestions.push_back(raw_typed);
        grp.handled_deterministically = true;
        return grp;
    }

    const auto& sp = spatialFor(display_id);
    auto cands = lexicon_.generateCandidates(raw_typed, touches, sp, fr_affinity_, 12);
    if (cands.empty()) {
        dec.suggestions.push_back(raw_typed);
        grp.handled_deterministically = true;
        return grp;
    }

    const bool has_raw = std::any_of(cands.begin(), cands.end(), [](const Candidate& candidate) {
        return candidate.is_exact_raw;
    });
    if (raw_is_exact && !has_raw) {
        grp.handled_deterministically = true;
        return grp;
    }

    // Ensure the raw/keep candidate is always explicitly represented for both OOV and in-lexicon words!
    const std::string raw_folded = Lexicon::foldAscii(raw_typed);
    if (!has_raw) {
        Candidate raw_cand;
        raw_cand.word = raw_typed;
        raw_cand.folded = raw_folded;
        raw_cand.flags = 0;
        raw_cand.spatial_logp = 0.0f;
        raw_cand.unigram_logp = -15.5f;
        raw_cand.lm_logp = 0.0f;
        raw_cand.total_score = -15.5f;
        raw_cand.edit_distance = 0;
        raw_cand.is_exact_folded = true;
        raw_cand.is_exact_raw = true;
        if (cands.size() >= 12) {
            cands.back() = std::move(raw_cand);
        } else {
            cands.push_back(std::move(raw_cand));
        }
    }

    std::vector<std::string> cand_words;
    cand_words.reserve(cands.size());
    for (const auto& c : cands) {
        cand_words.push_back(c.is_exact_raw ? raw_typed : shape.matchCasing(c.word));
    }

    bool scored = false;
    if (scorer_.isLoaded() && context_before.find_first_not_of(" \t\r\n") != std::string::npos &&
        raw_folded.size() >= 2) {
        auto lm_scores = scorer_.scoreCandidates(context_before, cand_words, cfg_.lm_budget_ms, &grp.score_outcome);
        if (lm_scores.size() == cands.size()) {
            scored = true;
            for (size_t i = 0; i < cands.size(); ++i) {
                cands[i].lm_logp = lm_scores[i];
            }
        }
    }

    grp.stem_raw = raw_typed;
    grp.ranker_ctx.raw_typed = raw_typed;
    grp.ranker_ctx.raw_flags = raw_flags;
    grp.ranker_ctx.raw_unigram = raw_is_exact ? raw_unigram : -15.5f;
    grp.ranker_ctx.raw_is_exact = raw_is_exact;
    grp.ranker_ctx.mid_sentence_capitalized =
        CandidateRanker::isMidSentenceCapitalized(shape.capitalized, context_before);
    grp.ranker_ctx.word_length = shape.length;
    grp.ranker_ctx.fr_affinity = fr_affinity_;
    grp.ranker_ctx.has_touches = (!raw_folded.empty() && touches.size() == raw_folded.size());
    grp.ranker_ctx.max_raw_tap_z =
        grp.ranker_ctx.has_touches ? CandidateRanker::computeMaxRawTapZ(raw_folded, touches, sp) : 0.0f;
    grp.ranker_ctx.lm_scored = scored;

    grp.candidates = std::move(cands);
    grp.cased_words = std::move(cand_words);
    CandidateRanker::extractFeatures(grp.ranker_ctx, grp.candidates, grp.features);
    return grp;
}

CommitDecision AutocorrectEngine::decideOnCommit(
    int display_id,
    const std::string& raw_typed,
    const std::vector<TouchPoint>& touches,
    const std::string& context_before) {
    if (use_learned_ranker_) {
        CommitCandidateGroup grp = inspectCommitCandidates(display_id, raw_typed, touches, context_before);
        if (grp.handled_deterministically &&
            (grp.deterministic_decision.was_autocorrected || !grp.candidates.empty() || raw_typed.size() < 4 ||
             lexicon_.isExactWord(raw_typed))) {
            return grp.deterministic_decision;
        }

        CommitDecision dec;
        dec.raw_text = raw_typed;
        dec.commit_text = raw_typed;
        dec.was_autocorrected = false;
        dec.score_outcome = grp.score_outcome;

        const auto ranked = grp.handled_deterministically
            ? std::vector<RankedCandidate>{}
            : ranker_.rankCandidates(grp.ranker_ctx, grp.candidates);
        if (ranked.empty() && grp.handled_deterministically) {
            // Even when single-word candidate recall returned 0 hits (e.g. merged two-word typo
            // "d'svoirbuk" -> "d'avoir un"), allow fallback two-word / slipped-elision rescue below.
            grp.ranker_ctx.raw_is_exact = false;
            grp.ranker_ctx.fr_affinity = fr_affinity_;
            grp.ranker_ctx.word_length = static_cast<int32_t>(Lexicon::foldAscii(raw_typed).size());
        } else if (ranked.empty()) {
            dec.suggestions.push_back(raw_typed);
            return dec;
        }

        const std::string stem_lower = Lexicon::toLowerUtf8(grp.stem_raw);
        const auto& tau = ranker_.thresholds();
        const float fr_aff = grp.ranker_ctx.fr_affinity;
        const bool raw_exact = grp.ranker_ctx.raw_is_exact;
        const uint8_t rflags = grp.ranker_ctx.raw_flags;
        const int32_t wlen = grp.ranker_ctx.word_length;

        auto isCandidateEligible = [&](size_t cidx) -> bool {
            const auto& cand = grp.candidates[cidx];
            if (cand.is_exact_raw || cand.word.empty()) return false;
            if (wlen >= 2 && cand.folded.size() < 2) return false;
            if (cand.edit_distance > 0 && (cand.flags & kLangPersonal) != 0 && cand.folded.size() >= 3) {
                bool any_v = false;
                for (char ch : cand.folded) {
                    if (ch == 'a' || ch == 'e' || ch == 'i' || ch == 'o' || ch == 'u' || ch == 'y') {
                        any_v = true;
                        break;
                    }
                }
                if (!any_v) return false;
            }
            if (cand.word.back() == '\'') return false;
            if (cand.word.size() >= 3 && cand.word.compare(cand.word.size() - 3, 3, "\xE2\x80\x99") == 0) return false;
            const std::string full = grp.prefix + grp.cased_words[cidx];
            if (normalizeNfc(full) == normalizeNfc(raw_typed)) return false;
            if (cand.is_exact_folded && (cand.flags & kFlagAccentOrApos)) {
                const bool best_fr_only = ((cand.flags & kLangFr) != 0) && ((cand.flags & kLangEn) == 0);
                const bool best_en_only = ((cand.flags & kLangEn) != 0) && ((cand.flags & kLangFr) == 0);
                if (raw_exact) {
                    if (stem_lower == "ca" && cand.word == "ça" && fr_aff >= -0.15f && !(rflags & kLangPersonal)) return true;
                    if (stem_lower == "dont" && cand.word == "don't") return fr_aff < -0.15f;
                    if (best_en_only && (rflags & kLangFr) && fr_aff >= -0.15f) return false;
                    if (best_fr_only && (rflags & kLangEn) && !(rflags & kLangFr) && fr_aff < -0.05f) return false;
                    return !(rflags & (kLangPersonal | kLangTech));
                }
                return (cand.unigram_logp > -15.5f || (cand.flags & kLangPersonal) != 0);
            }
            if (raw_exact) {
                if (!cfg_.allow_valid_word_override || (rflags & (kLangPersonal | kLangTech)) != 0 ||
                    cand.edit_distance != 1) {
                    return false;
                }
                if (wlen == 2) {
                    return cfg_.allow_short_valid_word_override && cand.spatial_logp > -4.2f &&
                           cand.unigram_logp > -8.8f;
                }
                return wlen > 2 && cand.spatial_logp > cfg_.max_valid_word_spatial_penalty;
            }
            if (wlen == 2) {
                const float sp_floor = (cfg_.ranker_oov_ed1_offset < -2.0f) ? -7.2f : -4.6f;
                const float uni_floor = (cfg_.ranker_oov_ed1_offset < -2.0f) ? -10.0f : -8.6f;
                return cand.edit_distance == 1 && cand.spatial_logp > sp_floor && cand.unigram_logp > uni_floor;
            }
            if (wlen >= 3) {
                if (cand.edit_distance == 1 && cand.spatial_logp > cfg_.max_oov_spatial_penalty_ed1 &&
                    (cand.unigram_logp > -15.2f || (cand.flags & kLangPersonal) != 0)) {
                    return true;
                }
                if (cfg_.allow_ed2_on_len3 && cand.edit_distance == 2 && wlen == 3 &&
                    cand.spatial_logp > -5.0f &&
                    (cand.unigram_logp > -9.5f || (cand.flags & kLangPersonal) != 0)) {
                    return true;
                }
                if (cfg_.allow_ed2_autocorrect && cand.edit_distance == 2 && wlen >= 4 &&
                    cand.spatial_logp > cfg_.max_oov_spatial_penalty_ed2 &&
                    (cand.unigram_logp > (wlen == 4 ? std::max(-12.5f, cfg_.min_ed2_unigram + 2.0f) : cfg_.min_ed2_unigram) ||
                     (cand.flags & kLangPersonal) != 0)) {
                    return true;
                }
                if (cfg_.allow_multi_slip_rescue && cand.edit_distance >= 3 && cand.edit_distance <= 4 &&
                    wlen >= 5 && cand.spatial_logp >= -2.35f * static_cast<float>(cand.edit_distance) - 1.5f &&
                    (cand.unigram_logp > -14.8f || (cand.flags & kLangPersonal) != 0)) {
                    return true;
                }
            }
            return false;
        };

        float raw_logit = 0.0f;
        float raw_lm_logp = -35.0f;
        bool found_raw = false;
        for (const auto& rc : ranked) {
            const auto& c = grp.candidates[rc.cand_index];
            if (c.is_exact_raw && !found_raw) {
                raw_logit = rc.logit;
                raw_lm_logp = c.lm_logp;
                found_raw = true;
                break;
            }
        }

        const RankedCandidate* best_alt_rc = nullptr;
        for (const auto& rc : ranked) {
            const auto& c = grp.candidates[rc.cand_index];
            if (!c.is_exact_raw && isCandidateEligible(rc.cand_index)) {
                best_alt_rc = &rc;
                break;
            }
        }

        // Unified Noisy-Channel Posterior (2D physical keyboard distance + lean-infer sentence logprob)
        // rescues multi-slip or contextual candidates (e.g. "connebt" -> "comment" instead of "donnent",
        // "gezt" -> "test" instead of "get", "je pense sue" -> "que" instead of "sur") whenever
        // lean-infer strongly prefers the candidate in the preceding sentence context.
        bool nc_posterior_override = false;
        if (best_alt_rc && grp.ranker_ctx.lm_scored && found_raw) {
            auto ncPosterior = [&](const Candidate& c) -> float {
                const bool c_fr = (c.flags & kLangFr) != 0;
                const bool c_en = (c.flags & kLangEn) != 0;
                float lang_adj = 0.0f;
                if (c_fr && !c_en) {
                    lang_adj = (fr_aff < -0.40f) ? (1.85f * fr_aff) : (1.15f * fr_aff);
                } else if (c_en && !c_fr) {
                    lang_adj = (fr_aff > 0.40f) ? (-1.85f * fr_aff) : (-1.15f * fr_aff);
                } else if (c_fr && c_en) {
                    lang_adj = 0.30f * std::fabs(fr_aff);
                }
                const float len_bonus = (static_cast<int32_t>(c.folded.size()) == wlen) ? 0.80f : 0.0f;
                return 1.25f * c.spatial_logp + 1.00f * c.lm_logp + 0.22f * c.unigram_logp + lang_adj + len_bonus;
            };

            const Candidate& c3_cand = grp.candidates[best_alt_rc->cand_index];
            const float c3_nc = ncPosterior(c3_cand);
            const RankedCandidate* nc_best_rc = nullptr;
            float nc_best_score = c3_nc;
            for (const auto& rc : ranked) {
                const auto& c = grp.candidates[rc.cand_index];
                if (c.is_exact_raw || rc.cand_index == best_alt_rc->cand_index || !isCandidateEligible(rc.cand_index)) {
                    continue;
                }
                if (c.lm_logp < c3_cand.lm_logp + 1.8f) continue;
                if (!raw_exact && (c.lm_logp - raw_lm_logp < 3.5f)) continue;
                const float sc = ncPosterior(c);
                if (sc >= c3_nc + 1.5f && sc > nc_best_score) {
                    nc_best_score = sc;
                    nc_best_rc = &rc;
                }
            }
            if (nc_best_rc) {
                best_alt_rc = nc_best_rc;
                if (!raw_exact) nc_posterior_override = true;
            }
        }

        if ((stem_lower == "ca" && fr_aff >= -0.15f && !(rflags & kLangPersonal)) ||
            (stem_lower == "dont" && fr_aff < -0.15f)) {
            const std::string wanted = (stem_lower == "ca") ? "ça" : "don't";
            for (const auto& rc : ranked) {
                if (grp.candidates[rc.cand_index].word == wanted) {
                    best_alt_rc = &rc;
                    break;
                }
            }
        }

        auto tryFallbackRescues = [&](CommitDecision& d) {
            if (raw_exact || grp.ranker_ctx.mid_sentence_capitalized) return;
            const WordShape raw_shape(raw_typed);
            if (raw_shape.protected_word) return;

            // A. Row-2 'l' <-> '\'' slipped-apostrophe French elision rescue
            // (e.g. "dlavoir" -> "d'avoir", "dlavis" -> "d'avis", "nlest" -> "n'est")
            if (grp.prefix.empty() && raw_typed.find('\'') == std::string::npos &&
                raw_typed.find("’") == std::string::npos && raw_typed.size() >= 4) {
                const std::string rl = Lexicon::toLowerUtf8(raw_typed);
                size_t el_len = 0;
                bool impossible_onset = false;
                if (rl.size() >= 5 && rl.compare(0, 3, "qul") == 0) {
                    el_len = 2;
                    impossible_onset = true;
                } else if (rl.size() >= 4 && rl[1] == 'l') {
                    char c0 = rl[0];
                    if (c0 == 'd' || c0 == 'j' || c0 == 'n' || c0 == 'm' || c0 == 't') {
                        el_len = 1;
                        impossible_onset = true;
                    }
                }
                if (el_len > 0 && el_len + 1 < raw_typed.size()) {
                    const std::string el_pref = raw_typed.substr(0, el_len) + "'";
                    const std::string el_stem = raw_typed.substr(el_len + 1);
                    const auto& sp_m = spatialFor(display_id);
                    auto stem_cands = lexicon_.generateCandidates(el_stem, {}, sp_m, std::max(0.3f, fr_aff), 4);
                    const Candidate* best_fr_stem = nullptr;
                    for (const auto& sc : stem_cands) {
                        if (sc.edit_distance > 1 || !(sc.flags & kLangFr) || sc.unigram_logp < -12.5f) continue;
                        if (sc.folded.empty()) continue;
                        char f0 = sc.folded[0];
                        if (f0 == 'a' || f0 == 'e' || f0 == 'i' || f0 == 'o' || f0 == 'u' || f0 == 'y' || f0 == 'h') {
                            best_fr_stem = &sc;
                            break;
                        }
                    }
                    if (best_fr_stem) {
                        const std::string elided_full = el_pref + best_fr_stem->word;
                        bool promote_elided = false;
                        if (scorer_.isLoaded() && context_before.find_first_not_of(" \t\r\n") != std::string::npos) {
                            std::vector<std::string> cmp = d.was_autocorrected
                                ? std::vector<std::string>{raw_typed, d.commit_text, elided_full}
                                : std::vector<std::string>{raw_typed, elided_full};
                            auto scs = scorer_.scoreCandidates(context_before, cmp, cfg_.lm_budget_ms);
                            if (d.was_autocorrected && scs.size() == 3) {
                                if (scs[2] > scs[0] + 4.5f && scs[2] > scs[1] + 1.2f) promote_elided = true;
                            } else if (!d.was_autocorrected && scs.size() == 2) {
                                if (scs[1] > scs[0] + 4.5f) promote_elided = true;
                            }
                        } else if (impossible_onset && best_fr_stem->edit_distance == 0 && !d.was_autocorrected) {
                            promote_elided = true;
                        }
                        if (promote_elided) {
                            d.commit_text = elided_full;
                            d.was_autocorrected = true;
                            d.is_accent_only = false;
                            d.confidence = 0.92f;
                            d.suggestions.insert(d.suggestions.begin(), elided_full);
                            if (d.suggestions.size() > 3) d.suggestions.resize(3);
                            return;
                        }
                    }
                }
            }

            // B. Bottom-row spacebar-slip ([c,v,b,n,m] -> ' ') & omitted-space two-word split rescue
            // (e.g. "d'svoirbuk" -> "d'avoir un", "avoirun" -> "avoir un", "itwas" -> "it was")
            if (!d.was_autocorrected && cfg_.merged_words_min_lm_gain < 50.0f &&
                !raw_shape.capitalized && Lexicon::foldAscii(raw_typed).size() >= 5 &&
                scorer_.isLoaded() && context_before.find_first_not_of(" \t\r\n") != std::string::npos) {
                const auto& sp_m = spatialFor(display_id);
                auto resolvePiece = [&](const std::string& piece, float min_uni, std::string& out_word,
                                        int& out_ed, float& out_score) -> bool {
                    std::string p_pref;
                    std::string p_stem = piece;
                    if (auto ep = splitElision(lexicon_, piece, {})) {
                        p_pref = ep->prefix;
                        p_stem = ep->stem;
                    }
                    if (Lexicon::foldAscii(p_stem).size() < 2) return false;
                    auto pcands = lexicon_.generateCandidates(p_stem, {}, sp_m, fr_aff, 4);
                    for (const auto& pc : pcands) {
                        if (pc.is_exact_raw && !lexicon_.isExactWord(p_stem)) continue;
                        if (pc.edit_distance <= 1 && pc.unigram_logp >= min_uni && pc.spatial_logp > -3.5f) {
                            out_word = p_pref + pc.word;
                            out_ed = pc.edit_distance;
                            out_score = pc.unigram_logp + pc.spatial_logp;
                            return true;
                        }
                    }
                    return false;
                };

                struct SplitCand {
                    std::string phrase;
                    float prior = -1e9f;
                };
                std::vector<SplitCand> splits;
                for (size_t k = 2; k + 2 <= raw_typed.size(); ++k) {
                    // Only split at valid UTF-8 codepoint boundaries
                    if ((static_cast<unsigned char>(raw_typed[k]) & 0xC0u) == 0x80u) continue;
                    // Mode 1: omitted space at k
                    {
                        std::string lw, rw;
                        int led = 0, red = 0;
                        float lsc = 0.0f, rsc = 0.0f;
                        if (resolvePiece(raw_typed.substr(0, k), -11.2f, lw, led, lsc) &&
                            resolvePiece(raw_typed.substr(k), -10.0f, rw, red, rsc) &&
                            led + red <= 2) {
                            splits.push_back({lw + " " + rw, lsc + rsc});
                        }
                    }
                    // Mode 2: bottom-row key above spacebar ('c','v','b','n','m') hit instead of space
                    char mid = raw_typed[k];
                    if (k + 2 < raw_typed.size() &&
                        (mid == 'c' || mid == 'v' || mid == 'b' || mid == 'n' || mid == 'm')) {
                        std::string lw, rw;
                        int led = 0, red = 0;
                        float lsc = 0.0f, rsc = 0.0f;
                        if (resolvePiece(raw_typed.substr(0, k), -11.2f, lw, led, lsc) &&
                            resolvePiece(raw_typed.substr(k + 1), -9.6f, rw, red, rsc) &&
                            led + red <= 2) {
                            splits.push_back({lw + " " + rw, lsc + rsc - 1.5f});
                        }
                    }
                }
                if (!splits.empty()) {
                    std::sort(splits.begin(), splits.end(), [](const SplitCand& a, const SplitCand& b) {
                        return a.prior > b.prior;
                    });
                    std::vector<std::string> batch = {raw_typed};
                    for (const auto& sc : splits) {
                        if (std::find(batch.begin(), batch.end(), sc.phrase) == batch.end()) {
                            batch.push_back(sc.phrase);
                            if (batch.size() >= 4) break;
                        }
                    }
                    if (batch.size() >= 2) {
                        auto scs = scorer_.scoreCandidates(context_before, batch, cfg_.lm_budget_ms);
                        if (scs.size() == batch.size()) {
                            size_t best_bi = 1;
                            for (size_t bi = 2; bi < scs.size(); ++bi) {
                                if (scs[bi] > scs[best_bi]) best_bi = bi;
                            }
                            if (scs[best_bi] - scs[0] >= cfg_.merged_words_min_lm_gain) {
                                d.commit_text = batch[best_bi];
                                d.was_autocorrected = true;
                                d.is_accent_only = false;
                                d.confidence = 0.88f;
                                d.suggestions.insert(d.suggestions.begin(), batch[best_bi]);
                                if (d.suggestions.size() > 3) d.suggestions.resize(3);
                            }
                        }
                    }
                }
            }
        };

        if (!best_alt_rc) {
            for (const auto& rc : ranked) {
                std::string w = grp.prefix + grp.cased_words[rc.cand_index];
                if (std::find(dec.suggestions.begin(), dec.suggestions.end(), w) == dec.suggestions.end()) {
                    dec.suggestions.push_back(std::move(w));
                    if (dec.suggestions.size() >= 3) break;
                }
            }
            if (dec.suggestions.empty()) dec.suggestions.push_back(raw_typed);
            dec.confidence = 1.0f;
            tryFallbackRescues(dec);
            return dec;
        }

        const Candidate& best = grp.candidates[best_alt_rc->cand_index];
        const std::string& best_stem_cased = grp.cased_words[best_alt_rc->cand_index];
        const std::string best_full = grp.prefix + best_stem_cased;
        const float lm_gain = (grp.ranker_ctx.lm_scored && found_raw) ? (best.lm_logp - raw_lm_logp) : 0.0f;
        const float base_margin = best_alt_rc->logit - (found_raw ? raw_logit : 0.0f);
        const float margin = base_margin +
            ((cfg_.active_lm_rerank_weight > 0.0f && lm_gain > 0.0f) ? cfg_.active_lm_rerank_weight * lm_gain : 0.0f);

        bool accept_change = false;
        bool accent_only = false;

        if (normalizeNfc(best_full) != normalizeNfc(raw_typed)) {
            if (best.is_exact_folded && (best.flags & kFlagAccentOrApos)) {
                accent_only = true;
                const bool best_fr_only = ((best.flags & kLangFr) != 0) && ((best.flags & kLangEn) == 0);
                const bool best_en_only = ((best.flags & kLangEn) != 0) && ((best.flags & kLangFr) == 0);
                if (raw_exact) {
                    const float preset_acc_off = (cfg_.accent_restore_min_margin - 0.35f) * 1.5f;
                    if (stem_lower == "ca" && best.word == "ça" && fr_aff >= -0.15f &&
                        !(rflags & kLangPersonal)) {
                        accept_change = true;
                    } else if (stem_lower == "dont" && best.word == "don't") {
                        accept_change = (fr_aff < -0.15f);
                    } else if (best_en_only && (rflags & kLangFr) && fr_aff >= -0.15f) {
                        accept_change = false;
                    } else if (best_fr_only && (rflags & kLangEn) && !(rflags & kLangFr) && fr_aff < -0.05f) {
                        accept_change = false;
                    } else if (!(rflags & (kLangPersonal | kLangTech))) {
                        if (base_margin >= tau.tau_accent_in_lex + preset_acc_off) {
                            accept_change = true;
                        } else if (cfg_.ranker_accent_in_lex_offset < 0.0f &&
                                   grp.ranker_ctx.lm_scored && found_raw && lm_gain >= 1.15f &&
                                   margin >= tau.tau_accent_in_lex + cfg_.ranker_accent_in_lex_offset) {
                            accept_change = true;
                        }
                    }
                } else {
                    if ((best.unigram_logp > -15.5f || (best.flags & kLangPersonal) != 0) &&
                        margin >= tau.tau_accent_oov + cfg_.ranker_accent_oov_offset) {
                        accept_change = true;
                    }
                }
            } else if (raw_exact) {
                // Valid dictionary word override (e.g., clod->cold, form->from, sont->son, maid->mais, su->au)
                if (cfg_.allow_valid_word_override &&
                    !(rflags & (kLangPersonal | kLangTech)) &&
                    best.edit_distance == 1) {
                    if (wlen == 2) {
                        if (cfg_.allow_short_valid_word_override &&
                            !grp.ranker_ctx.mid_sentence_capitalized &&
                            best.spatial_logp > -4.2f && best.unigram_logp > -8.8f &&
                            grp.ranker_ctx.lm_scored && found_raw && lm_gain >= 2.8f) {
                            accept_change = true;
                        }
                    } else if (wlen > 2) {
                        if (best.spatial_logp > -3.4f && base_margin >= tau.tau_valid_word) {
                            accept_change = true;
                        } else if (cfg_.ranker_valid_word_offset < 0.0f &&
                                   !grp.ranker_ctx.mid_sentence_capitalized &&
                                   best.spatial_logp > cfg_.max_valid_word_spatial_penalty &&
                                   grp.ranker_ctx.lm_scored && found_raw) {
                            const float req_lm_gain = (grp.ranker_ctx.raw_unigram > -8.2f) ? 3.5f : 2.35f;
                            if (lm_gain >= req_lm_gain &&
                                margin >= tau.tau_valid_word + cfg_.ranker_valid_word_offset) {
                                accept_change = true;
                            }
                        }
                    }
                }
            } else {
                // Genuine OOV word: abstain on clean proper nouns / unknown identifiers, rescue real typos
                if (wlen == 2) {
                    const float sp_floor = (cfg_.ranker_oov_ed1_offset < -2.0f) ? -7.2f : -4.6f;
                    const float uni_floor = (cfg_.ranker_oov_ed1_offset < -2.0f) ? -10.0f : -8.6f;
                    if (best.edit_distance == 1 && best.spatial_logp > sp_floor &&
                        best.unigram_logp > uni_floor &&
                        margin >= tau.tau_oov_ed1 - 1.2f + cfg_.ranker_oov_ed1_offset) {
                        accept_change = true;
                    }
                } else if (wlen >= 3) {
                    if (best.edit_distance == 1 &&
                        best.spatial_logp > cfg_.max_oov_spatial_penalty_ed1 &&
                        (best.unigram_logp > -15.2f || (best.flags & kLangPersonal) != 0) &&
                        margin >= tau.tau_oov_ed1 + cfg_.ranker_oov_ed1_offset) {
                        accept_change = true;
                    } else if (cfg_.allow_ed2_on_len3 &&
                               best.edit_distance == 2 && wlen == 3 &&
                               !grp.ranker_ctx.mid_sentence_capitalized &&
                               best.spatial_logp > -5.0f &&
                               (best.unigram_logp > -9.5f || (best.flags & kLangPersonal) != 0) &&
                               grp.ranker_ctx.lm_scored && found_raw && lm_gain >= 3.8f &&
                               margin >= tau.tau_oov_ed2 + cfg_.ranker_oov_ed2_offset) {
                        accept_change = true;
                    } else if (cfg_.allow_ed2_autocorrect &&
                               best.edit_distance == 2 &&
                               wlen >= 4 &&
                               best.spatial_logp > cfg_.max_oov_spatial_penalty_ed2 &&
                               (best.unigram_logp > (wlen == 4 ? std::max(-12.5f, cfg_.min_ed2_unigram + 2.0f) : cfg_.min_ed2_unigram) ||
                                (best.flags & kLangPersonal) != 0) &&
                               margin >= tau.tau_oov_ed2 + cfg_.ranker_oov_ed2_offset) {
                        accept_change = true;
                    } else if (nc_posterior_override && !grp.ranker_ctx.mid_sentence_capitalized) {
                        accept_change = true;
                    }
                    // High-confidence LM rescue for long lowercase multi-slip OOV typos
                    // (e.g. "incomoetenc" -> "incompetence", "chridtnss" -> "christmas", "ortjogrsoyiq" -> "orthographique")
                    if (!accept_change && cfg_.allow_multi_slip_rescue &&
                        !grp.ranker_ctx.mid_sentence_capitalized &&
                        wlen >= 5 && best.edit_distance >= 1 && best.edit_distance <= 4) {
                        if (grp.ranker_ctx.lm_scored && found_raw &&
                            (best.lm_logp - raw_lm_logp) >= cfg_.strong_lm_oov_rescue_nats) {
                            accept_change = true;
                        } else if (!grp.ranker_ctx.lm_scored && cfg_.ranker_oov_ed2_offset < -1.0f &&
                                   wlen >= 7 && best.edit_distance <= 3 &&
                                   best.spatial_logp >= -2.35f * static_cast<float>(best.edit_distance) &&
                                   best.unigram_logp > -12.5f) {
                            accept_change = true;
                        }
                    }
                }
            }
        }

        if (accept_change) {
            dec.commit_text = best_full;
            dec.was_autocorrected = true;
            dec.is_accent_only = accent_only;
            dec.confidence = std::clamp(best_alt_rc->prob, 0.55f, 0.99f);
            dec.suggestions.push_back(best_full);
        } else {
            dec.commit_text = raw_typed;
            dec.was_autocorrected = false;
            dec.confidence = 1.0f;
        }

        for (const auto& rc : ranked) {
            std::string w = grp.prefix + grp.cased_words[rc.cand_index];
            if (std::find(dec.suggestions.begin(), dec.suggestions.end(), w) == dec.suggestions.end()) {
                dec.suggestions.push_back(std::move(w));
                if (dec.suggestions.size() >= 3) break;
            }
        }
        if (dec.suggestions.empty()) {
            dec.suggestions.push_back(raw_typed);
        }
        tryFallbackRescues(dec);
        return dec;
    }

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
        if (scorer_.isLoaded() && fr_affinity_ >= -0.05f && !isAvoirSubject(prev)) {
            auto scores = scorer_.scoreCandidates(context_before, {raw_typed, accented}, cfg_.lm_budget_ms,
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

    const WordShape shape(raw_typed);
    if (shape.protected_word) {
        dec.suggestions.push_back(raw_typed);
        return dec;
    }

    if (auto part = splitElision(lexicon_, raw_typed, touches)) {
        auto sub = decideOnCommit(display_id, part->stem, part->touches, context_before + part->prefix);
        dec.score_outcome = sub.score_outcome;
        dec.commit_text = part->prefix + sub.commit_text;
        dec.was_autocorrected = sub.was_autocorrected;
        dec.is_accent_only = sub.is_accent_only;
        dec.confidence = sub.confidence;
        for (const auto& suggestion : sub.suggestions) {
            dec.suggestions.push_back(part->prefix + suggestion);
        }
        return dec;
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
    if (scorer_.isLoaded() && context_before.find_first_not_of(" \t\r\n") != std::string::npos &&
        Lexicon::foldAscii(raw_typed).size() > 2) {
        std::vector<std::string> cand_words;
        cand_words.reserve(cands.size());
        for (const auto& c : cands) cand_words.push_back(shape.matchCasing(c.word));
        auto lm_scores = scorer_.scoreCandidates(context_before, cand_words, cfg_.lm_budget_ms, &dec.score_outcome);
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
        std::string w = shape.matchCasing(c.word);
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
    std::string best_cased = shape.matchCasing(best.word);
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
                       ((has_cedilla_or_grave_a && shape.length >= 3) ||
                        (shape.length >= 4 && (raw_is_en_only || best.unigram_logp >= raw_unigram - 0.4f)))) {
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
        if (shape.length <= 2) {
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
    if (shape.length == 2) {
        bool tight_spatial = (best.edit_distance == 1 && best.spatial_logp > -4.6f);
        bool very_common = (best.unigram_logp > -8.6f);
        if (tight_spatial && very_common) {
            dec.commit_text = best_cased;
            dec.was_autocorrected = true;
            dec.confidence = std::clamp(0.84f + 0.05f * best.spatial_logp, 0.55f, 0.94f);
        }
    } else if (shape.length >= 3) {
        bool plausible_spatial =
            (best.edit_distance == 1 && best.spatial_logp > cfg_.max_oov_spatial_penalty_ed1) ||
            (cfg_.allow_ed2_autocorrect && best.edit_distance == 2 && shape.length >= 4 &&
             best.spatial_logp > cfg_.max_oov_spatial_penalty_ed2);
        float min_freq = (best.edit_distance == 1)
            ? -15.2f
            : (shape.length == 4 ? -11.5f : -13.5f);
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
    if (scorer_.isLoaded() && cfg_.lm_budget_ms > 0) {
        const int next_budget = std::max(cfg_.lm_budget_ms, 200);
        auto preds = scorer_.predictNextWords(context_before, top_k, &lexicon_, next_budget);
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
    if (!WordShape(raw_typed).protected_word) {
        lexicon_.addPersonalWord(raw_typed, -5.2f);
    }
}

}  // namespace monolith
