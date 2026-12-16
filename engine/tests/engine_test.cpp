#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "autocorrect_engine.h"
#include "normalization.h"

using namespace monolith;

static int g_passed = 0;
static int g_failed = 0;

static void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failed;
        return;
    }
    ++g_passed;
    std::cout << "[PASS] " << msg << "\n";
}

int main(int argc, char** argv) {
    std::string lex_path = (argc > 1) ? argv[1] : "../android/app/src/main/assets/monolith_lexicon.bin";
    std::string linfer_path = (argc > 2) ? argv[2] : "";

    AutocorrectEngine eng;
    check(eng.loadLexicon(lex_path), "Load binary bilingual FR+EN+Tech lexicon");
    if (g_failed) return 1;

    {
        AutocorrectEngine elision;
        if (!elision.loadLexicon(lex_path)) return 1;
        SpatialModel spatial;
        auto samples = [&](const std::string& stem) {
            std::vector<TouchPoint> result;
            for (char key : Lexicon::foldAscii(stem)) {
                const auto& stats = spatial.keyStats(key);
                result.push_back({stats.cx, stats.cy, key});
            }
            result.back().x -= 0.045f;
            return result;
        };
        for (const std::string prefix : {"l'", "l’"}) {
            const auto touches = samples("avex");
            const auto bare = elision.decideOnCommit(0, "avex", touches, "je " + prefix);
            const auto full = elision.decideOnCommit(0, prefix + "avex", touches, "je ");
            const auto fallback = elision.decideOnCommit(0, "avex", {}, "je " + prefix);
            check(bare.commit_text != fallback.commit_text && full.commit_text == prefix + bare.commit_text,
                  "Elision commit uses stem-only taps and preserves punctuation");
            auto partial = touches;
            partial.erase(partial.begin());
            check(elision.decideOnCommit(0, prefix + "avex", partial, "je ").commit_text == prefix + fallback.commit_text,
                  "Incomplete stem taps use non-spatial fallback");
            auto mismatched = touches;
            mismatched.front().key = 'x';
            check(elision.decideOnCommit(0, prefix + "avex", mismatched, "je ").commit_text == prefix + fallback.commit_text,
                  "Unrelated stem taps use non-spatial fallback");
            auto complete = touches;
            complete.insert(complete.begin(), {{0, 0, 'l'}, {0, 0, '\''}});
            check(elision.decideOnCommit(0, prefix + "avex", complete, "je ").commit_text == prefix + bare.commit_text,
                  "Whole-word taps count an apostrophe once, not by UTF-8 bytes");
            for (const std::string stem : {"écrirw", "e\u0301crirw"}) {
                const auto points = samples(stem);
                auto expected = elision.suggestWhileTyping(0, stem, points, "je  de ");
                for (auto& item : expected) item = prefix + item;
                check(!expected.empty() && elision.suggestWhileTyping(0, prefix + stem, points, "je ") == expected,
                      "Elision suggestions preserve canonical stem tap alignment");
            }
        }
    }

    bool has_lm = false;
    if (!linfer_path.empty()) {
        has_lm = eng.loadLanguageModel(linfer_path, 2);
        check(has_lm, "Load lean-infer v2 bilingual Transformer model: " + linfer_path);
        if (!has_lm) return 1;
    }

    // 1. Subtle French accent & apostrophe restoration on QWERTY (including capitalized!)
    {
        auto d1 = eng.decideOnCommit(0, "agreable", {}, "je trouve le clavier beaucoup plus ");
        check(d1.was_autocorrected && d1.commit_text == "agréable",
              "FR accent restore: agreable -> " + d1.commit_text);

        auto d1c = eng.decideOnCommit(0, "Agreable", {}, "");
        check(d1c.was_autocorrected && d1c.commit_text == "Agréable",
              "FR capitalized accent restore: Agreable -> " + d1c.commit_text);

        auto d1e = eng.decideOnCommit(0, "Etait", {}, "");
        check(d1e.was_autocorrected && d1e.commit_text == "Était",
              "FR UTF-8 capitalized accent restore: Etait -> " + d1e.commit_text);

        auto d2 = eng.decideOnCommit(0, "cest", {}, "oui ");
        check(d2.was_autocorrected && d2.commit_text == "c'est",
              "FR contraction restore: cest -> " + d2.commit_text);

        auto d3 = eng.decideOnCommit(0, "deja", {}, "j'ai ");
        check(d3.was_autocorrected && d3.commit_text == "déjà",
              "FR accent restore: deja -> " + d3.commit_text);

        auto d4 = eng.decideOnCommit(0, "telemetrie", {}, "desactive la ");
        check(d4.was_autocorrected && d4.commit_text == "télémétrie",
              "FR accent restore: telemetrie -> " + d4.commit_text);
    }

    // 2. Bilingual context disambiguation: "dont" in FR stays "dont", in EN becomes "don't"!
    {
        // Prime French affinity
        auto d_fr = eng.decideOnCommit(0, "dont", {}, "le clavier français avec des touches ");
        check(!d_fr.was_autocorrected && d_fr.commit_text == "dont",
              "FR context preserves 'dont': dont -> " + d_fr.commit_text);

        // Prime English affinity
        auto d_en = eng.decideOnCommit(0, "dont", {}, "I really think we should because they ");
        check(d_en.was_autocorrected && d_en.commit_text == "don't",
              "EN context restores 'don't': dont -> " + d_en.commit_text);
    }

    // 3. Real typo correction in FR and EN (including transpositions & adjacent misses)
    {
        auto d1 = eng.decideOnCommit(0, "frnaçais", {}, "en anglais et en ");
        check(d1.was_autocorrected && d1.commit_text == "français",
              "FR transposition fix: frnaçais -> " + d1.commit_text);

        auto d2 = eng.decideOnCommit(0, "beaucopu", {}, "je trouve le clavier ");
        check(d2.was_autocorrected && d2.commit_text == "beaucoup",
              "FR transposition fix: beaucopu -> " + d2.commit_text);

        auto d3 = eng.decideOnCommit(0, "keybaord", {}, "this ");
        check(d3.was_autocorrected && d3.commit_text == "keyboard",
              "EN transposition fix: keybaord -> " + d3.commit_text);

        auto d4 = eng.decideOnCommit(0, "teh", {}, "open ");
        check(d4.was_autocorrected && d4.commit_text == "the",
              "EN classic typo fix: teh -> " + d4.commit_text);

        auto d5 = eng.decideOnCommit(0, "clavir", {}, "le nouveau ");
        check(d5.was_autocorrected && d5.commit_text == "clavier",
              "FR omission fix: clavir -> " + d5.commit_text);

        // User's exact real-world test sentence: "Ok ceci est ui"
        check(eng.isValidWord("ceci"), "Bilingual spellcheck recognizes French word 'ceci'");
        auto d6 = eng.decideOnCommit(0, "ui", {}, "Ok ceci est ");
        check(d6.was_autocorrected && (d6.commit_text == "un" || d6.commit_text == "oui" || d6.commit_text == "qui"),
              "FR 2-letter typo fix ('Ok ceci est ui'): ui -> " + d6.commit_text);
        auto d6b = eng.decideOnCommit(0, "jr", {}, "oui ");
        check(d6b.was_autocorrected && d6b.commit_text == "je",
              "FR 2-letter neighbor typo fix: jr -> " + d6b.commit_text);
        auto d7 = eng.decideOnCommit(0, "UI", {}, "the new ");
        check(!d7.was_autocorrected && d7.commit_text == "UI",
              "Uppercase acronym 'UI' stays protected: UI -> " + d7.commit_text);

        // Real-world Razr telemetry missed typos (2-edit neighbor slips, FR elisions, cross-lang false positives)
        auto dr1 = eng.decideOnCommit(0, "gsut", {}, "il ");
        check(dr1.was_autocorrected && dr1.commit_text == "faut",
              "FR 4-char ed2 neighbor typo: gsut -> " + dr1.commit_text);

        auto dr2 = eng.decideOnCommit(0, "qusnf", {}, "dis moi ");
        check(dr2.was_autocorrected && dr2.commit_text == "quand",
              "FR 5-char ed2 neighbor typo: qusnf -> " + dr2.commit_text);

        auto dr3 = eng.decideOnCommit(0, "echsnhe", {}, "un bon ");
        check(dr3.was_autocorrected && dr3.commit_text == "échange",
              "FR ed2 + accent typo: echsnhe -> " + dr3.commit_text);

        auto dr4 = eng.decideOnCommit(0, "j'espere", {}, "oui ");
        check(dr4.was_autocorrected && dr4.commit_text == "j'espère",
              "FR elision accent restore: j'espere -> " + dr4.commit_text);

        auto dr5 = eng.decideOnCommit(0, "n'hesite", {}, "non ");
        const auto curly = eng.decideOnCommit(0, "n’hesite", {}, "non ");
        check(curly.was_autocorrected && curly.commit_text == "n’hésite" && curly.raw_text == "n’hesite",
              "French curly elision preserves raw spelling and punctuation");
        check(dr5.was_autocorrected && dr5.commit_text == "n'hésite",
              "FR elision accent restore: n'hesite -> " + dr5.commit_text);

        auto dr6 = eng.decideOnCommit(0, "l'interfsce", {}, "dans ");
        check(dr6.was_autocorrected && dr6.commit_text == "l'interface",
              "FR elision typo fix: l'interfsce -> " + dr6.commit_text);

        auto dr7 = eng.decideOnCommit(0, "debut", {}, "depuis le ");
        check(dr7.was_autocorrected && dr7.commit_text == "début",
              "FR context accent over EN word: debut -> " + dr7.commit_text);

        auto dr8 = eng.decideOnCommit(0, "maid", {}, "je veux bien ");
        check(dr8.was_autocorrected && dr8.commit_text == "mais",
              "FR cross-lang false-positive fix: maid -> " + dr8.commit_text);

        auto dr9 = eng.decideOnCommit(0, "Dams", {}, "je suis ");
        check(dr9.was_autocorrected && dr9.commit_text == "Dans",
              "FR cross-lang false-positive fix: Dams -> " + dr9.commit_text);

        auto dr10 = eng.decideOnCommit(0, "pad", {}, "ce n'est ");
        check(dr10.was_autocorrected && dr10.commit_text == "pas",
              "FR cross-lang false-positive fix: pad -> " + dr10.commit_text);

        // Contextual French 'a' -> 'à' and 'c' -> 'ç' inference
        auto da1 = eng.decideOnCommit(0, "a", {}, "je vais ");
        check(da1.was_autocorrected && da1.commit_text == "à",
              "FR contextual 'a' -> 'à' (je vais a): " + da1.commit_text);

        auto da2 = eng.decideOnCommit(0, "a", {}, "je suis ");
        check(da2.was_autocorrected && da2.commit_text == "à",
              "FR contextual 'a' -> 'à' (je suis a): " + da2.commit_text);

        auto da3 = eng.decideOnCommit(0, "a", {}, "il ");
        check(!da3.was_autocorrected && da3.commit_text == "a",
              "FR verb 'il a' stays unaccented: " + da3.commit_text);

        auto da4 = eng.decideOnCommit(0, "a", {}, "il y ");
        check(!da4.was_autocorrected && da4.commit_text == "a",
              "FR verb 'il y a' stays unaccented: " + da4.commit_text);

        auto da5 = eng.decideOnCommit(0, "a", {}, "this is ");
        check(!da5.was_autocorrected && da5.commit_text == "a",
              "EN article 'this is a' stays unaccented: " + da5.commit_text);

        auto dc1 = eng.decideOnCommit(0, "ca", {}, "oui ");
        check(dc1.was_autocorrected && dc1.commit_text == "ça",
              "FR 'ca' -> 'ça': " + dc1.commit_text);

        auto dc2 = eng.decideOnCommit(0, "Ca", {}, "bonjour ");
        check(dc2.was_autocorrected && dc2.commit_text == "Ça",
              "FR capitalized 'Ca' -> 'Ça': " + dc2.commit_text);

        auto dc3 = eng.decideOnCommit(0, "francais", {}, "en ");
        check(dc3.was_autocorrected && dc3.commit_text == "français",
              "FR cedilla 'francais' -> 'français': " + dc3.commit_text);

        auto dc4 = eng.decideOnCommit(0, "garcon", {}, "le ");
        check(dc4.was_autocorrected && dc4.commit_text == "garçon",
              "FR cedilla 'garcon' -> 'garçon': " + dc4.commit_text);
    }

    // 4. Subtlety / Anti-overcorrection: valid words, tech terms, code-switching, URLs, acronyms
    {
        auto d1 = eng.decideOnCommit(0, "push", {}, "j'ai ");
        check(!d1.was_autocorrected && d1.commit_text == "push",
              "Franglais tech word preserved: push -> " + d1.commit_text);

        auto d2 = eng.decideOnCommit(0, "github", {}, "sur ");
        check(!d2.was_autocorrected && d2.commit_text == "github",
              "Tech noun preserved: github -> " + d2.commit_text);

        auto d3 = eng.decideOnCommit(0, "SSH", {}, "connecte en ");
        check(!d3.was_autocorrected && d3.commit_text == "SSH",
              "Acronym preserved: SSH -> " + d3.commit_text);

        auto d4 = eng.decideOnCommit(0, "chat", {}, "mon ");
        check(!d4.was_autocorrected && d4.commit_text == "chat",
              "Valid bilingual word preserved: chat -> " + d4.commit_text);

        auto d5 = eng.decideOnCommit(0, "main", {}, "merge sur ");
        check(!d5.was_autocorrected && d5.commit_text == "main",
              "Valid bilingual word preserved: main -> " + d5.commit_text);

        auto d6 = eng.decideOnCommit(0, "thomas.md", {}, "voir ");
        check(!d6.was_autocorrected && d6.commit_text == "thomas.md",
              "Domain/URL preserved: thomas.md -> " + d6.commit_text);

        auto d7 = eng.decideOnCommit(0, "CamelCase", {}, "class ");
        check(!d7.was_autocorrected && d7.commit_text == "CamelCase",
              "CamelCase identifier preserved: CamelCase -> " + d7.commit_text);
    }

    // 5. Personal Text Replacements / Shortcuts (iPhone TextReplacements.db parity)
    {
        eng.addShortcut("omw", "On my way!");
        eng.addShortcut("@@", "thomas@thomas.md");
        auto d1 = eng.decideOnCommit(0, "omw", {}, "");
        check(d1.was_autocorrected && d1.is_shortcut && d1.commit_text == "On my way!",
              "Personal shortcut expansion: omw -> " + d1.commit_text);
        auto d2 = eng.decideOnCommit(0, "@@", {}, "my email is ");
        check(d2.was_autocorrected && d2.is_shortcut && d2.commit_text == "thomas@thomas.md",
              "Symbol shortcut expansion: @@ -> " + d2.commit_text);
    }

    // 6. Subtlety preset switching
    {
        eng.setSubtletyPreset(SubtletyPreset::ULTRA_SUBTLE);
        check(eng.config().valid_word_min_lm_gap > 6.0f, "ULTRA_SUBTLE raises valid-word guard");
        eng.setSubtletyPreset(SubtletyPreset::BALANCED_IOS);
        check(eng.config().valid_word_min_lm_gap < 5.0f, "BALANCED_IOS restores default guard");
    }

    // 7. Revert protection: after user reverts a word once, engine stops fighting them
    {
        eng.recordRevertedCorrection("omarchnix", "marchons");
        auto d = eng.decideOnCommit(0, "omarchnix", {}, "sur ");
        check(!d.was_autocorrected && d.commit_text == "omarchnix",
              "Reverted personal word protected: omarchnix -> " + d.commit_text);
    }

    // 8. Independent Display #0 & Display #1 spatial 2D Gaussian calibration
    {
        std::string before0 = eng.exportSpatialCalibration(0);
        std::string before1 = eng.exportSpatialCalibration(1);
        for (int i = 0; i < 30; ++i) {
            TouchPoint pt;
            pt.x = 0.25f + 0.014f;  // systematic thumb offset on 'e' on inner screen
            pt.y = 0.167f;
            pt.key = 'e';
            eng.recordAcceptedWord(0, "e", {pt});
        }
        std::string after0 = eng.exportSpatialCalibration(0);
        std::string after1 = eng.exportSpatialCalibration(1);
        check(before0 != after0, "Display #0 2D spatial calibration updates Gaussian offsets");
        check(before1 == after1, "Display #1 spatial calibration stays independent from Display #0");
        AutocorrectEngine eng2;
        check(eng2.loadSpatialCalibration(0, after0), "Reload serialized spatial calibration JSON");
    }

    // 9. Neural Transformer contextual tests (run when .linfer pack is supplied!)
    if (has_lm) {
        auto next_fr = eng.predictNextWords("je trouve le clavier beaucoup plus ", 3);
        check(!next_fr.empty(), "lean-infer next-word prediction (FR) returns candidates: " +
                                    (next_fr.empty() ? "" : next_fr[0]));

        auto next_en = eng.predictNextWords("I think this keyboard feels much ", 3);
        check(!next_en.empty(), "lean-infer next-word prediction (EN) returns candidates: " +
                                    (next_en.empty() ? "" : next_en[0]));

        auto ctx_fr = eng.decideOnCommit(0, "ageable", {}, "je trouve ce clavier vraiment très ");
        check(ctx_fr.was_autocorrected && ctx_fr.commit_text == "agréable",
              "lean-infer contextual FR correction: ageable -> " + ctx_fr.commit_text);

        auto ctx_en = eng.decideOnCommit(0, "bettre", {}, "this new keyboard is much ");
        check(ctx_en.was_autocorrected && ctx_en.commit_text == "better",
              "lean-infer contextual EN correction: bettre -> " + ctx_en.commit_text);
    }

    {
        const std::string decomposed = "cafe\u0301";
        check(normalizeNfc(decomposed) == "café" && normalizeNfc("👍🏽") == "👍🏽" &&
              normalizeNfc("\u0344") == "\u0308\u0301", "NFC composition, supplementary and expansion");
        check(Lexicon::toLowerUtf8("CAFE\u0301") == "café", "Canonical lexical lookup");
        for (const std::string& literal : std::vector<std::string>{decomposed, "<s>", "</s>", "<pad>", "<unk>"}) {
            const auto decision = eng.decideOnCommit(0, literal, {}, "je veux un ");
            check(!decision.was_autocorrected && decision.commit_text == literal && decision.raw_text == literal,
                  "Preserve literal and undo bytes");
        }
        Lexicon tiny;
        tiny.addPersonalWord("café", -1.0f);
        tiny.addPersonalWord("cafe", -20.0f);
        const auto retained = tiny.generateCandidates("cafe", {}, SpatialModel{}, 1.0f, 1);
        check(retained.size() == 1 && retained.front().is_exact_raw && retained.front().word == "cafe",
              "Keep low-frequency raw even in a single slot");
        eng.addPersonalWord("ca");
        check(eng.decideOnCommit(0, "ca", {}, "oui ").commit_text == "ca", "Personal word beats accent rule");
    }
    if (has_lm) {
        LinferScorer scorer;
        check(scorer.loadModel(linfer_path), "Load isolated lean-infer scorer");
        const std::string context = "je préfère ";
        const std::vector<std::string> words = {"l'autocorrection", "clavier", "télémétrie"};
        ScoreOutcome outcome = ScoreOutcome::Skipped;
        const auto reference = scorer.scoreCandidates(context, words, 2000, &outcome);
        check(reference.size() == words.size() && outcome == ScoreOutcome::Complete, "Full multi-token batch");
        check(scorer.scoreCandidates(context, words, 0, &outcome).empty() && outcome == ScoreOutcome::Disabled &&
              scorer.scoreCandidates(context, {"ok", ""}, 2000, &outcome).empty() && outcome == ScoreOutcome::Failed,
              "Disabled and failed batches cannot inherit a prior success");
        check(scorer.scoreCandidates(context, words, 0).empty() &&
              scorer.scoreCandidates(context, {"ok", ""}, 2000).empty() &&
              scorer.scoreCandidates(context, {"ok", std::string(4096, 'z')}, 2000).empty() &&
              scorer.scoreCandidates(context, std::vector<std::string>(13, "ok"), 2000).empty(),
              "Reject entire batch for unavailable budget or invalid branch");
        scorer.predictNextWords(context + "un autre ", 3);
        const std::vector<std::string> reversed(words.rbegin(), words.rend());
        const auto reordered = scorer.scoreCandidates("je pre\u0301fe\u0300re ", reversed, 2000);
        bool comparable = reference.size() == words.size() && reordered.size() == words.size();
        for (size_t index = 0; comparable && index < words.size(); ++index) {
            const auto single = scorer.scoreCandidates(context, {words[index]}, 2000);
            comparable = single.size() == 1 && std::abs(single.front() - reference[index]) < 0.01f &&
                         std::abs(reordered[words.size() - index - 1] - reference[index]) < 0.01f;
        }
        check(comparable, "NFC, reversed order, singleton and prediction cache parity within 0.01 nat");
        check(!scorer.loadModel(lex_path) && !scorer.isLoaded() && scorer.scoreCandidates(context, words).empty(),
              "Invalid replacement disables old model");
        check(scorer.loadModel(linfer_path) && scorer.scoreCandidates(context, words, 2000).size() == words.size(),
              "Reload after failed swap");
        AutocorrectEngine fallback;
        AutocorrectEngine control;
        check(fallback.loadLexicon(lex_path) && control.loadLexicon(lex_path) && fallback.loadLanguageModel(linfer_path),
              "Initialize paired fallback engines");
        auto config = fallback.config();
        config.lm_budget_ms = 0;
        fallback.setConfig(config);
        for (const auto& probe : std::vector<std::pair<std::string, std::string>>{
                 {"the water is ", "clod"}, {"je viens de lire ton ", "emial"}, {"je suis ", "Dams"},
                 {"tu vas ", "a"}, {"je ", "n'hesite"}}) {
            const auto actual = fallback.decideOnCommit(0, probe.second, {}, probe.first);
            const auto expected = control.decideOnCommit(0, probe.second, {}, probe.first);
            check(actual.commit_text == expected.commit_text && actual.suggestions == expected.suggestions &&
                  actual.was_autocorrected == expected.was_autocorrected && actual.confidence == expected.confidence,
                  "Zero-budget decision matches unloaded engine: " + probe.second);
        }
    }

    // 10. Latency benchmark
    {
        const std::vector<std::pair<std::string, std::string>> bench = {
            {"je trouve le clavier ", "beaucopu"},
            {"en anglais et en ", "frnaçais"},
            {"c'est super ", "agreable"},
            {"I think this ", "keybaord"},
            {"j'ai push le fix sur ", "githbu"},
            {"please check ", "teh"},
        };
        auto t0 = std::chrono::steady_clock::now();
        const int N = has_lm ? 24 : 120;
        for (int i = 0; i < N; ++i) {
            const auto& b = bench[i % bench.size()];
            auto dec = eng.decideOnCommit(0, b.second, {}, b.first);
            (void)dec;
        }
        auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
        double avg_ms = static_cast<double>(us) / (N * 1000.0);
        std::cout << "[BENCH] Average commit decision latency (" << (has_lm ? "with lean-infer LM" : "lexicon-only")
                  << "): " << avg_ms << " ms\n";
        check(avg_ms < (has_lm ? 60.0 : 15.0), "Latency within real-time budget");
    }

    for (const std::string raw : {"Été", "E\u0301té", "Être", "ÀÉ", "A\u0300E\u0301", "œ", "É", "E\u0301"}) {
        const auto decision = eng.decideOnCommit(0, raw, {}, "je vais ");
        check(!decision.was_autocorrected && decision.raw_text == raw && decision.commit_text == raw,
              "Keep accented capitals, exact spelling and single letters");
    }
    for (const auto& probe : std::vector<std::pair<std::string, std::string>>{
             {"Écrirw", "Écrire"}, {"E\u0301crirw", "Écrire"}, {"Œuvrw", "Œuvre"}}) {
        const auto decision = eng.decideOnCommit(0, probe.first, {}, "");
        const auto live = eng.suggestWhileTyping(0, probe.first, {}, "");
        check(decision.was_autocorrected && decision.raw_text == probe.first &&
              decision.commit_text == probe.second && !live.empty() && live.front() == probe.second,
              "Preserve initial capital in live suggestions and corrections");
    }

    // Active preset & multi-slip / slipped-apostrophe / spacebar-slip real-device regressions
    {
        eng.setSubtletyPreset(SubtletyPreset::HELPFUL);
        auto d_fleur = eng.decideOnCommit(0, "dleur", {}, "une jolie ");
        check(d_fleur.was_autocorrected && d_fleur.commit_text != "d'eur" &&
                  (!has_lm || d_fleur.commit_text == "fleur"),
              "Neighbor onset 'dleur' avoids false elision: " + d_fleur.commit_text);

        if (has_lm) {
            auto d_xmas = eng.decideOnCommit(0, "chridtnss", {}, "just before ");
            check(d_xmas.was_autocorrected && d_xmas.commit_text == "christmas",
                  "3-neighbor multi-slip rescue: chridtnss -> " + d_xmas.commit_text);

            auto d_inc = eng.decideOnCommit(0, "incomoetenc", {}, "just before christmas and terrible ");
            check(d_inc.was_autocorrected && d_inc.commit_text == "incompetence",
                  "Long word ed=2 Active rescue: incomoetenc -> " + d_inc.commit_text);

            auto d_split = eng.decideOnCommit(0, "d'svoirbuk", {}, "c'est une excellente idée ");
            check(d_split.was_autocorrected && d_split.commit_text == "d'avoir un",
                  "Spacebar-neighbor 'b' two-word split rescue: d'svoirbuk -> " + d_split.commit_text);

            auto d_el1 = eng.decideOnCommit(0, "dlavoir", {}, "cela permet ");
            check(d_el1.was_autocorrected && d_el1.commit_text == "d'avoir",
                  "Row-2 'l'<->''' slipped-apostrophe elision rescue: dlavoir -> " + d_el1.commit_text);

            auto d_el2 = eng.decideOnCommit(0, "dlavis", {}, "changer ");
            check(d_el2.was_autocorrected && d_el2.commit_text == "d'avis",
                  "Row-2 'l'<->''' slipped-apostrophe elision rescue: dlavis -> " + d_el2.commit_text);

            auto d_llama = eng.decideOnCommit(0, "llaam", {}, "tester le modèle ");
            check(d_llama.was_autocorrected && d_llama.commit_text == "llama",
                  "Double-l transposition avoids false l' elision: llaam -> " + d_llama.commit_text);

            auto d_diag = eng.decideOnCommit(0, "zvec", {}, "je viens ");
            check(d_diag.was_autocorrected && d_diag.commit_text == "avec",
                  "10-col diagonal a<->z first-char slip: zvec -> " + d_diag.commit_text);

            auto d_form = eng.decideOnCommit(0, "form", {}, "this message came ");
            check(d_form.was_autocorrected && d_form.commit_text == "from",
                  "Active real-word contextual transposition: form -> " + d_form.commit_text);

            auto d_su = eng.decideOnCommit(0, "su", {}, "je vais ");
            check(d_su.was_autocorrected && d_su.commit_text == "au",
                  "Active 2-letter real-word contextual slip: su -> " + d_su.commit_text);

            auto d_nicely = eng.decideOnCommit(0, "nciely", {}, "if it ran ");
            check(d_nicely.was_autocorrected && d_nicely.commit_text == "nicely",
                  "Transposition fix: nciely -> " + d_nicely.commit_text);

            auto d_ver = eng.decideOnCommit(0, "verison", {}, "running the last ");
            check(d_ver.was_autocorrected && d_ver.commit_text == "version",
                  "Transposition fix: verison -> " + d_ver.commit_text);

            auto d_ub = eng.decideOnCommit(0, "ub", {}, "Ceci est ");
            check(d_ub.was_autocorrected && d_ub.commit_text == "un",
                  "FR 2-letter neighbor slip: ub -> " + d_ub.commit_text);

            auto d_gezt = eng.decideOnCommit(0, "gezt", {}, "Ceci est un ");
            check(d_gezt.was_autocorrected && d_gezt.commit_text == "test",
                  "FR 2-neighbor posterior override over EN deletion: gezt -> " + d_gezt.commit_text);

            auto live_connebt = eng.suggestWhileTyping(0, "connebt", {}, "Ceci est un test alors ");
            auto d_connebt = eng.decideOnCommit(0, "connebt", {}, "Ceci est un test alors ");
            check(!live_connebt.empty() && live_connebt.front() == "comment" &&
                      d_connebt.was_autocorrected && d_connebt.commit_text == "comment",
                  "3-neighbor physical distance + LLM context ('alors connebt' -> 'comment', not 'donnent'): live=" +
                      (live_connebt.empty() ? std::string("") : live_connebt.front()) +
                      " commit=" + d_connebt.commit_text);

            auto live_connent = eng.suggestWhileTyping(0, "connent", {}, "Ceci est un test alors ");
            auto d_connent = eng.decideOnCommit(0, "connent", {}, "Ceci est un test alors ");
            check(!live_connent.empty() && live_connent.front() == "comment" &&
                      d_connent.was_autocorrected && d_connent.commit_text == "comment",
                  "2-neighbor LLM context ('alors connent' -> 'comment', not 'donnent'): " + d_connent.commit_text);
        }
        eng.setSubtletyPreset(SubtletyPreset::BALANCED_IOS);
    }

    if (g_failed) {
        std::cerr << g_failed << " FAILED, " << g_passed << " PASSED\n";
        return 1;
    }
    std::cout << "ALL " << g_passed << " ENGINE TESTS PASSED!\n";
    return 0;
}
