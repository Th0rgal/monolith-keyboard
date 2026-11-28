#include <cassert>
#include <chrono>
#include <iostream>
#include <string>
#include <vector>

#include "autocorrect_engine.h"

using namespace monolith;

static void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        std::exit(1);
    }
    std::cout << "[PASS] " << msg << "\n";
}

int main(int argc, char** argv) {
    std::string lex_path = (argc > 1) ? argv[1] : "../android/app/src/main/assets/monolith_lexicon.bin";
    std::string gguf_path = (argc > 2) ? argv[2] : "";

    AutocorrectEngine eng;
    check(eng.loadLexicon(lex_path), "Load binary bilingual FR+EN+Tech lexicon");

    if (!gguf_path.empty()) {
        check(eng.loadLanguageModel(gguf_path, 4), "Load GGUF bilingual Transformer model");
    }

    // 1. Subtle French accent & apostrophe restoration on QWERTY
    {
        auto d1 = eng.decideOnCommit(0, "agreable", {}, "je trouve le clavier beaucoup plus ");
        check(d1.was_autocorrected && d1.commit_text == "agréable",
              "FR accent restore: agreable -> " + d1.commit_text);

        auto d2 = eng.decideOnCommit(0, "cest", {}, "oui ");
        check(d2.was_autocorrected && d2.commit_text == "c'est",
              "FR contraction restore: cest -> " + d2.commit_text);

        auto d3 = eng.decideOnCommit(0, "deja", {}, "j'ai ");
        check(d3.was_autocorrected && d3.commit_text == "déjà",
              "FR accent restore: deja -> " + d3.commit_text);
    }

    // 2. Real typo correction in FR and EN (including user's exact typo "frnaçais"!)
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
    }

    // 3. Subtlety / Anti-overcorrection: valid words, tech terms, code-switching, acronyms MUST NOT be hijacked!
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
    }

    // 4. Revert protection: after user reverts a word once, engine stops fighting them
    {
        eng.recordRevertedCorrection("omarchnix", "marchons");
        auto d = eng.decideOnCommit(0, "omarchnix", {}, "sur ");
        check(!d.was_autocorrected && d.commit_text == "omarchnix",
              "Reverted personal word protected: omarchnix -> " + d.commit_text);
    }

    // 5. Spatial 2D Gaussian online calibration & serialization
    {
        std::string before = eng.exportSpatialCalibration(0);
        for (int i = 0; i < 30; ++i) {
            TouchPoint pt;
            pt.x = 0.25f + 0.012f;  // systematic +0.012 thumb bias on 'e'
            pt.y = 0.167f;
            pt.key = 'e';
            eng.recordAcceptedWord(0, "e", {pt});
        }
        std::string after = eng.exportSpatialCalibration(0);
        check(before != after, "Online 2D spatial calibration updates Gaussian offsets");
        AutocorrectEngine eng2;
        check(eng2.loadSpatialCalibration(0, after), "Reload serialized spatial calibration JSON");
    }

    // 6. Latency benchmark (200 word commits)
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
        constexpr int N = 120;
        for (int i = 0; i < N; ++i) {
            const auto& b = bench[i % bench.size()];
            auto dec = eng.decideOnCommit(0, b.second, {}, b.first);
            (void)dec;
        }
        auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
        double avg_ms = static_cast<double>(us) / (N * 1000.0);
        std::cout << "[BENCH] Average commit decision latency: " << avg_ms << " ms\n";
        check(avg_ms < 25.0, "Latency under 25 ms budget");
    }

    std::cout << "ALL ENGINE TESTS PASSED!\n";
    return 0;
}
