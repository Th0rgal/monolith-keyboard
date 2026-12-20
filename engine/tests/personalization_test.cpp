#include "local_personalizer.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace monolith;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const std::string& msg) {
    if (cond) {
        ++g_passed;
        std::cout << "[PASS] " << msg << "\n";
    } else {
        ++g_failed;
        std::cerr << "[FAIL] " << msg << "\n";
    }
}

std::string readText(const fs::path& p) {
    std::ifstream ifs(p);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: monolith_personalization_test <monolith_lexicon.bin> [v2-hq8.linfer] [tokenizer.json]\n";
        return 1;
    }
    const std::string lex_path = argv[1];
    const std::string linfer_path = (argc > 2) ? argv[2] : "";
    const std::string tok_path = (argc > 3) ? argv[3] : "";

    // 1. Content-level privacy filter tests
    check(!LocalPersonalizer::isSafeWordForLearning("482910"),
          "Privacy filter rejects 6-digit OTP/PIN");
    check(!LocalPersonalizer::isSafeWordForLearning("otp99"),
          "Privacy filter rejects mixed alphanumeric code");
    check(!LocalPersonalizer::isSafeWordForLearning("thomas@thomas.md"),
          "Privacy filter rejects email address");
    check(!LocalPersonalizer::isSafeWordForLearning("https://memory.thomas.md"),
          "Privacy filter rejects URL");
    check(!LocalPersonalizer::isSafeWordForLearning("sk_live_secret"),
          "Privacy filter rejects underscore/token identifier");
    check(!LocalPersonalizer::isSafeWordForLearning("BACKUPCODE"),
          "Privacy filter rejects long all-uppercase code");
    check(!LocalPersonalizer::isSafeWordForLearning("mySecretToken"),
          "Privacy filter rejects multi-hump camelCase secret");
    check(LocalPersonalizer::isSafeWordForLearning("omarch"),
          "Privacy filter accepts natural personal word 'omarch'");
    check(LocalPersonalizer::isSafeWordForLearning("d'omarchnix"),
          "Privacy filter accepts French elided personal word");
    check(LocalPersonalizer::isSafeWordForLearning("SideSystem"),
          "Privacy filter accepts natural proper noun with <=1 internal capital");

    const fs::path tmp_root = fs::temp_directory_path() / "monolith_c5_personalization_test";
    std::error_code ec;
    fs::remove_all(tmp_root, ec);
    fs::create_directories(tmp_root);

    PersonalizeConfig cfg;
    cfg.base_lexicon_path = lex_path;
    cfg.state_dir = tmp_root.string();
    cfg.linfer_path = linfer_path;
    cfg.tokenizer_path = tok_path;
    const int64_t day_ms = 86400LL * 1000LL;
    const int64_t now_ms = 1800000000000LL;
    cfg.now_ms = now_ms;

    // Verify frozen engine currently autocorrects OOV personal word "clavirx" / "marcheur" probe:
    // Find a natural OOV word that frozen engine autocorrects so holdout improvement is deterministic!
    AutocorrectEngine probe_eng;
    check(probe_eng.loadLexicon(lex_path), "Load base lexicon for C5 probe discovery");
    if (!linfer_path.empty() && fs::is_regular_file(linfer_path)) {
        check(probe_eng.openLanguageModel(linfer_path, tok_path, 1, 128),
              "Load lean-infer v2 HQ8 for C5 personalization tests");
    }

    const std::vector<std::string> candidate_neologisms = {"claviez", "omarch", "bilingu", "frangla"};
    std::string personal_word;
    std::string unwanted_corr;
    for (const auto& w : candidate_neologisms) {
        probe_eng.resetLanguageModel();
        auto d = probe_eng.decideOnCommit(0, w, {}, "je travaille sur ");
        if (d.was_autocorrected && d.commit_text != w) {
            personal_word = w;
            unwanted_corr = d.commit_text;
            break;
        }
    }
    check(!personal_word.empty(),
          "Found natural OOV personal word falsely corrected by frozen baseline (" +
              personal_word + " -> " + unwanted_corr + ")");

    // 2. Insufficient evidence check (< 16 clean events)
    {
        std::vector<PersonalCorrectionEvent> few = {
            {now_ms - 10000, 0, "je travaille sur ", personal_word, unwanted_corr, personal_word, "reverted_backspace", false, {}},
            {now_ms - 5000, 0, "this ", "keybaord", "keyboard", "keyboard", "accepted", false, {}},
        };
        auto rep = LocalPersonalizer::run(cfg, {}, few);
        check(rep.status == PersonalizeStatus::InsufficientEvidence &&
                  !fs::exists(tmp_root / LocalPersonalizer::kLearnedVocabFile),
              "Reject insufficient evidence (<16 events) with zero disk writes");
    }

    // Build realistic chronological history (20 events: 15 train + 5 later holdout)
    // Includes:
    // - Sensitive strings mixed in (must be stripped automatically!)
    // - A very old stale typo from 120 days ago (must decay to ~0!)
    // - Real typos accepted by user ("keybaord"->"keyboard", "clavir"->"clavier", "beaucopu"->"beaucoup")
    // - Repeated user reverts/keeps of `personal_word` in both train and later chronological holdout
    // - Per-display confirmed touches on Display #1 (shifted +0.018 in x) vs Display #0 (unshifted)
    std::vector<PersonalCorrectionEvent> history;
    int64_t t = now_ms - 3 * day_ms;

    // Inject sensitive tokens that MUST be ignored even if passed in
    history.push_back({t - 90000, 0, "code ", "482910", "482910", "482910", "kept_raw", false, {}});
    history.push_back({t - 80000, 0, "mail ", "thomas@thomas.md", "thomas@thomas.md", "thomas@thomas.md", "kept_raw", false, {}});

    // Stale 120-day-old one-off revert of "teh" (must decay via 14-day half-life: 2^(-120/14) = 0.0026 << 2.2)
    history.push_back({now_ms - 120 * day_ms, 0, "in ", "teh", "the", "teh", "reverted_backspace", false, {}});
    history.push_back({now_ms - 119 * day_ms, 0, "in ", "teh", "the", "teh", "reverted_backspace", false, {}});

    // Train events (15 clean events including the 2 stale ones above -> let's add 14 recent train events = 16 train, 5 holdout -> 21 total; 21/4 = 5 holdout, 16 train)
    for (int i = 0; i < 4; ++i) {
        history.push_back({t + i * 60000, 0, "je travaille sur ", personal_word, unwanted_corr, personal_word, "reverted_backspace", false, {}});
        history.push_back({t + i * 60000 + 10000, 0, "this new ", "keybaord", "keyboard", "keyboard", "accepted", false, {}});
        history.push_back({t + i * 60000 + 20000, 1, "un bon ", "clavir", "clavier", "clavier", "accepted", false, {}});
    }
    history.push_back({t + 300000, 0, "merci ", "beaucopu", "beaucoup", "beaucoup", "accepted", false, {}});
    history.push_back({t + 310000, 1, "je teste ", "frnaçais", "français", "français", "accepted", false, {}});

    // Later chronological holdout (5 events, t + 1 day): 3 personal keeps + 2 standard typo recoveries
    const int64_t hold_t = now_ms - 1 * day_ms;
    history.push_back({hold_t + 10000, 0, "je travaille sur ", personal_word, unwanted_corr, personal_word, "reverted_backspace", false, {}});
    history.push_back({hold_t + 20000, 1, "on déploie ", personal_word, unwanted_corr, personal_word, "reverted_backspace", false, {}});
    history.push_back({hold_t + 30000, 0, "le projet ", personal_word, unwanted_corr, personal_word, "kept_raw", false, {}});
    history.push_back({hold_t + 40000, 0, "this ", "keybaord", "keyboard", "keyboard", "accepted", false, {}});
    history.push_back({hold_t + 50000, 1, "le ", "clavir", "clavier", "clavier", "accepted", false, {}});

    // Per-display touch samples on Display #1 only (shifted +0.022f right on key 'e')
    SpatialModel default_sp;
    const auto& e_key = default_sp.keyStats('e');
    std::vector<PersonalTouchSample> touches;
    for (int i = 0; i < 20; ++i) {
        touches.push_back({t + i * 1000, 1, 'e', 'e', e_key.cx + 0.025f, e_key.cy - 0.010f, 95});
    }

    // 3. Abort triggers (Unplugged, UserActive, ThermalHigh, OptInDisabled) must abort cleanly with zero writes
    for (auto reason : {PersonalizeAbortReason::OptInDisabled,
                        PersonalizeAbortReason::Unplugged,
                        PersonalizeAbortReason::UserActive,
                        PersonalizeAbortReason::ThermalHigh}) {
        int calls = 0;
        auto rep = LocalPersonalizer::run(cfg, touches, history, {}, [&]() {
            ++calls;
            return (calls >= 2) ? reason : PersonalizeAbortReason::None;
        });
        check(rep.status == PersonalizeStatus::Aborted && rep.abort_reason == reason &&
                  !fs::exists(tmp_root / LocalPersonalizer::kLearnedVocabFile) &&
                  !fs::exists(tmp_root / LocalPersonalizer::kTxnMarkerFile),
              std::string("Mid-run abort on ") + LocalPersonalizer::abortReasonName(reason) +
                  " leaves disk clean");
    }

    // 4. Successful offline training + local holdout promotion
    auto promoted = LocalPersonalizer::run(cfg, touches, history);
    std::cout << "[INFO] C5 promotion summary: " << promoted.summary << "\n";
    check(promoted.status == PersonalizeStatus::Promoted,
          "Offline learner promoted on chronological later holdout (" + promoted.summary + ")");
    check(promoted.cand_holdout_false_changes < promoted.base_holdout_false_changes &&
              promoted.cand_holdout_false_changes == 0 &&
              promoted.cand_holdout_recoveries == promoted.base_holdout_recoveries,
          "Holdout false changes dropped to 0 with zero lost typo recoveries");

    const std::string learned_tsv = readText(tmp_root / LocalPersonalizer::kLearnedVocabFile);
    check(learned_tsv.find(personal_word) != std::string::npos &&
              learned_tsv.find("keybaord") == std::string::npos &&
              learned_tsv.find("clavir") == std::string::npos &&
              learned_tsv.find("teh") == std::string::npos &&
              learned_tsv.find("482910") == std::string::npos &&
              learned_tsv.find("thomas.md") == std::string::npos,
          "Learned vocabulary contains personal word while excluding accepted typos, decayed 120d word, and sensitive strings");

    const std::string receipt_json = readText(tmp_root / LocalPersonalizer::kReceiptFile);
    check(!receipt_json.empty() &&
              receipt_json.find(personal_word) == std::string::npos &&
              receipt_json.find("keybaord") == std::string::npos,
          "Personalization receipt logs aggregate holdout metrics with zero user words");

    // Verify Display #1 spatial calibration shifted while Display #0 stayed unshifted
    SpatialModel cal_d0, cal_d1;
    check(cal_d0.loadCalibrationJson(readText(tmp_root / LocalPersonalizer::kSpatialD0File)) &&
              cal_d1.loadCalibrationJson(readText(tmp_root / LocalPersonalizer::kSpatialD1File)),
          "Reload exported Display #0 and Display #1 spatial calibration JSON");
    check(std::fabs(cal_d0.keyStats('e').mx) < 1e-5f && cal_d1.keyStats('e').mx > 0.005f,
          "Per-display spatial calibration isolates Display #1 drift from Display #0");

    // 5. Holdout regression gate MUST reject a candidate that harms later holdout recovery
    {
        std::vector<PersonalCorrectionEvent> bad_history = history;
        // User reverted "keybaord" 5 times early on, then in later holdout expects "keybaord"->"keyboard"
        for (int i = 0; i < 5; ++i) {
            bad_history.push_back({t + 500 + i * 1000, 0, "my ", "keybaord", "keyboard", "keybaord", "reverted_backspace", false, {}});
        }
        for (int i = 0; i < 3; ++i) {
            bad_history.push_back({hold_t + 60000 + i * 1000, 0, "this ", "keybaord", "keyboard", "keyboard", "accepted", false, {}});
        }
        const std::string before_tsv = readText(tmp_root / LocalPersonalizer::kLearnedVocabFile);
        auto rej = LocalPersonalizer::run(cfg, touches, bad_history);
        check(rej.status == PersonalizeStatus::RejectedByHoldout,
              "Holdout promotion gate rejects regression (" + rej.summary + ")");
        check(readText(tmp_root / LocalPersonalizer::kLearnedVocabFile) == before_tsv,
              "Rejected candidate leaves active personalized files untouched");
        const std::string rej_receipt = readText(tmp_root / LocalPersonalizer::kReceiptFile);
        check(rej_receipt.find("\"status\": \"rejected_by_holdout\"") != std::string::npos &&
                  rej_receipt.find("keybaord") == std::string::npos,
              "Rejected holdout run still writes privacy-safe aggregate receipt");
    }

    // 5b. Decoupled vocab/spatial promotion: new personal word in train_ev not present in holdout
    //     ties holdout (0 regressions) and must still promote learned_personal_lexicon.tsv cleanly
    {
        std::vector<PersonalCorrectionEvent> tie_history = history;
        for (int i = 0; i < 4; ++i) {
            tie_history.push_back({t + 2000 + i * 1000, 0, "projet ", "monolithux", "monolithux", "monolithux", "kept_raw", false, {}});
        }
        auto decoupled = LocalPersonalizer::run(cfg, touches, tie_history);
        check(decoupled.status == PersonalizeStatus::Promoted &&
                  decoupled.cand_holdout_false_changes <= decoupled.base_holdout_false_changes &&
                  decoupled.cand_holdout_recoveries >= decoupled.base_holdout_recoveries,
              "Decoupled vocab/spatial update promotes on non-regressing holdout tie (" + decoupled.summary + ")");
        const std::string updated_tsv = readText(tmp_root / LocalPersonalizer::kLearnedVocabFile);
        check(updated_tsv.find("monolithux") != std::string::npos,
              "Decoupled promotion persists newly learned personal word 'monolithux'");
    }

    // 6. Simulate interrupted mid-commit crash (power loss / SIGKILL) and verify startup recovery
    {
        const std::string good_vocab = readText(tmp_root / LocalPersonalizer::kLearnedVocabFile);
        const std::string good_ranker = readText(tmp_root / LocalPersonalizer::kRankerWeightsFile);

        // Save current good state into .last_good as an interrupted second transaction would have done
        std::ofstream(tmp_root / (std::string(LocalPersonalizer::kLearnedVocabFile) + ".last_good")) << good_vocab;
        std::ofstream(tmp_root / (std::string(LocalPersonalizer::kRankerWeightsFile) + ".last_good")) << good_ranker;
        // Corrupt live files and leave txn marker + stray .tmp
        std::ofstream(tmp_root / LocalPersonalizer::kLearnedVocabFile) << "corrupted_partial_write";
        std::ofstream(tmp_root / LocalPersonalizer::kRankerWeightsFile) << "{\"version\":\"truncated";
        std::ofstream(tmp_root / (std::string(LocalPersonalizer::kSpatialD0File) + ".tmp")) << "stray";
        std::ofstream(tmp_root / LocalPersonalizer::kTxnMarkerFile) << "COMMIT_IN_PROGRESS\n";

        check(LocalPersonalizer::recoverIfInterrupted(tmp_root.string()),
              "recoverIfInterrupted detects interrupted transaction marker and repairs state");
        check(!fs::exists(tmp_root / LocalPersonalizer::kTxnMarkerFile) &&
                  !fs::exists(tmp_root / (std::string(LocalPersonalizer::kSpatialD0File) + ".tmp")) &&
                  readText(tmp_root / LocalPersonalizer::kLearnedVocabFile) == good_vocab &&
                  readText(tmp_root / LocalPersonalizer::kRankerWeightsFile) == good_ranker,
              "Interrupted-write recovery atomically restores exact .last_good state");
    }

    // 7. 1-tap rollback to initial pre-personalization (.last_good.absent) state & complete wipe
    {
        check(LocalPersonalizer::rollbackToLastGood(tmp_root.string()),
              "rollbackToLastGood succeeds");
        LocalPersonalizer::wipeAllPersonalization(tmp_root.string());
        check(!fs::exists(tmp_root / LocalPersonalizer::kLearnedVocabFile) &&
                  !fs::exists(tmp_root / LocalPersonalizer::kSpatialD0File) &&
                  !fs::exists(tmp_root / LocalPersonalizer::kSpatialD1File) &&
                  !fs::exists(tmp_root / LocalPersonalizer::kRankerWeightsFile) &&
                  !fs::exists(tmp_root / LocalPersonalizer::kReceiptFile),
              "1-tap wipeAllPersonalization removes all learned artifacts, backups, and receipts");
    }

    fs::remove_all(tmp_root, ec);

    if (g_failed > 0) {
        std::cerr << g_failed << " FAILED, " << g_passed << " PASSED\n";
        return 1;
    }
    std::cout << "ALL " << g_passed << " C5 PERSONALIZATION TESTS PASSED!\n";
    return 0;
}
