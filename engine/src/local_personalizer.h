#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "autocorrect_engine.h"

namespace monolith {

enum class PersonalizeAbortReason : int {
    None = 0,
    OptInDisabled = 1,
    Unplugged = 2,
    UserActive = 3,
    ThermalHigh = 4,
    TimeBudgetExceeded = 5,
};

enum class PersonalizeStatus : int {
    Promoted = 0,
    RejectedByHoldout = 1,
    InsufficientEvidence = 2,
    Aborted = 3,
    IoOrAssetError = 4,
};

struct PersonalTouchSample {
    int64_t ts_ms = 0;
    int display_id = 0;
    char raw_key = 0;
    char committed_char = 0;
    float norm_x = 0.0f;
    float norm_y = 0.0f;
    int32_t dt_ms = 0;
};

struct PersonalCorrectionEvent {
    int64_t ts_ms = 0;
    int display_id = 0;
    std::string context_prev;
    std::string raw_typed;
    std::string proposed;
    std::string final_word;
    std::string outcome;  // "kept_raw", "accepted", "reverted_backspace", "tap_raw", "tap_suggestion"
    bool is_accent = false;
    std::vector<TouchPoint> touches;  // optional explicit touch trace
};

struct PersonalVocabRow {
    std::string word;
    int32_t count = 0;
    std::string source;
    int64_t updated_ms = 0;
};

struct PersonalizeConfig {
    std::string base_lexicon_path;
    std::string state_dir;
    std::string static_personal_dict_path;  // optional user-imported personal_lexicon.tsv
    std::string linfer_path;                // optional local .linfer model
    std::string tokenizer_path;             // optional local tokenizer.json
    int64_t now_ms = 0;
    int max_wall_ms = 15000;
    int min_train_events = 12;
    int min_holdout_events = 4;
    int max_head_train_events = 160;
    int max_holdout_eval_events = 60;
    double half_life_days = 14.0;
};

struct PersonalizeReport {
    PersonalizeStatus status = PersonalizeStatus::InsufficientEvidence;
    PersonalizeAbortReason abort_reason = PersonalizeAbortReason::None;
    bool recovered_prior_interrupted_write = false;
    size_t train_events = 0;
    size_t holdout_events = 0;
    size_t holdout_keep_events = 0;
    size_t holdout_correct_events = 0;
    size_t calibrated_touches_d0 = 0;
    size_t calibrated_touches_d1 = 0;
    size_t learned_vocab_words = 0;
    bool personal_head_enabled = false;
    size_t base_holdout_false_changes = 0;
    size_t cand_holdout_false_changes = 0;
    size_t base_holdout_recoveries = 0;
    size_t cand_holdout_recoveries = 0;
    double base_holdout_loglik = 0.0;
    double cand_holdout_loglik = 0.0;
    double elapsed_ms = 0.0;
    std::string summary;
};

class LocalPersonalizer {
public:
    static constexpr const char* kLearnedVocabFile = "learned_personal_lexicon.tsv";
    static constexpr const char* kSpatialD0File = "spatial_cal_d0.json";
    static constexpr const char* kSpatialD1File = "spatial_cal_d1.json";
    static constexpr const char* kRankerWeightsFile = "c3_ranker_weights.json";
    static constexpr const char* kReceiptFile = "personalization_receipt.json";
    static constexpr const char* kTxnMarkerFile = "personalization_txn.marker";

    using AbortCheckFn = std::function<PersonalizeAbortReason()>;

    // Content-level privacy guard: natural alphabetic/apostrophe/hyphen words only (no digits, OTPs, emails, URLs, keys).
    static bool isSafeWordForLearning(const std::string& word);

    // Repairs any interrupted atomic commit left behind by power loss or process death, and validates saved JSON state.
    static bool recoverIfInterrupted(const std::string& state_dir);

    // Atomically restores the previous `.last_good` personalization snapshot.
    static bool rollbackToLastGood(const std::string& state_dir);

    // Complete 1-tap reset of all learned personalization artifacts, backups, markers, and receipts.
    static void wipeAllPersonalization(const std::string& state_dir);

    static const char* statusName(PersonalizeStatus s);
    static const char* abortReasonName(PersonalizeAbortReason r);

    static PersonalizeReport run(
        const PersonalizeConfig& cfg,
        const std::vector<PersonalTouchSample>& touches,
        const std::vector<PersonalCorrectionEvent>& events,
        const std::vector<PersonalVocabRow>& vocab = {},
        AbortCheckFn abort_check = {});
};

}  // namespace monolith
