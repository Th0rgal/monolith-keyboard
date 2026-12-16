#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "candidate_ranker.h"
#include "lexicon.h"
#include "linfer_scorer.h"
#include "spatial_model.h"

namespace monolith {

enum class SubtletyPreset : int {
    ULTRA_SUBTLE = 0,  // Only accents/contractions & obvious OOV typos
    BALANCED_IOS = 1,  // Default iOS-like subtle bilingual FR/EN feel
    HELPFUL = 2        // More proactive rescue for very fast sloppy tapping
};

struct SubtletyConfig {
    float valid_word_min_lm_gap = 3.2f;
    float accent_restore_min_margin = 0.35f;
    float lm_weight = 1.05f;
    float max_oov_spatial_penalty_ed1 = -6.2f;
    float max_oov_spatial_penalty_ed2 = -9.5f;
    float max_valid_word_spatial_penalty = -3.4f;
    float ranker_oov_ed1_offset = 0.0f;
    float ranker_oov_ed2_offset = 0.0f;
    float ranker_accent_oov_offset = 0.0f;
    float ranker_accent_in_lex_offset = 0.0f;
    float ranker_valid_word_offset = 0.0f;
    float active_lm_rerank_weight = 0.0f;
    float min_ed2_unigram = -13.5f;
    float strong_lm_oov_rescue_nats = 15.5f;
    float merged_words_min_lm_gain = 10.5f;
    bool allow_ed2_autocorrect = true;
    bool allow_ed2_on_len3 = false;
    bool allow_multi_slip_rescue = true;
    bool allow_valid_word_override = true;
    bool allow_short_valid_word_override = false;
    int lm_budget_ms = 22;

    static SubtletyConfig forPreset(SubtletyPreset preset) {
        SubtletyConfig c;
        switch (preset) {
            case SubtletyPreset::ULTRA_SUBTLE:
                c.valid_word_min_lm_gap = 99.0f;
                c.accent_restore_min_margin = 0.75f;
                c.max_oov_spatial_penalty_ed1 = -3.4f;
                c.max_oov_spatial_penalty_ed2 = -4.5f;
                c.max_valid_word_spatial_penalty = -2.5f;
                c.ranker_oov_ed1_offset = 1.20f;
                c.ranker_oov_ed2_offset = 99.0f;
                c.ranker_accent_oov_offset = 0.50f;
                c.ranker_accent_in_lex_offset = 1.20f;
                c.ranker_valid_word_offset = 99.0f;
                c.active_lm_rerank_weight = 0.0f;
                c.strong_lm_oov_rescue_nats = 99.0f;
                c.merged_words_min_lm_gain = 99.0f;
                c.allow_ed2_autocorrect = false;
                c.allow_ed2_on_len3 = false;
                c.allow_multi_slip_rescue = false;
                c.allow_valid_word_override = false;
                c.allow_short_valid_word_override = false;
                break;
            case SubtletyPreset::BALANCED_IOS:
                c.valid_word_min_lm_gap = 3.2f;
                c.accent_restore_min_margin = 0.35f;
                c.max_oov_spatial_penalty_ed1 = -6.2f;
                c.max_oov_spatial_penalty_ed2 = -9.5f;
                c.max_valid_word_spatial_penalty = -3.4f;
                c.ranker_oov_ed1_offset = 0.0f;
                c.ranker_oov_ed2_offset = 0.0f;
                c.ranker_accent_oov_offset = 0.0f;
                c.ranker_accent_in_lex_offset = 0.0f;
                c.ranker_valid_word_offset = 0.0f;
                c.active_lm_rerank_weight = 0.0f;
                c.min_ed2_unigram = -13.5f;
                c.strong_lm_oov_rescue_nats = 15.5f;
                c.merged_words_min_lm_gain = 10.5f;
                c.allow_ed2_autocorrect = true;
                c.allow_ed2_on_len3 = false;
                c.allow_multi_slip_rescue = true;
                c.allow_valid_word_override = true;
                c.allow_short_valid_word_override = false;
                break;
            case SubtletyPreset::HELPFUL:
                c.valid_word_min_lm_gap = 1.6f;
                c.accent_restore_min_margin = 0.12f;
                c.max_oov_spatial_penalty_ed1 = -9.8f;
                c.max_oov_spatial_penalty_ed2 = -13.5f;
                c.max_valid_word_spatial_penalty = -5.6f;
                c.ranker_oov_ed1_offset = -3.20f;
                c.ranker_oov_ed2_offset = -5.50f;
                c.ranker_accent_oov_offset = -2.00f;
                c.ranker_accent_in_lex_offset = -2.20f;
                c.ranker_valid_word_offset = -3.00f;
                c.active_lm_rerank_weight = 0.42f;
                c.min_ed2_unigram = -15.5f;
                c.strong_lm_oov_rescue_nats = 5.5f;
                c.merged_words_min_lm_gain = 4.8f;
                c.allow_ed2_autocorrect = true;
                c.allow_ed2_on_len3 = true;
                c.allow_multi_slip_rescue = true;
                c.allow_valid_word_override = true;
                c.allow_short_valid_word_override = true;
                break;
        }
        return c;
    }
};

struct CommitDecision {
    ScoreOutcome score_outcome = ScoreOutcome::Skipped;
    std::string commit_text;
    std::string raw_text;
    bool was_autocorrected = false;
    bool is_accent_only = false;
    bool is_shortcut = false;
    float confidence = 0.0f;
    std::vector<std::string> suggestions;  // up to 3 suggestions for the top bar
};

struct CommitCandidateGroup {
    bool handled_deterministically = false;
    CommitDecision deterministic_decision;
    std::string prefix;  // elision prefix if split
    std::string stem_raw;
    RankerContextInfo ranker_ctx;
    std::vector<Candidate> candidates;
    std::vector<std::string> cased_words;
    std::vector<std::array<float, CandidateRanker::kInDim>> features;
    ScoreOutcome score_outcome = ScoreOutcome::Skipped;
};

class AutocorrectEngine {
public:
    AutocorrectEngine();

    bool loadLexicon(const std::string& bin_path);
    size_t loadPersonalDictionary(const std::string& path);
    size_t loadShortcuts(const std::string& path);
    void addShortcut(const std::string& trigger, const std::string& expansion);

    // C1 in-process lean-infer lifecycle & scoring contract:
    // open, reset, scoreCandidates, nextLogits, cancel, close
    bool openLanguageModel(const std::string& linfer_path,
                           const std::string& tokenizer_path = "",
                           int n_threads = 1,
                           int max_ctx = 128);
    bool loadLanguageModel(const std::string& linfer_path, int n_threads = 1) {
        return openLanguageModel(linfer_path, "", n_threads, 128);
    }
    void resetLanguageModel();
    void cancelLanguageModel(uint64_t generation = 0) { scorer_.cancel(generation); }
    void closeLanguageModel() { scorer_.close(); }
    uint64_t nextLanguageModelGeneration() { return scorer_.nextGeneration(); }

    bool isLanguageModelLoaded() const { return scorer_.isLoaded(); }
    int tokenizerProfile() const { return scorer_.tokenizerProfile(); }
    std::string languageModelStatus() const { return scorer_.statusSummary(); }
    std::string languageModelError() const { return scorer_.lastError(); }
    std::string languageModelPackSha256() const { return scorer_.packSha256(); }
    std::string languageModelTokenizerSha256() const { return scorer_.tokenizerSha256(); }

    std::vector<float> scoreCandidates(
        const std::string& context_prefix,
        const std::vector<std::string>& candidates,
        int max_budget_ms = 22,
        ScoreOutcome* outcome = nullptr,
        uint64_t generation = 0) {
        return scorer_.scoreCandidates(context_prefix, candidates, max_budget_ms, outcome, generation);
    }

    std::vector<float> scoreCandidateBranches(
        const std::vector<int32_t>& context_ids,
        const std::vector<std::vector<int32_t>>& branch_suffixes,
        int max_budget_ms = 22,
        ScoreOutcome* outcome = nullptr,
        uint64_t generation = 0) {
        return scorer_.scoreCandidateBranches(context_ids, branch_suffixes, max_budget_ms, outcome, generation);
    }

    std::vector<float> nextLogits(
        const std::vector<int32_t>& context_ids,
        int max_budget_ms = 22,
        ScoreOutcome* outcome = nullptr,
        uint64_t generation = 0) {
        return scorer_.nextLogits(context_ids, max_budget_ms, outcome, generation);
    }

    const LinferScorer& scorer() const { return scorer_; }

    bool loadSpatialCalibration(int display_id, const std::string& json_text);
    std::string exportSpatialCalibration(int display_id) const;
    void resetSpatialCalibration(int display_id) { spatialFor(display_id) = SpatialModel(); }

    void setConfig(const SubtletyConfig& cfg) { cfg_ = cfg; }
    void setSubtletyPreset(SubtletyPreset preset) { cfg_ = SubtletyConfig::forPreset(preset); }
    const SubtletyConfig& config() const { return cfg_; }

    void setUseLearnedRanker(bool enabled) { use_learned_ranker_ = enabled; }
    bool useLearnedRanker() const { return use_learned_ranker_; }
    bool loadRankerWeights(const std::string& json_text) { return ranker_.loadWeightsJson(json_text); }
    bool loadRankerWeightsFile(const std::string& path) { return ranker_.loadWeightsFile(path); }
    void resetRankerWeights() { ranker_.resetToDefaultWeights(); }
    std::string exportRankerWeights() const { return ranker_.exportWeightsJson(); }
    CandidateRanker& ranker() { return ranker_; }
    const CandidateRanker& ranker() const { return ranker_; }

    // Inspect exact live candidate group & 20-d ranker features for training/parity verification
    CommitCandidateGroup inspectCommitCandidates(
        int display_id,
        const std::string& raw_typed,
        const std::vector<TouchPoint>& touches,
        const std::string& context_before);

    // Real-time suggestions while typing the current word (<2 ms, lexicon + spatial only)
    std::vector<std::string> suggestWhileTyping(
        int display_id,
        const std::string& raw_typed,
        const std::vector<TouchPoint>& touches,
        const std::string& context_before);

    // Full subtle autocorrect decision at word boundary (space / punctuation)
    CommitDecision decideOnCommit(
        int display_id,
        const std::string& raw_typed,
        const std::vector<TouchPoint>& touches,
        const std::string& context_before);

    // Next-word predictions right after spacebar
    std::vector<std::string> predictNextWords(const std::string& context_before, int top_k = 3);

    // Feedback hooks for online personalization
    void recordAcceptedWord(int display_id, const std::string& word, const std::vector<TouchPoint>& touches);
    void recordRevertedCorrection(const std::string& raw_typed, const std::string& rejected_correction);
    void addPersonalWord(const std::string& word);

    bool isValidWord(const std::string& word) const { return lexicon_.isExactWord(word); }

    float frAffinity() const { return fr_affinity_; }

private:
    Lexicon lexicon_;
    SpatialModel spatial_d0_;  // Razr 60 Ultra inner display (Display #0)
    SpatialModel spatial_d1_;  // Razr 60 Ultra cover display (Display #1)
    LinferScorer scorer_;
    CandidateRanker ranker_;
    bool use_learned_ranker_ = true;
    SubtletyConfig cfg_;
    std::unordered_map<std::string, std::string> shortcuts_;

    // Rolling smooth language affinity in [-1.0 (EN), +1.0 (FR)]
    float fr_affinity_ = 0.0f;

    SpatialModel& spatialFor(int display_id) { return display_id == 1 ? spatial_d1_ : spatial_d0_; }
    const SpatialModel& spatialFor(int display_id) const { return display_id == 1 ? spatial_d1_ : spatial_d0_; }

    void updateLanguageAffinity(const std::string& context_before);
};

}  // namespace monolith
