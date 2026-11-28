#pragma once

#include <string>
#include <vector>

#include "lexicon.h"
#include "llama_reranker.h"
#include "spatial_model.h"

namespace monolith {

struct SubtletyConfig {
    // Thresholds calibrated for "subtle iOS-like" bilingual FR/EN autocorrect:
    // 1. If raw_typed is NOT a valid word in FR/EN/personal, auto-correct when top candidate beats raw cleanly.
    float oov_min_score_gap = 0.0f;
    // 2. If raw_typed IS already a valid word (without needing accents), only replace if contextual LM + spatial
    //    advantage is overwhelming (prevents frustrating cross-language overcorrections!).
    float valid_word_min_lm_gap = 4.2f;
    // 3. Accent/apostrophe restoration (folded(cand) == folded(raw), e.g. "deja"->"déjà", "cest"->"c'est"):
    //    apply smoothly with low friction when the accented form is clearly dominant.
    float accent_restore_min_margin = 0.45f;
    // 4. Weight of Transformer contextual log-prob vs spatial+unigram score
    float lm_weight = 1.05f;
    // 5. Max wall-clock ms for on-device Transformer reranking
    int lm_budget_ms = 22;
};

struct CommitDecision {
    std::string commit_text;
    std::string raw_text;
    bool was_autocorrected = false;
    bool is_accent_only = false;
    float confidence = 0.0f;
    std::vector<std::string> suggestions;  // up to 3 suggestions for the top bar
};

class AutocorrectEngine {
public:
    AutocorrectEngine();

    bool loadLexicon(const std::string& bin_path);
    size_t loadPersonalDictionary(const std::string& path);
    bool loadLanguageModel(const std::string& gguf_path, int n_threads = 4);
    bool loadSpatialCalibration(int display_id, const std::string& json_text);
    std::string exportSpatialCalibration(int display_id) const;

    void setConfig(const SubtletyConfig& cfg) { cfg_ = cfg; }
    const SubtletyConfig& config() const { return cfg_; }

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

    float frAffinity() const { return fr_affinity_; }

private:
    Lexicon lexicon_;
    SpatialModel spatial_d0_;  // Razr 60 Ultra inner display (Display #0)
    SpatialModel spatial_d1_;  // Razr 60 Ultra cover display (Display #1)
    LlamaReranker reranker_;
    SubtletyConfig cfg_;

    // Rolling smooth language affinity in [-1.0 (EN), +1.0 (FR)]
    float fr_affinity_ = 0.0f;

    SpatialModel& spatialFor(int display_id) { return display_id == 1 ? spatial_d1_ : spatial_d0_; }
    const SpatialModel& spatialFor(int display_id) const { return display_id == 1 ? spatial_d1_ : spatial_d0_; }

    void updateLanguageAffinity(const std::string& context_before);
    static bool shouldNeverAutocorrect(const std::string& raw_typed);
    static std::string matchCasing(const std::string& raw_typed, const std::string& candidate);
};

}  // namespace monolith
