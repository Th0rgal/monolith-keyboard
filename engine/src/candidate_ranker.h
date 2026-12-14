#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "lexicon.h"
#include "spatial_model.h"

namespace monolith {

struct RankerThresholds {
    float tau_accent_oov = -0.35f;
    float tau_accent_in_lex = 0.25f;
    float tau_valid_word = 0.85f;
    float tau_oov_ed1 = -0.25f;
    float tau_oov_ed2 = 0.15f;
};

struct RankerContextInfo {
    std::string raw_typed;
    uint8_t raw_flags = 0;
    float raw_unigram = -15.5f;
    bool raw_is_exact = false;
    bool mid_sentence_capitalized = false;
    int32_t word_length = 0;
    float fr_affinity = 0.0f;
    bool has_touches = false;
    float max_raw_tap_z = 0.0f;
    bool lm_scored = false;
};

struct RankedCandidate {
    size_t cand_index = 0;
    float logit = 0.0f;
    float prob = 0.0f;
    std::array<float, 20> features{};
    std::array<float, 16> h2{};
};

class CandidateRanker {
public:
    static constexpr int kInDim = 20;
    static constexpr int kH1Dim = 64;
    static constexpr int kH2Dim = 16;

    CandidateRanker();

    void resetToDefaultWeights();
    bool loadWeightsJson(const std::string& json_text);
    bool loadWeightsFile(const std::string& path);
    std::string exportWeightsJson() const;

    // C5 offline local personalization hook: lightweight 17-param head over penultimate 16-d features
    void setPersonalHead(const std::array<float, kH2Dim>& weights, float bias, bool enabled = true);
    void clearPersonalHead();
    bool hasPersonalHead() const { return personal_enabled_; }
    const std::array<float, kH2Dim>& personalWeights() const { return personal_w_; }
    float personalBias() const { return personal_b_; }

    const RankerThresholds& thresholds() const { return thresholds_; }
    void setThresholds(const RankerThresholds& t) { thresholds_ = t; }
    const std::string& versionTag() const { return version_tag_; }

    static float computeMaxRawTapZ(
        const std::string& raw_folded,
        const std::vector<TouchPoint>& touches,
        const SpatialModel& spatial);

    static bool isMidSentenceCapitalized(
        bool word_capitalized,
        const std::string& context_before);

    static void extractFeatures(
        const RankerContextInfo& ctx,
        const std::vector<Candidate>& cands,
        std::vector<std::array<float, kInDim>>& out_features);

    float forwardOne(
        const std::array<float, kInDim>& x,
        std::array<float, kH2Dim>* out_h2 = nullptr) const;

    std::vector<RankedCandidate> rankCandidates(
        const RankerContextInfo& ctx,
        const std::vector<Candidate>& cands) const;

private:
    std::string version_tag_ = "c3.default.v1";
    std::array<float, kH1Dim * kInDim> w1_{};
    std::array<float, kH1Dim> b1_{};
    std::array<float, kH2Dim * kH1Dim> w2_{};
    std::array<float, kH2Dim> b2_{};
    std::array<float, kH2Dim> w3_{};
    float b3_ = 0.0f;
    RankerThresholds thresholds_{};

    bool personal_enabled_ = false;
    std::array<float, kH2Dim> personal_w_{};
    float personal_b_ = 0.0f;
};

}  // namespace monolith
