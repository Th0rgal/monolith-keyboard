#include "candidate_ranker.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace monolith {

namespace {

#include "c3_ranker_weights_default.inc"

bool hasCedillaOrGraveA(const std::string& word) {
    return (word.find("\xC3\xA7") != std::string::npos) ||  // ç
           (word.find("\xC3\x87") != std::string::npos) ||  // Ç
           (word.find("\xC3\xA0") != std::string::npos) ||  // à
           (word.find("\xC3\x80") != std::string::npos);    // À
}

bool parseFloatArrayField(const std::string& json, const std::string& key, float* dst, size_t expected_len) {
    const std::string needle = "\"" + key + "\"";
    auto pos = json.find(needle);
    if (pos == std::string::npos) return false;
    pos = json.find('[', pos + needle.size());
    if (pos == std::string::npos) return false;
    ++pos;
    size_t idx = 0;
    const char* base = json.c_str();
    const char* p = base + pos;
    const char* end = base + json.size();
    while (p < end && idx < expected_len) {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',')) ++p;
        if (p >= end || *p == ']') break;
        char* next = nullptr;
        float val = std::strtof(p, &next);
        if (next == p || !std::isfinite(val)) return false;
        dst[idx++] = val;
        p = next;
    }
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    return idx == expected_len && p < end && *p == ']';
}

bool parseFloatScalarField(const std::string& json, const std::string& key, float* out_val) {
    const std::string needle = "\"" + key + "\"";
    auto pos = json.find(needle);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    const char* p = json.c_str() + pos + 1;
    const char* end = json.c_str() + json.size();
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    if (p >= end) return false;
    char* next = nullptr;
    float val = std::strtof(p, &next);
    if (next == p || !std::isfinite(val)) return false;
    *out_val = val;
    return true;
}

std::string parseStringField(const std::string& json, const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    auto pos = json.find(needle);
    if (pos == std::string::npos) return "";
    pos = json.find(':', pos + needle.size());
    if (pos == std::string::npos) return "";
    pos = json.find('"', pos + 1);
    if (pos == std::string::npos) return "";
    auto end = json.find('"', pos + 1);
    if (end == std::string::npos) return "";
    return json.substr(pos + 1, end - (pos + 1));
}

}  // namespace

CandidateRanker::CandidateRanker() {
    resetToDefaultWeights();
}

void CandidateRanker::resetToDefaultWeights() {
    version_tag_ = kDefaultRankerVersion;
    std::memcpy(w1_.data(), kDefaultW1, sizeof(kDefaultW1));
    std::memcpy(b1_.data(), kDefaultB1, sizeof(kDefaultB1));
    std::memcpy(w2_.data(), kDefaultW2, sizeof(kDefaultW2));
    std::memcpy(b2_.data(), kDefaultB2, sizeof(kDefaultB2));
    std::memcpy(w3_.data(), kDefaultW3, sizeof(kDefaultW3));
    b3_ = kDefaultB3;
    thresholds_.tau_accent_oov = kDefaultThresholds[0];
    thresholds_.tau_accent_in_lex = kDefaultThresholds[1];
    thresholds_.tau_valid_word = kDefaultThresholds[2];
    thresholds_.tau_oov_ed1 = kDefaultThresholds[3];
    thresholds_.tau_oov_ed2 = kDefaultThresholds[4];
}

void CandidateRanker::setPersonalHead(const std::array<float, kH2Dim>& weights, float bias, bool enabled) {
    for (float v : weights) {
        if (!std::isfinite(v)) return;
    }
    if (!std::isfinite(bias)) return;
    personal_w_ = weights;
    personal_b_ = bias;
    personal_enabled_ = enabled;
}

void CandidateRanker::clearPersonalHead() {
    personal_w_.fill(0.0f);
    personal_b_ = 0.0f;
    personal_enabled_ = false;
}

bool CandidateRanker::loadWeightsJson(const std::string& json_text) {
    std::array<float, kH1Dim * kInDim> nw1{};
    std::array<float, kH1Dim> nb1{};
    std::array<float, kH2Dim * kH1Dim> nw2{};
    std::array<float, kH2Dim> nb2{};
    std::array<float, kH2Dim> nw3{};
    float nb3 = 0.0f;
    std::array<float, 5> ntau{};

    if (!parseFloatArrayField(json_text, "w1", nw1.data(), nw1.size())) return false;
    if (!parseFloatArrayField(json_text, "b1", nb1.data(), nb1.size())) return false;
    if (!parseFloatArrayField(json_text, "w2", nw2.data(), nw2.size())) return false;
    if (!parseFloatArrayField(json_text, "b2", nb2.data(), nb2.size())) return false;
    if (!parseFloatArrayField(json_text, "w3", nw3.data(), nw3.size())) return false;
    if (!parseFloatScalarField(json_text, "b3", &nb3)) return false;
    if (!parseFloatArrayField(json_text, "thresholds", ntau.data(), ntau.size())) return false;

    w1_ = nw1;
    b1_ = nb1;
    w2_ = nw2;
    b2_ = nb2;
    w3_ = nw3;
    b3_ = nb3;
    thresholds_.tau_accent_oov = ntau[0];
    thresholds_.tau_accent_in_lex = ntau[1];
    thresholds_.tau_valid_word = ntau[2];
    thresholds_.tau_oov_ed1 = ntau[3];
    thresholds_.tau_oov_ed2 = ntau[4];

    std::string ver = parseStringField(json_text, "version");
    if (!ver.empty()) version_tag_ = std::move(ver);

    std::array<float, kH2Dim> pw{};
    float pb = 0.0f;
    if (parseFloatArrayField(json_text, "personal_w", pw.data(), pw.size()) &&
        parseFloatScalarField(json_text, "personal_b", &pb)) {
        bool pen = json_text.find("\"personal_enabled\":true") != std::string::npos ||
                   json_text.find("\"personal_enabled\": true") != std::string::npos;
        setPersonalHead(pw, pb, pen);
    }
    return true;
}

bool CandidateRanker::loadWeightsFile(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return loadWeightsJson(oss.str());
}

std::string CandidateRanker::exportWeightsJson() const {
    std::ostringstream oss;
    oss << std::setprecision(9);
    auto dumpArr = [&](const char* name, const float* data, size_t n) {
        oss << "\"" << name << "\":[";
        for (size_t i = 0; i < n; ++i) {
            if (i > 0) oss << ",";
            oss << data[i];
        }
        oss << "]";
    };
    oss << "{\"version\":\"" << version_tag_ << "\",";
    dumpArr("w1", w1_.data(), w1_.size()); oss << ",";
    dumpArr("b1", b1_.data(), b1_.size()); oss << ",";
    dumpArr("w2", w2_.data(), w2_.size()); oss << ",";
    dumpArr("b2", b2_.data(), b2_.size()); oss << ",";
    dumpArr("w3", w3_.data(), w3_.size()); oss << ",";
    oss << "\"b3\":" << b3_ << ",";
    float t[5] = {
        thresholds_.tau_accent_oov,
        thresholds_.tau_accent_in_lex,
        thresholds_.tau_valid_word,
        thresholds_.tau_oov_ed1,
        thresholds_.tau_oov_ed2,
    };
    dumpArr("thresholds", t, 5);
    oss << ",\"personal_enabled\":" << (personal_enabled_ ? "true" : "false") << ",";
    dumpArr("personal_w", personal_w_.data(), personal_w_.size());
    oss << ",\"personal_b\":" << personal_b_ << "}";
    return oss.str();
}

float CandidateRanker::computeMaxRawTapZ(
    const std::string& raw_folded,
    const std::vector<TouchPoint>& touches,
    const SpatialModel& spatial) {
    if (raw_folded.empty() || touches.size() != raw_folded.size()) return 0.0f;
    float max_z = 0.0f;
    for (size_t i = 0; i < raw_folded.size(); ++i) {
        char c = raw_folded[i];
        if (c < 'a' || c > 'z') continue;
        const auto& g = spatial.keyStats(c);
        float dx = (touches[i].x - (g.cx + g.mx)) / std::max(g.sx, 0.02f);
        float dy = (touches[i].y - (g.cy + g.my)) / std::max(g.sy, 0.05f);
        float z = std::sqrt(dx * dx + dy * dy);
        if (z > max_z) max_z = z;
    }
    return max_z;
}

bool CandidateRanker::isMidSentenceCapitalized(
    bool word_capitalized,
    const std::string& context_before) {
    if (!word_capitalized) return false;
    int i = static_cast<int>(context_before.size()) - 1;
    while (i >= 0 && (context_before[i] == ' ' || context_before[i] == '\t')) --i;
    if (i < 0) return false;  // start of field -> sentence-initial
    char last = context_before[static_cast<size_t>(i)];
    if (last == '.' || last == '!' || last == '?' || last == '\n' || last == ':') {
        return false;
    }
    return true;
}

void CandidateRanker::extractFeatures(
    const RankerContextInfo& ctx,
    const std::vector<Candidate>& cands,
    std::vector<std::array<float, kInDim>>& out_features) {
    out_features.assign(cands.size(), std::array<float, kInDim>{});
    if (cands.empty()) return;

    const float fr_aff = std::clamp(ctx.fr_affinity, -1.0f, 1.0f);
    const float abs_fr = std::fabs(fr_aff);
    auto priorScore = [&](const Candidate& c) -> float {
        bool c_fr = (c.flags & kLangFr) != 0;
        bool c_en = (c.flags & kLangEn) != 0;
        float lb = 0.0f;
        if (c_fr && !c_en) lb += 0.65f * fr_aff;
        else if (c_en && !c_fr) lb -= 0.65f * fr_aff;
        if (c.flags & kLangPersonal) lb += 0.55f;
        return 1.35f * c.spatial_logp + 0.58f * c.unigram_logp + lb;
    };

    float best_alt_prior = -30.0f;
    bool found_alt = false;
    float raw_lm_logp = 0.0f;
    bool found_raw_lm = false;
    float max_lm_logp = -1e9f;
    bool any_cross_lang_alt = false;

    for (const auto& c : cands) {
        if (!c.is_exact_raw) {
            float pr = priorScore(c);
            if (!found_alt || pr > best_alt_prior) {
                best_alt_prior = pr;
                found_alt = true;
            }
            if (ctx.raw_is_exact && c.edit_distance == 1 && c.spatial_logp > -3.0f &&
                c.unigram_logp > ctx.raw_unigram + 1.8f) {
                bool c_fr = (c.flags & kLangFr) != 0;
                bool c_en = (c.flags & kLangEn) != 0;
                bool wl_fr = (fr_aff > 0.25f && !(ctx.raw_flags & kLangFr) && c_fr);
                bool wl_en = (fr_aff < -0.25f && !(ctx.raw_flags & kLangEn) && c_en);
                if (wl_fr || wl_en) any_cross_lang_alt = true;
            }
        }
        if (ctx.lm_scored) {
            if (c.is_exact_raw && !found_raw_lm) {
                raw_lm_logp = c.lm_logp;
                found_raw_lm = true;
            }
            if (c.lm_logp > max_lm_logp) max_lm_logp = c.lm_logp;
        }
    }
    if (ctx.lm_scored && !found_raw_lm) {
        raw_lm_logp = max_lm_logp;
    }

    const float len_norm = std::clamp(static_cast<float>(ctx.word_length - 5) / 5.0f, -1.0f, 1.5f);
    const float tap_slop = ctx.has_touches
        ? std::clamp((ctx.max_raw_tap_z - 1.15f) / 1.1f, -1.0f, 2.0f)
        : 0.35f;

    for (size_t i = 0; i < cands.size(); ++i) {
        const auto& c = cands[i];
        auto& f = out_features[i];

        const bool is_raw = c.is_exact_raw;
        const bool is_acc_only = !is_raw && c.is_exact_folded && ((c.flags & kFlagAccentOrApos) != 0);
        const bool c_fr = (c.flags & kLangFr) != 0;
        const bool c_en = (c.flags & kLangEn) != 0;

        f[0] = is_raw ? 1.0f : 0.0f;
        f[1] = ctx.raw_is_exact ? 1.0f : 0.0f;
        f[2] = is_acc_only ? 1.0f : 0.0f;
        f[3] = (c.edit_distance == 1) ? 1.0f : 0.0f;
        f[4] = (c.edit_distance >= 2) ? 1.0f : 0.0f;
        f[5] = std::clamp(c.spatial_logp / 10.0f, -1.5f, 0.5f);
        f[6] = std::clamp((priorScore(c) - best_alt_prior) / 4.0f, -2.0f, 1.0f);
        f[7] = std::clamp((c.unigram_logp + 10.0f) / 6.0f, -1.5f, 1.5f);
        f[8] = ctx.raw_is_exact
            ? std::clamp((c.unigram_logp - ctx.raw_unigram) / 6.0f, -2.0f, 2.0f)
            : 0.0f;

        if (c_fr && !c_en) {
            f[9] = fr_aff;
        } else if (c_en && !c_fr) {
            f[9] = -fr_aff;
        } else if (c_fr && c_en) {
            f[9] = 0.25f * abs_fr;
        } else {
            f[9] = 0.0f;
        }
        f[10] = fr_aff;

        bool wrong_lang_fr = (fr_aff > 0.25f && !(ctx.raw_flags & kLangFr) && c_fr);
        bool wrong_lang_en = (fr_aff < -0.25f && !(ctx.raw_flags & kLangEn) && c_en);
        if (is_raw) {
            f[11] = any_cross_lang_alt ? -1.0f : 0.0f;
        } else {
            f[11] = (ctx.raw_is_exact && (wrong_lang_fr || wrong_lang_en)) ? 1.0f : 0.0f;
        }
        f[12] = (c.is_exact_folded && hasCedillaOrGraveA(c.word)) ? 1.0f : 0.0f;
        f[13] = is_raw
            ? (((c.flags & (kLangPersonal | kLangTech)) != 0) ? 1.0f : 0.0f)
            : (((c.flags & kLangPersonal) != 0) ? 1.0f : 0.0f);
        f[14] = len_norm;
        f[15] = (!ctx.raw_is_exact && ctx.mid_sentence_capitalized) ? 1.0f : 0.0f;
        f[16] = tap_slop;

        if (ctx.lm_scored) {
            f[17] = 1.0f;
            f[18] = std::clamp((c.lm_logp - raw_lm_logp) / 8.0f, -2.5f, 2.5f);
            f[19] = std::clamp((c.lm_logp - max_lm_logp) / 4.0f, -4.0f, 0.0f);
        } else {
            f[17] = 0.0f;
            f[18] = 0.0f;
            f[19] = 0.0f;
        }
    }
}

float CandidateRanker::forwardOne(
    const std::array<float, kInDim>& x,
    std::array<float, kH2Dim>* out_h2) const {
    std::array<float, kH1Dim> h1{};
    for (int i = 0; i < kH1Dim; ++i) {
        float acc = b1_[static_cast<size_t>(i)];
        const size_t row = static_cast<size_t>(i) * kInDim;
        for (int j = 0; j < kInDim; ++j) {
            acc = acc + w1_[row + static_cast<size_t>(j)] * x[static_cast<size_t>(j)];
        }
        h1[static_cast<size_t>(i)] = acc > 0.0f ? acc : 0.0f;
    }

    std::array<float, kH2Dim> h2{};
    for (int i = 0; i < kH2Dim; ++i) {
        float acc = b2_[static_cast<size_t>(i)];
        const size_t row = static_cast<size_t>(i) * kH1Dim;
        for (int j = 0; j < kH1Dim; ++j) {
            acc = acc + w2_[row + static_cast<size_t>(j)] * h1[static_cast<size_t>(j)];
        }
        h2[static_cast<size_t>(i)] = acc > 0.0f ? acc : 0.0f;
    }

    float logit = b3_;
    for (int i = 0; i < kH2Dim; ++i) {
        logit = logit + w3_[static_cast<size_t>(i)] * h2[static_cast<size_t>(i)];
    }

    // Residual noisy-channel skip connection (exact IEEE-754 dyadic constants)
    float out_logit = 0.0f;
    if (x[0] > 0.5f) {
        out_logit = (x[17] > 0.5f) ? (logit + 4.0f * x[19]) : logit;
    } else if (x[17] > 0.5f) {
        out_logit = (logit + 3.5f * x[6]) + 4.0f * x[19];
    } else if (x[2] > 0.5f) {
        out_logit = logit + 4.0f * x[6];
    } else {
        out_logit = 4.0f * x[6];
    }

    if (personal_enabled_) {
        float p_delta = personal_b_;
        for (int i = 0; i < kH2Dim; ++i) {
            p_delta = p_delta + personal_w_[static_cast<size_t>(i)] * h2[static_cast<size_t>(i)];
        }
        out_logit = out_logit + p_delta;
    }

    if (out_h2) *out_h2 = h2;
    return out_logit;
}

std::vector<RankedCandidate> CandidateRanker::rankCandidates(
    const RankerContextInfo& ctx,
    const std::vector<Candidate>& cands) const {
    std::vector<std::array<float, kInDim>> feats;
    extractFeatures(ctx, cands, feats);

    std::vector<RankedCandidate> out(cands.size());
    if (cands.empty()) return out;

    float max_logit = -1e30f;
    for (size_t i = 0; i < cands.size(); ++i) {
        out[i].cand_index = i;
        out[i].features = feats[i];
        out[i].logit = forwardOne(feats[i], &out[i].h2);
        if (out[i].logit > max_logit) max_logit = out[i].logit;
    }

    float sum_exp = 0.0f;
    for (auto& rc : out) {
        rc.prob = std::exp(rc.logit - max_logit);
        sum_exp += rc.prob;
    }
    const float inv_sum = sum_exp > 0.0f ? (1.0f / sum_exp) : 0.0f;
    for (auto& rc : out) {
        rc.prob *= inv_sum;
    }

    std::stable_sort(out.begin(), out.end(), [](const RankedCandidate& a, const RankedCandidate& b) {
        return a.logit > b.logit;
    });
    return out;
}

}  // namespace monolith
