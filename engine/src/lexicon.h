#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "spatial_model.h"

namespace monolith {

constexpr uint8_t kLangFr = 1 << 0;
constexpr uint8_t kLangEn = 1 << 1;
constexpr uint8_t kLangPersonal = 1 << 2;
constexpr uint8_t kLangTech = 1 << 3;
constexpr uint8_t kFlagAccentOrApos = 1 << 4;

struct LexiconEntry {
    std::string folded;
    std::string word;
    uint8_t flags = 0;
    float log_freq = -12.0f;
};

struct Candidate {
    std::string word;
    std::string folded;
    uint8_t flags = 0;
    float spatial_logp = 0.0f;
    float unigram_logp = 0.0f;
    float lm_logp = 0.0f;
    float total_score = 0.0f;
    int edit_distance = 0;
    bool is_exact_folded = false;
    bool is_exact_raw = false;
};

class Lexicon {
public:
    // Load binary monolith_lexicon.bin from file or memory buffer
    bool loadBinaryFile(const std::string& path);
    bool loadBinaryBuffer(const uint8_t* data, size_t size);

    // Load optional personal words (TSV or newline-separated, e.g. imported from iPhone or learned locally)
    size_t loadPersonalWords(const std::string& path);
    void addPersonalWord(const std::string& word, float log_freq = -4.2f);

    // ASCII fold UTF-8 string (lowercase, strip French accents & apostrophes/hyphens)
    static std::string foldAscii(const std::string& utf8_word);
    static std::string toLowerUtf8(const std::string& utf8_word);

    // Exact lookup on raw UTF-8 (case-insensitive)
    bool isExactWord(const std::string& utf8_word, uint8_t* out_flags = nullptr, float* out_log_freq = nullptr) const;

    // Exact lookup on folded ASCII (returns all accent/apostrophe variants, sorted by frequency)
    std::vector<const LexiconEntry*> lookupFolded(const std::string& folded) const;

    // Spatial + edit-distance candidate generation (<2 ms on mobile CPU)
    std::vector<Candidate> generateCandidates(
        const std::string& raw_typed,
        const std::vector<TouchPoint>& touches,
        const SpatialModel& spatial,
        float fr_affinity,
        int max_candidates = 16) const;

    // Prefix completions for the suggestion bar while typing
    std::vector<Candidate> prefixCompletions(
        const std::string& raw_prefix,
        float fr_affinity,
        int max_results = 3) const;

    size_t size() const { return entries_.size(); }

private:
    std::vector<LexiconEntry> entries_;
    // Map folded_ascii -> [start_idx, end_idx) into entries_ (entries_ sorted by folded)
    std::unordered_map<std::string, std::pair<uint32_t, uint32_t>> folded_index_;
    // Exact lowercased UTF-8 word -> index in entries_
    std::unordered_map<std::string, uint32_t> exact_index_;
    // Length buckets for fast bounded spatial scan
    std::vector<std::vector<uint32_t>> by_folded_len_;

    void rebuildIndices();
};

}  // namespace monolith
