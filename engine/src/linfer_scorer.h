#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "lexicon.h"
#include "linfer_tokenizer.h"

namespace monolith {

enum class ScoreOutcome {
    Skipped,
    Disabled,
    Deadline,
    Cancelled,
    Stale,
    Failed,
    Complete
};

struct LayerTrace {
    float embed_l2 = 0.0f;
    std::vector<float> embed_head16;
    std::vector<float> layer_l2;
    std::vector<std::vector<float>> layer_head16;
    float final_norm_l2 = 0.0f;
    std::vector<float> final_norm_head16;
    std::vector<std::pair<int32_t, float>> top16_logits;
};

// In-process lean-infer v2 (.linfer) dense Llama CPU scorer & next-word predictor.
// Implements the C1 contract: open, reset, scoreCandidates, nextLogits, cancel, close.
// Validates .linfer v2 magic, bank/tensor layout, and IEEE 802.3 CRC-32 checksums on
// header, directory, and every tensor payload (`F32` tag=6 and `HQ8` super-tiles tag=3).
class LinferScorer {
public:
    LinferScorer();
    ~LinferScorer();

    LinferScorer(const LinferScorer&) = delete;
    LinferScorer& operator=(const LinferScorer&) = delete;

    // 1. Lifecycle & status
    bool open(const std::string& linfer_path,
              const std::string& tokenizer_path = "",
              int n_threads = 1,
              int max_ctx = 128);
    void reset();
    void cancel(uint64_t generation = 0);
    void close();

    // Compatibility aliases for AutocorrectEngine / existing test harnesses
    bool loadModel(const std::string& linfer_path, int n_threads = 1, int max_ctx = 128) {
        return open(linfer_path, "", n_threads, max_ctx);
    }
    void unload() { close(); }

    bool isLoaded() const;
    int tokenizerProfile() const;
    int numLayers() const;
    std::string quantFormatName() const;
    std::string packSha256() const;
    std::string tokenizerSha256() const;
    std::string statusSummary() const;
    std::string lastError() const;
    uint64_t nextGeneration();

    const LinferTokenizer* tokenizer() const;

    // 2. Atomic batched candidate scoring (shared prefix + boundary retokenization)
    std::vector<float> scoreCandidates(
        const std::string& context_prefix,
        const std::vector<std::string>& candidates,
        int max_budget_ms = 22,
        ScoreOutcome* outcome = nullptr,
        uint64_t generation = 0);

    // Explicit token-ID batch entry point for direct JNI / contract tests:
    // scores each branch suffix conditioned on shared `context_ids`.
    std::vector<float> scoreCandidateBranches(
        const std::vector<int32_t>& context_ids,
        const std::vector<std::vector<int32_t>>& branch_suffixes,
        int max_budget_ms = 22,
        ScoreOutcome* outcome = nullptr,
        uint64_t generation = 0);

    // 3. Next-token logits & whole-word next-word prediction
    std::vector<float> nextLogits(
        const std::vector<int32_t>& context_ids,
        int max_budget_ms = 22,
        ScoreOutcome* outcome = nullptr,
        uint64_t generation = 0);

    std::vector<std::pair<std::string, float>> predictNextWords(
        const std::string& context_prefix,
        int top_k = 3,
        const Lexicon* lexicon = nullptr,
        int max_budget_ms = 200,
        uint64_t generation = 0);

    // 4. Layer-by-layer parity trace against PyTorch/Transformers reference
    bool traceForward(const std::vector<int32_t>& token_ids, LayerTrace& out_trace);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace monolith
