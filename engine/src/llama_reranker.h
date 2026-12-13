#pragma once

#include <string>
#include <utility>
#include <vector>

namespace monolith {

class LlamaReranker {
public:
    LlamaReranker();
    ~LlamaReranker();

    LlamaReranker(const LlamaReranker&) = delete;
    LlamaReranker& operator=(const LlamaReranker&) = delete;

    // Load quantized GGUF model from disk (Q4_K_M or Q8_0). Returns true on success.
    bool loadModel(const std::string& gguf_path, int n_threads = 4, int n_ctx = 128);
    void unload();
    bool isLoaded() const;

    // Given preceding context (e.g. last ~24 words) and candidate words (without leading space),
    // returns log P_LM(candidate | context) for each candidate in the same order.
    // Returns empty vector if model is not loaded or budget exceeded.
    std::vector<float> scoreCandidates(
        const std::string& context_prefix,
        const std::vector<std::string>& candidates,
        int max_budget_ms = 25);

    // Predict top-k next words after context_prefix (for post-spacebar QuickType bar).
    std::vector<std::pair<std::string, float>> predictNextWords(
        const std::string& context_prefix,
        int top_k = 3);

private:
    void unloadLocked();
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace monolith
