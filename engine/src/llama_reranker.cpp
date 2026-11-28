#include "llama_reranker.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>

#ifdef MONOLITH_WITH_LLAMA
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include "llama.h"
#endif

namespace monolith {

struct LlamaReranker::Impl {
    std::mutex mu;
    bool loaded = false;
#ifdef MONOLITH_WITH_LLAMA
    llama_model* model = nullptr;
    llama_context* ctx = nullptr;
    const llama_vocab* vocab = nullptr;
    std::vector<llama_token> cached_prefix_tokens;
    int n_ctx = 128;
#endif
};

LlamaReranker::LlamaReranker() : impl_(new Impl()) {}

LlamaReranker::~LlamaReranker() {
    unload();
    delete impl_;
}

bool LlamaReranker::isLoaded() const {
    return impl_ && impl_->loaded;
}

void LlamaReranker::unload() {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->mu);
#ifdef MONOLITH_WITH_LLAMA
    if (impl_->ctx) {
        llama_free(impl_->ctx);
        impl_->ctx = nullptr;
    }
    if (impl_->model) {
        llama_model_free(impl_->model);
        impl_->model = nullptr;
    }
    impl_->vocab = nullptr;
    impl_->cached_prefix_tokens.clear();
#endif
    impl_->loaded = false;
}

bool LlamaReranker::loadModel(const std::string& gguf_path, int n_threads, int n_ctx) {
    unload();
#ifndef MONOLITH_WITH_LLAMA
    (void)gguf_path;
    (void)n_threads;
    (void)n_ctx;
    return false;
#else
    std::lock_guard<std::mutex> lock(impl_->mu);
    llama_log_set([](ggml_log_level, const char*, void*) {}, nullptr);
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;  // Fast ARM64 NEON/dotprod CPU for 33M param model (~3-8 ms)

    impl_->model = llama_model_load_from_file(gguf_path.c_str(), mparams);
    if (!impl_->model) return false;

    impl_->vocab = llama_model_get_vocab(impl_->model);
    impl_->n_ctx = std::clamp(n_ctx, 64, 256);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(impl_->n_ctx);
    cparams.n_batch = static_cast<uint32_t>(impl_->n_ctx);
    cparams.n_ubatch = static_cast<uint32_t>(impl_->n_ctx);
    cparams.n_threads = std::clamp(n_threads, 1, 6);
    cparams.n_threads_batch = std::clamp(n_threads, 1, 6);

    impl_->ctx = llama_init_from_model(impl_->model, cparams);
    if (!impl_->ctx) {
        llama_model_free(impl_->model);
        impl_->model = nullptr;
        return false;
    }
    impl_->loaded = true;
    return true;
#endif
}

#ifdef MONOLITH_WITH_LLAMA
namespace {

std::vector<llama_token> tokenizeText(const llama_vocab* vocab, const std::string& text, bool add_bos) {
    int32_t cap = static_cast<int32_t>(text.size()) + 8;
    std::vector<llama_token> toks(cap);
    int32_t n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                               toks.data(), cap, add_bos, /*special=*/false);
    if (n < 0) {
        toks.resize(static_cast<size_t>(-n));
        n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                           toks.data(), static_cast<int32_t>(toks.size()), add_bos, false);
    }
    if (n < 0) return {};
    toks.resize(static_cast<size_t>(n));
    return toks;
}

float logSoftmaxAt(const float* logits, int n_vocab, llama_token target) {
    if (!logits || target < 0 || target >= n_vocab) return -18.0f;
    float max_v = logits[0];
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > max_v) max_v = logits[i];
    }
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        sum_exp += std::exp(static_cast<double>(logits[i] - max_v));
    }
    double lse = static_cast<double>(max_v) + std::log(sum_exp);
    return static_cast<float>(static_cast<double>(logits[target]) - lse);
}

// Ensure prefix tokens are evaluated in KV cache seq 0 (reusing longest common prefix).
bool ensurePrefixEvaluated(llama_context* ctx,
                           std::vector<llama_token>& cached,
                           const std::vector<llama_token>& prefix) {
    size_t common = 0;
    while (common < cached.size() && common < prefix.size() && cached[common] == prefix[common]) {
        ++common;
    }
    // Always re-evaluate at least the final prefix token if prefix == cached so logits are fresh
    if (common == prefix.size() && !prefix.empty()) {
        common = prefix.size() - 1;
    }

    auto* mem = llama_get_memory(ctx);
    llama_memory_seq_rm(mem, 0, static_cast<llama_pos>(common), -1);

    size_t to_eval = prefix.size() - common;
    if (to_eval > 0) {
        llama_batch batch = llama_batch_init(static_cast<int32_t>(to_eval), 0, 1);
        for (size_t i = 0; i < to_eval; ++i) {
            batch.token[i] = prefix[common + i];
            batch.pos[i] = static_cast<llama_pos>(common + i);
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = (i + 1 == to_eval) ? 1 : 0;
        }
        batch.n_tokens = static_cast<int32_t>(to_eval);
        int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) {
            cached.clear();
            return false;
        }
    }
    cached = prefix;
    return true;
}

}  // namespace
#endif

std::vector<float> LlamaReranker::scoreCandidates(
    const std::string& context_prefix,
    const std::vector<std::string>& candidates,
    int max_budget_ms) {
#ifndef MONOLITH_WITH_LLAMA
    (void)context_prefix;
    (void)candidates;
    (void)max_budget_ms;
    return {};
#else
    if (!impl_ || !impl_->loaded || candidates.empty()) return {};
    std::lock_guard<std::mutex> lock(impl_->mu);
    auto t_start = std::chrono::steady_clock::now();

    // GPT-2 ByteLevel BPE attaches spaces to the START of words ("Ġword").
    // Strip trailing space from context_prefix and prepend a single space to each candidate
    // so every candidate hits the exact in-distribution "Ġword" BPE token!
    std::string trimmed_ctx = context_prefix;
    const bool had_trailing_space = !trimmed_ctx.empty() && trimmed_ctx.back() == ' ';
    while (!trimmed_ctx.empty() && trimmed_ctx.back() == ' ') {
        trimmed_ctx.pop_back();
    }

    // Trim context to last ~48 tokens so KV eval stays <3 ms
    std::vector<llama_token> prefix = tokenizeText(impl_->vocab, trimmed_ctx, /*add_bos=*/true);
    const size_t max_prefix = static_cast<size_t>(std::max(16, impl_->n_ctx - 24));
    if (prefix.size() > max_prefix) {
        llama_token bos = llama_vocab_bos(impl_->vocab);
        std::vector<llama_token> trimmed;
        trimmed.reserve(max_prefix);
        if (bos >= 0) trimmed.push_back(bos);
        trimmed.insert(trimmed.end(), prefix.end() - (max_prefix - trimmed.size()), prefix.end());
        prefix = std::move(trimmed);
    }
    if (prefix.empty()) {
        llama_token bos = llama_vocab_bos(impl_->vocab);
        if (bos >= 0) prefix.push_back(bos);
        else return {};
    }

    if (!ensurePrefixEvaluated(impl_->ctx, impl_->cached_prefix_tokens, prefix)) {
        return {};
    }

    const int n_vocab = llama_vocab_n_tokens(impl_->vocab);
    const float* base_logits = llama_get_logits_ith(impl_->ctx, -1);
    if (!base_logits) return {};

    // Copy base log-softmax once so multi-token candidates don't overwrite base_logits
    std::vector<float> base_lprobs(static_cast<size_t>(n_vocab));
    {
        float max_v = base_logits[0];
        for (int i = 1; i < n_vocab; ++i) max_v = std::max(max_v, base_logits[i]);
        double sum_exp = 0.0;
        for (int i = 0; i < n_vocab; ++i) sum_exp += std::exp(static_cast<double>(base_logits[i] - max_v));
        double lse = static_cast<double>(max_v) + std::log(sum_exp);
        for (int i = 0; i < n_vocab; ++i) {
            base_lprobs[i] = static_cast<float>(static_cast<double>(base_logits[i]) - lse);
        }
    }

    const bool prepend_space = !trimmed_ctx.empty() && (had_trailing_space || trimmed_ctx.back() != '\'');
    std::vector<float> scores(candidates.size(), -18.0f);
    auto* mem = llama_get_memory(impl_->ctx);
    const llama_pos base_pos = static_cast<llama_pos>(prefix.size());

    for (size_t ci = 0; ci < candidates.size(); ++ci) {
        std::string piece = prepend_space ? (" " + candidates[ci]) : candidates[ci];
        auto ctoks = tokenizeText(impl_->vocab, piece, /*add_bos=*/false);
        if (ctoks.empty()) continue;

        float lp = (ctoks[0] >= 0 && ctoks[0] < n_vocab) ? base_lprobs[ctoks[0]] : -18.0f;

        if (ctoks.size() > 1) {
            auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  std::chrono::steady_clock::now() - t_start)
                                  .count();
            if (elapsed_ms < max_budget_ms) {
                // Score remaining subword tokens on top of cached prefix, then pop them from KV cache
                size_t steps = std::min<size_t>(ctoks.size() - 1, 6);
                llama_batch batch = llama_batch_init(static_cast<int32_t>(steps), 0, 1);
                for (size_t j = 0; j < steps; ++j) {
                    batch.token[j] = ctoks[j];
                    batch.pos[j] = base_pos + static_cast<llama_pos>(j);
                    batch.n_seq_id[j] = 1;
                    batch.seq_id[j][0] = 0;
                    batch.logits[j] = 1;
                }
                batch.n_tokens = static_cast<int32_t>(steps);
                if (llama_decode(impl_->ctx, batch) == 0) {
                    for (size_t j = 0; j < steps; ++j) {
                        const float* l = llama_get_logits_ith(impl_->ctx, static_cast<int32_t>(j));
                        lp += logSoftmaxAt(l, n_vocab, ctoks[j + 1]);
                    }
                }
                llama_batch_free(batch);
                llama_memory_seq_rm(mem, 0, base_pos, -1);
            } else {
                // Out of latency budget: light penalty per unscored subword
                lp -= 1.8f * static_cast<float>(ctoks.size() - 1);
            }
        }
        scores[ci] = lp;
    }

    return scores;
#endif
}

std::vector<std::pair<std::string, float>> LlamaReranker::predictNextWords(
    const std::string& context_prefix,
    int top_k) {
#ifndef MONOLITH_WITH_LLAMA
    (void)context_prefix;
    (void)top_k;
    return {};
#else
    if (!impl_ || !impl_->loaded) return {};
    std::lock_guard<std::mutex> lock(impl_->mu);

    std::string ctx_str = context_prefix;
    while (!ctx_str.empty() && ctx_str.back() == ' ') {
        ctx_str.pop_back();
    }
    auto prefix = tokenizeText(impl_->vocab, ctx_str, /*add_bos=*/true);
    if (prefix.empty()) return {};
    const size_t max_prefix = static_cast<size_t>(std::max(16, impl_->n_ctx - 8));
    if (prefix.size() > max_prefix) {
        prefix.erase(prefix.begin(), prefix.end() - max_prefix);
    }

    if (!ensurePrefixEvaluated(impl_->ctx, impl_->cached_prefix_tokens, prefix)) {
        return {};
    }

    const int n_vocab = llama_vocab_n_tokens(impl_->vocab);
    const float* logits = llama_get_logits_ith(impl_->ctx, -1);
    if (!logits) return {};

    // Pick top 24 raw tokens, decode to text, keep clean whole words
    std::vector<std::pair<llama_token, float>> top;
    top.reserve(static_cast<size_t>(n_vocab));
    for (int i = 0; i < n_vocab; ++i) {
        top.emplace_back(static_cast<llama_token>(i), logits[i]);
    }
    int scan = std::min(32, n_vocab);
    std::partial_sort(top.begin(), top.begin() + scan, top.end(),
                      [](const auto& a, const auto& b) { return a.second > b.second; });

    std::vector<std::pair<std::string, float>> out;
    char buf[128];
    for (int i = 0; i < scan && static_cast<int>(out.size()) < top_k; ++i) {
        int n = llama_token_to_piece(impl_->vocab, top[i].first, buf, sizeof(buf) - 1, 0, false);
        if (n <= 0) continue;
        buf[n] = '\0';
        std::string w(buf, static_cast<size_t>(n));
        // Trim leading/trailing spaces
        while (!w.empty() && w.front() == ' ') w.erase(w.begin());
        while (!w.empty() && (w.back() == ' ' || w.back() == '\n' || w.back() == '\r')) w.pop_back();
        if (w.size() < 2) continue;
        bool has_alpha = false;
        bool bad = false;
        for (unsigned char ch : w) {
            if (ch == '\n' || ch == '\t' || ch == '<' || ch == '>') { bad = true; break; }
            if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || ch >= 0xC0) has_alpha = true;
        }
        if (bad || !has_alpha) continue;
        out.emplace_back(std::move(w), top[i].second);
    }
    return out;
#endif
}

}  // namespace monolith
#ifdef MONOLITH_WITH_LLAMA
#pragma GCC diagnostic pop
#endif
