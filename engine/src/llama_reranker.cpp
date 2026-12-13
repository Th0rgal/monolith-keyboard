#include "llama_reranker.h"
#include "normalization.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <mutex>

#ifdef MONOLITH_WITH_LLAMA
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include "llama_tokenization.h"
#endif

namespace monolith {

constexpr size_t kMaxCandidates = 12;

struct LlamaReranker::Impl {
    std::mutex mu;
    std::atomic<int> profile{0};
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
    return tokenizerProfile() != 0;
}

int LlamaReranker::tokenizerProfile() const {
    return impl_->profile.load();
}

void LlamaReranker::unload() {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->mu);
    unloadLocked();
}

void LlamaReranker::unloadLocked() {
    impl_->profile = 0;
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
}

bool LlamaReranker::loadModel(const std::string& gguf_path, int n_threads, int n_ctx) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    unloadLocked();
#ifndef MONOLITH_WITH_LLAMA
    (void)gguf_path;
    (void)n_threads;
    (void)n_ctx;
    return false;
#else
    static std::once_flag initialized;
    std::call_once(initialized, [] {
        llama_log_set([](ggml_log_level, const char*, void*) {}, nullptr);
        llama_backend_init();
    });

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;  // Fast ARM64 NEON/dotprod CPU for 33M param model (~3-8 ms)

    impl_->model = llama_model_load_from_file(gguf_path.c_str(), mparams);
    if (!impl_->model) return false;

    impl_->vocab = llama_model_get_vocab(impl_->model);
    char architecture[32] = {};
    if (llama_model_meta_val_str(impl_->model, "general.architecture", architecture, sizeof(architecture)) != 5 ||
        std::string(architecture) != "llama" || llama_model_n_layer(impl_->model) != 8 ||
        llama_model_n_embd(impl_->model) != 512 || !impl_->vocab || llama_vocab_n_tokens(impl_->vocab) != 16384 ||
        llama_vocab_bos(impl_->vocab) != 1 || llama_vocab_eos(impl_->vocab) != 2 ||
        llama_vocab_get_add_eos(impl_->vocab)) {
        unloadLocked();
        return false;
    }
    const auto probe = tokenizeText(impl_->vocab, "je suis ici keyboard café", true);
    const bool version_one = probe == std::vector<llama_token>{1, 1422, 1487, 2258, 15233, 10583};
    const bool version_two = probe == std::vector<llama_token>{1, 1411, 1443, 2255, 15418, 10535};
    if ((!version_one && !version_two) ||
        tokenizeText(impl_->vocab, "<s>", false) != std::vector<llama_token>{31, 86, 33}) {
        unloadLocked();
        return false;
    }
    impl_->n_ctx = std::clamp(n_ctx, 64, 256);

    llama_context_params cparams = llama_context_default_params();
    cparams.kv_unified = true;
    cparams.n_seq_max = kMaxCandidates + 1;
    cparams.n_ctx = static_cast<uint32_t>(impl_->n_ctx * 2);
    cparams.n_batch = static_cast<uint32_t>(impl_->n_ctx);
    cparams.n_ubatch = static_cast<uint32_t>(impl_->n_ctx);
    cparams.n_threads = std::clamp(n_threads, 1, 6);
    cparams.n_threads_batch = std::clamp(n_threads, 1, 6);

    impl_->ctx = llama_init_from_model(impl_->model, cparams);
    if (!impl_->ctx) {
        unloadLocked();
        return false;
    }
    impl_->profile = version_one ? 1 : 2;
    return true;
#endif
}

#ifdef MONOLITH_WITH_LLAMA
std::vector<llama_token> tokenizeText(const llama_vocab* vocab, const std::string& input, bool add_bos) {
    const auto text = normalizeNfc(input);
    int32_t cap = static_cast<int32_t>(text.size()) + 8;
    std::vector<llama_token> toks(cap);
    int32_t n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                               toks.data(), cap, false, false);
    if (n < 0) {
        toks.resize(static_cast<size_t>(-n));
        n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                           toks.data(), static_cast<int32_t>(toks.size()), false, false);
    }
    if (n < 0) return {};
    toks.resize(static_cast<size_t>(n));
    if (add_bos) toks.insert(toks.begin(), llama_vocab_bos(vocab));
    return toks;
}

namespace {

double logNormalizer(const float* logits, int n_vocab) {
    float max_v = logits[0];
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > max_v) max_v = logits[i];
    }
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        sum_exp += std::exp(static_cast<double>(logits[i] - max_v));
    }
    return static_cast<double>(max_v) + std::log(sum_exp);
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
    if (!llama_memory_seq_rm(mem, 0, static_cast<llama_pos>(common), -1)) {
        llama_memory_clear(mem, true);
        cached.clear();
        return false;
    }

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
            llama_memory_clear(mem, true);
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
    int max_budget_ms,
    ScoreOutcome* outcome) {
    if (outcome) *outcome = ScoreOutcome::Failed;
    if (max_budget_ms <= 0) {
        if (outcome) *outcome = ScoreOutcome::Disabled;
        return {};
    }
#ifndef MONOLITH_WITH_LLAMA
    (void)context_prefix;
    (void)candidates;
    return {};
#else
    if (candidates.empty() || candidates.size() > kMaxCandidates) return {};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(max_budget_ms);
    const auto expired = [&] {
        if (std::chrono::steady_clock::now() < deadline) return false;
        if (outcome) *outcome = ScoreOutcome::Deadline;
        return true;
    };
    std::unique_lock<std::mutex> lock(impl_->mu, std::try_to_lock);
    if (!lock || !isLoaded()) return {};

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
    const double base_normalizer = logNormalizer(base_logits, n_vocab);

    std::vector<std::vector<llama_token>> branches;
    std::vector<float> scores;
    branches.reserve(candidates.size());
    scores.reserve(candidates.size());
    const bool prepend_space = !trimmed_ctx.empty() && (had_trailing_space || trimmed_ctx.back() != '\'');
    int32_t tail_count = 0;
    for (const auto& candidate : candidates) {
        if (candidate.empty()) return {};
        auto tokens = tokenizeText(impl_->vocab, prepend_space ? " " + candidate : candidate, false);
        if (tokens.empty() || tokens.size() - 1 + prefix.size() > static_cast<size_t>(impl_->n_ctx)) return {};
        tail_count += static_cast<int32_t>(tokens.size() - 1);
        if (tokens.front() < 0 || tokens.front() >= n_vocab) return {};
        scores.push_back(static_cast<float>(base_logits[tokens.front()] - base_normalizer));
        branches.push_back(std::move(tokens));
    }
    if (tail_count > impl_->n_ctx || expired()) return {};
    if (tail_count > 0) {
        auto* memory = llama_get_memory(impl_->ctx);
        llama_batch batch = llama_batch_init(tail_count, 0, 1);
        batch.n_tokens = 0;
        for (size_t branch = 0; branch < branches.size(); ++branch) {
            const auto& tokens = branches[branch];
            if (tokens.size() == 1) continue;
            const auto sequence = static_cast<llama_seq_id>(branch + 1);
            llama_memory_seq_cp(memory, 0, sequence, 0, -1);
            for (size_t index = 0; index + 1 < tokens.size(); ++index) {
                const int32_t slot = batch.n_tokens++;
                batch.token[slot] = tokens[index];
                batch.pos[slot] = static_cast<llama_pos>(prefix.size() + index);
                batch.n_seq_id[slot] = 1;
                batch.seq_id[slot][0] = sequence;
                batch.logits[slot] = 1;
            }
        }
        const int status = llama_decode(impl_->ctx, batch);
        llama_batch_free(batch);
        llama_memory_seq_keep(memory, 0);
        if (status != 0) {
            llama_memory_clear(memory, true);
            impl_->cached_prefix_tokens.clear();
            return {};
        }
        int32_t slot = 0;
        for (size_t branch = 0; branch < branches.size(); ++branch) {
            for (size_t index = 1; index < branches[branch].size(); ++index) {
                const auto* logits = llama_get_logits_ith(impl_->ctx, slot++);
                const auto target = branches[branch][index];
                if (!logits || target < 0 || target >= n_vocab) return {};
                scores[branch] += static_cast<float>(logits[target] - logNormalizer(logits, n_vocab));
            }
        }
    }
    if (expired() || !std::all_of(scores.begin(), scores.end(), [](float score) { return std::isfinite(score); })) return {};
    if (outcome) *outcome = ScoreOutcome::Complete;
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
    std::unique_lock<std::mutex> lock(impl_->mu, std::try_to_lock);
    if (!lock || !isLoaded() || top_k <= 0) return {};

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
