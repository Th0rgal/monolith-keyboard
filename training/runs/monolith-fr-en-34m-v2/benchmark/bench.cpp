#include "autocorrect_engine.h"
#include "llama_tokenization.h"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>

using namespace monolith;
using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

int main(int argc, char **argv) {
    if (argc != 4) return 1;
    const char* configured = std::getenv("MONOLITH_BENCH_THREADS");
    const int threads = configured ? std::stoi(configured) : 4;
    if (threads < 1 || threads > 6) return 9;
    std::string mode = argv[1], path = argv[2], line;
    if (mode == "tokens") {
        llama_backend_init();
        auto params = llama_model_default_params();
        params.n_gpu_layers = 0;
        params.vocab_only = true;
        auto model = llama_model_load_from_file(path.c_str(), params);
        if (!model) return 2;
        auto vocab = llama_model_get_vocab(model);
        while (std::getline(std::cin, line)) {
            if (line.empty()) return 3;
            const auto ids = tokenizeText(vocab, line.substr(1), line[0] == '1');
            for (const auto token : ids) std::cout << token << ' ';
            std::cout << '\n';
        }
        llama_model_free(model);
        return 0;
    }
    if (mode == "scores") {
        LlamaReranker ranker;
        if (!ranker.loadModel(path, threads, 128)) return 4;
        while (std::getline(std::cin, line)) {
            std::istringstream input(line);
            std::string context, word;
            std::getline(input, context, '|');
            std::vector<std::string> words;
            while (std::getline(input, word, '|')) words.push_back(word);
            auto scores = ranker.scoreCandidates(context, words, 10000);
            if (scores.size() != words.size()) return 5;
            for (float score : scores) {
                if (!std::isfinite(score)) return 6;
                std::cout << score << ' ';
            }
            std::cout << '\n';
        }
        return 0;
    }
    AutocorrectEngine engine;
    if (!engine.loadLexicon(argv[3])) return 7;
    engine.setSubtletyPreset(SubtletyPreset::BALANCED_IOS);
    if (path != "lex" && (!engine.loadLanguageModel(path, threads) || !engine.isLanguageModelLoaded())) return 8;
    while (std::getline(std::cin, line)) {
        std::istringstream input(line);
        std::string group, context, raw, target;
        std::getline(input, group, '|');
        std::getline(input, context, '|');
        std::getline(input, raw, '|');
        std::getline(input, target);
        context += ' ';
        bool valid = engine.isValidWord(raw);
        auto start = Clock::now();
        if (mode == "commit") {
            auto decision = engine.decideOnCommit(0, raw, {}, context);
            double time = elapsed(start);
            std::cout << time << '|' << valid << '|' << decision.commit_text;
            for (auto &item : decision.suggestions) std::cout << '|' << item;
        } else {
            auto predictions = engine.predictNextWords(context, 3);
            double time = elapsed(start);
            std::cout << time << '|' << valid;
            for (auto &item : predictions) std::cout << '|' << item;
        }
        std::cout << '\n';
    }
}
