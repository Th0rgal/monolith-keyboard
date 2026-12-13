#include "autocorrect_engine.h"
#include "llama.h"
#include <chrono>
#include <cmath>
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
            std::vector<llama_token> ids(line.size() + 8);
            int count = llama_tokenize(vocab, line.data()+1, line.size()-1, ids.data(), ids.size(), line[0]=='1', false);
            if (count < 0) return 3;
            for (int pos = 0; pos < count; ++pos) std::cout << ids[pos] << ' ';
            std::cout << '\n';
        }
        llama_model_free(model);
        return 0;
    }
    if (mode == "scores") {
        LlamaReranker ranker;
        if (!ranker.loadModel(path, 4, 128)) return 4;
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
    if (path != "lex" && (!engine.loadLanguageModel(path, 4) || !engine.isLanguageModelLoaded())) return 8;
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
