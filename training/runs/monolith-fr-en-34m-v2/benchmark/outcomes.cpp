#include "autocorrect_engine.h"

#include <chrono>
#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>

using namespace monolith;
using Clock = std::chrono::steady_clock;

struct Probe {
    std::string context, raw, target;
};

struct Trial {
    CommitDecision decision;
    double ms;
};

static bool same(const CommitDecision& actual, const CommitDecision& expected) {
    return actual.commit_text == expected.commit_text && actual.raw_text == expected.raw_text &&
           actual.was_autocorrected == expected.was_autocorrected && actual.is_accent_only == expected.is_accent_only &&
           actual.is_shortcut == expected.is_shortcut && actual.suggestions == expected.suggestions &&
           std::abs(actual.confidence - expected.confidence) < 0.0001f;
}

int main(int argc, char** argv) {
    if (argc != 4) return 1;
    const int threads = std::stoi(argv[3]);
    std::vector<Probe> probes;
    std::string line, group;
    while (std::getline(std::cin, line)) {
        std::istringstream input(line);
        Probe probe;
        if (!std::getline(input, group, '|') || !std::getline(input, probe.context, '|') ||
            !std::getline(input, probe.raw, '|') || !std::getline(input, probe.target)) return 2;
        probe.context += ' ';
        probes.push_back(std::move(probe));
    }
    if (probes.size() != 360) return 3;
    auto replay = [&](int budget) {
        AutocorrectEngine engine;
        if (!engine.loadLexicon(argv[1]) || (budget >= 0 && !engine.loadLanguageModel(argv[2], threads))) {
            throw std::runtime_error("fixture load failed");
        }
        auto config = SubtletyConfig::forPreset(SubtletyPreset::BALANCED_IOS);
        config.lm_budget_ms = budget;
        engine.setConfig(config);
        std::vector<Trial> trials;
        for (const auto& probe : probes) {
            const auto start = Clock::now();
            auto decision = engine.decideOnCommit(0, probe.raw, {}, probe.context);
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            trials.push_back({std::move(decision), ms});
        }
        return trials;
    };
    const auto unloaded = replay(-1);
    const auto complete = replay(2000);
    for (int budget : {2000, 0, 1, 22}) {
        const auto trials = budget == 2000 ? complete : replay(budget);
        for (size_t index = 60; index < probes.size(); ++index) {
            const auto& probe = probes[index];
            const auto& actual = trials[index].decision;
            const auto& full = complete[index].decision;
            const auto& fallback = unloaded[index].decision;
            const char* outcome = "failed";
            switch (actual.score_outcome) {
                case ScoreOutcome::Skipped: outcome = "skipped"; break;
                case ScoreOutcome::Disabled: outcome = "disabled"; break;
                case ScoreOutcome::Deadline: outcome = "deadline"; break;
                case ScoreOutcome::Complete: outcome = "complete"; break;
                case ScoreOutcome::Failed: return 4;
            }
            const bool scored = actual.score_outcome == ScoreOutcome::Complete;
            const bool skipped = actual.score_outcome == ScoreOutcome::Skipped;
            if (skipped != (full.score_outcome == ScoreOutcome::Skipped) ||
                (!skipped && full.score_outcome != ScoreOutcome::Complete) ||
                (!skipped && (budget == 0) != (actual.score_outcome == ScoreOutcome::Disabled)) ||
                !same(actual, scored ? full : fallback)) return 5;
            std::cout << budget << ' ' << outcome << ' ' << trials[index].ms << ' '
                      << (probe.raw != probe.target) << ' ' << (actual.commit_text == probe.target) << ' '
                      << (full.commit_text == probe.target) << ' ' << (fallback.commit_text == probe.target) << '\n';
        }
    }
}
