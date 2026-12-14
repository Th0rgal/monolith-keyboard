#include "autocorrect_engine.h"
#include <iomanip>
#include <iostream>
#include <sstream>

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    monolith::AutocorrectEngine engine;
    if (!engine.loadLexicon(argv[1])) return 2;
    const bool loaded = *argv[2] != 0;
    if (loaded && !engine.loadLanguageModel(argv[2], 4)) return 3;
    auto config = engine.config();
    config.lm_budget_ms = 2000;
    engine.setConfig(config);
    std::string line, group, context, raw, target;
    int count = 0;
    while (std::getline(std::cin, line)) {
        std::istringstream input(line);
        if (!std::getline(input, group, '|') || !std::getline(input, context, '|') ||
            !std::getline(input, raw, '|') || !std::getline(input, target)) return 4;
        const auto result = engine.decideOnCommit(0, raw, {}, context + " ");
        if (result.score_outcome != monolith::ScoreOutcome::Skipped &&
            result.score_outcome != monolith::ScoreOutcome::Complete) return 5;
        std::cout << std::quoted(result.commit_text) << ' ' << std::quoted(result.raw_text) << ' '
                  << result.was_autocorrected << result.is_accent_only << result.is_shortcut << ' '
                  << static_cast<int>(result.score_outcome) << ' ' << std::hexfloat << result.confidence;
        for (const auto& suggestion : result.suggestions) std::cout << ' ' << std::quoted(suggestion);
        std::cout << '\n';
        ++count;
    }
    return count == 60 ? 0 : 6;
}
