#include "autocorrect_engine.h"
#include <iostream>
#include <sstream>

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    monolith::AutocorrectEngine engine;
    if (!engine.loadLexicon(argv[1])) return 2;
    engine.setSubtletyPreset(monolith::SubtletyPreset::BALANCED_IOS);
    const int display = std::stoi(argv[2]);
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream input(line);
        std::string group, context, raw;
        std::getline(input, group, '|');
        std::getline(input, context, '|');
        std::getline(input, raw, '|');
        auto decision = engine.decideOnCommit(display, raw, {}, context + " ");
        std::cout << decision.commit_text;
        for (auto &item : decision.suggestions) std::cout << '|' << item;
        std::cout << '\n';
    }
}
