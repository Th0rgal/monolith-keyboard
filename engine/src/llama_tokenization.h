#pragma once

#include <string>
#include <vector>
#include "llama.h"

namespace monolith {

std::vector<llama_token> tokenizeText(const llama_vocab* vocab, const std::string& input, bool add_bos);

}
