#pragma once

#include <string>
#include <vector>
#include <unicode/unorm2.h>
#include <unicode/ustring.h>

namespace monolith {

inline std::string normalizeNfc(const std::string& input) {
    if (input.empty() || input.size() > INT32_MAX) return input;
    bool ascii = true;
    for (unsigned char byte : input) {
        if (byte >= 128) { ascii = false; break; }
    }
    if (ascii) return input;
    UErrorCode status = U_ZERO_ERROR;
    std::vector<UChar> source(input.size());
    int32_t length = 0;
    u_strFromUTF8(source.data(), source.size(), &length, input.data(), input.size(), &status);
    if (U_FAILURE(status)) return input;
    const auto* normalizer = unorm2_getNFCInstance(&status);
    if (U_FAILURE(status)) return input;
    std::vector<UChar> normalized(length);
    int32_t count = unorm2_normalize(normalizer, source.data(), length, normalized.data(), length, &status);
    if (status == U_BUFFER_OVERFLOW_ERROR) {
        status = U_ZERO_ERROR;
        normalized.resize(count);
        count = unorm2_normalize(normalizer, source.data(), length, normalized.data(), count, &status);
    }
    if (U_FAILURE(status) || count > INT32_MAX / 3) return input;
    std::string output(count * 3, '\0');
    int32_t bytes = 0;
    u_strToUTF8(output.data(), output.size(), &bytes, normalized.data(), count, &status);
    if (U_FAILURE(status)) return input;
    output.resize(bytes);
    return output;
}

}
