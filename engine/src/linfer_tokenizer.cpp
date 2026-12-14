#include "linfer_tokenizer.h"

#include "normalization.h"
#include "sha256.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <unicode/uchar.h>
#include <unicode/utf8.h>

namespace monolith {

namespace {

struct JsonCursor {
    const char* data = nullptr;
    size_t size = 0;
    size_t pos = 0;

    void skipWs() {
        while (pos < size) {
            char c = data[pos];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++pos;
            else break;
        }
    }

    bool consume(char expected) {
        skipWs();
        if (pos < size && data[pos] == expected) {
            ++pos;
            return true;
        }
        return false;
    }

    static int hexVal(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }

    bool parseHex4(uint32_t& out) {
        if (pos + 4 > size) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            int d = hexVal(data[pos + i]);
            if (d < 0) return false;
            v = (v << 4) | static_cast<uint32_t>(d);
        }
        pos += 4;
        out = v;
        return true;
    }

    static void appendUtf8(std::string& out, UChar32 cp) {
        char buf[U8_MAX_LENGTH];
        int32_t off = 0;
        UBool err = false;
        U8_APPEND(buf, off, U8_MAX_LENGTH, cp, err);
        if (!err) out.append(buf, static_cast<size_t>(off));
    }

    bool parseString(std::string& out) {
        skipWs();
        if (pos >= size || data[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < size) {
            unsigned char c = static_cast<unsigned char>(data[pos++]);
            if (c == '"') return true;
            if (c < 0x20) return false;
            if (c != '\\') {
                out.push_back(static_cast<char>(c));
                continue;
            }
            if (pos >= size) return false;
            char esc = data[pos++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t u1 = 0;
                    if (!parseHex4(u1)) return false;
                    UChar32 cp = static_cast<UChar32>(u1);
                    if (u1 >= 0xD800 && u1 <= 0xDBFF) {
                        if (pos + 2 > size || data[pos] != '\\' || data[pos + 1] != 'u') return false;
                        pos += 2;
                        uint32_t u2 = 0;
                        if (!parseHex4(u2) || u2 < 0xDC00 || u2 > 0xDFFF) return false;
                        cp = 0x10000 + static_cast<UChar32>(((u1 - 0xD800) << 10) | (u2 - 0xDC00));
                    } else if (u1 >= 0xDC00 && u1 <= 0xDFFF) {
                        return false;
                    }
                    appendUtf8(out, cp);
                    break;
                }
                default: return false;
            }
        }
        return false;
    }

    bool parseInt64(int64_t& out) {
        skipWs();
        if (pos >= size) return false;
        bool neg = false;
        if (data[pos] == '-') { neg = true; ++pos; }
        if (pos >= size || data[pos] < '0' || data[pos] > '9') return false;
        uint64_t acc = 0;
        while (pos < size && data[pos] >= '0' && data[pos] <= '9') {
            acc = acc * 10 + static_cast<uint64_t>(data[pos] - '0');
            if (acc > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
            ++pos;
        }
        out = neg ? -static_cast<int64_t>(acc) : static_cast<int64_t>(acc);
        return true;
    }

    bool parseBool(bool& out) {
        skipWs();
        if (pos + 4 <= size && std::strncmp(data + pos, "true", 4) == 0) {
            pos += 4;
            out = true;
            return true;
        }
        if (pos + 5 <= size && std::strncmp(data + pos, "false", 5) == 0) {
            pos += 5;
            out = false;
            return true;
        }
        return false;
    }

    bool skipValue(int depth = 0) {
        if (depth > 32) return false;
        skipWs();
        if (pos >= size) return false;
        char c = data[pos];
        if (c == '"') {
            std::string tmp;
            return parseString(tmp);
        }
        if (c == '{') {
            ++pos;
            if (consume('}')) return true;
            while (true) {
                std::string k;
                if (!parseString(k) || !consume(':') || !skipValue(depth + 1)) return false;
                if (consume(',')) continue;
                return consume('}');
            }
        }
        if (c == '[') {
            ++pos;
            if (consume(']')) return true;
            while (true) {
                if (!skipValue(depth + 1)) return false;
                if (consume(',')) continue;
                return consume(']');
            }
        }
        if (c == 't' || c == 'f') {
            bool b = false;
            return parseBool(b);
        }
        if (c == 'n') {
            if (pos + 4 <= size && std::strncmp(data + pos, "null", 4) == 0) {
                pos += 4;
                return true;
            }
            return false;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            ++pos;
            while (pos < size) {
                char d = data[pos];
                if ((d >= '0' && d <= '9') || d == '.' || d == 'e' || d == 'E' || d == '+' || d == '-') ++pos;
                else break;
            }
            return true;
        }
        return false;
    }
};

struct ByteLevelTables {
    std::array<std::string, 256> byte_to_utf8;
    std::unordered_map<UChar32, uint8_t> cp_to_byte;

    ByteLevelTables() {
        auto inStandard = [](int b) {
            return (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        };
        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            UChar32 cp = inStandard(b) ? static_cast<UChar32>(b) : static_cast<UChar32>(256 + extra++);
            char buf[U8_MAX_LENGTH];
            int32_t off = 0;
            UBool err = false;
            U8_APPEND(buf, off, U8_MAX_LENGTH, cp, err);
            (void)err;
            byte_to_utf8[static_cast<size_t>(b)].assign(buf, static_cast<size_t>(off));
            cp_to_byte[cp] = static_cast<uint8_t>(b);
        }
    }
};

const ByteLevelTables& byteLevelTables() {
    static const ByteLevelTables tables;
    return tables;
}

inline bool isUnicodeLetter(UChar32 cp) {
    return (U_GET_GC_MASK(cp) & U_GC_L_MASK) != 0;
}

inline bool isUnicodeNumber(UChar32 cp) {
    return (U_GET_GC_MASK(cp) & U_GC_N_MASK) != 0;
}

inline bool isUnicodeWhitespace(UChar32 cp) {
    return u_isUWhiteSpace(cp) != 0;
}

struct CodePointSpan {
    UChar32 cp;
    int32_t byte_start;
    int32_t byte_end;
};

// Exact scanner for GPT-2 ByteLevel regex:
// 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
std::vector<std::string> splitGpt2ByteLevel(const std::string& nfc_utf8) {
    std::vector<std::string> pieces;
    if (nfc_utf8.empty()) return pieces;
    const int32_t len = static_cast<int32_t>(nfc_utf8.size());
    std::vector<CodePointSpan> cps;
    cps.reserve(nfc_utf8.size());
    for (int32_t off = 0; off < len;) {
        int32_t start = off;
        UChar32 cp = 0;
        U8_NEXT(nfc_utf8.data(), off, len, cp);
        if (cp < 0) return {};
        cps.push_back({cp, start, off});
    }

    const size_t n = cps.size();
    size_t i = 0;
    while (i < n) {
        if (cps[i].cp == '\'' && i + 1 < n) {
            UChar32 c1 = cps[i + 1].cp;
            if (i + 2 < n) {
                UChar32 c2 = cps[i + 2].cp;
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    pieces.push_back(nfc_utf8.substr(cps[i].byte_start, cps[i + 2].byte_end - cps[i].byte_start));
                    i += 3;
                    continue;
                }
            }
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                pieces.push_back(nfc_utf8.substr(cps[i].byte_start, cps[i + 1].byte_end - cps[i].byte_start));
                i += 2;
                continue;
            }
        }

        size_t j = (cps[i].cp == ' ' && i + 1 < n && !isUnicodeWhitespace(cps[i + 1].cp)) ? (i + 1) : i;
        if (j < n && isUnicodeLetter(cps[j].cp)) {
            size_t k = j + 1;
            while (k < n && isUnicodeLetter(cps[k].cp)) ++k;
            pieces.push_back(nfc_utf8.substr(cps[i].byte_start, cps[k - 1].byte_end - cps[i].byte_start));
            i = k;
            continue;
        }
        if (j < n && isUnicodeNumber(cps[j].cp)) {
            size_t k = j + 1;
            while (k < n && isUnicodeNumber(cps[k].cp)) ++k;
            pieces.push_back(nfc_utf8.substr(cps[i].byte_start, cps[k - 1].byte_end - cps[i].byte_start));
            i = k;
            continue;
        }
        if (j < n && !isUnicodeWhitespace(cps[j].cp)) {
            size_t k = j + 1;
            while (k < n && !isUnicodeWhitespace(cps[k].cp) && !isUnicodeLetter(cps[k].cp) && !isUnicodeNumber(cps[k].cp)) {
                ++k;
            }
            pieces.push_back(nfc_utf8.substr(cps[i].byte_start, cps[k - 1].byte_end - cps[i].byte_start));
            i = k;
            continue;
        }

        size_t k = i + 1;
        while (k < n && isUnicodeWhitespace(cps[k].cp)) ++k;
        if (k < n && (k - i) > 1) {
            pieces.push_back(nfc_utf8.substr(cps[i].byte_start, cps[k - 2].byte_end - cps[i].byte_start));
            i = k - 1;
            continue;
        }
        pieces.push_back(nfc_utf8.substr(cps[i].byte_start, cps[k - 1].byte_end - cps[i].byte_start));
        i = k;
    }
    return pieces;
}

inline uint64_t packPair(int32_t a, int32_t b) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
}

}  // namespace

void LinferTokenizer::clear() {
    loaded_ = false;
    profile_id_ = 0;
    sha256_.clear();
    byte_to_id_.fill(-1);
    id_to_bytes_.clear();
    merges_.clear();
}

bool LinferTokenizer::loadFromFile(const std::string& json_path) {
    std::ifstream in(json_path, std::ios::binary | std::ios::ate);
    if (!in) {
        clear();
        return false;
    }
    const auto sz = in.tellg();
    if (sz <= 0 || sz > 32 * 1024 * 1024) {
        clear();
        return false;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(buf.data()), sz)) {
        clear();
        return false;
    }
    return loadFromJsonBytes(buf.data(), buf.size());
}

bool LinferTokenizer::loadFromJsonBytes(const uint8_t* data, size_t len) {
    clear();
    if (!data || len == 0 || len > 32 * 1024 * 1024) return false;
    sha256_ = sha256Hex(data, len);

    JsonCursor cur{reinterpret_cast<const char*>(data), len, 0};
    if (!cur.consume('{')) return false;

    bool has_nfc = false;
    bool has_byte_level = false;
    bool add_prefix_space = true;
    bool use_regex = false;
    bool has_model = false;
    std::unordered_map<std::string, int32_t> vocab;
    std::vector<std::pair<std::string, std::string>> raw_merges;

    while (true) {
        if (cur.consume('}')) break;
        std::string key;
        if (!cur.parseString(key) || !cur.consume(':')) return false;
        if (key == "normalizer") {
            if (!cur.consume('{')) return false;
            while (!cur.consume('}')) {
                std::string nk, nv;
                if (!cur.parseString(nk) || !cur.consume(':')) return false;
                if (nk == "type") {
                    if (!cur.parseString(nv)) return false;
                    has_nfc = (nv == "NFC");
                } else if (!cur.skipValue()) return false;
                cur.consume(',');
            }
        } else if (key == "pre_tokenizer") {
            if (!cur.consume('{')) return false;
            while (!cur.consume('}')) {
                std::string pk;
                if (!cur.parseString(pk) || !cur.consume(':')) return false;
                if (pk == "type") {
                    std::string pv;
                    if (!cur.parseString(pv)) return false;
                    has_byte_level = (pv == "ByteLevel");
                } else if (pk == "add_prefix_space") {
                    if (!cur.parseBool(add_prefix_space)) return false;
                } else if (pk == "use_regex") {
                    if (!cur.parseBool(use_regex)) return false;
                } else if (!cur.skipValue()) return false;
                cur.consume(',');
            }
        } else if (key == "model") {
            if (!cur.consume('{')) return false;
            std::string mtype;
            while (!cur.consume('}')) {
                std::string mk;
                if (!cur.parseString(mk) || !cur.consume(':')) return false;
                if (mk == "type") {
                    if (!cur.parseString(mtype)) return false;
                } else if (mk == "vocab") {
                    if (!cur.consume('{')) return false;
                    vocab.reserve(20000);
                    if (!cur.consume('}')) {
                        while (true) {
                            std::string tok;
                            int64_t id = -1;
                            if (!cur.parseString(tok) || !cur.consume(':') || !cur.parseInt64(id)) return false;
                            if (id < 0 || id > 262144) return false;
                            vocab.emplace(std::move(tok), static_cast<int32_t>(id));
                            if (cur.consume(',')) continue;
                            if (!cur.consume('}')) return false;
                            break;
                        }
                    }
                } else if (mk == "merges") {
                    if (!cur.consume('[')) return false;
                    raw_merges.reserve(20000);
                    if (!cur.consume(']')) {
                        while (true) {
                            cur.skipWs();
                            std::string a, b;
                            if (cur.pos < cur.size && cur.data[cur.pos] == '[') {
                                ++cur.pos;
                                if (!cur.parseString(a) || !cur.consume(',') || !cur.parseString(b) || !cur.consume(']'))
                                    return false;
                            } else {
                                std::string joined;
                                if (!cur.parseString(joined)) return false;
                                auto sp = joined.find(' ');
                                if (sp == std::string::npos || sp == 0 || sp + 1 >= joined.size()) return false;
                                a = joined.substr(0, sp);
                                b = joined.substr(sp + 1);
                            }
                            raw_merges.emplace_back(std::move(a), std::move(b));
                            if (cur.consume(',')) continue;
                            if (!cur.consume(']')) return false;
                            break;
                        }
                    }
                } else if (!cur.skipValue()) return false;
                cur.consume(',');
            }
            has_model = (mtype == "BPE");
        } else {
            if (!cur.skipValue()) return false;
        }
        if (cur.consume(',')) continue;
        if (cur.consume('}')) break;
        return false;
    }

    if (!has_nfc || !has_byte_level || add_prefix_space || !use_regex || !has_model) return false;
    if (vocab.size() != 16384 || raw_merges.empty()) return false;

    auto checkSpecial = [&](const char* name, int32_t expected) {
        auto it = vocab.find(name);
        return it != vocab.end() && it->second == expected;
    };
    if (!checkSpecial("<unk>", 0) || !checkSpecial("<s>", 1) || !checkSpecial("</s>", 2) || !checkSpecial("<pad>", 3)) {
        return false;
    }

    const auto& tables = byteLevelTables();
    id_to_bytes_.assign(vocab.size(), {});
    for (const auto& kv : vocab) {
        int32_t id = kv.second;
        if (id < 0 || static_cast<size_t>(id) >= vocab.size()) return false;
        if (id < 4) {
            id_to_bytes_[static_cast<size_t>(id)] = kv.first;
            continue;
        }
        std::string decoded;
        const std::string& sym = kv.first;
        const int32_t slen = static_cast<int32_t>(sym.size());
        for (int32_t off = 0; off < slen;) {
            UChar32 cp = 0;
            U8_NEXT(sym.data(), off, slen, cp);
            auto bit = tables.cp_to_byte.find(cp);
            if (bit == tables.cp_to_byte.end()) return false;
            decoded.push_back(static_cast<char>(bit->second));
        }
        id_to_bytes_[static_cast<size_t>(id)] = std::move(decoded);
    }

    for (int b = 0; b < 256; ++b) {
        auto it = vocab.find(tables.byte_to_utf8[static_cast<size_t>(b)]);
        if (it == vocab.end()) return false;
        byte_to_id_[static_cast<size_t>(b)] = it->second;
    }

    merges_.reserve(raw_merges.size() * 2);
    for (uint32_t rank = 0; rank < raw_merges.size(); ++rank) {
        const auto& pair = raw_merges[rank];
        auto it_a = vocab.find(pair.first);
        auto it_b = vocab.find(pair.second);
        auto it_ab = vocab.find(pair.first + pair.second);
        if (it_a == vocab.end() || it_b == vocab.end() || it_ab == vocab.end()) return false;
        merges_.emplace(packPair(it_a->second, it_b->second), MergeEntry{rank, it_ab->second});
    }

    loaded_ = true;

    // Verify canonical profile probe & literal special-token behavior
    const auto probe = encode("je suis ici keyboard café", true);
    const bool v2 = (probe == std::vector<int32_t>{1, 1411, 1443, 2255, 15418, 10535});
    const bool v1 = (probe == std::vector<int32_t>{1, 1422, 1487, 2258, 15233, 10583});
    if ((!v1 && !v2) || encode("<s>", false) != std::vector<int32_t>{31, 86, 33}) {
        clear();
        return false;
    }
    profile_id_ = v2 ? 2 : 1;
    return true;
}

std::vector<int32_t> LinferTokenizer::encodeBpePiece(const std::string& piece_utf8) const {
    if (piece_utf8.empty()) return {};
    if (piece_utf8.size() > 512) return {};
    std::vector<int32_t> ids;
    ids.reserve(piece_utf8.size());
    for (unsigned char b : piece_utf8) {
        ids.push_back(byte_to_id_[b]);
    }
    while (ids.size() >= 2) {
        uint32_t best_rank = std::numeric_limits<uint32_t>::max();
        size_t best_idx = ids.size();
        int32_t best_merged = -1;
        for (size_t i = 0; i + 1 < ids.size(); ++i) {
            auto it = merges_.find(packPair(ids[i], ids[i + 1]));
            if (it != merges_.end() && it->second.rank < best_rank) {
                best_rank = it->second.rank;
                best_idx = i;
                best_merged = it->second.merged_id;
            }
        }
        if (best_idx == ids.size()) break;
        ids[best_idx] = best_merged;
        ids.erase(ids.begin() + static_cast<ptrdiff_t>(best_idx + 1));
    }
    return ids;
}

std::vector<int32_t> LinferTokenizer::encode(const std::string& text, bool add_bos) const {
    if (!loaded_) return {};
    std::vector<int32_t> out;
    if (add_bos) out.push_back(bos_id_);
    if (text.empty()) return out;
    const std::string norm = normalizeNfc(text);
    const auto pieces = splitGpt2ByteLevel(norm);
    for (const auto& piece : pieces) {
        auto sub = encodeBpePiece(piece);
        out.insert(out.end(), sub.begin(), sub.end());
    }
    return out;
}

const std::string& LinferTokenizer::tokenBytes(int32_t token_id) const {
    static const std::string kEmpty;
    if (!loaded_ || token_id < 0 || static_cast<size_t>(token_id) >= id_to_bytes_.size()) return kEmpty;
    return id_to_bytes_[static_cast<size_t>(token_id)];
}

}  // namespace monolith
