#include "lexicon.h"
#include "normalization.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <unordered_set>

namespace monolith {

namespace {

// Decode one UTF-8 codepoint starting at pos, advancing pos.
uint32_t nextCodepoint(const std::string& s, size_t& pos) {
    unsigned char c = static_cast<unsigned char>(s[pos]);
    if (c < 0x80) {
        pos += 1;
        return c;
    }
    if ((c & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        uint32_t cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(s[pos + 1]) & 0x3F);
        pos += 2;
        return cp;
    }
    if ((c & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        uint32_t cp = ((c & 0x0F) << 12) |
                      ((static_cast<unsigned char>(s[pos + 1]) & 0x3F) << 6) |
                      (static_cast<unsigned char>(s[pos + 2]) & 0x3F);
        pos += 3;
        return cp;
    }
    if ((c & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        uint32_t cp = ((c & 0x07) << 18) |
                      ((static_cast<unsigned char>(s[pos + 1]) & 0x3F) << 12) |
                      ((static_cast<unsigned char>(s[pos + 2]) & 0x3F) << 6) |
                      (static_cast<unsigned char>(s[pos + 3]) & 0x3F);
        pos += 4;
        return cp;
    }
    pos += 1;
    return c;
}

void appendUtf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

uint32_t lowerLatinCp(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return cp + 32;
    if (cp >= 0xC0 && cp <= 0xD6) return cp + 32;
    if (cp >= 0xD8 && cp <= 0xDE) return cp + 32;
    if (cp == 0x0152) return 0x0153;  // Œ -> œ
    if (cp == 0x0178) return 0x00FF;  // Ÿ -> ÿ
    if (cp == 0x2019) return '\'';    // curly apostrophe -> '
    return cp;
}

// Compute spatial-weighted Damerau-Levenshtein log-likelihood between typed sequence and candidate folded string.
// Returns {edit_distance, spatial_logp}. Returns {99, -1e9} if edit_distance > max_ed.
std::pair<int, float> scoreSpatialAlignment(
    const std::string& typed,
    const std::string& cand,
    const std::vector<TouchPoint>& touches,
    const SpatialModel& spatial,
    int max_ed) {
    const int n = static_cast<int>(typed.size());
    const int m = static_cast<int>(cand.size());
    if (std::abs(n - m) > max_ed) return {99, -1e9f};

    // Fast path: identical folded string
    if (typed == cand) {
        float lp = 0.0f;
        if (static_cast<int>(touches.size()) == n) {
            for (int i = 0; i < n; ++i) {
                lp += spatial.logProbTouchGivenKey(touches[i], cand[i]) -
                      spatial.logProbTouchGivenKey(touches[i], typed[i]);
            }
        }
        return {0, lp};
    }

    // Small stack-allocated DP (words <= 32 chars)
    if (n > 32 || m > 32) return {99, -1e9f};

    int ed[34][34];
    float cost[34][34];
    constexpr float kInf = 1e6f;

    for (int i = 0; i <= n; ++i) {
        for (int j = 0; j <= m; ++j) {
            ed[i][j] = 99;
            cost[i][j] = kInf;
        }
    }
    ed[0][0] = 0;
    cost[0][0] = 0.0f;

    // Costs (positive = penalty; negated at the end to become log-prob)
    constexpr float kInsCost = 3.0f;     // missed a key
    constexpr float kDelCost = 3.2f;     // accidental extra key
    constexpr float kTransCost = 1.45f;  // fast two-thumb rollover swap (e.g. "teh" -> "the", "frnaçais")

    const bool has_touches = (static_cast<int>(touches.size()) == n);

    for (int i = 0; i <= n; ++i) {
        int j_lo = std::max(0, i - max_ed - 1);
        int j_hi = std::min(m, i + max_ed + 1);
        for (int j = j_lo; j <= j_hi; ++j) {
            if (i == 0 && j == 0) continue;

            // Deletion (extra typed key)
            if (i > 0 && ed[i - 1][j] + 1 <= max_ed) {
                float extra_pen = kDelCost;
                // Double-tap of adjacent char is cheaper (common mobile typo)
                if (i >= 2 && typed[i - 1] == typed[i - 2]) extra_pen = 2.1f;
                float c = cost[i - 1][j] + extra_pen;
                if (c < cost[i][j]) {
                    cost[i][j] = c;
                    ed[i][j] = ed[i - 1][j] + 1;
                }
            }
            // Insertion (omitted key)
            if (j > 0 && ed[i][j - 1] + 1 <= max_ed) {
                float ins_pen = kInsCost;
                // Omitted double letter (e.g. "aple" -> "apple", "comit" -> "commit") is very common
                if (j >= 2 && cand[j - 1] == cand[j - 2]) ins_pen = 1.95f;
                float c = cost[i][j - 1] + ins_pen;
                if (c < cost[i][j]) {
                    cost[i][j] = c;
                    ed[i][j] = ed[i][j - 1] + 1;
                }
            }
            // Match or substitution
            if (i > 0 && j > 0) {
                bool eq = (typed[i - 1] == cand[j - 1]);
                int new_ed = ed[i - 1][j - 1] + (eq ? 0 : 1);
                if (new_ed <= max_ed) {
                    float sub_pen = 0.0f;
                    if (!eq) {
                        if (has_touches) {
                            const float lp_target = spatial.logProbTouchGivenKey(touches[i - 1], cand[j - 1]);
                            const float lp_typed = spatial.logProbTouchGivenKey(touches[i - 1], typed[i - 1]);
                            sub_pen = std::max(0.35f, (lp_typed - lp_target) * 0.62f + 0.45f);
                            if (spatial.isNeighbor(typed[i - 1], cand[j - 1])) {
                                const float d_key = spatial.keyDistance(typed[i - 1], cand[j - 1]);
                                const float max_cap = 0.95f + 0.85f * d_key * d_key;
                                sub_pen = std::min(sub_pen, max_cap);
                            }
                        } else {
                            sub_pen = -spatial.keyProximityLogProb(typed[i - 1], cand[j - 1]);
                        }
                    }
                    float c = cost[i - 1][j - 1] + sub_pen;
                    if (c < cost[i][j]) {
                        cost[i][j] = c;
                        ed[i][j] = new_ed;
                    }
                }
            }
            // Adjacent transposition (Damerau)
            if (i > 1 && j > 1 && typed[i - 1] == cand[j - 2] && typed[i - 2] == cand[j - 1]) {
                int new_ed = ed[i - 2][j - 2] + 1;
                if (new_ed <= max_ed) {
                    float c = cost[i - 2][j - 2] + kTransCost;
                    if (c < cost[i][j] || (new_ed < ed[i][j] && c <= cost[i][j] + 0.90f)) {
                        cost[i][j] = std::min(cost[i][j], c);
                        ed[i][j] = new_ed;
                    }
                }
            }
        }
    }

    if (ed[n][m] > max_ed || cost[n][m] >= kInf * 0.5f) return {99, -1e9f};
    return {ed[n][m], -cost[n][m]};
}

}  // namespace

std::string Lexicon::toLowerUtf8(const std::string& input) {
    const auto utf8_word = normalizeNfc(input);
    std::string out;
    out.reserve(utf8_word.size());
    size_t pos = 0;
    while (pos < utf8_word.size()) {
        uint32_t cp = lowerLatinCp(nextCodepoint(utf8_word, pos));
        appendUtf8(out, cp);
    }
    return out;
}

std::string Lexicon::foldAscii(const std::string& input) {
    const auto utf8_word = normalizeNfc(input);
    std::string out;
    out.reserve(utf8_word.size());
    size_t pos = 0;
    while (pos < utf8_word.size()) {
        uint32_t cp = lowerLatinCp(nextCodepoint(utf8_word, pos));
        if (cp >= 'a' && cp <= 'z') {
            out.push_back(static_cast<char>(cp));
        } else {
            switch (cp) {
                case 0xE0: case 0xE1: case 0xE2: case 0xE3: case 0xE4: case 0xE5:
                    out.push_back('a'); break;
                case 0xE7:
                    out.push_back('c'); break;
                case 0xE8: case 0xE9: case 0xEA: case 0xEB:
                    out.push_back('e'); break;
                case 0xEC: case 0xED: case 0xEE: case 0xEF:
                    out.push_back('i'); break;
                case 0xF1:
                    out.push_back('n'); break;
                case 0xF2: case 0xF3: case 0xF4: case 0xF5: case 0xF6:
                    out.push_back('o'); break;
                case 0xF9: case 0xFA: case 0xFB: case 0xFC:
                    out.push_back('u'); break;
                case 0xFD: case 0xFF:
                    out.push_back('y'); break;
                case 0x0153:  // œ
                    out.push_back('o'); out.push_back('e'); break;
                case 0xE6:    // æ
                    out.push_back('a'); out.push_back('e'); break;
                default:
                    // apostrophes, hyphens, punctuation ignored in folded form
                    break;
            }
        }
    }
    return out;
}

bool Lexicon::loadBinaryFile(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    auto sz = ifs.tellg();
    if (sz <= 16) return false;
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    ifs.seekg(0);
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) return false;
    return loadBinaryBuffer(buf.data(), buf.size());
}

bool Lexicon::loadBinaryBuffer(const uint8_t* data, size_t size) {
    if (!data || size < 16) return false;
    if (std::memcmp(data, "MLK1", 4) != 0) return false;

    uint32_t version = 0, count = 0;
    std::memcpy(&version, data + 4, 4);
    std::memcpy(&count, data + 8, 4);
    if (version != 1) return false;

    entries_.clear();
    entries_.reserve(count + 256);

    size_t off = 16;
    for (uint32_t i = 0; i < count; ++i) {
        if (off + 8 > size) return false;
        uint8_t flen = data[off];
        uint8_t wlen = data[off + 1];
        uint8_t flags = data[off + 2];
        float log_freq = -12.0f;
        std::memcpy(&log_freq, data + off + 4, 4);
        off += 8;
        if (off + flen + wlen > size) return false;

        LexiconEntry e;
        e.folded.assign(reinterpret_cast<const char*>(data + off), flen);
        off += flen;
        e.word.assign(reinterpret_cast<const char*>(data + off), wlen);
        off += wlen;
        e.flags = flags;
        e.log_freq = log_freq;
        entries_.push_back(std::move(e));
    }

    rebuildIndices();
    return true;
}

void Lexicon::rebuildIndices() {
    std::sort(entries_.begin(), entries_.end(), [](const LexiconEntry& a, const LexiconEntry& b) {
        if (a.folded != b.folded) return a.folded < b.folded;
        return a.log_freq > b.log_freq;
    });

    folded_index_.clear();
    folded_index_.reserve(entries_.size());
    exact_index_.clear();
    exact_index_.reserve(entries_.size());
    by_folded_len_.assign(34, {});

    uint32_t n = static_cast<uint32_t>(entries_.size());
    uint32_t i = 0;
    while (i < n) {
        uint32_t j = i + 1;
        while (j < n && entries_[j].folded == entries_[i].folded) ++j;
        folded_index_[entries_[i].folded] = {i, j};
        size_t fl = entries_[i].folded.size();
        if (fl < by_folded_len_.size()) {
            // Store group leader index once per unique folded key
            by_folded_len_[fl].push_back(i);
        }
        for (uint32_t k = i; k < j; ++k) {
            std::string lw = toLowerUtf8(entries_[k].word);
            auto it = exact_index_.find(lw);
            if (it == exact_index_.end() || entries_[k].log_freq > entries_[it->second].log_freq) {
                exact_index_[lw] = k;
            }
        }
        i = j;
    }
}

void Lexicon::addPersonalWord(const std::string& word, float log_freq) {
    std::string folded = foldAscii(word);
    if (folded.empty() || folded.size() > 32) return;
    std::string lw = toLowerUtf8(word);
    auto it = exact_index_.find(lw);
    if (it != exact_index_.end()) {
        entries_[it->second].flags |= kLangPersonal;
        entries_[it->second].log_freq = std::max(entries_[it->second].log_freq, log_freq);
        return;
    }
    LexiconEntry e;
    e.folded = std::move(folded);
    e.word = word;
    e.flags = kLangPersonal | kLangFr | kLangEn | (lw != e.folded ? kFlagAccentOrApos : 0);
    e.log_freq = log_freq;
    entries_.push_back(std::move(e));
    rebuildIndices();
}

size_t Lexicon::loadPersonalWords(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return 0;
    size_t added = 0;
    std::string line;
    while (std::getline(ifs, line)) {
        auto tab = line.find('\t');
        std::string w = (tab == std::string::npos) ? line : line.substr(0, tab);
        while (!w.empty() && (w.back() == '\r' || w.back() == ' ')) w.pop_back();
        if (w.empty() || w[0] == '#') continue;
        std::string folded = foldAscii(w);
        if (folded.empty() || folded.size() > 32) continue;
        std::string lw = toLowerUtf8(w);
        auto it = exact_index_.find(lw);
        if (it != exact_index_.end()) {
            entries_[it->second].flags |= kLangPersonal;
            entries_[it->second].log_freq = std::max(entries_[it->second].log_freq, -7.8f);
        } else {
            LexiconEntry e;
            e.folded = std::move(folded);
            e.word = std::move(w);
            e.flags = kLangPersonal | kLangFr | kLangEn | (lw != e.folded ? kFlagAccentOrApos : 0);
            e.log_freq = -8.2f;
            entries_.push_back(std::move(e));
        }
        ++added;
    }
    if (added > 0) rebuildIndices();
    return added;
}

bool Lexicon::isExactWord(const std::string& utf8_word, uint8_t* out_flags, float* out_log_freq) const {
    std::string lw = toLowerUtf8(utf8_word);
    auto it = exact_index_.find(lw);
    if (it == exact_index_.end()) return false;
    const auto& e = entries_[it->second];
    if (out_flags) *out_flags = e.flags;
    if (out_log_freq) *out_log_freq = e.log_freq;
    return true;
}

std::vector<const LexiconEntry*> Lexicon::lookupFolded(const std::string& folded) const {
    std::vector<const LexiconEntry*> out;
    auto it = folded_index_.find(folded);
    if (it == folded_index_.end()) return out;
    for (uint32_t k = it->second.first; k < it->second.second; ++k) {
        out.push_back(&entries_[k]);
    }
    return out;
}

std::vector<Candidate> Lexicon::generateCandidates(
    const std::string& raw_typed,
    const std::vector<TouchPoint>& touches,
    const SpatialModel& spatial,
    float fr_affinity,
    int max_candidates) const {
    std::vector<Candidate> results;
    std::string folded = foldAscii(raw_typed);
    std::string raw_lower = toLowerUtf8(raw_typed);
    if (folded.empty() || folded.size() > 30 || max_candidates <= 0) return results;

    const int n = static_cast<int>(folded.size());
    const int max_ed = (n <= 3) ? 1 : 2;

    // Language affinity bonus (gentle, never excludes either language!)
    // fr_affinity in [-1.0 (strongly EN), +1.0 (strongly FR)]
    auto langBonus = [&](uint8_t flags) -> float {
        bool is_fr = (flags & kLangFr) != 0;
        bool is_en = (flags & kLangEn) != 0;
        float b = 0.0f;
        if (is_fr && !is_en) b += 0.65f * fr_affinity;
        else if (is_en && !is_fr) b -= 0.65f * fr_affinity;
        if (flags & kLangPersonal) b += 0.55f;
        return b;
    };

    auto pushGroup = [&](uint32_t leader_idx, int ed, float sp_lp) {
        const std::string& fkey = entries_[leader_idx].folded;
        auto it = folded_index_.find(fkey);
        if (it == folded_index_.end()) return;
        for (uint32_t k = it->second.first; k < it->second.second; ++k) {
            const auto& e = entries_[k];
            Candidate c;
            c.word = e.word;
            c.folded = e.folded;
            c.flags = e.flags;
            c.edit_distance = ed;
            c.spatial_logp = sp_lp;
            c.unigram_logp = e.log_freq;
            c.is_exact_folded = (ed == 0);
            c.is_exact_raw = (toLowerUtf8(e.word) == raw_lower);
            // Combine spatial likelihood (primary!) + unigram frequency prior + gentle language affinity
            c.total_score = 1.35f * sp_lp + 0.58f * e.log_freq + langBonus(e.flags);
            if (c.is_exact_raw) c.total_score += 0.45f;
            results.push_back(std::move(c));
        }
    };

    // 1. Exact folded match (accent/apostrophe restoration, ed == 0)
    auto exact_it = folded_index_.find(folded);
    if (exact_it != folded_index_.end()) {
        auto [ed, sp_lp] = scoreSpatialAlignment(folded, folded, touches, spatial, 0);
        pushGroup(exact_it->second.first, ed, sp_lp);
    }

    // 2. Bounded scan over length buckets [n - max_ed, n + max_ed]
    // Cheap character-bag & first-letter prefilter makes scanning ~50k words take <1.2 ms
    uint32_t typed_mask = 0;
    for (char ch : folded) {
        if (ch >= 'a' && ch <= 'z') typed_mask |= (1u << (ch - 'a'));
    }

    int len_lo = std::max(1, n - max_ed);
    int len_hi = std::min(static_cast<int>(by_folded_len_.size()) - 1, n + max_ed);

    for (int L = len_lo; L <= len_hi; ++L) {
        for (uint32_t leader_idx : by_folded_len_[L]) {
            const auto& e = entries_[leader_idx];
            if (e.folded == folded) continue;  // already added
            // Skip ultra-rare words when edit distance > 0 (prevents weird rare-word overcorrections!)
            if (e.log_freq < -15.2f && !(e.flags & kLangPersonal)) continue;

            // Fast bitmask filter: count distinct letters in candidate not in typed
            uint32_t cmask = 0;
            for (char ch : e.folded) {
                if (ch >= 'a' && ch <= 'z') cmask |= (1u << (ch - 'a'));
            }
            int extra_bits = __builtin_popcount(cmask & ~typed_mask);
            if (extra_bits > max_ed) continue;
            int missing_bits = __builtin_popcount(typed_mask & ~cmask);
            if (missing_bits > max_ed) continue;

            // First-char sanity: allow exact match, neighbor, omitted first char ("ui"->"oui"),
            // or extra accidental first char
            if (n >= 2 && e.folded[0] != folded[0] &&
                !spatial.isNeighbor(folded[0], e.folded[0]) &&
                !(e.folded.size() >= 2 && e.folded[1] == folded[0]) &&
                !(folded.size() >= 2 && folded[1] == e.folded[0])) {
                continue;
            }

            auto [ed, sp_lp] = scoreSpatialAlignment(folded, e.folded, touches, spatial, max_ed);
            if (ed <= max_ed && sp_lp > -12.0f) {
                pushGroup(leader_idx, ed, sp_lp);
            }
        }
    }

    // 2b. Fast L1-cached continuous 2D keyboard-distance scan over same-length words (L == n, n >= 5).
    // Collects into a separate secondary pool (capped to at most 2 slots after primary ed <= 2
    // candidates!) so ed = 3..4 multi-slips ("connebt" -> "comment", "chridtnss" -> "christmas")
    // always reach lean-infer without ever crowding ed <= 2 targets out of the top-12 batch.
    std::vector<Candidate> multi_slip_results;
    auto pushMultiSlipGroup = [&](uint32_t leader_idx, int ed, float sp_lp) {
        const std::string& fkey = entries_[leader_idx].folded;
        auto it = folded_index_.find(fkey);
        if (it == folded_index_.end()) return;
        for (uint32_t k = it->second.first; k < it->second.second; ++k) {
            const auto& e = entries_[k];
            Candidate c;
            c.word = e.word;
            c.folded = e.folded;
            c.flags = e.flags;
            c.edit_distance = ed;
            c.spatial_logp = sp_lp;
            c.unigram_logp = e.log_freq;
            c.is_exact_folded = false;
            c.is_exact_raw = (toLowerUtf8(e.word) == raw_lower);
            c.total_score = 1.35f * sp_lp + 0.58f * e.log_freq + langBonus(e.flags);
            multi_slip_results.push_back(std::move(c));
        }
    };

    if (n >= 5 && n < static_cast<int>(by_folded_len_.size())) {
        const bool has_t = (static_cast<int>(touches.size()) == n);
        float tap_pen[32][26];
        for (int i = 0; i < n; ++i) {
            const char tc = folded[static_cast<size_t>(i)];
            const float lp_typed = has_t ? spatial.logProbTouchGivenKey(touches[static_cast<size_t>(i)], tc) : 0.0f;
            for (int c = 0; c < 26; ++c) {
                const char kc = static_cast<char>('a' + c);
                if (kc == tc) {
                    tap_pen[i][c] = 0.0f;
                } else if (has_t) {
                    const float lp_target = spatial.logProbTouchGivenKey(touches[static_cast<size_t>(i)], kc);
                    float pen = std::max(0.35f, (lp_typed - lp_target) * 0.62f + 0.45f);
                    if (spatial.isNeighbor(tc, kc)) {
                        const float d_key = spatial.keyDistance(tc, kc);
                        pen = std::min(pen, 0.95f + 0.85f * d_key * d_key);
                    }
                    tap_pen[i][c] = pen;
                } else {
                    tap_pen[i][c] = -spatial.keyProximityLogProb(tc, kc);
                }
            }
        }

        const int max_slips = std::min(4, (n + 1) / 2);
        const float max_cost = 2.15f * static_cast<float>(max_slips) + 0.25f;
        for (uint32_t leader_idx : by_folded_len_[static_cast<size_t>(n)]) {
            const auto& e = entries_[leader_idx];
            if (e.folded == folded) continue;
            if (e.log_freq < -14.2f && !(e.flags & kLangPersonal)) continue;
            if (e.folded[0] != folded[0] && !spatial.isNeighbor(folded[0], e.folded[0])) continue;

            float cost = 0.0f;
            int slips = 0;
            for (int i = 0; i < n; ++i) {
                const char kc = e.folded[static_cast<size_t>(i)];
                if (kc != folded[static_cast<size_t>(i)]) {
                    ++slips;
                    if (slips > max_slips) {
                        cost = max_cost + 1.0f;
                        break;
                    }
                    if (kc >= 'a' && kc <= 'z') {
                        cost += tap_pen[i][kc - 'a'];
                    } else {
                        cost += 5.0f;
                    }
                    if (cost > max_cost) break;
                }
            }
            if (slips > max_ed && slips <= max_slips && cost <= max_cost) {
                pushMultiSlipGroup(leader_idx, slips, -cost);
            }
        }
    }

    // 3. Multi-slip length-mismatch & truncated-prefix rescue for long fast-typed words (n >= 7)
    bool has_close_dict = false;
    for (const auto& r : results) {
        if (!r.is_exact_raw && r.edit_distance <= 2 && r.spatial_logp > -5.6f && r.unigram_logp > -14.2f) {
            has_close_dict = true;
            break;
        }
    }
    if (n >= 7 && !has_close_dict) {
        const int rescue_ed = (n >= 10) ? 4 : 3;
        const int r_lo = std::max(5, n - 1);
        const int r_hi = std::min(static_cast<int>(by_folded_len_.size()) - 1, n + 3);
        for (int L = r_lo; L <= r_hi; ++L) {
            for (uint32_t leader_idx : by_folded_len_[L]) {
                const auto& e = entries_[leader_idx];
                if (e.folded == folded) continue;
                if (e.log_freq < -14.8f && !(e.flags & kLangPersonal)) continue;
                if (e.folded[0] != folded[0] && !spatial.isNeighbor(folded[0], e.folded[0])) continue;

                // Compare against full word if length within +1, or against n-char prefix for truncated long words
                if (L <= n + 1) {
                    uint32_t cmask = 0;
                    for (char ch : e.folded) {
                        if (ch >= 'a' && ch <= 'z') cmask |= (1u << (ch - 'a'));
                    }
                    if (__builtin_popcount(cmask & ~typed_mask) > rescue_ed) continue;
                    if (__builtin_popcount(typed_mask & ~cmask) > rescue_ed) continue;

                    auto [ed, sp_lp] = scoreSpatialAlignment(folded, e.folded, touches, spatial, rescue_ed);
                    // Require tight per-edit spatial proximity (genuine adjacent-key neighbor slips only)
                    if (ed > max_ed && ed <= rescue_ed && sp_lp >= -2.55f * static_cast<float>(ed)) {
                        pushGroup(leader_idx, ed, sp_lp);
                    }
                } else if (n >= 9) {
                    const std::string pref = e.folded.substr(0, static_cast<size_t>(n));
                    auto [ed_p, sp_p] = scoreSpatialAlignment(folded, pref, touches, spatial, rescue_ed);
                    if (ed_p <= rescue_ed && sp_p >= -2.45f * static_cast<float>(ed_p)) {
                        const int extra_tail = L - n;
                        const int eff_ed = std::min(4, ed_p + (extra_tail + 1) / 2);
                        const float eff_sp = sp_p - 1.15f * static_cast<float>(extra_tail);
                        if (eff_sp > -12.5f) {
                            pushGroup(leader_idx, eff_ed, eff_sp);
                        }
                    }
                }
            }
        }
    }

    // Sort and keep top candidates (deduplicating by word), reserving up to 2 tail slots for
    // top continuous-distance multi-slip (ed=3..4) candidates so ed <= 2 recall never drops.
    std::sort(results.begin(), results.end(), [](const Candidate& a, const Candidate& b) {
        return a.total_score > b.total_score;
    });
    if (!multi_slip_results.empty()) {
        std::sort(multi_slip_results.begin(), multi_slip_results.end(), [](const Candidate& a, const Candidate& b) {
            return a.total_score > b.total_score;
        });
    }

    const int reserve_multi = (!multi_slip_results.empty() && max_candidates >= 6) ? 2 : 0;
    const int primary_cap = max_candidates - reserve_multi;

    std::vector<Candidate> dedup;
    dedup.reserve(static_cast<size_t>(max_candidates));
    std::unordered_set<std::string> seen;
    size_t next_primary = 0;
    for (; next_primary < results.size(); ++next_primary) {
        if (static_cast<int>(dedup.size()) >= primary_cap) break;
        if (seen.insert(results[next_primary].word).second) {
            dedup.push_back(std::move(results[next_primary]));
        }
    }
    for (auto& mc : multi_slip_results) {
        if (static_cast<int>(dedup.size()) >= max_candidates) break;
        if (seen.insert(mc.word).second) {
            dedup.push_back(std::move(mc));
        }
    }
    for (; next_primary < results.size(); ++next_primary) {
        if (static_cast<int>(dedup.size()) >= max_candidates) break;
        if (seen.insert(results[next_primary].word).second) {
            dedup.push_back(std::move(results[next_primary]));
        }
    }
    if (!dedup.empty() && std::none_of(dedup.begin(), dedup.end(), [](const Candidate& candidate) {
            return candidate.is_exact_raw;
        })) {
        auto raw = std::find_if(results.begin(), results.end(), [](const Candidate& candidate) {
            return candidate.is_exact_raw;
        });
        if (raw != results.end()) dedup.back() = *raw;
    }
    return dedup;
}

std::vector<Candidate> Lexicon::prefixCompletions(
    const std::string& raw_prefix,
    float fr_affinity,
    int max_results) const {
    std::vector<Candidate> out;
    std::string fp = foldAscii(raw_prefix);
    if (fp.size() < 2) return out;

    // Binary search lower_bound on sorted entries_.folded
    auto it = std::lower_bound(
        entries_.begin(), entries_.end(), fp,
        [](const LexiconEntry& e, const std::string& prefix) { return e.folded < prefix; });

    int scanned = 0;
    while (it != entries_.end() && scanned < 250) {
        if (it->folded.size() < fp.size() || it->folded.compare(0, fp.size(), fp) != 0) break;
        Candidate c;
        c.word = it->word;
        c.folded = it->folded;
        c.flags = it->flags;
        c.unigram_logp = it->log_freq;
        c.is_exact_folded = (it->folded == fp);
        bool is_fr = (it->flags & kLangFr) != 0;
        bool is_en = (it->flags & kLangEn) != 0;
        float lb = (is_fr && !is_en) ? (0.6f * fr_affinity) : ((is_en && !is_fr) ? (-0.6f * fr_affinity) : 0.0f);
        float len_pen = -0.18f * static_cast<float>(it->folded.size() - fp.size());
        c.total_score = it->log_freq + lb + len_pen + (c.is_exact_folded ? 1.2f : 0.0f);
        out.push_back(std::move(c));
        ++it;
        ++scanned;
    }

    std::sort(out.begin(), out.end(), [](const Candidate& a, const Candidate& b) {
        return a.total_score > b.total_score;
    });
    if (static_cast<int>(out.size()) > max_results) out.resize(max_results);
    return out;
}

}  // namespace monolith
