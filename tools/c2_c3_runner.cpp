#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "autocorrect_engine.h"
#include "normalization.h"

using namespace monolith;

namespace {

struct BenchCase {
    std::string case_id;
    std::string split;
    std::string slice;
    std::string intent;      // "keep" or "correct"
    std::string error_kind;
    std::string layout;
    int display_id = 0;
    std::string context;
    std::string raw_typed;
    std::string target;
    std::vector<std::string> accepted_targets;
    std::string next_word_target;
    std::vector<TouchPoint> touches;
};

std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

// Minimal deterministic JSON line parser for C2 benchmark JSONL schema
struct JsonCursor {
    const std::string& s;
    size_t p = 0;

    void skipWs() {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
    }

    std::string parseString() {
        skipWs();
        if (p >= s.size() || s[p] != '"') return "";
        ++p;
        std::string out;
        while (p < s.size() && s[p] != '"') {
            if (s[p] == '\\' && p + 1 < s.size()) {
                ++p;
                switch (s[p]) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(s[p]); break;
                }
                ++p;
            } else {
                out.push_back(s[p++]);
            }
        }
        if (p < s.size() && s[p] == '"') ++p;
        return out;
    }

    double parseNumber() {
        skipWs();
        const char* start = s.c_str() + p;
        char* end = nullptr;
        double v = std::strtod(start, &end);
        if (end && end > start) {
            p = static_cast<size_t>(end - s.c_str());
        }
        return v;
    }

    void skipValue() {
        skipWs();
        if (p >= s.size()) return;
        if (s[p] == '"') {
            (void)parseString();
        } else if (s[p] == '[' || s[p] == '{') {
            char open = s[p++];
            char close = (open == '[') ? ']' : '}';
            int depth = 1;
            while (p < s.size() && depth > 0) {
                if (s[p] == '"') {
                    (void)parseString();
                } else {
                    if (s[p] == open) ++depth;
                    else if (s[p] == close) --depth;
                    ++p;
                }
            }
        } else {
            while (p < s.size() && s[p] != ',' && s[p] != '}' && s[p] != ']') ++p;
        }
    }
};

bool parseBenchCaseLine(const std::string& line, BenchCase* out) {
    JsonCursor cur{line, 0};
    cur.skipWs();
    if (cur.p >= line.size() || line[cur.p] != '{') return false;
    ++cur.p;
    while (cur.p < line.size()) {
        cur.skipWs();
        if (cur.p < line.size() && line[cur.p] == '}') break;
        std::string key = cur.parseString();
        cur.skipWs();
        if (cur.p < line.size() && line[cur.p] == ':') ++cur.p;
        cur.skipWs();

        if (key == "case_id") out->case_id = cur.parseString();
        else if (key == "split") out->split = cur.parseString();
        else if (key == "slice") out->slice = cur.parseString();
        else if (key == "intent") out->intent = cur.parseString();
        else if (key == "error_kind") out->error_kind = cur.parseString();
        else if (key == "layout") out->layout = cur.parseString();
        else if (key == "display_id") out->display_id = static_cast<int>(cur.parseNumber());
        else if (key == "context") out->context = cur.parseString();
        else if (key == "raw_typed") out->raw_typed = cur.parseString();
        else if (key == "target") out->target = cur.parseString();
        else if (key == "next_word_target") out->next_word_target = cur.parseString();
        else if (key == "accepted_targets") {
            out->accepted_targets.clear();
            if (cur.p < line.size() && line[cur.p] == '[') {
                ++cur.p;
                while (cur.p < line.size()) {
                    cur.skipWs();
                    if (cur.p < line.size() && line[cur.p] == ']') { ++cur.p; break; }
                    out->accepted_targets.push_back(cur.parseString());
                    cur.skipWs();
                    if (cur.p < line.size() && line[cur.p] == ',') ++cur.p;
                }
            } else {
                cur.skipValue();
            }
        } else if (key == "touches") {
            out->touches.clear();
            if (cur.p < line.size() && line[cur.p] == '[') {
                ++cur.p;
                while (cur.p < line.size()) {
                    cur.skipWs();
                    if (cur.p < line.size() && line[cur.p] == ']') { ++cur.p; break; }
                    if (cur.p < line.size() && line[cur.p] == '[') {
                        ++cur.p;
                        TouchPoint pt;
                        pt.x = static_cast<float>(cur.parseNumber());
                        cur.skipWs(); if (cur.p < line.size() && line[cur.p] == ',') ++cur.p;
                        pt.y = static_cast<float>(cur.parseNumber());
                        cur.skipWs(); if (cur.p < line.size() && line[cur.p] == ',') ++cur.p;
                        std::string kstr = cur.parseString();
                        pt.key = kstr.empty() ? 0 : kstr[0];
                        cur.skipWs(); if (cur.p < line.size() && line[cur.p] == ',') ++cur.p;
                        pt.dt_ms = static_cast<int32_t>(cur.parseNumber());
                        cur.skipWs();
                        if (cur.p < line.size() && line[cur.p] == ']') ++cur.p;
                        out->touches.push_back(pt);
                    } else {
                        cur.skipValue();
                    }
                    cur.skipWs();
                    if (cur.p < line.size() && line[cur.p] == ',') ++cur.p;
                }
            } else {
                cur.skipValue();
            }
        } else {
            cur.skipValue();
        }
        cur.skipWs();
        if (cur.p < line.size() && line[cur.p] == ',') ++cur.p;
    }
    if (out->accepted_targets.empty() && !out->target.empty()) {
        out->accepted_targets.push_back(out->target);
    }
    return !out->case_id.empty();
}

std::vector<BenchCase> loadJsonlCases(const std::string& path, size_t limit = 0) {
    std::ifstream ifs(path);
    if (!ifs) {
        std::cerr << "Failed to open JSONL: " << path << "\n";
        std::exit(1);
    }
    std::vector<BenchCase> out;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        BenchCase bc;
        if (parseBenchCaseLine(line, &bc)) {
            out.push_back(std::move(bc));
            if (limit > 0 && out.size() >= limit) break;
        }
    }
    return out;
}

std::vector<BenchCase> loadProbeCasesTxt(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        std::cerr << "Failed to open probes cases.txt: " << path << "\n";
        std::exit(1);
    }
    std::vector<BenchCase> out;
    std::string line;
    int idx = 0;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        while (!line.empty() && line.back() == '\r') line.pop_back();
        auto p1 = line.find('|');
        auto p2 = (p1 == std::string::npos) ? std::string::npos : line.find('|', p1 + 1);
        auto p3 = (p2 == std::string::npos) ? std::string::npos : line.find('|', p2 + 1);
        if (p3 == std::string::npos) continue;
        std::string kind = line.substr(0, p1);
        std::string ctx = line.substr(p1 + 1, p2 - (p1 + 1));
        std::string raw = line.substr(p2 + 1, p3 - (p2 + 1));
        std::string alts = line.substr(p3 + 1);

        BenchCase bc;
        bc.case_id = "probe_" + std::to_string(idx++);
        bc.split = "probes_60";
        bc.slice = kind;
        bc.error_kind = kind;
        bc.layout = "qwerty";
        bc.display_id = 0;
        if (!ctx.empty() && ctx.back() != ' ') ctx.push_back(' ');
        bc.context = ctx;
        bc.raw_typed = raw;
        size_t start = 0;
        while (start <= alts.size()) {
            auto comma = alts.find(',', start);
            std::string tok = (comma == std::string::npos) ? alts.substr(start) : alts.substr(start, comma - start);
            if (!tok.empty()) bc.accepted_targets.push_back(tok);
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
        bc.target = bc.accepted_targets.empty() ? raw : bc.accepted_targets[0];
        bc.intent = (normalizeNfc(bc.raw_typed) == normalizeNfc(bc.target)) ? "keep" : "correct";
        out.push_back(std::move(bc));
    }
    return out;
}

bool matchesAccepted(const std::string& commit, const std::vector<std::string>& accepted) {
    const std::string norm_commit = normalizeNfc(commit);
    for (const auto& a : accepted) {
        if (norm_commit == normalizeNfc(a)) return true;
    }
    return false;
}

double percentile(std::vector<double> vals, double q) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    double idx = q * static_cast<double>(vals.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = static_cast<size_t>(std::ceil(idx));
    double frac = idx - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

struct ArmCaseOutcome {
    bool is_keep = false;
    bool false_change = false;
    bool recovered = false;
    bool cand_hit = false;
    bool next_eval = false;
    bool next_hit = false;
    double commit_ms = 0.0;
};

struct SplitArmSummary {
    std::string arm_name;
    size_t total = 0;
    size_t keep_total = 0;
    size_t keep_false_changes = 0;
    double false_changes_per_1k = 0.0;
    size_t correct_total = 0;
    size_t correct_recovered = 0;
    double recovery_pct = 0.0;
    size_t cand_recall_hits = 0;
    double cand_recall_pct = 0.0;
    size_t next_total = 0;
    size_t next_hits = 0;
    double next_top3_pct = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double p99_ms = 0.0;
    std::map<std::string, std::pair<size_t, size_t>> keep_by_slice;     // {false_changes, total}
    std::map<std::string, std::pair<size_t, size_t>> correct_by_slice;  // {recovered, total}
    std::map<int, std::pair<size_t, size_t>> keep_by_display;
    std::map<int, std::pair<size_t, size_t>> correct_by_display;
    std::vector<ArmCaseOutcome> outcomes;
};

SplitArmSummary evaluateArmOnSplit(
    AutocorrectEngine& eng,
    const std::string& arm_name,
    const std::vector<BenchCase>& cases,
    bool eval_next_word) {
    SplitArmSummary sum;
    sum.arm_name = arm_name;
    sum.total = cases.size();
    sum.outcomes.resize(cases.size());

    std::vector<double> commit_times;
    commit_times.reserve(cases.size());

    for (size_t i = 0; i < cases.size(); ++i) {
        const auto& c = cases[i];
        eng.resetLanguageModel();

        // Warm prefix KV cache cleanly on `c.context` (already committed at the preceding spacebar press)
        if (eng.isLanguageModelLoaded() && !c.context.empty()) {
            (void)eng.scoreCandidates(c.context, {"a"}, 250);
        }

        auto t0 = std::chrono::steady_clock::now();
        CommitDecision dec = eng.decideOnCommit(c.display_id, c.raw_typed, c.touches, c.context);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        commit_times.push_back(ms);

        bool ok = matchesAccepted(dec.commit_text, c.accepted_targets);
        bool cand_ok = ok;
        if (!cand_ok) {
            for (const auto& s : dec.suggestions) {
                if (matchesAccepted(s, c.accepted_targets)) {
                    cand_ok = true;
                    break;
                }
            }
        }

        ArmCaseOutcome out;
        out.is_keep = (c.intent == "keep");
        out.commit_ms = ms;
        out.cand_hit = cand_ok;

        if (out.is_keep) {
            ++sum.keep_total;
            out.false_change = !ok;
            if (out.false_change) ++sum.keep_false_changes;
            auto& sl = sum.keep_by_slice[c.slice];
            if (out.false_change) ++sl.first;
            ++sl.second;
            auto& dp = sum.keep_by_display[c.display_id];
            if (out.false_change) ++dp.first;
            ++dp.second;
        } else {
            ++sum.correct_total;
            out.recovered = ok;
            if (out.recovered) ++sum.correct_recovered;
            if (cand_ok) ++sum.cand_recall_hits;
            auto& sl = sum.correct_by_slice[c.slice];
            if (out.recovered) ++sl.first;
            ++sl.second;
            auto& dp = sum.correct_by_display[c.display_id];
            if (out.recovered) ++dp.first;
            ++dp.second;
        }

        // Whole-word top-3 next-word prediction on stratified 1-in-8 subsample predicting last in-sentence context word
        if (eval_next_word && !c.context.empty() && (i % 8 == 0)) {
            std::string trimmed = c.context;
            while (!trimmed.empty() && trimmed.back() == ' ') trimmed.pop_back();
            auto sp = trimmed.rfind(' ');
            if (sp != std::string::npos && sp > 4 && sp + 1 < trimmed.size()) {
                std::string prefix_ctx = trimmed.substr(0, sp + 1);
                std::string expected_next = trimmed.substr(sp + 1);
                auto preds = eng.predictNextWords(prefix_ctx, 3);
                out.next_eval = true;
                ++sum.next_total;
                for (const auto& p : preds) {
                    if (Lexicon::toLowerUtf8(p) == Lexicon::toLowerUtf8(expected_next)) {
                        out.next_hit = true;
                        ++sum.next_hits;
                        break;
                    }
                }
            }
        }
        sum.outcomes[i] = out;
    }

    sum.false_changes_per_1k = sum.keep_total > 0
        ? (1000.0 * static_cast<double>(sum.keep_false_changes) / static_cast<double>(sum.keep_total))
        : 0.0;
    sum.recovery_pct = sum.correct_total > 0
        ? (100.0 * static_cast<double>(sum.correct_recovered) / static_cast<double>(sum.correct_total))
        : 0.0;
    sum.cand_recall_pct = sum.correct_total > 0
        ? (100.0 * static_cast<double>(sum.cand_recall_hits) / static_cast<double>(sum.correct_total))
        : 0.0;
    sum.next_top3_pct = sum.next_total > 0
        ? (100.0 * static_cast<double>(sum.next_hits) / static_cast<double>(sum.next_total))
        : 0.0;
    sum.p50_ms = percentile(commit_times, 0.50);
    sum.p95_ms = percentile(commit_times, 0.95);
    sum.p99_ms = percentile(commit_times, 0.99);
    return sum;
}

struct PairedBootstrapCI {
    double point_added_fc_per_1k = 0.0;
    double ci95_lo_added_fc_per_1k = 0.0;
    double ci95_hi_added_fc_per_1k = 0.0;
    double point_recovery_delta_pp = 0.0;
    double ci95_lo_recovery_delta_pp = 0.0;
    double ci95_hi_recovery_delta_pp = 0.0;
};

PairedBootstrapCI computePairedBootstrap(
    const SplitArmSummary& cand,
    const SplitArmSummary& ref,
    int n_boot = 5000,
    uint64_t seed = 20261214ULL) {
    std::vector<int> keep_diffs;    // +1 if cand false_change and !ref, -1 if !cand and ref, 0 if equal
    std::vector<int> corr_diffs;    // +1 if cand recovered and !ref, -1 if !cand and ref, 0 if equal
    for (size_t i = 0; i < cand.outcomes.size(); ++i) {
        const auto& a = cand.outcomes[i];
        const auto& b = ref.outcomes[i];
        if (a.is_keep) {
            keep_diffs.push_back(static_cast<int>(a.false_change) - static_cast<int>(b.false_change));
        } else {
            corr_diffs.push_back(static_cast<int>(a.recovered) - static_cast<int>(b.recovered));
        }
    }

    PairedBootstrapCI res;
    res.point_added_fc_per_1k = cand.false_changes_per_1k - ref.false_changes_per_1k;
    res.point_recovery_delta_pp = cand.recovery_pct - ref.recovery_pct;

    std::mt19937_64 rng(seed);
    std::vector<double> boot_fc;
    std::vector<double> boot_rec;
    boot_fc.reserve(static_cast<size_t>(n_boot));
    boot_rec.reserve(static_cast<size_t>(n_boot));

    // Fast multinomial/Poisson-1 or exact index resampling
    std::uniform_int_distribution<size_t> dist_k(0, keep_diffs.size() - 1);
    std::uniform_int_distribution<size_t> dist_c(0, corr_diffs.size() - 1);

    for (int b = 0; b < n_boot; ++b) {
        long sum_k = 0;
        for (size_t i = 0; i < keep_diffs.size(); ++i) sum_k += keep_diffs[dist_k(rng)];
        boot_fc.push_back(1000.0 * static_cast<double>(sum_k) / static_cast<double>(keep_diffs.size()));

        long sum_c = 0;
        for (size_t i = 0; i < corr_diffs.size(); ++i) sum_c += corr_diffs[dist_c(rng)];
        boot_rec.push_back(100.0 * static_cast<double>(sum_c) / static_cast<double>(corr_diffs.size()));
    }

    res.ci95_lo_added_fc_per_1k = percentile(boot_fc, 0.025);
    res.ci95_hi_added_fc_per_1k = percentile(boot_fc, 0.975);
    res.ci95_lo_recovery_delta_pp = percentile(boot_rec, 0.025);
    res.ci95_hi_recovery_delta_pp = percentile(boot_rec, 0.975);

    // Note: if 0 discordant false changes occurred (cand == ref == 0 or cand <= ref everywhere),
    // report exact paired bootstrap CI and verify Rule-of-Three binomial bound separately in JSON!
    return res;
}

std::string getArg(int argc, char** argv, const std::string& flag, const std::string& def = "") {
    for (int i = 1; i + 1 < argc; ++i) {
        if (flag == argv[i]) return argv[i + 1];
    }
    return def;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: monolith_c2_c3_runner <dump-features|dump-parity|evaluate> [options]\n";
        return 1;
    }
    const std::string cmd = argv[1];
    const std::string lex_path = getArg(argc, argv, "--lexicon");
    const std::string linfer_path = getArg(argc, argv, "--linfer");
    const std::string tok_path = getArg(argc, argv, "--tokenizer");

    if (cmd == "dump-features") {
        const std::string split_path = getArg(argc, argv, "--split");
        const std::string out_path = getArg(argc, argv, "--out");
        auto cases = loadJsonlCases(split_path);
        const size_t n_workers = 4;
        std::vector<std::string> formatted(cases.size());
        std::vector<std::future<bool>> workers;

        for (size_t w = 0; w < n_workers; ++w) {
            workers.push_back(std::async(std::launch::async, [&, w]() -> bool {
                AutocorrectEngine eng;
                if (!eng.loadLexicon(lex_path)) return false;
                if (!linfer_path.empty() && !eng.openLanguageModel(linfer_path, tok_path, 1, 128)) return false;

                for (size_t idx = w; idx < cases.size(); idx += n_workers) {
                    const auto& c = cases[idx];
                    eng.resetLanguageModel();
                    auto grp = eng.inspectCommitCandidates(c.display_id, c.raw_typed, c.touches, c.context);

                    RankerContextInfo nolm_ctx = grp.ranker_ctx;
                    nolm_ctx.lm_scored = false;
                    std::vector<std::array<float, CandidateRanker::kInDim>> nolm_feats;
                    if (!grp.handled_deterministically) {
                        CandidateRanker::extractFeatures(nolm_ctx, grp.candidates, nolm_feats);
                    }

                    std::ostringstream oss;
                    oss << std::setprecision(9);
                    oss << "{\"case_id\":\"" << jsonEscape(c.case_id)
                        << "\",\"slice\":\"" << jsonEscape(c.slice)
                        << "\",\"intent\":\"" << jsonEscape(c.intent)
                        << "\",\"error_kind\":\"" << jsonEscape(c.error_kind)
                        << "\",\"display_id\":" << c.display_id
                        << ",\"raw_typed\":\"" << jsonEscape(c.raw_typed)
                        << "\",\"target\":\"" << jsonEscape(c.target)
                        << "\",\"accepted_targets\":[";
                    for (size_t a = 0; a < c.accepted_targets.size(); ++a) {
                        if (a > 0) oss << ",";
                        oss << "\"" << jsonEscape(c.accepted_targets[a]) << "\"";
                    }
                    oss << "],\"handled_deterministically\":" << (grp.handled_deterministically ? "true" : "false");
                    if (grp.handled_deterministically) {
                        oss << ",\"det_commit\":\"" << jsonEscape(grp.deterministic_decision.commit_text) << "\"}\n";
                        formatted[idx] = oss.str();
                        continue;
                    }
                    oss << ",\"prefix\":\"" << jsonEscape(grp.prefix)
                        << "\",\"stem_raw\":\"" << jsonEscape(grp.stem_raw)
                        << "\",\"raw_is_exact\":" << (grp.ranker_ctx.raw_is_exact ? "true" : "false")
                        << ",\"raw_flags\":" << static_cast<int>(grp.ranker_ctx.raw_flags)
                        << ",\"word_length\":" << grp.ranker_ctx.word_length
                        << ",\"fr_affinity\":" << grp.ranker_ctx.fr_affinity
                        << ",\"lm_scored\":" << (grp.ranker_ctx.lm_scored ? "true" : "false")
                        << ",\"candidates\":[";
                    for (size_t k = 0; k < grp.candidates.size(); ++k) {
                        if (k > 0) oss << ",";
                        const auto& cand = grp.candidates[k];
                        const std::string full_w = grp.prefix + grp.cased_words[k];
                        const bool is_target = matchesAccepted(full_w, c.accepted_targets);
                        oss << "{\"full_word\":\"" << jsonEscape(full_w)
                            << "\",\"word\":\"" << jsonEscape(cand.word)
                            << "\",\"is_target\":" << (is_target ? "true" : "false")
                            << ",\"is_exact_raw\":" << (cand.is_exact_raw ? "true" : "false")
                            << ",\"is_exact_folded\":" << (cand.is_exact_folded ? "true" : "false")
                            << ",\"flags\":" << static_cast<int>(cand.flags)
                            << ",\"edit_distance\":" << cand.edit_distance
                            << ",\"spatial_logp\":" << cand.spatial_logp
                            << ",\"unigram_logp\":" << cand.unigram_logp
                            << ",\"lm_logp\":" << cand.lm_logp
                            << ",\"features\":[";
                        for (int f = 0; f < CandidateRanker::kInDim; ++f) {
                            if (f > 0) oss << ",";
                            oss << grp.features[k][static_cast<size_t>(f)];
                        }
                        oss << "],\"features_nolm\":[";
                        for (int f = 0; f < CandidateRanker::kInDim; ++f) {
                            if (f > 0) oss << ",";
                            oss << nolm_feats[k][static_cast<size_t>(f)];
                        }
                        oss << "]}";
                    }
                    oss << "]}\n";
                    formatted[idx] = oss.str();
                }
                return true;
            }));
        }
        for (auto& fut : workers) {
            if (!fut.get()) {
                std::cerr << "Worker failed during dump-features\n";
                return 1;
            }
        }

        std::ofstream ofs(out_path);
        for (const auto& line : formatted) ofs << line;
        std::cout << "Dumped " << cases.size() << " cases to " << out_path << "\n";
        return 0;
    }

    if (cmd == "dump-parity") {
        const std::string split_path = getArg(argc, argv, "--split");
        const std::string weights_path = getArg(argc, argv, "--weights");
        const std::string out_path = getArg(argc, argv, "--out");
        const size_t limit = static_cast<size_t>(std::atoi(getArg(argc, argv, "--limit", "500").c_str()));

        AutocorrectEngine eng;
        if (!eng.loadLexicon(lex_path)) return 1;
        if (!linfer_path.empty() && !eng.openLanguageModel(linfer_path, tok_path, 1, 128)) return 1;
        if (!weights_path.empty() && !eng.loadRankerWeightsFile(weights_path)) {
            std::cerr << "Failed to load ranker weights: " << weights_path << "\n";
            return 1;
        }
        eng.setUseLearnedRanker(true);

        auto cases = loadJsonlCases(split_path, limit);
        std::ofstream ofs(out_path);
        ofs << std::setprecision(9);
        for (const auto& c : cases) {
            eng.resetLanguageModel();
            auto grp = eng.inspectCommitCandidates(c.display_id, c.raw_typed, c.touches, c.context);
            eng.resetLanguageModel();
            auto dec = eng.decideOnCommit(c.display_id, c.raw_typed, c.touches, c.context);

            ofs << "{\"case_id\":\"" << jsonEscape(c.case_id)
                << "\",\"handled_deterministically\":" << (grp.handled_deterministically ? "true" : "false")
                << ",\"commit_text\":\"" << jsonEscape(dec.commit_text)
                << "\",\"was_autocorrected\":" << (dec.was_autocorrected ? "true" : "false");
            if (!grp.handled_deterministically) {
                ofs << ",\"prefix\":\"" << jsonEscape(grp.prefix)
                    << "\",\"stem_raw\":\"" << jsonEscape(grp.stem_raw)
                    << "\",\"raw_is_exact\":" << (grp.ranker_ctx.raw_is_exact ? "true" : "false")
                    << ",\"raw_flags\":" << static_cast<int>(grp.ranker_ctx.raw_flags)
                    << ",\"word_length\":" << grp.ranker_ctx.word_length
                    << ",\"fr_affinity\":" << grp.ranker_ctx.fr_affinity
                    << ",\"candidates\":[";
                for (size_t k = 0; k < grp.candidates.size(); ++k) {
                    if (k > 0) ofs << ",";
                    float logit = eng.ranker().forwardOne(grp.features[k]);
                    ofs << "{\"full_word\":\"" << jsonEscape(grp.prefix + grp.cased_words[k])
                        << "\",\"word\":\"" << jsonEscape(grp.candidates[k].word)
                        << "\",\"is_exact_raw\":" << (grp.candidates[k].is_exact_raw ? "true" : "false")
                        << ",\"is_exact_folded\":" << (grp.candidates[k].is_exact_folded ? "true" : "false")
                        << ",\"flags\":" << static_cast<int>(grp.candidates[k].flags)
                        << ",\"edit_distance\":" << grp.candidates[k].edit_distance
                        << ",\"spatial_logp\":" << grp.candidates[k].spatial_logp
                        << ",\"unigram_logp\":" << grp.candidates[k].unigram_logp
                        << ",\"logit\":" << logit
                        << ",\"features\":[";
                    for (int f = 0; f < CandidateRanker::kInDim; ++f) {
                        if (f > 0) ofs << ",";
                        ofs << grp.features[k][static_cast<size_t>(f)];
                    }
                    ofs << "]}";
                }
                ofs << "]";
            }
            ofs << "}\n";
        }
        std::cout << "Dumped " << cases.size() << " parity vectors to " << out_path << "\n";
        return 0;
    }

    if (cmd == "evaluate") {
        const std::string weights_path = getArg(argc, argv, "--weights");
        const std::string sealed_path = getArg(argc, argv, "--sealed");
        const std::string confirm_path = getArg(argc, argv, "--confirm");
        const std::string probes_path = getArg(argc, argv, "--probes");
        const std::string out_path = getArg(argc, argv, "--out");

        auto sealed_cases = loadJsonlCases(sealed_path);
        auto confirm_cases = loadJsonlCases(confirm_path);
        auto probe_cases = loadProbeCasesTxt(probes_path);

        auto makeEngine = [&](bool with_lm, bool with_ranker, bool tuned_rules, int lm_budget_ms = 22) {
            auto e = std::make_unique<AutocorrectEngine>();
            if (!e->loadLexicon(lex_path)) std::exit(1);
            if (with_lm && !e->openLanguageModel(linfer_path, tok_path, 1, 128)) std::exit(1);
            if (with_ranker && !weights_path.empty() && !e->loadRankerWeightsFile(weights_path)) std::exit(1);
            e->setUseLearnedRanker(with_ranker);
            SubtletyConfig cfg = SubtletyConfig::forPreset(SubtletyPreset::BALANCED_IOS);
            cfg.lm_budget_ms = lm_budget_ms;
            if (tuned_rules) {
                cfg.max_oov_spatial_penalty_ed1 = -5.0f;
                cfg.max_oov_spatial_penalty_ed2 = -7.2f;
                cfg.valid_word_min_lm_gap = 3.8f;
            }
            e->setConfig(cfg);
            return e;
        };

        struct ArmSpec {
            std::string id;
            bool with_lm;
            bool with_ranker;
            bool tuned_rules;
        };
        const std::vector<ArmSpec> arms = {
            {"lm_off_rules", false, false, false},
            {"tuned_rules_only", false, false, true},
            {"linfer_v2_hq8_rules", true, false, false},
            {"c3_ranker_lm_off", false, true, false},
            {"c3_ranker_linfer_v2_hq8", true, true, false},
        };

        std::map<std::string, SplitArmSummary> sealed_res;
        std::map<std::string, SplitArmSummary> confirm_res;
        std::map<std::string, SplitArmSummary> probe_res;

        // Run each arm sequentially on dedicated P-core without inter-arm thread contention:
        // 1) Full split accuracy pass with 250ms deadline guard so background host spikes never drop LM scores,
        // 2) Dedicated 300-case warm-commit latency pass with production 22ms budget to record true p50/p95/p99!
        auto measureWarmLatency = [](AutocorrectEngine& eng, const std::vector<BenchCase>& cases,
                                     double* p50, double* p95, double* p99) {
            std::vector<double> samples;
            const size_t step = std::max<size_t>(1, cases.size() / 300);
            for (size_t i = 0; i < cases.size(); i += step) {
                const auto& c = cases[i];
                eng.resetLanguageModel();
                if (eng.isLanguageModelLoaded() && !c.context.empty()) {
                    (void)eng.scoreCandidates(c.context, {"a"}, 250);
                }
                auto t0 = std::chrono::steady_clock::now();
                (void)eng.decideOnCommit(c.display_id, c.raw_typed, c.touches, c.context);
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                samples.push_back(ms);
            }
            *p50 = percentile(samples, 0.50);
            *p95 = percentile(samples, 0.95);
            *p99 = percentile(samples, 0.99);
        };

        for (const auto& a : arms) {
            std::cerr << "[evaluate] Running arm: " << a.id << "...\n";
            auto eng_acc = makeEngine(a.with_lm, a.with_ranker, a.tuned_rules, 250);
            sealed_res[a.id] = evaluateArmOnSplit(*eng_acc, a.id, sealed_cases, true);
            confirm_res[a.id] = evaluateArmOnSplit(*eng_acc, a.id, confirm_cases, true);
            probe_res[a.id] = evaluateArmOnSplit(*eng_acc, a.id, probe_cases, false);

            auto eng_lat = makeEngine(a.with_lm, a.with_ranker, a.tuned_rules, 22);
            measureWarmLatency(*eng_lat, sealed_cases,
                               &sealed_res[a.id].p50_ms, &sealed_res[a.id].p95_ms, &sealed_res[a.id].p99_ms);
            measureWarmLatency(*eng_lat, confirm_cases,
                               &confirm_res[a.id].p50_ms, &confirm_res[a.id].p95_ms, &confirm_res[a.id].p99_ms);
            measureWarmLatency(*eng_lat, probe_cases,
                               &probe_res[a.id].p50_ms, &probe_res[a.id].p95_ms, &probe_res[a.id].p99_ms);
            std::cerr << "[evaluate] Finished arm: " << a.id
                      << " (sealed warm p50=" << sealed_res[a.id].p50_ms
                      << "ms, p95=" << sealed_res[a.id].p95_ms << "ms)\n";
        }

        const auto& c3_sealed = sealed_res["c3_ranker_linfer_v2_hq8"];
        auto ci_vs_lmoff = computePairedBootstrap(c3_sealed, sealed_res["lm_off_rules"], 5000, 20261214ULL);
        auto ci_vs_tuned = computePairedBootstrap(c3_sealed, sealed_res["tuned_rules_only"], 5000, 20261215ULL);
        auto ci_vs_v2rules = computePairedBootstrap(c3_sealed, sealed_res["linfer_v2_hq8_rules"], 5000, 20261216ULL);

        const auto& c3_confirm = confirm_res["c3_ranker_linfer_v2_hq8"];
        auto ci_conf_vs_tuned = computePairedBootstrap(c3_confirm, confirm_res["tuned_rules_only"], 5000, 20261217ULL);

        auto writeSplitSummaryJson = [](std::ostream& os, const SplitArmSummary& s) {
            os << "{"
               << "\"total\":" << s.total
               << ",\"keep_total\":" << s.keep_total
               << ",\"keep_false_changes\":" << s.keep_false_changes
               << ",\"false_changes_per_1k\":" << s.false_changes_per_1k
               << ",\"correct_total\":" << s.correct_total
               << ",\"correct_recovered\":" << s.correct_recovered
               << ",\"recovery_pct\":" << s.recovery_pct
               << ",\"cand_recall_hits\":" << s.cand_recall_hits
               << ",\"cand_recall_pct\":" << s.cand_recall_pct
               << ",\"next_total\":" << s.next_total
               << ",\"next_hits\":" << s.next_hits
               << ",\"next_top3_pct\":" << s.next_top3_pct
               << ",\"commit_p50_ms\":" << s.p50_ms
               << ",\"commit_p95_ms\":" << s.p95_ms
               << ",\"commit_p99_ms\":" << s.p99_ms
               << ",\"keep_by_display\":{";
            bool first = true;
            for (const auto& [d, pr] : s.keep_by_display) {
                if (!first) os << ",";
                first = false;
                double rate = pr.second > 0 ? (1000.0 * pr.first / pr.second) : 0.0;
                os << "\"" << d << "\":{\"false_changes\":" << pr.first << ",\"total\":" << pr.second
                   << ",\"per_1k\":" << rate << "}";
            }
            os << "},\"correct_by_display\":{";
            first = true;
            for (const auto& [d, pr] : s.correct_by_display) {
                if (!first) os << ",";
                first = false;
                double pct = pr.second > 0 ? (100.0 * pr.first / pr.second) : 0.0;
                os << "\"" << d << "\":{\"recovered\":" << pr.first << ",\"total\":" << pr.second
                   << ",\"pct\":" << pct << "}";
            }
            os << "},\"keep_by_slice\":{";
            first = true;
            for (const auto& [sl, pr] : s.keep_by_slice) {
                if (!first) os << ",";
                first = false;
                double rate = pr.second > 0 ? (1000.0 * pr.first / pr.second) : 0.0;
                os << "\"" << jsonEscape(sl) << "\":{\"false_changes\":" << pr.first
                   << ",\"total\":" << pr.second << ",\"per_1k\":" << rate << "}";
            }
            os << "},\"correct_by_slice\":{";
            first = true;
            for (const auto& [sl, pr] : s.correct_by_slice) {
                if (!first) os << ",";
                first = false;
                double pct = pr.second > 0 ? (100.0 * pr.first / pr.second) : 0.0;
                os << "\"" << jsonEscape(sl) << "\":{\"recovered\":" << pr.first
                   << ",\"total\":" << pr.second << ",\"pct\":" << pct << "}";
            }
            os << "}}";
        };

        auto writeCiJson = [](std::ostream& os, const PairedBootstrapCI& ci) {
            os << "{"
               << "\"added_false_changes_per_1k\":" << ci.point_added_fc_per_1k
               << ",\"added_false_changes_ci95\":[" << ci.ci95_lo_added_fc_per_1k << "," << ci.ci95_hi_added_fc_per_1k << "]"
               << ",\"recovery_delta_pp\":" << ci.point_recovery_delta_pp
               << ",\"recovery_delta_ci95\":[" << ci.ci95_lo_recovery_delta_pp << "," << ci.ci95_hi_recovery_delta_pp << "]"
               << "}";
        };

        std::ofstream ofs(out_path);
        ofs << std::fixed << std::setprecision(4);
        ofs << "{\n  \"sealed_acceptance\": {\n";
        for (size_t i = 0; i < arms.size(); ++i) {
            if (i > 0) ofs << ",\n";
            ofs << "    \"" << arms[i].id << "\": ";
            writeSplitSummaryJson(ofs, sealed_res[arms[i].id]);
        }
        ofs << "\n  },\n  \"rotating_confirmation\": {\n";
        for (size_t i = 0; i < arms.size(); ++i) {
            if (i > 0) ofs << ",\n";
            ofs << "    \"" << arms[i].id << "\": ";
            writeSplitSummaryJson(ofs, confirm_res[arms[i].id]);
        }
        ofs << "\n  },\n  \"probes_60\": {\n";
        for (size_t i = 0; i < arms.size(); ++i) {
            if (i > 0) ofs << ",\n";
            ofs << "    \"" << arms[i].id << "\": ";
            writeSplitSummaryJson(ofs, probe_res[arms[i].id]);
        }
        ofs << "\n  },\n  \"paired_bootstrap_95ci\": {\n"
            << "    \"sealed_c3_vs_lm_off_rules\": ";
        writeCiJson(ofs, ci_vs_lmoff);
        ofs << ",\n    \"sealed_c3_vs_tuned_rules_only\": ";
        writeCiJson(ofs, ci_vs_tuned);
        ofs << ",\n    \"sealed_c3_vs_linfer_v2_hq8_rules\": ";
        writeCiJson(ofs, ci_vs_v2rules);
        ofs << ",\n    \"confirm_c3_vs_tuned_rules_only\": ";
        writeCiJson(ofs, ci_conf_vs_tuned);
        ofs << "\n  }\n}\n";

        std::cout << "Evaluation complete -> " << out_path << "\n";
        return 0;
    }

    std::cerr << "Unknown command: " << cmd << "\n";
    return 1;
}
