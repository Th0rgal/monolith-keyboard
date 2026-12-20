#include "local_personalizer.h"
#include "normalization.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <sys/stat.h>
#include <unicode/uchar.h>
#include <unicode/utf8.h>
#include <unistd.h>
#include <unordered_map>

namespace monolith {

namespace {

namespace fs = std::filesystem;

constexpr std::array<const char*, 4> kManagedFiles = {
    LocalPersonalizer::kLearnedVocabFile,
    LocalPersonalizer::kSpatialD0File,
    LocalPersonalizer::kSpatialD1File,
    LocalPersonalizer::kRankerWeightsFile,
};

bool writeAndFsyncFile(const fs::path& p, const std::string& data) {
    int fd = ::open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return false;
    size_t total = 0;
    while (total < data.size()) {
        ssize_t n = ::write(fd, data.data() + total, data.size() - total);
        if (n <= 0) {
            ::close(fd);
            return false;
        }
        total += static_cast<size_t>(n);
    }
    bool ok = (::fsync(fd) == 0);
    if (::close(fd) != 0) ok = false;
    return ok;
}

void fsyncDirectory(const fs::path& dir) {
    int dfd = ::open(dir.c_str(), O_RDONLY);
    if (dfd >= 0) {
        (void)::fsync(dfd);
        ::close(dfd);
    }
}

std::string readFileText(const fs::path& p, bool* ok = nullptr) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) {
        if (ok) *ok = false;
        return {};
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    if (ok) *ok = true;
    return oss.str();
}

void loadStateIntoEngine(
    AutocorrectEngine& eng,
    const PersonalizeConfig& cfg,
    bool include_existing_personalization) {
    eng.loadLexicon(cfg.base_lexicon_path);
    if (!cfg.static_personal_dict_path.empty() && fs::is_regular_file(cfg.static_personal_dict_path)) {
        eng.loadPersonalDictionary(cfg.static_personal_dict_path);
    }
    eng.resetSpatialCalibration(0);
    eng.resetSpatialCalibration(1);
    eng.resetRankerWeights();

    if (include_existing_personalization && !cfg.state_dir.empty()) {
        const fs::path dir(cfg.state_dir);
        const fs::path vocab_p = dir / LocalPersonalizer::kLearnedVocabFile;
        if (fs::is_regular_file(vocab_p)) {
            eng.loadPersonalDictionary(vocab_p.string());
        }
        const fs::path d0_p = dir / LocalPersonalizer::kSpatialD0File;
        if (fs::is_regular_file(d0_p)) {
            eng.loadSpatialCalibration(0, readFileText(d0_p));
        }
        const fs::path d1_p = dir / LocalPersonalizer::kSpatialD1File;
        if (fs::is_regular_file(d1_p)) {
            eng.loadSpatialCalibration(1, readFileText(d1_p));
        }
        const fs::path rk_p = dir / LocalPersonalizer::kRankerWeightsFile;
        if (fs::is_regular_file(rk_p)) {
            eng.loadRankerWeightsFile(rk_p.string());
        }
    }

    if (!cfg.linfer_path.empty() && fs::is_regular_file(cfg.linfer_path)) {
        eng.openLanguageModel(cfg.linfer_path, cfg.tokenizer_path, 1, 128);
    }
}

struct HoldoutMetrics {
    size_t keep_total = 0;
    size_t correct_total = 0;
    size_t false_changes = 0;
    size_t recoveries = 0;
    double sum_loglik = 0.0;
    size_t scored_groups = 0;
};

HoldoutMetrics evaluateEvents(
    AutocorrectEngine& eng,
    const std::vector<PersonalCorrectionEvent>& holdout) {
    HoldoutMetrics m;
    for (const auto& ev : holdout) {
        eng.resetLanguageModel();
        const std::string raw_nfc = normalizeNfc(ev.raw_typed);
        const std::string target_nfc = normalizeNfc(ev.final_word);
        const bool is_keep = (raw_nfc == target_nfc);
        if (is_keep) {
            ++m.keep_total;
        } else {
            ++m.correct_total;
        }

        CommitDecision dec = eng.decideOnCommit(ev.display_id, ev.raw_typed, ev.touches, ev.context_prev);
        const std::string got_nfc = normalizeNfc(dec.commit_text);
        if (is_keep) {
            if (got_nfc != target_nfc) ++m.false_changes;
        } else {
            if (got_nfc == target_nfc) ++m.recoveries;
        }

        // Also compute target log-probability under candidate ranker for continuous calibration fidelity
        eng.resetLanguageModel();
        CommitCandidateGroup grp =
            eng.inspectCommitCandidates(ev.display_id, ev.raw_typed, ev.touches, ev.context_prev);
        if (!grp.handled_deterministically && !grp.candidates.empty()) {
            const auto ranked = eng.ranker().rankCandidates(grp.ranker_ctx, grp.candidates);
            for (const auto& rc : ranked) {
                const std::string cand_full = normalizeNfc(grp.prefix + grp.cased_words[rc.cand_index]);
                if (cand_full == target_nfc) {
                    m.sum_loglik += std::log(std::max(static_cast<double>(rc.prob), 1e-6));
                    ++m.scored_groups;
                    break;
                }
            }
        }
    }
    return m;
}

bool restoreOneFromBackup(const fs::path& dir, const char* name) {
    const fs::path live = dir / name;
    const fs::path bak = dir / (std::string(name) + ".last_good");
    const fs::path absent = dir / (std::string(name) + ".last_good.absent");
    std::error_code ec;
    fs::remove(dir / (std::string(name) + ".tmp"), ec);
    if (fs::is_regular_file(bak)) {
        bool ok = false;
        std::string content = readFileText(bak, &ok);
        if (ok) {
            const fs::path rtmp = dir / (std::string(name) + ".restore.tmp");
            if (writeAndFsyncFile(rtmp, content)) {
                fs::rename(rtmp, live, ec);
                return !ec;
            }
        }
        return false;
    }
    if (fs::is_regular_file(absent)) {
        fs::remove(live, ec);
        return true;
    }
    return false;
}

}  // namespace

const char* LocalPersonalizer::statusName(PersonalizeStatus s) {
    switch (s) {
        case PersonalizeStatus::Promoted: return "promoted";
        case PersonalizeStatus::RejectedByHoldout: return "rejected_by_holdout";
        case PersonalizeStatus::InsufficientEvidence: return "insufficient_evidence";
        case PersonalizeStatus::Aborted: return "aborted";
        case PersonalizeStatus::IoOrAssetError: return "io_or_asset_error";
    }
    return "unknown";
}

const char* LocalPersonalizer::abortReasonName(PersonalizeAbortReason r) {
    switch (r) {
        case PersonalizeAbortReason::None: return "none";
        case PersonalizeAbortReason::OptInDisabled: return "opt_in_disabled";
        case PersonalizeAbortReason::Unplugged: return "unplugged";
        case PersonalizeAbortReason::UserActive: return "user_active";
        case PersonalizeAbortReason::ThermalHigh: return "thermal_high";
        case PersonalizeAbortReason::TimeBudgetExceeded: return "time_budget_exceeded";
    }
    return "unknown";
}

bool LocalPersonalizer::isSafeWordForLearning(const std::string& raw) {
    const std::string s = normalizeNfc(raw);
    if (s.empty() || s.size() > 64) return false;

    const int32_t bytes = static_cast<int32_t>(s.size());
    int32_t cp_count = 0;
    int32_t alpha_count = 0;
    int32_t upper_count = 0;
    int32_t internal_upper = 0;

    for (int32_t off = 0; off < bytes;) {
        const bool is_first = (cp_count == 0);
        UChar32 cp = 0;
        U8_NEXT(s.data(), off, bytes, cp);
        const bool is_last = (off >= bytes);
        if (cp <= 0) return false;
        if (u_isdigit(cp)) return false;

        const bool is_apos_or_hyphen = (cp == '\'' || cp == 0x2019 || cp == '-');
        if (is_apos_or_hyphen) {
            if (is_first || is_last) return false;
        } else if (u_isalpha(cp)) {
            ++alpha_count;
            if (u_isupper(cp) || u_istitle(cp)) {
                ++upper_count;
                if (!is_first) ++internal_upper;
            }
        } else {
            // Reject whitespace, @, /, :, ., _, $, #, emojis, symbols, and punctuation
            return false;
        }
        ++cp_count;
    }

    if (cp_count < 2 || cp_count > 28 || alpha_count < 2) return false;
    // Reject long all-caps codes/acronyms (>= 5 chars) and camelCase/API identifiers (>= 2 internal capitals)
    if (upper_count == alpha_count && alpha_count >= 5) return false;
    if (internal_upper >= 2) return false;
    return true;
}

bool LocalPersonalizer::recoverIfInterrupted(const std::string& state_dir) {
    if (state_dir.empty()) return false;
    const fs::path dir(state_dir);
    if (!fs::is_directory(dir)) return false;

    std::error_code ec;
    for (const char* name : kManagedFiles) {
        fs::remove(dir / (std::string(name) + ".tmp"), ec);
        fs::remove(dir / (std::string(name) + ".restore.tmp"), ec);
    }
    fs::remove(dir / (std::string(kReceiptFile) + ".tmp"), ec);

    bool recovered = false;
    const fs::path marker = dir / kTxnMarkerFile;
    if (fs::exists(marker)) {
        for (const char* name : kManagedFiles) {
            if (!restoreOneFromBackup(dir, name)) {
                // No prior backup existed -> interrupted first-time write; remove partial live file
                fs::remove(dir / name, ec);
            }
        }
        fs::remove(marker, ec);
        fsyncDirectory(dir);
        recovered = true;
    }

    // Validate JSON integrity of spatial calibration and ranker weights; auto-restore if truncated/corrupt
    for (const char* sp_name : {kSpatialD0File, kSpatialD1File}) {
        const fs::path sp_p = dir / sp_name;
        if (fs::is_regular_file(sp_p)) {
            SpatialModel probe;
            if (!probe.loadCalibrationJson(readFileText(sp_p))) {
                if (!restoreOneFromBackup(dir, sp_name)) {
                    fs::remove(sp_p, ec);
                }
                recovered = true;
            }
        }
    }
    const fs::path rk_p = dir / kRankerWeightsFile;
    if (fs::is_regular_file(rk_p)) {
        CandidateRanker probe;
        if (!probe.loadWeightsFile(rk_p.string())) {
            if (!restoreOneFromBackup(dir, kRankerWeightsFile)) {
                fs::remove(rk_p, ec);
            }
            recovered = true;
        }
    }
    if (recovered) fsyncDirectory(dir);
    return recovered;
}

bool LocalPersonalizer::rollbackToLastGood(const std::string& state_dir) {
    if (state_dir.empty()) return false;
    const fs::path dir(state_dir);
    if (!fs::is_directory(dir)) return false;

    bool any_backup = false;
    for (const char* name : kManagedFiles) {
        if (fs::is_regular_file(dir / (std::string(name) + ".last_good")) ||
            fs::is_regular_file(dir / (std::string(name) + ".last_good.absent"))) {
            any_backup = true;
        }
    }
    if (!any_backup) return false;

    for (const char* name : kManagedFiles) {
        (void)restoreOneFromBackup(dir, name);
    }
    std::error_code ec;
    fs::remove(dir / kTxnMarkerFile, ec);
    fsyncDirectory(dir);
    return true;
}

void LocalPersonalizer::wipeAllPersonalization(const std::string& state_dir) {
    if (state_dir.empty()) return;
    const fs::path dir(state_dir);
    if (!fs::is_directory(dir)) return;

    std::error_code ec;
    for (const char* name : kManagedFiles) {
        fs::remove(dir / name, ec);
        fs::remove(dir / (std::string(name) + ".tmp"), ec);
        fs::remove(dir / (std::string(name) + ".restore.tmp"), ec);
        fs::remove(dir / (std::string(name) + ".last_good"), ec);
        fs::remove(dir / (std::string(name) + ".last_good.absent"), ec);
    }
    fs::remove(dir / kReceiptFile, ec);
    fs::remove(dir / (std::string(kReceiptFile) + ".tmp"), ec);
    fs::remove(dir / kTxnMarkerFile, ec);
    fsyncDirectory(dir);
}

PersonalizeReport LocalPersonalizer::run(
    const PersonalizeConfig& cfg,
    const std::vector<PersonalTouchSample>& touches,
    const std::vector<PersonalCorrectionEvent>& events,
    const std::vector<PersonalVocabRow>& vocab,
    AbortCheckFn abort_check) {
    const auto t_start = std::chrono::steady_clock::now();
    PersonalizeReport rep;

    auto elapsedMs = [&]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    };
    auto checkAbort = [&]() -> bool {
        if (cfg.max_wall_ms > 0 && elapsedMs() > static_cast<double>(cfg.max_wall_ms)) {
            rep.status = PersonalizeStatus::Aborted;
            rep.abort_reason = PersonalizeAbortReason::TimeBudgetExceeded;
            rep.elapsed_ms = elapsedMs();
            rep.summary = "aborted: time_budget_exceeded";
            return true;
        }
        if (abort_check) {
            PersonalizeAbortReason r = abort_check();
            if (r != PersonalizeAbortReason::None) {
                rep.status = PersonalizeStatus::Aborted;
                rep.abort_reason = r;
                rep.elapsed_ms = elapsedMs();
                rep.summary = std::string("aborted: ") + abortReasonName(r);
                return true;
            }
        }
        return false;
    };

    if (!cfg.state_dir.empty()) {
        std::error_code ec;
        fs::create_directories(cfg.state_dir, ec);
        rep.recovered_prior_interrupted_write = recoverIfInterrupted(cfg.state_dir);
    }

    if (checkAbort()) return rep;

    if (cfg.base_lexicon_path.empty() || !fs::is_regular_file(cfg.base_lexicon_path) || cfg.state_dir.empty()) {
        rep.status = PersonalizeStatus::IoOrAssetError;
        rep.elapsed_ms = elapsedMs();
        rep.summary = "error: missing base lexicon or state_dir";
        return rep;
    }

    // Group raw touch batches by (display_id, ts_ms) so SQLite correction_events without inline touches match cleanly
    struct TouchBatchKey {
        int display_id;
        int64_t ts_ms;
        bool operator<(const TouchBatchKey& o) const {
            if (display_id != o.display_id) return display_id < o.display_id;
            return ts_ms < o.ts_ms;
        }
    };
    std::map<TouchBatchKey, std::vector<TouchPoint>> touch_batches;
    for (const auto& t : touches) {
        if (t.raw_key < 'a' || t.raw_key > 'z') continue;
        if (t.norm_x < -0.1f || t.norm_x > 1.1f || t.norm_y < -0.1f || t.norm_y > 1.1f) continue;
        TouchPoint pt;
        pt.x = t.norm_x;
        pt.y = t.norm_y;
        pt.key = t.raw_key;
        pt.dt_ms = t.dt_ms;
        touch_batches[{t.display_id == 1 ? 1 : 0, t.ts_ms}].push_back(pt);
    }

    // Filter and sort eligible correction events chronologically (privacy-safe words only!)
    struct IndexedEvent {
        size_t seq;
        PersonalCorrectionEvent ev;
    };
    std::vector<IndexedEvent> clean_events;
    clean_events.reserve(events.size());
    for (size_t i = 0; i < events.size(); ++i) {
        const auto& e = events[i];
        if (!isSafeWordForLearning(e.raw_typed) || !isSafeWordForLearning(e.final_word)) continue;
        if (e.outcome != "kept_raw" && e.outcome != "accepted" &&
            e.outcome != "reverted_backspace" && e.outcome != "tap_raw" &&
            e.outcome != "tap_suggestion") {
            continue;
        }
        PersonalCorrectionEvent copy = e;
        copy.display_id = (e.display_id == 1) ? 1 : 0;
        if (copy.touches.empty()) {
            const std::string folded = Lexicon::foldAscii(copy.raw_typed);
            auto it = touch_batches.lower_bound({copy.display_id, copy.ts_ms - 150});
            while (it != touch_batches.end() && it->first.display_id == copy.display_id &&
                   it->first.ts_ms <= copy.ts_ms + 150) {
                if (it->second.size() == folded.size()) {
                    copy.touches = it->second;
                    break;
                }
                ++it;
            }
        }
        clean_events.push_back({i, std::move(copy)});
    }

    std::stable_sort(clean_events.begin(), clean_events.end(), [](const IndexedEvent& a, const IndexedEvent& b) {
        if (a.ev.ts_ms != b.ev.ts_ms) return a.ev.ts_ms < b.ev.ts_ms;
        return a.seq < b.seq;
    });

    const size_t total_n = clean_events.size();
    const size_t min_hold = static_cast<size_t>(std::max(1, cfg.min_holdout_events));
    const size_t min_tr = static_cast<size_t>(std::max(1, cfg.min_train_events));
    if (total_n < min_tr + min_hold) {
        rep.status = PersonalizeStatus::InsufficientEvidence;
        rep.elapsed_ms = elapsedMs();
        rep.summary = "insufficient_evidence: need >= " + std::to_string(min_tr + min_hold) +
                      " clean events, got " + std::to_string(total_n);
        return rep;
    }

    const size_t holdout_n = std::max(min_hold, total_n / 4);
    if (total_n < min_tr + holdout_n) {
        rep.status = PersonalizeStatus::InsufficientEvidence;
        rep.elapsed_ms = elapsedMs();
        rep.summary = "insufficient_evidence: train split smaller than min_train_events";
        return rep;
    }
    const size_t split_idx = total_n - holdout_n;
    const int64_t cutoff_ts = clean_events[split_idx - 1].ev.ts_ms;
    const int64_t ref_now_ms = cfg.now_ms > 0 ? cfg.now_ms : clean_events.back().ev.ts_ms;

    std::vector<PersonalCorrectionEvent> train_ev;
    std::vector<PersonalCorrectionEvent> holdout_ev;
    train_ev.reserve(split_idx);
    holdout_ev.reserve(holdout_n);
    for (size_t i = 0; i < split_idx; ++i) train_ev.push_back(std::move(clean_events[i].ev));
    for (size_t i = split_idx; i < total_n; ++i) holdout_ev.push_back(std::move(clean_events[i].ev));

    rep.train_events = train_ev.size();
    rep.holdout_events = holdout_ev.size();

    // Load baseline (current last-good state) and candidate engines
    AutocorrectEngine baseline_engine;
    AutocorrectEngine candidate_engine;
    loadStateIntoEngine(baseline_engine, cfg, /*include_existing_personalization=*/true);
    loadStateIntoEngine(candidate_engine, cfg, /*include_existing_personalization=*/true);

    if (checkAbort()) return rep;

    // 1. Per-display (Display #0 & Display #1) 2D Gaussian spatial calibration strictly on train touches (ts_ms <= cutoff_ts)
    SpatialModel sp_d0;
    SpatialModel sp_d1;
    {
        const fs::path d0_p = fs::path(cfg.state_dir) / kSpatialD0File;
        const fs::path d1_p = fs::path(cfg.state_dir) / kSpatialD1File;
        if (fs::is_regular_file(d0_p)) sp_d0.loadCalibrationJson(readFileText(d0_p));
        if (fs::is_regular_file(d1_p)) sp_d1.loadCalibrationJson(readFileText(d1_p));
    }

    size_t taps_d0 = 0;
    size_t taps_d1 = 0;
    for (const auto& t : touches) {
        if (t.ts_ms > cutoff_ts) continue;
        if (t.committed_char < 'a' || t.committed_char > 'z') continue;
        if (t.norm_x < 0.0f || t.norm_x > 1.0f || t.norm_y < 0.0f || t.norm_y > 1.0f) continue;
        if (t.display_id == 1) {
            sp_d1.observeConfirmedTouch(t.committed_char, t.norm_x, t.norm_y, 0.025f);
            ++taps_d1;
        } else {
            sp_d0.observeConfirmedTouch(t.committed_char, t.norm_x, t.norm_y, 0.025f);
            ++taps_d0;
        }
    }
    // Also incorporate confirmed touches attached directly to train correction events
    for (const auto& ev : train_ev) {
        if (normalizeNfc(ev.raw_typed) != normalizeNfc(ev.final_word)) continue;
        const std::string folded = Lexicon::foldAscii(ev.final_word);
        if (ev.touches.size() != folded.size()) continue;
        for (size_t k = 0; k < folded.size(); ++k) {
            char c = folded[k];
            if (c < 'a' || c > 'z') continue;
            if (ev.display_id == 1) {
                sp_d1.observeConfirmedTouch(c, ev.touches[k].x, ev.touches[k].y, 0.025f);
                ++taps_d1;
            } else {
                sp_d0.observeConfirmedTouch(c, ev.touches[k].x, ev.touches[k].y, 0.025f);
                ++taps_d0;
            }
        }
    }
    if (taps_d0 >= 8) {
        candidate_engine.loadSpatialCalibration(0, sp_d0.exportCalibrationJson());
        rep.calibrated_touches_d0 = taps_d0;
    }
    if (taps_d1 >= 8) {
        candidate_engine.loadSpatialCalibration(1, sp_d1.exportCalibrationJson());
        rep.calibrated_touches_d1 = taps_d1;
    }

    if (checkAbort()) return rep;

    // 2. Time-decayed personal vocabulary (exponential half-life = cfg.half_life_days, strictly <= cutoff_ts)
    const double half_life_ms = std::max(1.0, cfg.half_life_days) * 86400.0 * 1000.0;
    auto decayWeight = [&](int64_t ts) -> double {
        const double age_ms = static_cast<double>(std::max<int64_t>(0, cutoff_ts - ts));
        return std::pow(0.5, age_ms / half_life_ms);
    };

    struct VocabAccum {
        std::string canonical;
        double support = 0.0;
        double typo_penalty = 0.0;
        int explicit_reverts = 0;
    };
    std::unordered_map<std::string, VocabAccum> vocab_acc;

    for (const auto& ev : train_ev) {
        const double w = decayWeight(ev.ts_ms);
        const std::string raw_nfc = normalizeNfc(ev.raw_typed);
        const std::string fin_nfc = normalizeNfc(ev.final_word);
        if (ev.outcome == "reverted_backspace" || ev.outcome == "tap_raw") {
            const std::string key = Lexicon::toLowerUtf8(raw_nfc);
            auto& a = vocab_acc[key];
            if (a.canonical.empty()) a.canonical = raw_nfc;
            a.support += 1.6 * w;
            a.explicit_reverts += 1;
        } else if (ev.outcome == "kept_raw" && raw_nfc == fin_nfc) {
            const std::string key = Lexicon::toLowerUtf8(raw_nfc);
            auto& a = vocab_acc[key];
            if (a.canonical.empty()) a.canonical = raw_nfc;
            a.support += 0.85 * w;
        } else if ((ev.outcome == "accepted" || ev.outcome == "tap_suggestion") && raw_nfc != fin_nfc) {
            const std::string raw_key = Lexicon::toLowerUtf8(raw_nfc);
            vocab_acc[raw_key].typo_penalty += 1.5 * w;
        }
    }
    for (const auto& row : vocab) {
        if (row.updated_ms > cutoff_ts || row.count <= 0) continue;
        if (!isSafeWordForLearning(row.word)) continue;
        const std::string nfc = normalizeNfc(row.word);
        const std::string key = Lexicon::toLowerUtf8(nfc);
        const double w = std::pow(0.5, static_cast<double>(std::max<int64_t>(0, ref_now_ms - row.updated_ms)) / half_life_ms);
        auto& a = vocab_acc[key];
        if (a.canonical.empty()) a.canonical = nfc;
        const double mult = (row.source == "reverted_protect") ? 1.5 : 0.8;
        a.support += mult * std::min(row.count, 10) * w;
        if (row.source == "reverted_protect") a.explicit_reverts += row.count;
    }

    // Load clean base lexicon alone to check whether a word is already standard in-lexicon
    Lexicon base_lex;
    base_lex.loadBinaryFile(cfg.base_lexicon_path);

    std::vector<std::pair<double, std::string>> promoted_words;
    for (const auto& kv : vocab_acc) {
        const auto& a = kv.second;
        if (a.canonical.empty() || !isSafeWordForLearning(a.canonical)) continue;
        const double net = a.support - a.typo_penalty;
        if (net < 2.2) continue;
        const bool in_base = base_lex.isExactWord(a.canonical);
        // Only add an already-in-lexicon word to personal vocab if the user explicitly reverted an unwanted override on it
        if (in_base && a.explicit_reverts == 0) continue;
        promoted_words.emplace_back(net, a.canonical);
    }
    std::sort(promoted_words.begin(), promoted_words.end(), [](const auto& a, const auto& b) {
        if (std::fabs(a.first - b.first) > 1e-6) return a.first > b.first;
        return a.second < b.second;
    });
    if (promoted_words.size() > 512) promoted_words.resize(512);

    std::ostringstream vocab_tsv;
    for (const auto& pw : promoted_words) {
        candidate_engine.addPersonalWord(pw.second);
        vocab_tsv << pw.second << "\n";
    }
    rep.learned_vocab_words = promoted_words.size();

    if (checkAbort()) return rep;

    // 3. Compact 17-parameter personal ranking head over penultimate h2[16] (L2-regularized listwise cross-entropy)
    struct HeadSample {
        double weight = 1.0;
        size_t target_idx = 0;
        std::vector<float> base_logits;
        std::vector<std::array<float, CandidateRanker::kH2Dim>> h2s;
    };
    const std::string base_ranker_json = baseline_engine.exportRankerWeights();
    bool candidate_head_trained = false;
    candidate_engine.ranker().clearPersonalHead();

    const size_t head_cap = cfg.max_head_train_events > 0
        ? static_cast<size_t>(cfg.max_head_train_events)
        : train_ev.size();
    const size_t head_start = train_ev.size() > head_cap ? (train_ev.size() - head_cap) : 0;

    std::vector<HeadSample> head_samples;
    head_samples.reserve(train_ev.size() - head_start);
    for (size_t ti = head_start; ti < train_ev.size(); ++ti) {
        if (((ti - head_start) & 7u) == 0u && checkAbort()) return rep;
        const auto& ev = train_ev[ti];
        candidate_engine.resetLanguageModel();
        CommitCandidateGroup grp =
            candidate_engine.inspectCommitCandidates(ev.display_id, ev.raw_typed, ev.touches, ev.context_prev);
        if (grp.handled_deterministically || grp.candidates.size() < 2) continue;
        const auto ranked = candidate_engine.ranker().rankCandidates(grp.ranker_ctx, grp.candidates);
        if (ranked.size() < 2) continue;

        const std::string target_nfc = normalizeNfc(ev.final_word);
        int found_idx = -1;
        HeadSample hs;
        hs.weight = decayWeight(ev.ts_ms);
        hs.base_logits.reserve(ranked.size());
        hs.h2s.reserve(ranked.size());
        for (size_t j = 0; j < ranked.size(); ++j) {
            const std::string cand_full = normalizeNfc(grp.prefix + grp.cased_words[ranked[j].cand_index]);
            if (cand_full == target_nfc && found_idx < 0) {
                found_idx = static_cast<int>(j);
            }
            hs.base_logits.push_back(ranked[j].logit);
            hs.h2s.push_back(ranked[j].h2);
        }
        if (found_idx >= 0) {
            hs.target_idx = static_cast<size_t>(found_idx);
            head_samples.push_back(std::move(hs));
        }
    }

    if (head_samples.size() >= 6) {
        std::array<double, CandidateRanker::kH2Dim> theta{};
        const double l2_reg = 0.25;
        const double lr = 0.08;

        auto evalLoss = [&](const std::array<double, CandidateRanker::kH2Dim>& w_vec) -> double {
            double total_nll = 0.0;
            double w_sum = 0.0;
            for (const auto& hs : head_samples) {
                double mx = -1e30;
                std::vector<double> z(hs.base_logits.size());
                for (size_t j = 0; j < hs.base_logits.size(); ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < CandidateRanker::kH2Dim; ++d) {
                        dot += w_vec[static_cast<size_t>(d)] * hs.h2s[j][static_cast<size_t>(d)];
                    }
                    z[j] = static_cast<double>(hs.base_logits[j]) + dot;
                    if (z[j] > mx) mx = z[j];
                }
                double se = 0.0;
                for (double v : z) se += std::exp(v - mx);
                double logp = (z[hs.target_idx] - mx) - std::log(std::max(se, 1e-12));
                total_nll -= hs.weight * logp;
                w_sum += hs.weight;
            }
            double reg = 0.0;
            for (double v : w_vec) reg += v * v;
            return (total_nll / std::max(w_sum, 1e-6)) + 0.5 * l2_reg * reg;
        };

        const double init_loss = evalLoss(theta);
        for (int step = 0; step < 28; ++step) {
            if ((step & 7) == 0 && checkAbort()) return rep;
            std::array<double, CandidateRanker::kH2Dim> grad{};
            double w_sum = 0.0;
            for (const auto& hs : head_samples) {
                double mx = -1e30;
                std::vector<double> z(hs.base_logits.size());
                for (size_t j = 0; j < hs.base_logits.size(); ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < CandidateRanker::kH2Dim; ++d) {
                        dot += theta[static_cast<size_t>(d)] * hs.h2s[j][static_cast<size_t>(d)];
                    }
                    z[j] = static_cast<double>(hs.base_logits[j]) + dot;
                    if (z[j] > mx) mx = z[j];
                }
                double se = 0.0;
                for (double& v : z) {
                    v = std::exp(v - mx);
                    se += v;
                }
                for (size_t j = 0; j < z.size(); ++j) {
                    const double p = z[j] / std::max(se, 1e-12);
                    const double diff = (j == hs.target_idx) ? (p - 1.0) : p;
                    for (int d = 0; d < CandidateRanker::kH2Dim; ++d) {
                        grad[static_cast<size_t>(d)] +=
                            hs.weight * diff * static_cast<double>(hs.h2s[j][static_cast<size_t>(d)]);
                    }
                }
                w_sum += hs.weight;
            }
            const double inv_w = 1.0 / std::max(w_sum, 1e-6);
            for (int d = 0; d < CandidateRanker::kH2Dim; ++d) {
                const size_t idx = static_cast<size_t>(d);
                double g = grad[idx] * inv_w + l2_reg * theta[idx];
                theta[idx] = std::clamp(theta[idx] - lr * g, -0.75, 0.75);
            }
        }

        const double final_loss = evalLoss(theta);
        if (final_loss + 1e-4 < init_loss) {
            std::array<float, CandidateRanker::kH2Dim> pw{};
            for (int d = 0; d < CandidateRanker::kH2Dim; ++d) {
                pw[static_cast<size_t>(d)] = static_cast<float>(theta[static_cast<size_t>(d)]);
            }
            candidate_engine.ranker().setPersonalHead(pw, 0.0f, true);
            candidate_head_trained = true;
            rep.personal_head_enabled = true;
        }
    }

    if (checkAbort()) return rep;

    // 4. Evaluate Frozen/Last-Good Baseline vs Candidate on Chronological Later Local Holdout
    //    Two-tier gate:
    //      - Tier 1 (full candidate with 17-param personal head): promoted only on strict holdout
    //        improvement with zero false-change or recovery regressions.
    //      - Tier 2 (decoupled vocab + per-display 2D spatial calibration, keeping baseline ranker):
    //        if the personal head ties or regresses, drop it and still promote safe vocab/spatial
    //        updates when holdout has zero regressions and no log-likelihood degradation.
    const size_t holdout_cap = cfg.max_holdout_eval_events > 0
        ? static_cast<size_t>(cfg.max_holdout_eval_events)
        : holdout_ev.size();
    std::vector<PersonalCorrectionEvent> eval_holdout(
        holdout_ev.size() > holdout_cap
            ? (holdout_ev.end() - static_cast<std::ptrdiff_t>(holdout_cap))
            : holdout_ev.begin(),
        holdout_ev.end());
    rep.holdout_events = eval_holdout.size();

    const fs::path dir(cfg.state_dir);
    auto writeReceipt = [&](const char* status_str) {
        std::ostringstream receipt;
        receipt << std::fixed << std::setprecision(4)
                << "{\n"
                << "  \"schema\": \"monolith-c5-personalization-receipt-v1\",\n"
                << "  \"status\": \"" << status_str << "\",\n"
                << "  \"timestamp_ms\": " << ref_now_ms << ",\n"
                << "  \"train_events\": " << rep.train_events << ",\n"
                << "  \"holdout_events\": " << rep.holdout_events << ",\n"
                << "  \"holdout_keep_events\": " << rep.holdout_keep_events << ",\n"
                << "  \"holdout_correct_events\": " << rep.holdout_correct_events << ",\n"
                << "  \"calibrated_touches_d0\": " << rep.calibrated_touches_d0 << ",\n"
                << "  \"calibrated_touches_d1\": " << rep.calibrated_touches_d1 << ",\n"
                << "  \"learned_vocab_words\": " << rep.learned_vocab_words << ",\n"
                << "  \"personal_head_enabled\": " << (rep.personal_head_enabled ? "true" : "false") << ",\n"
                << "  \"base_holdout_false_changes\": " << rep.base_holdout_false_changes << ",\n"
                << "  \"cand_holdout_false_changes\": " << rep.cand_holdout_false_changes << ",\n"
                << "  \"base_holdout_recoveries\": " << rep.base_holdout_recoveries << ",\n"
                << "  \"cand_holdout_recoveries\": " << rep.cand_holdout_recoveries << ",\n"
                << "  \"base_holdout_loglik\": " << rep.base_holdout_loglik << ",\n"
                << "  \"cand_holdout_loglik\": " << rep.cand_holdout_loglik << ",\n"
                << "  \"elapsed_ms\": " << rep.elapsed_ms << "\n"
                << "}\n";
        std::error_code rec_ec;
        const fs::path rec_tmp = dir / (std::string(kReceiptFile) + ".tmp");
        if (writeAndFsyncFile(rec_tmp, receipt.str())) {
            fs::rename(rec_tmp, dir / kReceiptFile, rec_ec);
        }
        fsyncDirectory(dir);
    };

    const HoldoutMetrics base_m = evaluateEvents(baseline_engine, eval_holdout);
    if (checkAbort()) return rep;

    auto meanLogLik = [](const HoldoutMetrics& m) -> double {
        return m.scored_groups > 0 ? (m.sum_loglik / static_cast<double>(m.scored_groups)) : 0.0;
    };
    const double base_ll = meanLogLik(base_m);

    bool promote = false;
    bool promote_ranker_head = false;
    HoldoutMetrics chosen_m;
    double chosen_ll = base_ll;

    if (candidate_head_trained) {
        const HoldoutMetrics head_m = evaluateEvents(candidate_engine, eval_holdout);
        if (checkAbort()) return rep;
        const double head_ll = meanLogLik(head_m);
        const bool no_fc_reg = (head_m.false_changes <= base_m.false_changes);
        const bool no_rec_reg = (head_m.recoveries >= base_m.recoveries);
        const bool strict_imp =
            (head_m.false_changes < base_m.false_changes) ||
            (head_m.recoveries > base_m.recoveries) ||
            (head_ll > base_ll + 0.015);
        chosen_m = head_m;
        chosen_ll = head_ll;
        if (no_fc_reg && no_rec_reg && strict_imp) {
            promote = true;
            promote_ranker_head = true;
        } else {
            // Drop candidate personal head and evaluate decoupled spatial + learned vocab only
            candidate_engine.loadRankerWeights(base_ranker_json);
            rep.personal_head_enabled = false;
        }
    }

    if (!promote) {
        const HoldoutMetrics decoupled_m = evaluateEvents(candidate_engine, eval_holdout);
        if (checkAbort()) return rep;
        const double decoupled_ll = meanLogLik(decoupled_m);
        const bool no_fc_reg = (decoupled_m.false_changes <= base_m.false_changes);
        const bool no_rec_reg = (decoupled_m.recoveries >= base_m.recoveries);
        const bool strict_imp =
            (decoupled_m.false_changes < base_m.false_changes) ||
            (decoupled_m.recoveries > base_m.recoveries) ||
            (decoupled_ll > base_ll + 0.015);

        const std::string existing_vocab = readFileText(dir / kLearnedVocabFile);
        const bool vocab_changed = !promoted_words.empty() && (vocab_tsv.str() != existing_vocab);
        const bool safe_decoupled_update = vocab_changed && (decoupled_ll >= base_ll - 1e-4);

        chosen_m = decoupled_m;
        chosen_ll = decoupled_ll;
        if (no_fc_reg && no_rec_reg && (strict_imp || safe_decoupled_update)) {
            promote = true;
            promote_ranker_head = false;
        }
    }

    rep.holdout_keep_events = base_m.keep_total;
    rep.holdout_correct_events = base_m.correct_total;
    rep.base_holdout_false_changes = base_m.false_changes;
    rep.cand_holdout_false_changes = chosen_m.false_changes;
    rep.base_holdout_recoveries = base_m.recoveries;
    rep.cand_holdout_recoveries = chosen_m.recoveries;
    rep.base_holdout_loglik = base_ll;
    rep.cand_holdout_loglik = chosen_ll;
    rep.personal_head_enabled = promote_ranker_head;

    if (!promote) {
        rep.status = PersonalizeStatus::RejectedByHoldout;
        rep.elapsed_ms = elapsedMs();
        writeReceipt("rejected_by_holdout");
        std::ostringstream msg;
        msg << "rejected_by_holdout: false_changes " << base_m.false_changes << "->" << chosen_m.false_changes
            << ", recoveries " << base_m.recoveries << "->" << chosen_m.recoveries
            << ", loglik " << std::fixed << std::setprecision(4)
            << rep.base_holdout_loglik << "->" << rep.cand_holdout_loglik;
        rep.summary = msg.str();
        return rep;
    }

    // Final abort check immediately prior to atomic disk commit
    if (checkAbort()) return rep;

    // 5. Atomic multi-file staging (.tmp + fsync -> txn marker -> .last_good backup -> atomic rename -> unlink marker)
    //    When promoting decoupled vocab/spatial only (`!promote_ranker_head`), preserve existing
    //    c3_ranker_weights.json state (do not shadow compiled-in C3 defaults if absent).
    std::vector<std::pair<const char*, std::string>> staged_payloads = {
        {kLearnedVocabFile, vocab_tsv.str()},
        {kSpatialD0File, candidate_engine.exportSpatialCalibration(0)},
        {kSpatialD1File, candidate_engine.exportSpatialCalibration(1)},
    };
    if (promote_ranker_head || fs::is_regular_file(dir / kRankerWeightsFile)) {
        staged_payloads.emplace_back(kRankerWeightsFile, candidate_engine.exportRankerWeights());
    }

    std::error_code ec;
    for (const auto& item : staged_payloads) {
        const fs::path tmp_p = dir / (std::string(item.first) + ".tmp");
        if (!writeAndFsyncFile(tmp_p, item.second)) {
            for (const auto& cleanup : staged_payloads) {
                fs::remove(dir / (std::string(cleanup.first) + ".tmp"), ec);
            }
            rep.status = PersonalizeStatus::IoOrAssetError;
            rep.elapsed_ms = elapsedMs();
            rep.summary = std::string("error: failed staging ") + item.first;
            return rep;
        }
    }

    // Snapshot current live files to `.last_good` (or `.last_good.absent`) before touching live paths
    for (const char* name : kManagedFiles) {
        const fs::path live = dir / name;
        const fs::path bak = dir / (std::string(name) + ".last_good");
        const fs::path absent = dir / (std::string(name) + ".last_good.absent");
        fs::remove(bak, ec);
        fs::remove(absent, ec);
        if (fs::is_regular_file(live)) {
            bool ok = false;
            std::string prev = readFileText(live, &ok);
            if (!ok || !writeAndFsyncFile(bak, prev)) {
                rep.status = PersonalizeStatus::IoOrAssetError;
                rep.elapsed_ms = elapsedMs();
                rep.summary = std::string("error: failed snapshotting .last_good for ") + name;
                return rep;
            }
        } else {
            if (!writeAndFsyncFile(absent, "ABSENT\n")) {
                rep.status = PersonalizeStatus::IoOrAssetError;
                rep.elapsed_ms = elapsedMs();
                rep.summary = std::string("error: failed writing .last_good.absent for ") + name;
                return rep;
            }
        }
    }

    const fs::path marker = dir / kTxnMarkerFile;
    if (!writeAndFsyncFile(marker, "COMMIT_IN_PROGRESS\n")) {
        rep.status = PersonalizeStatus::IoOrAssetError;
        rep.elapsed_ms = elapsedMs();
        rep.summary = "error: failed writing transaction marker";
        return rep;
    }
    fsyncDirectory(dir);

    for (const auto& item : staged_payloads) {
        const fs::path tmp_p = dir / (std::string(item.first) + ".tmp");
        const fs::path live_p = dir / item.first;
        fs::rename(tmp_p, live_p, ec);
        if (ec) {
            // Immediate atomic rollback on rename failure
            (void)recoverIfInterrupted(cfg.state_dir);
            rep.status = PersonalizeStatus::IoOrAssetError;
            rep.elapsed_ms = elapsedMs();
            rep.summary = std::string("error: atomic rename failed for ") + item.first;
            return rep;
        }
    }

    fs::remove(marker, ec);
    rep.status = PersonalizeStatus::Promoted;
    rep.elapsed_ms = elapsedMs();

    // Write privacy-safe aggregate receipt (strictly counts & holdout metrics — zero user words or contexts!)
    writeReceipt("promoted");

    std::ostringstream msg;
    msg << "promoted: vocab=" << rep.learned_vocab_words
        << ", cal(d0=" << rep.calibrated_touches_d0 << ",d1=" << rep.calibrated_touches_d1 << ")"
        << ", head=" << (rep.personal_head_enabled ? "on" : "kept")
        << ", holdout_fc=" << rep.base_holdout_false_changes << "->" << rep.cand_holdout_false_changes
        << ", holdout_rec=" << rep.base_holdout_recoveries << "->" << rep.cand_holdout_recoveries;
    rep.summary = msg.str();
    return rep;
}

}  // namespace monolith
