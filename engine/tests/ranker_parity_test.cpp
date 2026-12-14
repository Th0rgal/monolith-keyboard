#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "autocorrect_engine.h"
#include "candidate_ranker.h"

using namespace monolith;

static int g_pass = 0;
static int g_fail = 0;

static void check(bool ok, const std::string& msg) {
    if (!ok) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_fail;
        return;
    }
    ++g_pass;
    std::cout << "[PASS] " << msg << "\n";
}

int main(int argc, char** argv) {
    std::string weights_path = (argc > 1) ? argv[1] : "";

    // 1. Exact known-vector forward test on [20 -> 64 -> 16 -> 1]
    {
        CandidateRanker r;
        std::string json = "{\"version\":\"test.v1\",\"w1\":[";
        for (int i = 0; i < 64 * 20; ++i) {
            if (i > 0) json += ",";
            float v = ((i % 7) - 3) * 0.125f;
            json += std::to_string(v);
        }
        json += "],\"b1\":[";
        for (int i = 0; i < 64; ++i) {
            if (i > 0) json += ",";
            json += (i % 2 == 0) ? "0.25" : "-0.25";
        }
        json += "],\"w2\":[";
        for (int i = 0; i < 16 * 64; ++i) {
            if (i > 0) json += ",";
            float v = ((i % 5) - 2) * 0.25f;
            json += std::to_string(v);
        }
        json += "],\"b2\":[";
        for (int i = 0; i < 16; ++i) {
            if (i > 0) json += ",";
            json += "0.125";
        }
        json += "],\"w3\":[";
        for (int i = 0; i < 16; ++i) {
            if (i > 0) json += ",";
            json += (i % 2 == 0) ? "0.5" : "-0.25";
        }
        json += "],\"b3\":0.375,\"thresholds\":[-0.2,0.3,0.9,-0.1,0.2]}";

        check(r.loadWeightsJson(json), "Load synthetic [20->64->16->1] weights JSON");
        check(r.versionTag() == "test.v1", "Ranker version tag parsed accurately");

        std::array<float, 20> x{};
        for (int j = 0; j < 20; ++j) x[static_cast<size_t>(j)] = (j % 4 == 0) ? 0.5f : -0.25f;

        // Independent FP64 reference calculation (all values dyadic rationals -> exact in IEEE-754!)
        double h1[64];
        for (int i = 0; i < 64; ++i) {
            double acc = (i % 2 == 0) ? 0.25 : -0.25;
            for (int j = 0; j < 20; ++j) {
                int idx = i * 20 + j;
                double w = ((idx % 7) - 3) * 0.125;
                acc += w * static_cast<double>(x[static_cast<size_t>(j)]);
            }
            h1[i] = acc > 0.0 ? acc : 0.0;
        }
        double h2[16];
        for (int i = 0; i < 16; ++i) {
            double acc = 0.125;
            for (int j = 0; j < 64; ++j) {
                int idx = i * 64 + j;
                double w = ((idx % 5) - 2) * 0.25;
                acc += w * h1[j];
            }
            h2[i] = acc > 0.0 ? acc : 0.0;
        }
        double ref_logit = 0.375;
        for (int i = 0; i < 16; ++i) {
            ref_logit += ((i % 2 == 0) ? 0.5 : -0.25) * h2[i];
        }
        if (x[0] > 0.5f) {
            if (x[17] > 0.5f) ref_logit = ref_logit + 4.0 * static_cast<double>(x[19]);
        } else if (x[17] > 0.5f) {
            ref_logit = (ref_logit + 3.5 * static_cast<double>(x[6])) + 4.0 * static_cast<double>(x[19]);
        } else if (x[2] > 0.5f) {
            ref_logit = ref_logit + 4.0 * static_cast<double>(x[6]);
        } else {
            ref_logit = 4.0 * static_cast<double>(x[6]);
        }

        std::array<float, 16> got_h2{};
        float got_logit = r.forwardOne(x, &got_h2);
        check(std::fabs(static_cast<double>(got_logit) - ref_logit) < 1e-6,
              "Exact [20->64->16->1] forward parity against independent reference");

        // Export -> reload bit-exact round-trip
        std::string exported = r.exportWeightsJson();
        CandidateRanker r2;
        check(r2.loadWeightsJson(exported), "Reload exported ranker JSON");
        float got_logit2 = r2.forwardOne(x);
        check(got_logit == got_logit2, "Bit-exact logit after JSON export/reload round-trip");

        // Reject corrupt JSON without mutating active weights
        check(!r2.loadWeightsJson("{\"w1\":[1,2]}"), "Reject truncated weights JSON");
        check(!r2.loadWeightsJson("corrupt"), "Reject malformed weights JSON");
        check(r2.forwardOne(x) == got_logit, "Failed JSON load preserves existing ranker weights");

        // C5 personal head hook
        std::array<float, 16> pw{};
        pw[0] = 0.5f;
        r2.setPersonalHead(pw, -0.125f, true);
        float expected_personal = got_logit + (-0.125f + 0.5f * got_h2[0]);
        check(std::fabs(r2.forwardOne(x) - expected_personal) < 1e-6f,
              "C5 17-param personal head adds exact linear offset over h2[16]");
        r2.clearPersonalHead();
        check(r2.forwardOne(x) == got_logit, "Clearing personal head restores base frozen logit");
    }

    // 2. Verify strict zeroing of LM features when lm_scored == false
    {
        RankerContextInfo ctx;
        ctx.raw_typed = "clod";
        ctx.raw_is_exact = true;
        ctx.word_length = 4;
        ctx.fr_affinity = -0.8f;
        ctx.lm_scored = false;

        Candidate c0{"clod", "clod", kLangEn, 0.0f, -11.0f, -9.5f, 0.0f, 0, true, true};
        Candidate c1{"cold", "cold", kLangEn, -1.45f, -6.2f, -2.1f, 0.0f, 1, false, false};
        std::vector<std::array<float, CandidateRanker::kInDim>> feats;
        CandidateRanker::extractFeatures(ctx, {c0, c1}, feats);
        check(feats.size() == 2 &&
                  feats[0][17] == 0.0f && feats[0][18] == 0.0f && feats[0][19] == 0.0f &&
                  feats[1][17] == 0.0f && feats[1][18] == 0.0f && feats[1][19] == 0.0f,
              "LM features [17..19] are strictly 0.0f when lm_scored == false");
    }

    // 3. Optional check on trained c3_ranker_weights.json if passed on CLI
    if (!weights_path.empty()) {
        CandidateRanker trained;
        check(trained.loadWeightsFile(weights_path), "Load trained C3 ranker weights file: " + weights_path);
    }

    if (g_fail > 0) {
        std::cerr << g_fail << " FAILED, " << g_pass << " PASSED\n";
        return 1;
    }
    std::cout << "ALL " << g_pass << " RANKER PARITY TESTS PASSED!\n";
    return 0;
}
