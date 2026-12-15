#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

namespace {

constexpr int kIn = 20;
constexpr int kH1 = 64;
constexpr int kH2 = 16;

// Quality features wrt which candidate log-odds must be provably non-decreasing everywhere in R^20:
// f5: spatial_logp, f6: prior_vs_best_alt, f7: unigram_logp, f8: unigram_vs_raw, f18: lm_vs_raw, f19: lm_vs_max
constexpr bool isMonotoneQualityCol(int col) {
    return col == 5 || col == 6 || col == 7 || col == 8 || col == 18 || col == 19;
}

struct Group {
    int32_t pos_idx = -1;
    int32_t nolm_pos_idx = -1;
    float sample_w = 1.0f;
    std::vector<std::array<float, kIn>> feats_lm;
    std::vector<std::array<float, kIn>> feats_nolm;
};

// Difference-of-two-monotone-ReLU sub-networks projection inside [20 -> 64 -> 16 -> 1]:
// - Sub-network + (H1[0..31] -> H2[0..7]): w3 >= 0, w2 >= 0, w1[:, mono] >= 0
// - Sub-network - (H1[32..63] -> H2[8..15]): w3 <= 0, w2 >= 0, w1[:, mono] <= 0
// Preserves arbitrary (+/-) universal approximation over all 14 indicator/context features
// while guaranteeing d(raw_mlp)/d(x_col) >= 0 everywhere in R^20 for col in {5,6,7,8,18,19}.
void projectMonotone(std::vector<double>& w1, std::vector<double>& w2, std::vector<double>& w3) {
    for (int j = 0; j < kH1; ++j) {
        const size_t row1 = static_cast<size_t>(j) * kIn;
        for (int col = 0; col < kIn; ++col) {
            if (!isMonotoneQualityCol(col)) continue;
            if (j < 32) {
                if (w1[row1 + static_cast<size_t>(col)] < 0.0) w1[row1 + static_cast<size_t>(col)] = 0.0;
            } else {
                if (w1[row1 + static_cast<size_t>(col)] > 0.0) w1[row1 + static_cast<size_t>(col)] = 0.0;
            }
        }
    }
    for (int i = 0; i < kH2; ++i) {
        const size_t row2 = static_cast<size_t>(i) * kH1;
        for (int j = 0; j < kH1; ++j) {
            const bool same_half = (i < 8 && j < 32) || (i >= 8 && j >= 32);
            if (!same_half) {
                w2[row2 + static_cast<size_t>(j)] = 0.0;
            } else if (w2[row2 + static_cast<size_t>(j)] < 0.0) {
                w2[row2 + static_cast<size_t>(j)] = 0.0;
            }
        }
        if (i < 8) {
            if (w3[static_cast<size_t>(i)] < 0.0) w3[static_cast<size_t>(i)] = 0.0;
        } else {
            if (w3[static_cast<size_t>(i)] > 0.0) w3[static_cast<size_t>(i)] = 0.0;
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: monolith_train_c3_fast <in.bin> <out.bin> <epochs> <seed>\n";
        return 1;
    }
    std::ifstream ifs(argv[1], std::ios::binary);
    if (!ifs) return 1;
    const int epochs = std::atoi(argv[3]);
    const uint64_t seed = static_cast<uint64_t>(std::atoll(argv[4]));

    uint32_t n_groups = 0;
    ifs.read(reinterpret_cast<char*>(&n_groups), 4);
    std::vector<Group> groups(n_groups);
    for (uint32_t g = 0; g < n_groups; ++g) {
        uint32_t n_cands = 0;
        ifs.read(reinterpret_cast<char*>(&n_cands), 4);
        ifs.read(reinterpret_cast<char*>(&groups[g].pos_idx), 4);
        ifs.read(reinterpret_cast<char*>(&groups[g].nolm_pos_idx), 4);
        ifs.read(reinterpret_cast<char*>(&groups[g].sample_w), 4);
        groups[g].feats_lm.resize(n_cands);
        groups[g].feats_nolm.resize(n_cands);
        for (uint32_t c = 0; c < n_cands; ++c) {
            ifs.read(reinterpret_cast<char*>(groups[g].feats_lm[c].data()), kIn * sizeof(float));
            ifs.read(reinterpret_cast<char*>(groups[g].feats_nolm[c].data()), kIn * sizeof(float));
        }
    }

    std::mt19937_64 init_rng(seed);
    auto initVec = [&](size_t n, double scale) {
        std::normal_distribution<double> dist(0.0, scale);
        std::vector<double> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = dist(init_rng);
        return v;
    };

    auto w1 = initVec(kH1 * kIn, std::sqrt(2.0 / kIn));
    std::vector<double> b1(kH1, 0.05);
    auto w2 = initVec(kH2 * kH1, std::sqrt(2.0 / 32.0));
    std::vector<double> b2(kH2, 0.05);
    auto w3 = initVec(kH2, std::sqrt(1.0 / 8.0));
    for (int i = 0; i < kH2; ++i) {
        w3[static_cast<size_t>(i)] = (i < 8) ? std::fabs(w3[static_cast<size_t>(i)])
                                             : -std::fabs(w3[static_cast<size_t>(i)]);
        for (int j = 0; j < kH1; ++j) {
            w2[static_cast<size_t>(i) * kH1 + static_cast<size_t>(j)] =
                std::fabs(w2[static_cast<size_t>(i) * kH1 + static_cast<size_t>(j)]);
        }
    }
    double b3 = 0.0;
    projectMonotone(w1, w2, w3);

    std::vector<double> mw1(w1.size(), 0.0), vw1(w1.size(), 0.0);
    std::vector<double> mb1(b1.size(), 0.0), vb1(b1.size(), 0.0);
    std::vector<double> mw2(w2.size(), 0.0), vw2(w2.size(), 0.0);
    std::vector<double> mb2(b2.size(), 0.0), vb2(b2.size(), 0.0);
    std::vector<double> mw3(w3.size(), 0.0), vw3(w3.size(), 0.0);
    double mb3 = 0.0, vb3 = 0.0;
    int step = 0;

    std::mt19937_64 shuf_rng(seed + 101);
    std::mt19937_64 drop_rng(seed + 202);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    std::vector<size_t> order(groups.size());
    std::iota(order.begin(), order.end(), 0);
    const size_t batch_size = 64;
    const double wd = 2.0e-2;
    const double b1_adam = 0.9, b2_adam = 0.999, eps = 1e-8;

    for (int ep = 1; ep <= epochs; ++ep) {
        std::shuffle(order.begin(), order.end(), shuf_rng);
        double cos_f = 0.5 * (1.0 + std::cos(3.14159265358979323846 * (ep - 1) / std::max(1, epochs - 1)));
        double lr = 4e-4 + (3.5e-3 - 4e-4) * cos_f;
        double ep_loss = 0.0;
        int nb = 0;

        for (size_t b0 = 0; b0 < order.size(); b0 += batch_size) {
            size_t bend = std::min(order.size(), b0 + batch_size);
            std::vector<double> gw1(w1.size(), 0.0), gb1(b1.size(), 0.0);
            std::vector<double> gw2(w2.size(), 0.0), gb2(b2.size(), 0.0);
            std::vector<double> gw3(w3.size(), 0.0);
            double gb3 = 0.0;
            double batch_loss = 0.0;
            int n_used = 0;

            for (size_t bi = b0; bi < bend; ++bi) {
                const auto& grp = groups[order[bi]];
                if (grp.pos_idx < 0) continue;
                bool use_nolm = (u01(drop_rng) < 0.28);
                int eff_pos = use_nolm ? grp.nolm_pos_idx : grp.pos_idx;
                if (eff_pos < 0) continue;

                const size_t nc = grp.feats_lm.size();
                std::vector<double> logits(nc);
                std::vector<std::array<double, kH1>> h1s(nc);
                std::vector<std::array<double, kH2>> h2s(nc);
                double max_l = -1e30;

                for (size_t k = 0; k < nc; ++k) {
                    const auto& x = use_nolm ? grp.feats_nolm[k] : grp.feats_lm[k];
                    auto& h1 = h1s[k];
                    for (int i = 0; i < kH1; ++i) {
                        double acc = b1[i];
                        const size_t row = static_cast<size_t>(i) * kIn;
                        for (int j = 0; j < kIn; ++j) acc += w1[row + j] * x[j];
                        h1[i] = acc > 0.0 ? acc : 0.0;
                    }
                    auto& h2 = h2s[k];
                    double l = b3;
                    for (int i = 0; i < kH2; ++i) {
                        double acc = b2[i];
                        const size_t row = static_cast<size_t>(i) * kH1;
                        for (int j = 0; j < kH1; ++j) acc += w2[row + j] * h1[j];
                        h2[i] = acc > 0.0 ? acc : 0.0;
                        l += w3[i] * h2[i];
                    }
                    double raw_mlp = l;
                    if (x[0] > 0.5f) {
                        logits[k] = (x[17] > 0.5f) ? (raw_mlp + 4.0 * static_cast<double>(x[19])) : raw_mlp;
                    } else if (x[17] > 0.5f) {
                        logits[k] = (raw_mlp + 3.5 * static_cast<double>(x[6])) + 4.0 * static_cast<double>(x[19]);
                    } else if (x[2] > 0.5f) {
                        logits[k] = raw_mlp + 4.0 * static_cast<double>(x[6]);
                    } else {
                        logits[k] = 4.0 * static_cast<double>(x[6]);
                    }
                    if (logits[k] > max_l) max_l = logits[k];
                }

                double s_exp = 0.0;
                std::vector<double> probs(nc);
                for (size_t k = 0; k < nc; ++k) {
                    probs[k] = std::exp(logits[k] - max_l);
                    s_exp += probs[k];
                }
                for (size_t k = 0; k < nc; ++k) probs[k] /= s_exp;

                batch_loss -= grp.sample_w * std::log(std::max(probs[static_cast<size_t>(eff_pos)], 1e-12));
                ++n_used;

                for (size_t k = 0; k < nc; ++k) {
                    const auto& x = use_nolm ? grp.feats_nolm[k] : grp.feats_lm[k];
                    double d_out = grp.sample_w * (probs[k] - (static_cast<int>(k) == eff_pos ? 1.0 : 0.0));
                    double mlp_scale = 1.0;
                    if (x[0] <= 0.5f && x[17] <= 0.5f) {
                        mlp_scale = (x[2] > 0.5f) ? 1.0 : 0.0;
                    }
                    double dl = d_out * mlp_scale;
                    if (std::fabs(dl) < 1e-12) continue;
                    const auto& h1 = h1s[k];
                    const auto& h2 = h2s[k];
                    gb3 += dl;
                    std::array<double, kH1> dh1{};
                    for (int i = 0; i < kH2; ++i) {
                        if (h2[i] > 0.0) {
                            gw3[i] += dl * h2[i];
                            double dh2 = dl * w3[i];
                            gb2[i] += dh2;
                            const size_t row2 = static_cast<size_t>(i) * kH1;
                            for (int j = 0; j < kH1; ++j) {
                                if (h1[j] > 0.0) {
                                    gw2[row2 + j] += dh2 * h1[j];
                                    dh1[j] += dh2 * w2[row2 + j];
                                }
                            }
                        }
                    }
                    for (int j = 0; j < kH1; ++j) {
                        if (h1[j] > 0.0 && dh1[j] != 0.0) {
                            gb1[j] += dh1[j];
                            const size_t row1 = static_cast<size_t>(j) * kIn;
                            for (int col = 0; col < kIn; ++col) {
                                gw1[row1 + col] += dh1[j] * x[col];
                            }
                        }
                    }
                }
            }

            if (n_used == 0) continue;
            double inv_n = 1.0 / n_used;
            ++step;
            double bc1 = 1.0 - std::pow(b1_adam, step);
            double bc2 = 1.0 - std::pow(b2_adam, step);
            double step_lr = lr / bc1;

            auto upd = [&](std::vector<double>& p, const std::vector<double>& g,
                           std::vector<double>& m, std::vector<double>& v, bool use_wd) {
                for (size_t i = 0; i < p.size(); ++i) {
                    double gi = g[i] * inv_n;
                    m[i] = b1_adam * m[i] + (1.0 - b1_adam) * gi;
                    v[i] = b2_adam * v[i] + (1.0 - b2_adam) * gi * gi;
                    double denom = std::sqrt(v[i] / bc2) + eps;
                    if (use_wd) p[i] -= lr * wd * p[i];
                    p[i] -= step_lr * (m[i] / denom);
                }
            };
            upd(w1, gw1, mw1, vw1, true);
            upd(b1, gb1, mb1, vb1, false);
            upd(w2, gw2, mw2, vw2, true);
            upd(b2, gb2, mb2, vb2, false);
            upd(w3, gw3, mw3, vw3, true);
            double g3 = gb3 * inv_n;
            mb3 = b1_adam * mb3 + (1.0 - b1_adam) * g3;
            vb3 = b2_adam * vb3 + (1.0 - b2_adam) * g3 * g3;
            b3 -= step_lr * (mb3 / (std::sqrt(vb3 / bc2) + eps));

            projectMonotone(w1, w2, w3);

            ep_loss += batch_loss * inv_n;
            ++nb;
        }
        if (ep == 1 || ep == 10 || ep == 20 || ep == 30 || ep == epochs) {
            std::cout << "[fast-c++ epoch " << ep << "/" << epochs << "] loss=" << (ep_loss / std::max(1, nb))
                      << " lr=" << lr << "\n";
        }
    }

    std::ofstream ofs(argv[2], std::ios::binary);
    auto writeF32 = [&](const std::vector<double>& v) {
        for (double d : v) {
            float f = static_cast<float>(d);
            ofs.write(reinterpret_cast<const char*>(&f), sizeof(float));
        }
    };
    writeF32(w1);
    writeF32(b1);
    writeF32(w2);
    writeF32(b2);
    writeF32(w3);
    float fb3 = static_cast<float>(b3);
    ofs.write(reinterpret_cast<const char*>(&fb3), sizeof(float));
    return 0;
}
