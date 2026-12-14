#include "linfer_scorer.h"

#include "normalization.h"
#include "sha256.h"

#include <unicode/uchar.h>
#include <unicode/utf8.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace monolith {

namespace {

constexpr uint32_t kLinferMagicLo = 0x4E41454Cu;  // "LEAN"
constexpr uint32_t kLinferMagicHi = 0x52464E49u;  // "INFR"
constexpr uint32_t kLinferVersion = 2u;
constexpr uint32_t kFmtHq8Tile = 3u;
constexpr uint32_t kFmtF32 = 6u;

constexpr uint32_t kVocabSize = 16384u;
constexpr uint32_t kHiddenDim = 512u;
constexpr uint32_t kNumQHeads = 8u;
constexpr uint32_t kNumKvHeads = 4u;
constexpr uint32_t kHeadDim = 64u;
constexpr uint32_t kKvDim = kNumKvHeads * kHeadDim;  // 256
constexpr uint32_t kIntermDim = 1536u;
constexpr uint32_t kMaxSeqCap = 256u;
constexpr size_t kMaxCandidates = 12u;
constexpr float kRmsEps = 1e-5f;
constexpr float kRopeTheta = 10000.0f;

inline uint16_t readU16LE(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t readU32LE(const uint8_t* p) {
    return static_cast<uint32_t>(readU16LE(p)) | (static_cast<uint32_t>(readU16LE(p + 2)) << 16);
}

inline uint64_t readU64LE(const uint8_t* p) {
    return static_cast<uint64_t>(readU32LE(p)) | (static_cast<uint64_t>(readU32LE(p + 4)) << 32);
}

inline float fp16ToF32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t em = h & 0x7FFFu;
    uint32_t bits = 0;
    if (em >= 0x0400u && em < 0x7C00u) {
        bits = sign | ((em + 0x1C000u) << 13);
    } else if (em == 0u) {
        bits = sign;
    } else if (em >= 0x7C00u) {
        bits = sign | 0x7F800000u | ((em & 0x3FFu) << 13);
    } else {
        uint32_t e = 113u, m = em;
        while ((m & 0x400u) == 0u) {
            m <<= 1;
            --e;
        }
        bits = sign | (e << 23) | ((m & 0x3FFu) << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

struct VaBankEntry {
    uint32_t bank_id = 0;
    uint32_t residency = 0;
    uint32_t first_layer = 0;
    uint32_t last_layer = 0;
    uint64_t host_offset = 0;
    uint64_t total_bytes = 0;
};

struct TensorDirEntry {
    std::string name;
    uint32_t layer_idx = 0;
    uint16_t fmt_tag = 0;
    uint32_t had_block = 0;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t bank_id = 0;
    uint64_t in_bank_offset = 0;
    uint64_t byte_len = 0;
    uint32_t payload_crc32 = 0;
    uint64_t file_offset = 0;
};

uint64_t expectedTiledBytes(uint16_t fmt_tag, uint32_t rows, uint32_t cols) {
    if (rows == 0 || cols == 0) return 0;
    if (fmt_tag == kFmtF32) {
        uint64_t raw = static_cast<uint64_t>(rows) * cols * 4ULL;
        return ((raw + 127ULL) / 128ULL) * 128ULL;
    }
    if (fmt_tag == kFmtHq8Tile) {
        uint64_t r64 = (static_cast<uint64_t>(rows) + 63ULL) / 64ULL;
        uint64_t c64 = (static_cast<uint64_t>(cols) + 63ULL) / 64ULL;
        return r64 * c64 * 4224ULL;
    }
    return 0;
}

struct LinearWeight {
    uint32_t rows = 0;
    uint32_t cols = 0;
    bool is_hq8 = false;
    std::vector<float> f32;
    std::vector<int8_t> q8;
    std::vector<float> scales;

    void unpackFrom(const uint8_t* payload, uint16_t fmt_tag, uint32_t r, uint32_t c) {
        rows = r;
        cols = c;
        if (fmt_tag == kFmtF32) {
            is_hq8 = false;
            q8.clear();
            scales.clear();
            f32.resize(static_cast<size_t>(r) * c);
            std::memcpy(f32.data(), payload, f32.size() * sizeof(float));
            return;
        }
        // HQ8 64x64 super-tile: 64 groups * 64 B (8 LSB bit-planes x 8 B) = 4096 B planes + 128 B FP16 scales
        is_hq8 = true;
        f32.clear();
        const uint32_t col_tiles = c / 64u;
        q8.resize(static_cast<size_t>(r) * c);
        scales.resize(static_cast<size_t>(r) * col_tiles);

        for (uint32_t row = 0; row < r; ++row) {
            const uint32_t rt = row / 64u;
            const uint32_t lr = row % 64u;
            for (uint32_t cg = 0; cg < col_tiles; ++cg) {
                const uint8_t* st = payload + static_cast<size_t>(rt * col_tiles + cg) * 4224u;
                const uint8_t* gp = st + lr * 64u;
                const uint16_t sb = readU16LE(st + 4096u + lr * 2u);
                scales[static_cast<size_t>(row) * col_tiles + cg] = fp16ToF32(sb);

                int8_t* dst = q8.data() + static_cast<size_t>(row) * c + cg * 64u;
                for (uint32_t b = 0; b < 8u; ++b) {
                    for (uint32_t j = 0; j < 8u; ++j) {
                        uint32_t code = 0;
                        for (uint32_t p = 0; p < 8u; ++p) {
                            code |= ((static_cast<uint32_t>(gp[8u * p + b]) >> j) & 1u) << p;
                        }
                        dst[8u * b + j] = static_cast<int8_t>(static_cast<int>(code) - 128);
                    }
                }
            }
        }
    }

    void extractRow(uint32_t row, float* dst) const {
        if (!is_hq8) {
            std::memcpy(dst, f32.data() + static_cast<size_t>(row) * cols, cols * sizeof(float));
            return;
        }
        const uint32_t col_tiles = cols / 64u;
        const int8_t* qw = q8.data() + static_cast<size_t>(row) * cols;
        const float* sc = scales.data() + static_cast<size_t>(row) * col_tiles;
        for (uint32_t cg = 0; cg < col_tiles; ++cg) {
            const float s = sc[cg];
            const int8_t* gq = qw + cg * 64u;
            float* gd = dst + cg * 64u;
            for (uint32_t j = 0; j < 64u; ++j) {
                gd[j] = s * static_cast<float>(gq[j]);
            }
        }
    }
};

struct LayerWeights {
    std::vector<float> input_norm;
    std::vector<float> post_attn_norm;
    LinearWeight q_proj;
    LinearWeight k_proj;
    LinearWeight v_proj;
    LinearWeight o_proj;
    LinearWeight gate_proj;
    LinearWeight up_proj;
    LinearWeight down_proj;
};

class WorkerPool {
public:
    explicit WorkerPool(int n_threads = 1) { resize(n_threads); }
    ~WorkerPool() { shutdown(); }

    void resize(int n_threads) {
        shutdown();
        num_threads_ = std::clamp(n_threads, 1, 6);
        if (num_threads_ <= 1) return;
        stop_ = false;
        gen_ = 0;
        active_workers_ = 0;
        const int extra = num_threads_ - 1;
        workers_.reserve(static_cast<size_t>(extra));
        for (int i = 1; i <= extra; ++i) {
            workers_.emplace_back([this, i]() { workerLoop(i); });
        }
    }

    void shutdown() {
        if (workers_.empty()) {
            num_threads_ = 1;
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        work_cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
        num_threads_ = 1;
    }

    int numThreads() const { return num_threads_; }

    void parallelRows(uint32_t total_rows, bool enable_mt, const std::function<void(uint32_t, uint32_t)>& fn) {
        if (!enable_mt || num_threads_ <= 1 || total_rows < static_cast<uint32_t>(num_threads_ * 4)) {
            fn(0, total_rows);
            return;
        }
        const uint32_t nth = static_cast<uint32_t>(num_threads_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            task_ = &fn;
            total_rows_ = total_rows;
            active_nth_ = nth;
            remaining_ = static_cast<int>(workers_.size());
            ++gen_;
        }
        work_cv_.notify_all();

        const uint32_t per = (total_rows + nth - 1u) / nth;
        const uint32_t r1 = std::min(total_rows, per);
        if (0 < r1) fn(0, r1);

        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [this]() { return remaining_ == 0; });
        task_ = nullptr;
    }

private:
    void workerLoop(int tid) {
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lk(mu_);
        while (true) {
            work_cv_.wait(lk, [this, seen]() { return stop_ || gen_ != seen; });
            if (stop_) return;
            seen = gen_;
            const auto* fn = task_;
            const uint32_t rows = total_rows_;
            const uint32_t nth = active_nth_;
            lk.unlock();

            if (fn && static_cast<uint32_t>(tid) < nth) {
                const uint32_t per = (rows + nth - 1u) / nth;
                const uint32_t r0 = static_cast<uint32_t>(tid) * per;
                const uint32_t r1 = std::min(rows, r0 + per);
                if (r0 < r1) (*fn)(r0, r1);
            }

            lk.lock();
            if (--remaining_ == 0) done_cv_.notify_one();
        }
    }

    int num_threads_ = 1;
    std::mutex mu_;
    std::condition_variable work_cv_;
    std::condition_variable done_cv_;
    bool stop_ = false;
    uint64_t gen_ = 0;
    int active_workers_ = 0;
    int remaining_ = 0;
    uint32_t total_rows_ = 0;
    uint32_t active_nth_ = 1;
    const std::function<void(uint32_t, uint32_t)>* task_ = nullptr;
    std::vector<std::thread> workers_;
};

void rmsNormBatch(const float* x, const float* w, uint32_t m_tokens, uint32_t dim, float* out) {
    for (uint32_t m = 0; m < m_tokens; ++m) {
        const float* xm = x + static_cast<size_t>(m) * dim;
        float* ym = out + static_cast<size_t>(m) * dim;
        float ss = 0.0f;
#if defined(__aarch64__)
        float32x4_t vacc = vdupq_n_f32(0.0f);
        uint32_t i = 0;
        for (; i + 4 <= dim; i += 4) {
            float32x4_t vx = vld1q_f32(xm + i);
            vacc = vfmaq_f32(vacc, vx, vx);
        }
        ss = vaddvq_f32(vacc);
        for (; i < dim; ++i) ss += xm[i] * xm[i];
#else
        for (uint32_t i = 0; i < dim; ++i) ss += xm[i] * xm[i];
#endif
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + kRmsEps);
        for (uint32_t i = 0; i < dim; ++i) {
            ym[i] = (xm[i] * inv) * w[i];
        }
    }
}

void linearForward(const LinearWeight& w, const float* x, uint32_t m_tokens, float* y, WorkerPool& pool) {
    const uint32_t rows = w.rows;
    const uint32_t cols = w.cols;
    const bool use_mt = (static_cast<uint64_t>(rows) * cols * m_tokens) >= 131072ULL;

    if (!w.is_hq8) {
        pool.parallelRows(rows, use_mt, [&](uint32_t r0, uint32_t r1) {
            for (uint32_t r = r0; r < r1; ++r) {
                const float* wr = w.f32.data() + static_cast<size_t>(r) * cols;
                for (uint32_t m = 0; m < m_tokens; ++m) {
                    const float* xm = x + static_cast<size_t>(m) * cols;
                    float acc = 0.0f;
#if defined(__aarch64__)
                    float32x4_t v0 = vdupq_n_f32(0.0f);
                    float32x4_t v1 = vdupq_n_f32(0.0f);
                    float32x4_t v2 = vdupq_n_f32(0.0f);
                    float32x4_t v3 = vdupq_n_f32(0.0f);
                    uint32_t k = 0;
                    for (; k + 16 <= cols; k += 16) {
                        v0 = vfmaq_f32(v0, vld1q_f32(wr + k), vld1q_f32(xm + k));
                        v1 = vfmaq_f32(v1, vld1q_f32(wr + k + 4), vld1q_f32(xm + k + 4));
                        v2 = vfmaq_f32(v2, vld1q_f32(wr + k + 8), vld1q_f32(xm + k + 8));
                        v3 = vfmaq_f32(v3, vld1q_f32(wr + k + 12), vld1q_f32(xm + k + 12));
                    }
                    acc = vaddvq_f32(vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3)));
                    for (; k < cols; ++k) acc += wr[k] * xm[k];
#else
                    for (uint32_t k = 0; k < cols; ++k) acc += wr[k] * xm[k];
#endif
                    y[static_cast<size_t>(m) * rows + r] = acc;
                }
            }
        });
        return;
    }

    const uint32_t col_tiles = cols / 64u;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    // Dynamic per-64-group int8 activation quantization for ARMv8.2+ SDOT (`vdotq_s32`):
    // quantizes `x` once (`m_tokens * cols`) and executes 4 x `vdotq_s32` per 64-weight group.
    std::vector<int8_t> x_q8(static_cast<size_t>(m_tokens) * cols);
    std::vector<float> x_scales(static_cast<size_t>(m_tokens) * col_tiles);
    for (uint32_t m = 0; m < m_tokens; ++m) {
        const float* xm = x + static_cast<size_t>(m) * cols;
        int8_t* qm = x_q8.data() + static_cast<size_t>(m) * cols;
        float* sm = x_scales.data() + static_cast<size_t>(m) * col_tiles;
        for (uint32_t cg = 0; cg < col_tiles; ++cg) {
            const float* gx = xm + cg * 64u;
            float32x4_t vmax = vdupq_n_f32(0.0f);
            for (uint32_t off = 0; off < 64u; off += 16u) {
                vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(gx + off)));
                vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(gx + off + 4)));
                vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(gx + off + 8)));
                vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(gx + off + 12)));
            }
            const float amax = vmaxvq_f32(vmax);
            if (amax == 0.0f) {
                sm[cg] = 0.0f;
                std::memset(qm + cg * 64u, 0, 64u);
                continue;
            }
            const float sc = amax / 127.0f;
            const float inv_sc = 127.0f / amax;
            sm[cg] = sc;
            float32x4_t vinv = vdupq_n_f32(inv_sc);
            int8_t* gq = qm + cg * 64u;
            for (uint32_t off = 0; off < 64u; off += 16u) {
                int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(gx + off), vinv));
                int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(gx + off + 4), vinv));
                int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(gx + off + 8), vinv));
                int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(gx + off + 12), vinv));
                int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                vst1q_s8(gq + off, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
            }
        }
    }

    pool.parallelRows(rows, use_mt, [&](uint32_t r0, uint32_t r1) {
        for (uint32_t r = r0; r < r1; ++r) {
            const int8_t* qr = w.q8.data() + static_cast<size_t>(r) * cols;
            const float* sr = w.scales.data() + static_cast<size_t>(r) * col_tiles;

            uint32_t m = 0;
            for (; m + 4 <= m_tokens; m += 4) {
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                const int8_t* x0 = x_q8.data() + static_cast<size_t>(m) * cols;
                const int8_t* x1 = x_q8.data() + static_cast<size_t>(m + 1) * cols;
                const int8_t* x2 = x_q8.data() + static_cast<size_t>(m + 2) * cols;
                const int8_t* x3 = x_q8.data() + static_cast<size_t>(m + 3) * cols;
                const float* xs0 = x_scales.data() + static_cast<size_t>(m) * col_tiles;
                const float* xs1 = x_scales.data() + static_cast<size_t>(m + 1) * col_tiles;
                const float* xs2 = x_scales.data() + static_cast<size_t>(m + 2) * col_tiles;
                const float* xs3 = x_scales.data() + static_cast<size_t>(m + 3) * col_tiles;

                for (uint32_t cg = 0; cg < col_tiles; ++cg) {
                    const int8_t* gq = qr + cg * 64u;
                    const uint32_t k = cg * 64u;
                    int8x16_t w0 = vld1q_s8(gq);
                    int8x16_t w1 = vld1q_s8(gq + 16);
                    int8x16_t w2 = vld1q_s8(gq + 32);
                    int8x16_t w3 = vld1q_s8(gq + 48);

                    int32x4_t d0 = vdupq_n_s32(0), d1 = vdupq_n_s32(0);
                    int32x4_t d2 = vdupq_n_s32(0), d3 = vdupq_n_s32(0);

                    d0 = vdotq_s32(d0, w0, vld1q_s8(x0 + k));
                    d0 = vdotq_s32(d0, w1, vld1q_s8(x0 + k + 16));
                    d0 = vdotq_s32(d0, w2, vld1q_s8(x0 + k + 32));
                    d0 = vdotq_s32(d0, w3, vld1q_s8(x0 + k + 48));

                    d1 = vdotq_s32(d1, w0, vld1q_s8(x1 + k));
                    d1 = vdotq_s32(d1, w1, vld1q_s8(x1 + k + 16));
                    d1 = vdotq_s32(d1, w2, vld1q_s8(x1 + k + 32));
                    d1 = vdotq_s32(d1, w3, vld1q_s8(x1 + k + 48));

                    d2 = vdotq_s32(d2, w0, vld1q_s8(x2 + k));
                    d2 = vdotq_s32(d2, w1, vld1q_s8(x2 + k + 16));
                    d2 = vdotq_s32(d2, w2, vld1q_s8(x2 + k + 32));
                    d2 = vdotq_s32(d2, w3, vld1q_s8(x2 + k + 48));

                    d3 = vdotq_s32(d3, w0, vld1q_s8(x3 + k));
                    d3 = vdotq_s32(d3, w1, vld1q_s8(x3 + k + 16));
                    d3 = vdotq_s32(d3, w2, vld1q_s8(x3 + k + 32));
                    d3 = vdotq_s32(d3, w3, vld1q_s8(x3 + k + 48));

                    const float ws = sr[cg];
                    acc0 += (ws * xs0[cg]) * static_cast<float>(vaddvq_s32(d0));
                    acc1 += (ws * xs1[cg]) * static_cast<float>(vaddvq_s32(d1));
                    acc2 += (ws * xs2[cg]) * static_cast<float>(vaddvq_s32(d2));
                    acc3 += (ws * xs3[cg]) * static_cast<float>(vaddvq_s32(d3));
                }
                y[static_cast<size_t>(m) * rows + r] = acc0;
                y[static_cast<size_t>(m + 1) * rows + r] = acc1;
                y[static_cast<size_t>(m + 2) * rows + r] = acc2;
                y[static_cast<size_t>(m + 3) * rows + r] = acc3;
            }
            for (; m < m_tokens; ++m) {
                const int8_t* xm = x_q8.data() + static_cast<size_t>(m) * cols;
                const float* xsm = x_scales.data() + static_cast<size_t>(m) * col_tiles;
                float acc = 0.0f;
                for (uint32_t cg = 0; cg < col_tiles; ++cg) {
                    const int8_t* gq = qr + cg * 64u;
                    const int8_t* gx = xm + cg * 64u;
                    int32x4_t d = vdupq_n_s32(0);
                    d = vdotq_s32(d, vld1q_s8(gq), vld1q_s8(gx));
                    d = vdotq_s32(d, vld1q_s8(gq + 16), vld1q_s8(gx + 16));
                    d = vdotq_s32(d, vld1q_s8(gq + 32), vld1q_s8(gx + 32));
                    d = vdotq_s32(d, vld1q_s8(gq + 48), vld1q_s8(gx + 48));
                    acc += (sr[cg] * xsm[cg]) * static_cast<float>(vaddvq_s32(d));
                }
                y[static_cast<size_t>(m) * rows + r] = acc;
            }
        }
    });
    return;
#endif

    pool.parallelRows(rows, use_mt, [&](uint32_t r0, uint32_t r1) {
        for (uint32_t r = r0; r < r1; ++r) {
            const int8_t* qr = w.q8.data() + static_cast<size_t>(r) * cols;
            const float* sr = w.scales.data() + static_cast<size_t>(r) * col_tiles;

            uint32_t m = 0;
#if defined(__aarch64__)
            for (; m + 4 <= m_tokens; m += 4) {
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                const float* x0 = x + static_cast<size_t>(m) * cols;
                const float* x1 = x + static_cast<size_t>(m + 1) * cols;
                const float* x2 = x + static_cast<size_t>(m + 2) * cols;
                const float* x3 = x + static_cast<size_t>(m + 3) * cols;
                for (uint32_t cg = 0; cg < col_tiles; ++cg) {
                    const int8_t* gq = qr + cg * 64u;
                    const float sc = sr[cg];
                    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                    for (uint32_t off = 0; off < 64u; off += 16u) {
                        int8x16_t b16 = vld1q_s8(gq + off);
                        int16x8_t lo8 = vmovl_s8(vget_low_s8(b16));
                        int16x8_t hi8 = vmovl_s8(vget_high_s8(b16));
                        float32x4_t w0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo8)));
                        float32x4_t w1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo8)));
                        float32x4_t w2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi8)));
                        float32x4_t w3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi8)));
                        const uint32_t k = cg * 64u + off;

                        a0 = vfmaq_f32(a0, w0, vld1q_f32(x0 + k));
                        a0 = vfmaq_f32(a0, w1, vld1q_f32(x0 + k + 4));
                        a0 = vfmaq_f32(a0, w2, vld1q_f32(x0 + k + 8));
                        a0 = vfmaq_f32(a0, w3, vld1q_f32(x0 + k + 12));

                        a1 = vfmaq_f32(a1, w0, vld1q_f32(x1 + k));
                        a1 = vfmaq_f32(a1, w1, vld1q_f32(x1 + k + 4));
                        a1 = vfmaq_f32(a1, w2, vld1q_f32(x1 + k + 8));
                        a1 = vfmaq_f32(a1, w3, vld1q_f32(x1 + k + 12));

                        a2 = vfmaq_f32(a2, w0, vld1q_f32(x2 + k));
                        a2 = vfmaq_f32(a2, w1, vld1q_f32(x2 + k + 4));
                        a2 = vfmaq_f32(a2, w2, vld1q_f32(x2 + k + 8));
                        a2 = vfmaq_f32(a2, w3, vld1q_f32(x2 + k + 12));

                        a3 = vfmaq_f32(a3, w0, vld1q_f32(x3 + k));
                        a3 = vfmaq_f32(a3, w1, vld1q_f32(x3 + k + 4));
                        a3 = vfmaq_f32(a3, w2, vld1q_f32(x3 + k + 8));
                        a3 = vfmaq_f32(a3, w3, vld1q_f32(x3 + k + 12));
                    }
                    acc0 += sc * vaddvq_f32(a0);
                    acc1 += sc * vaddvq_f32(a1);
                    acc2 += sc * vaddvq_f32(a2);
                    acc3 += sc * vaddvq_f32(a3);
                }
                y[static_cast<size_t>(m) * rows + r] = acc0;
                y[static_cast<size_t>(m + 1) * rows + r] = acc1;
                y[static_cast<size_t>(m + 2) * rows + r] = acc2;
                y[static_cast<size_t>(m + 3) * rows + r] = acc3;
            }
#endif
            for (; m < m_tokens; ++m) {
                const float* xm = x + static_cast<size_t>(m) * cols;
                float acc = 0.0f;
#if defined(__aarch64__)
                for (uint32_t cg = 0; cg < col_tiles; ++cg) {
                    const int8_t* gq = qr + cg * 64u;
                    const float* gx = xm + cg * 64u;
                    float32x4_t ga = vdupq_n_f32(0.0f);
                    for (uint32_t off = 0; off < 64u; off += 16u) {
                        int8x16_t b16 = vld1q_s8(gq + off);
                        int16x8_t lo8 = vmovl_s8(vget_low_s8(b16));
                        int16x8_t hi8 = vmovl_s8(vget_high_s8(b16));
                        ga = vfmaq_f32(ga, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo8))), vld1q_f32(gx + off));
                        ga = vfmaq_f32(ga, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo8))), vld1q_f32(gx + off + 4));
                        ga = vfmaq_f32(ga, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi8))), vld1q_f32(gx + off + 8));
                        ga = vfmaq_f32(ga, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi8))), vld1q_f32(gx + off + 12));
                    }
                    acc += sr[cg] * vaddvq_f32(ga);
                }
#else
                for (uint32_t cg = 0; cg < col_tiles; ++cg) {
                    const int8_t* gq = qr + cg * 64u;
                    const float* gx = xm + cg * 64u;
                    float part = 0.0f;
                    for (uint32_t j = 0; j < 64u; ++j) part += static_cast<float>(gq[j]) * gx[j];
                    acc += sr[cg] * part;
                }
#endif
                y[static_cast<size_t>(m) * rows + r] = acc;
            }
        }
    });
}

double logNormalizer(const float* logits, uint32_t n_vocab) {
    float max_v = logits[0];
    for (uint32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > max_v) max_v = logits[i];
    }
    double sum_exp = 0.0;
    for (uint32_t i = 0; i < n_vocab; ++i) {
        sum_exp += std::exp(static_cast<double>(logits[i] - max_v));
    }
    return static_cast<double>(max_v) + std::log(sum_exp);
}

float l2Norm(const float* x, uint32_t n) {
    double s = 0.0;
    for (uint32_t i = 0; i < n; ++i) s += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    return static_cast<float>(std::sqrt(s));
}

bool endsWithApostrophe(const std::string& s) {
    if (s.empty()) return false;
    if (s.back() == '\'') return true;
    return s.size() >= 3 && s.compare(s.size() - 3, 3, "\xE2\x80\x99") == 0;
}

bool isValidCleanWordText(const std::string& w) {
    if (w.empty() || w.size() > 36) return false;
    const int32_t len = static_cast<int32_t>(w.size());
    int32_t cp_count = 0;
    for (int32_t off = 0; off < len;) {
        UChar32 cp = 0;
        U8_NEXT(w.data(), off, len, cp);
        if (cp <= 0x20 || cp == 0xFFFD) return false;
        if (!u_isalpha(cp) && cp != '\'' && cp != 0x2019 && cp != '-') return false;
        ++cp_count;
    }
    return cp_count >= 1;
}

}  // namespace

struct LinferScorer::Impl {
    mutable std::mutex mu;
    std::atomic<bool> loaded{false};
    std::atomic<int> profile{0};
    std::atomic<int> num_layers{0};
    std::atomic<uint64_t> active_gen{0};
    std::atomic<uint64_t> cancelled_gen{0};

    uint16_t quant_fmt_tag = 0;
    uint32_t max_ctx = 128;
    std::string pack_sha256;
    std::string status = "lean-infer · unloaded";
    std::string last_error;

    LinferTokenizer tokenizer;
    LinearWeight embed_tokens;
    std::vector<LayerWeights> layers;
    std::vector<float> final_norm;

    // Precomputed RoPE cos/sin [kMaxSeqCap][32]
    std::array<std::array<float, 32>, kMaxSeqCap> rope_cos{};
    std::array<std::array<float, 32>, kMaxSeqCap> rope_sin{};

    // Bounded in-RAM prefix KV cache: [layer][max_ctx * kKvDim]
    std::vector<int32_t> cached_prefix;
    std::vector<std::vector<float>> kv_k;
    std::vector<std::vector<float>> kv_v;
    std::vector<float> cached_last_hidden;  // [kHiddenDim] at cached_prefix.size() - 1
    std::vector<float> cached_base_logits;  // [kVocabSize] at cached_prefix.size() - 1
    double cached_base_lse = 0.0;
    bool has_cached_base_logits = false;

    WorkerPool pool{1};

    Impl() {
        for (uint32_t pos = 0; pos < kMaxSeqCap; ++pos) {
            for (uint32_t i = 0; i < 32u; ++i) {
                const double inv_freq = 1.0 / std::pow(static_cast<double>(kRopeTheta), (2.0 * i) / 64.0);
                const double angle = static_cast<double>(pos) * inv_freq;
                rope_cos[pos][i] = static_cast<float>(std::cos(angle));
                rope_sin[pos][i] = static_cast<float>(std::sin(angle));
            }
        }
    }

    void applyRope(float* heads_buf, uint32_t num_heads, uint32_t pos) const {
        const auto& cs = rope_cos[pos];
        const auto& sn = rope_sin[pos];
        for (uint32_t h = 0; h < num_heads; ++h) {
            float* hv = heads_buf + h * kHeadDim;
            for (uint32_t i = 0; i < 32u; ++i) {
                const float x0 = hv[i];
                const float x1 = hv[i + 32u];
                hv[i] = x0 * cs[i] - x1 * sn[i];
                hv[i + 32u] = x1 * cs[i] + x0 * sn[i];
            }
        }
    }

    void closeLocked() {
        loaded.store(false);
        profile.store(0);
        num_layers.store(0);
        quant_fmt_tag = 0;
        pack_sha256.clear();
        tokenizer.clear();
        embed_tokens = {};
        layers.clear();
        final_norm.clear();
        cached_prefix.clear();
        kv_k.clear();
        kv_v.clear();
        cached_last_hidden.clear();
        cached_base_logits.clear();
        has_cached_base_logits = false;
        pool.shutdown();
    }

    bool aborted(uint64_t gen,
                 std::chrono::steady_clock::time_point deadline,
                 ScoreOutcome* outcome) const {
        if (!loaded.load(std::memory_order_relaxed)) {
            if (outcome) *outcome = ScoreOutcome::Failed;
            return true;
        }
        const uint64_t cgen = cancelled_gen.load(std::memory_order_relaxed);
        if (gen != 0 && cgen >= gen) {
            if (outcome) *outcome = ScoreOutcome::Cancelled;
            return true;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            if (outcome) *outcome = ScoreOutcome::Deadline;
            return true;
        }
        return false;
    }

    // Evaluates prefix tokens [common .. target_prefix.size()-1] into kv_k/kv_v and stores
    // the final post-stack hidden state of target_prefix.back() in cached_last_hidden.
    bool ensurePrefixEvaluated(const std::vector<int32_t>& target_prefix,
                               uint64_t gen,
                               std::chrono::steady_clock::time_point deadline,
                               ScoreOutcome* outcome) {
        if (target_prefix.empty() || target_prefix.size() > max_ctx) {
            if (outcome) *outcome = ScoreOutcome::Failed;
            return false;
        }
        size_t common = 0;
        while (common < cached_prefix.size() &&
               common < target_prefix.size() &&
               cached_prefix[common] == target_prefix[common]) {
            ++common;
        }
        // If cached_prefix matched completely cleanly and no new tokens need evaluation,
        // cached_last_hidden already holds the hidden state for target_prefix.back()!
        if (common == target_prefix.size() && cached_prefix.size() == target_prefix.size() &&
            cached_last_hidden.size() == kHiddenDim) {
            return true;
        }
        // If target_prefix is a strict prefix of cached_prefix, re-evaluate just the last token
        // so cached_last_hidden corresponds to target_prefix.back().
        if (common == target_prefix.size() && common > 0) {
            common = target_prefix.size() - 1;
        }

        const uint32_t m_tok = static_cast<uint32_t>(target_prefix.size() - common);
        std::vector<float> cur(static_cast<size_t>(m_tok) * kHiddenDim);
        for (uint32_t m = 0; m < m_tok; ++m) {
            const int32_t tid = target_prefix[common + m];
            if (tid < 0 || static_cast<uint32_t>(tid) >= kVocabSize) {
                if (outcome) *outcome = ScoreOutcome::Failed;
                return false;
            }
            embed_tokens.extractRow(static_cast<uint32_t>(tid), cur.data() + static_cast<size_t>(m) * kHiddenDim);
        }

        std::vector<float> normed(static_cast<size_t>(m_tok) * kHiddenDim);
        std::vector<float> q_all(static_cast<size_t>(m_tok) * kHiddenDim);
        std::vector<float> k_all(static_cast<size_t>(m_tok) * kKvDim);
        std::vector<float> v_all(static_cast<size_t>(m_tok) * kKvDim);
        std::vector<float> attn_out(static_cast<size_t>(m_tok) * kHiddenDim);
        std::vector<float> proj_out(static_cast<size_t>(m_tok) * kHiddenDim);
        std::vector<float> gate_buf(static_cast<size_t>(m_tok) * kIntermDim);
        std::vector<float> up_buf(static_cast<size_t>(m_tok) * kIntermDim);

        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

        for (size_t l = 0; l < layers.size(); ++l) {
            if (aborted(gen, deadline, outcome)) {
                cached_prefix.clear();
                cached_last_hidden.clear();
                return false;
            }
            const auto& lw = layers[l];
            rmsNormBatch(cur.data(), lw.input_norm.data(), m_tok, kHiddenDim, normed.data());
            linearForward(lw.q_proj, normed.data(), m_tok, q_all.data(), pool);
            linearForward(lw.k_proj, normed.data(), m_tok, k_all.data(), pool);
            linearForward(lw.v_proj, normed.data(), m_tok, v_all.data(), pool);

            float* lk_cache = kv_k[l].data();
            float* lv_cache = kv_v[l].data();
            for (uint32_t m = 0; m < m_tok; ++m) {
                const uint32_t pos = static_cast<uint32_t>(common + m);
                applyRope(q_all.data() + static_cast<size_t>(m) * kHiddenDim, kNumQHeads, pos);
                applyRope(k_all.data() + static_cast<size_t>(m) * kKvDim, kNumKvHeads, pos);
                std::memcpy(lk_cache + static_cast<size_t>(pos) * kKvDim,
                            k_all.data() + static_cast<size_t>(m) * kKvDim,
                            kKvDim * sizeof(float));
                std::memcpy(lv_cache + static_cast<size_t>(pos) * kKvDim,
                            v_all.data() + static_cast<size_t>(m) * kKvDim,
                            kKvDim * sizeof(float));
            }

            std::vector<float> scores;
            scores.reserve(target_prefix.size());
            for (uint32_t m = 0; m < m_tok; ++m) {
                const uint32_t pos = static_cast<uint32_t>(common + m);
                scores.resize(pos + 1);
                for (uint32_t qh = 0; qh < kNumQHeads; ++qh) {
                    const uint32_t kvh = qh / (kNumQHeads / kNumKvHeads);
                    const float* qv = q_all.data() + static_cast<size_t>(m) * kHiddenDim + qh * kHeadDim;
                    float max_s = -std::numeric_limits<float>::infinity();
                    for (uint32_t p = 0; p <= pos; ++p) {
                        const float* kv = lk_cache + static_cast<size_t>(p) * kKvDim + kvh * kHeadDim;
                        float dot = 0.0f;
                        for (uint32_t d = 0; d < kHeadDim; ++d) dot += qv[d] * kv[d];
                        const float s = dot * attn_scale;
                        scores[p] = s;
                        if (s > max_s) max_s = s;
                    }
                    float sum_e = 0.0f;
                    for (uint32_t p = 0; p <= pos; ++p) {
                        scores[p] = std::exp(scores[p] - max_s);
                        sum_e += scores[p];
                    }
                    const float inv_e = 1.0f / sum_e;
                    float* out_h = attn_out.data() + static_cast<size_t>(m) * kHiddenDim + qh * kHeadDim;
                    std::fill(out_h, out_h + kHeadDim, 0.0f);
                    for (uint32_t p = 0; p <= pos; ++p) {
                        const float w = scores[p] * inv_e;
                        const float* vv = lv_cache + static_cast<size_t>(p) * kKvDim + kvh * kHeadDim;
                        for (uint32_t d = 0; d < kHeadDim; ++d) out_h[d] += w * vv[d];
                    }
                }
            }

            linearForward(lw.o_proj, attn_out.data(), m_tok, proj_out.data(), pool);
            for (size_t i = 0; i < cur.size(); ++i) cur[i] += proj_out[i];

            rmsNormBatch(cur.data(), lw.post_attn_norm.data(), m_tok, kHiddenDim, normed.data());
            linearForward(lw.gate_proj, normed.data(), m_tok, gate_buf.data(), pool);
            linearForward(lw.up_proj, normed.data(), m_tok, up_buf.data(), pool);
            for (size_t i = 0; i < gate_buf.size(); ++i) {
                const float g = gate_buf[i];
                gate_buf[i] = (g / (1.0f + std::exp(-g))) * up_buf[i];
            }
            linearForward(lw.down_proj, gate_buf.data(), m_tok, proj_out.data(), pool);
            for (size_t i = 0; i < cur.size(); ++i) cur[i] += proj_out[i];
        }

        cached_prefix = target_prefix;
        cached_last_hidden.assign(cur.end() - kHiddenDim, cur.end());
        has_cached_base_logits = false;
        return true;
    }

    // Evaluates batched prefix-trie deduplicated multi-token continuation branches starting from
    // cached_prefix (length = lcp) without mutating cached_prefix or kv_k/kv_v.
    struct BranchSlot {
        int32_t parent_slot;  // -1 for root (step 0), else index < current in `slots`
        uint32_t local_step;  // 0 .. branch_tokens-2
        int32_t token_id;
    };

    struct ScoreEdge {
        uint32_t slot_idx;
        uint32_t branch_idx;
        int32_t target_id;
    };

    bool scoreMultiBranchTails(uint32_t lcp,
                               const std::vector<BranchSlot>& slots,
                               const std::vector<ScoreEdge>& edges,
                               std::vector<float>& inout_scores,
                               uint64_t gen,
                               std::chrono::steady_clock::time_point deadline,
                               ScoreOutcome* outcome) {
        const uint32_t m_tok = static_cast<uint32_t>(slots.size());
        if (m_tok == 0) return true;

        // Precompute exact ancestor slot indices [0 .. step] for each trie slot `s`
        std::vector<std::vector<uint32_t>> ancestors(m_tok);
        for (uint32_t s = 0; s < m_tok; ++s) {
            const uint32_t step = slots[s].local_step;
            ancestors[s].resize(step + 1u);
            int32_t cur_idx = static_cast<int32_t>(s);
            for (int32_t j = static_cast<int32_t>(step); j >= 0; --j) {
                ancestors[s][static_cast<size_t>(j)] = static_cast<uint32_t>(cur_idx);
                cur_idx = slots[static_cast<size_t>(cur_idx)].parent_slot;
            }
        }

        std::vector<float> cur(static_cast<size_t>(m_tok) * kHiddenDim);
        for (uint32_t s = 0; s < m_tok; ++s) {
            embed_tokens.extractRow(static_cast<uint32_t>(slots[s].token_id),
                                    cur.data() + static_cast<size_t>(s) * kHiddenDim);
        }

        std::vector<float> normed(static_cast<size_t>(m_tok) * kHiddenDim);
        std::vector<float> q_all(static_cast<size_t>(m_tok) * kHiddenDim);
        std::vector<float> k_all(static_cast<size_t>(m_tok) * kKvDim);
        std::vector<float> v_all(static_cast<size_t>(m_tok) * kKvDim);
        std::vector<float> attn_out(static_cast<size_t>(m_tok) * kHiddenDim);
        std::vector<float> proj_out(static_cast<size_t>(m_tok) * kHiddenDim);
        std::vector<float> gate_buf(static_cast<size_t>(m_tok) * kIntermDim);
        std::vector<float> up_buf(static_cast<size_t>(m_tok) * kIntermDim);

        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

        for (size_t l = 0; l < layers.size(); ++l) {
            if (aborted(gen, deadline, outcome)) return false;
            const auto& lw = layers[l];
            rmsNormBatch(cur.data(), lw.input_norm.data(), m_tok, kHiddenDim, normed.data());
            linearForward(lw.q_proj, normed.data(), m_tok, q_all.data(), pool);
            linearForward(lw.k_proj, normed.data(), m_tok, k_all.data(), pool);
            linearForward(lw.v_proj, normed.data(), m_tok, v_all.data(), pool);

            for (uint32_t s = 0; s < m_tok; ++s) {
                const uint32_t pos = lcp + slots[s].local_step;
                applyRope(q_all.data() + static_cast<size_t>(s) * kHiddenDim, kNumQHeads, pos);
                applyRope(k_all.data() + static_cast<size_t>(s) * kKvDim, kNumKvHeads, pos);
            }

            const float* lk_cache = kv_k[l].data();
            const float* lv_cache = kv_v[l].data();
            std::vector<float> scores;
            for (uint32_t s = 0; s < m_tok; ++s) {
                const auto& anc = ancestors[s];
                const uint32_t step = slots[s].local_step;
                const uint32_t total_kv = lcp + step + 1u;
                scores.resize(total_kv);

                for (uint32_t qh = 0; qh < kNumQHeads; ++qh) {
                    const uint32_t kvh = qh / (kNumQHeads / kNumKvHeads);
                    const float* qv = q_all.data() + static_cast<size_t>(s) * kHiddenDim + qh * kHeadDim;
                    float max_s = -std::numeric_limits<float>::infinity();

                    // Attend over shared cached prefix [0 .. lcp - 1]
                    for (uint32_t p = 0; p < lcp; ++p) {
                        const float* kv = lk_cache + static_cast<size_t>(p) * kKvDim + kvh * kHeadDim;
                        float dot = 0.0f;
                        for (uint32_t d = 0; d < kHeadDim; ++d) dot += qv[d] * kv[d];
                        const float sc = dot * attn_scale;
                        scores[p] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                    // Attend over private trie ancestor path [0 .. step]
                    for (uint32_t j = 0; j <= step; ++j) {
                        const float* kv = k_all.data() + static_cast<size_t>(anc[j]) * kKvDim + kvh * kHeadDim;
                        float dot = 0.0f;
                        for (uint32_t d = 0; d < kHeadDim; ++d) dot += qv[d] * kv[d];
                        const float sc = dot * attn_scale;
                        scores[lcp + j] = sc;
                        if (sc > max_s) max_s = sc;
                    }

                    float sum_e = 0.0f;
                    for (uint32_t p = 0; p < total_kv; ++p) {
                        scores[p] = std::exp(scores[p] - max_s);
                        sum_e += scores[p];
                    }
                    const float inv_e = 1.0f / sum_e;
                    float* out_h = attn_out.data() + static_cast<size_t>(s) * kHiddenDim + qh * kHeadDim;
                    std::fill(out_h, out_h + kHeadDim, 0.0f);

                    for (uint32_t p = 0; p < lcp; ++p) {
                        const float w = scores[p] * inv_e;
                        const float* vv = lv_cache + static_cast<size_t>(p) * kKvDim + kvh * kHeadDim;
                        for (uint32_t d = 0; d < kHeadDim; ++d) out_h[d] += w * vv[d];
                    }
                    for (uint32_t j = 0; j <= step; ++j) {
                        const float w = scores[lcp + j] * inv_e;
                        const float* vv = v_all.data() + static_cast<size_t>(anc[j]) * kKvDim + kvh * kHeadDim;
                        for (uint32_t d = 0; d < kHeadDim; ++d) out_h[d] += w * vv[d];
                    }
                }
            }

            linearForward(lw.o_proj, attn_out.data(), m_tok, proj_out.data(), pool);
            for (size_t i = 0; i < cur.size(); ++i) cur[i] += proj_out[i];

            rmsNormBatch(cur.data(), lw.post_attn_norm.data(), m_tok, kHiddenDim, normed.data());
            linearForward(lw.gate_proj, normed.data(), m_tok, gate_buf.data(), pool);
            linearForward(lw.up_proj, normed.data(), m_tok, up_buf.data(), pool);
            for (size_t i = 0; i < gate_buf.size(); ++i) {
                const float g = gate_buf[i];
                gate_buf[i] = (g / (1.0f + std::exp(-g))) * up_buf[i];
            }
            linearForward(lw.down_proj, gate_buf.data(), m_tok, proj_out.data(), pool);
            for (size_t i = 0; i < cur.size(); ++i) cur[i] += proj_out[i];
        }

        if (aborted(gen, deadline, outcome)) return false;
        rmsNormBatch(cur.data(), final_norm.data(), m_tok, kHiddenDim, normed.data());
        std::vector<float> logits(static_cast<size_t>(m_tok) * kVocabSize);
        linearForward(embed_tokens, normed.data(), m_tok, logits.data(), pool);
        if (aborted(gen, deadline, outcome)) return false;

        std::vector<double> slot_lse(m_tok);
        for (uint32_t s = 0; s < m_tok; ++s) {
            slot_lse[s] = logNormalizer(logits.data() + static_cast<size_t>(s) * kVocabSize, kVocabSize);
        }
        for (const auto& edge : edges) {
            if (edge.target_id < 0 || static_cast<uint32_t>(edge.target_id) >= kVocabSize) {
                if (outcome) *outcome = ScoreOutcome::Failed;
                return false;
            }
            const float* row_logits = logits.data() + static_cast<size_t>(edge.slot_idx) * kVocabSize;
            inout_scores[edge.branch_idx] +=
                static_cast<float>(static_cast<double>(row_logits[edge.target_id]) - slot_lse[edge.slot_idx]);
        }
        return true;
    }

    std::vector<float> scoreBranchesLocked(
        const std::vector<int32_t>& context_ids,
        const std::vector<std::vector<int32_t>>& branch_suffixes,
        uint64_t effective_gen,
        std::chrono::steady_clock::time_point deadline,
        ScoreOutcome* outcome) {
        if (aborted(effective_gen, deadline, outcome)) return {};

        uint32_t total_tail_slots = 0;
        for (const auto& suf : branch_suffixes) {
            if (suf.empty() || context_ids.size() + suf.size() - 1 > max_ctx) return {};
            for (int32_t id : suf) {
                if (id < 0 || static_cast<uint32_t>(id) >= kVocabSize) return {};
            }
            total_tail_slots += static_cast<uint32_t>(suf.size() - 1);
        }
        if (total_tail_slots > max_ctx) return {};

        if (!ensurePrefixEvaluated(context_ids, effective_gen, deadline, outcome)) {
            return {};
        }
        if (aborted(effective_gen, deadline, outcome)) return {};

        if (!has_cached_base_logits || cached_base_logits.size() != kVocabSize) {
            std::vector<float> base_norm(kHiddenDim);
            rmsNormBatch(cached_last_hidden.data(), final_norm.data(), 1, kHiddenDim, base_norm.data());
            cached_base_logits.resize(kVocabSize);
            linearForward(embed_tokens, base_norm.data(), 1, cached_base_logits.data(), pool);
            if (aborted(effective_gen, deadline, outcome)) {
                has_cached_base_logits = false;
                return {};
            }
            cached_base_lse = logNormalizer(cached_base_logits.data(), kVocabSize);
            has_cached_base_logits = true;
        }

        std::vector<float> scores(branch_suffixes.size(), 0.0f);

        std::vector<BranchSlot> slots;
        slots.reserve(total_tail_slots);
        std::vector<ScoreEdge> edges;
        edges.reserve(total_tail_slots);

        for (size_t b = 0; b < branch_suffixes.size(); ++b) {
            const auto& suf = branch_suffixes[b];
            scores[b] = static_cast<float>(static_cast<double>(cached_base_logits[suf[0]]) - cached_base_lse);
            int32_t parent = -1;
            for (size_t j = 0; j + 1 < suf.size(); ++j) {
                int32_t found = -1;
                for (size_t s = 0; s < slots.size(); ++s) {
                    if (slots[s].parent_slot == parent && slots[s].token_id == suf[j]) {
                        found = static_cast<int32_t>(s);
                        break;
                    }
                }
                if (found < 0) {
                    found = static_cast<int32_t>(slots.size());
                    slots.push_back({parent, static_cast<uint32_t>(j), suf[j]});
                }
                edges.push_back({static_cast<uint32_t>(found), static_cast<uint32_t>(b), suf[j + 1]});
                parent = found;
            }
        }

        if (!slots.empty()) {
            if (!scoreMultiBranchTails(static_cast<uint32_t>(context_ids.size()),
                                       slots, edges,
                                       scores, effective_gen, deadline, outcome)) {
                return {};
            }
        }

        if (aborted(effective_gen, deadline, outcome)) return {};
        for (float s : scores) {
            if (!std::isfinite(s)) {
                if (outcome) *outcome = ScoreOutcome::Failed;
                return {};
            }
        }
        if (outcome) *outcome = ScoreOutcome::Complete;
        return scores;
    }
};

LinferScorer::LinferScorer() : impl_(new Impl()) {}

LinferScorer::~LinferScorer() {
    close();
    delete impl_;
    impl_ = nullptr;
}

bool LinferScorer::isLoaded() const {
    return impl_ && impl_->loaded.load(std::memory_order_acquire);
}

int LinferScorer::tokenizerProfile() const {
    return impl_ ? impl_->profile.load(std::memory_order_acquire) : 0;
}

int LinferScorer::numLayers() const {
    return impl_ ? impl_->num_layers.load(std::memory_order_acquire) : 0;
}

std::string LinferScorer::quantFormatName() const {
    if (!impl_) return "none";
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->loaded.load()) return "none";
    return impl_->quant_fmt_tag == kFmtHq8Tile ? "hq8Tile" : "f32";
}

std::string LinferScorer::packSha256() const {
    if (!impl_) return {};
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->pack_sha256;
}

std::string LinferScorer::tokenizerSha256() const {
    if (!impl_) return {};
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->tokenizer.sha256();
}

std::string LinferScorer::statusSummary() const {
    if (!impl_) return "lean-infer · unavailable";
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->status;
}

std::string LinferScorer::lastError() const {
    if (!impl_) return "null impl";
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->last_error;
}

const LinferTokenizer* LinferScorer::tokenizer() const {
    return (impl_ && isLoaded()) ? &impl_->tokenizer : nullptr;
}

uint64_t LinferScorer::nextGeneration() {
    return impl_->active_gen.fetch_add(1, std::memory_order_acq_rel) + 1;
}

void LinferScorer::cancel(uint64_t generation) {
    if (!impl_) return;
    const uint64_t target = (generation == 0)
        ? impl_->active_gen.load(std::memory_order_acquire)
        : generation;
    uint64_t cur = impl_->cancelled_gen.load(std::memory_order_relaxed);
    while (cur < target && !impl_->cancelled_gen.compare_exchange_weak(cur, target, std::memory_order_release)) {}
}

void LinferScorer::reset() {
    if (!impl_) return;
    cancel(0);
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->cached_prefix.clear();
    impl_->cached_last_hidden.clear();
    impl_->has_cached_base_logits = false;
    for (auto& k : impl_->kv_k) std::fill(k.begin(), k.end(), 0.0f);
    for (auto& v : impl_->kv_v) std::fill(v.begin(), v.end(), 0.0f);
}

void LinferScorer::close() {
    if (!impl_) return;
    cancel(0);
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->closeLocked();
    impl_->status = "lean-infer · unloaded";
}

bool LinferScorer::open(const std::string& linfer_path,
                        const std::string& tokenizer_path,
                        int n_threads,
                        int max_ctx) {
    if (!impl_) return false;
    cancel(0);
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->closeLocked();
    impl_->last_error.clear();

    auto fail = [&](const std::string& reason) {
        impl_->closeLocked();
        impl_->last_error = reason;
        impl_->status = "lean-infer · error (" + reason + ")";
        return false;
    };

    if (linfer_path.empty()) return fail("empty model path");

    // Resolve tokenizer.json path
    std::string tok_file = tokenizer_path;
    if (tok_file.empty()) {
        std::filesystem::path p(linfer_path);
        std::filesystem::path sibling = p.parent_path() / "tokenizer.json";
        std::filesystem::path suffixed = std::filesystem::path(linfer_path + ".tokenizer.json");
        if (std::filesystem::is_regular_file(sibling)) {
            tok_file = sibling.string();
        } else if (std::filesystem::is_regular_file(suffixed)) {
            tok_file = suffixed.string();
        } else {
            return fail("missing tokenizer.json alongside .linfer pack");
        }
    }

    if (!impl_->tokenizer.loadFromFile(tok_file) || impl_->tokenizer.profileId() != 2) {
        return fail("incompatible or unreadable v2 tokenizer.json");
    }

    std::ifstream in(linfer_path, std::ios::binary | std::ios::ate);
    if (!in) return fail("cannot open .linfer file");
    const auto fsz = in.tellg();
    if (fsz < 4096 || fsz > 256 * 1024 * 1024) return fail("invalid .linfer file size");
    std::vector<uint8_t> buf(static_cast<size_t>(fsz));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(buf.data()), fsz)) return fail("short read on .linfer file");
    in.close();

    // 1. Validate .linfer v2 header & CRCs (matches LeanInfer.Pack.decodeAndValidateLinferDirectory?)
    if (readU32LE(buf.data()) != kLinferMagicLo || readU32LE(buf.data() + 4) != kLinferMagicHi) {
        return fail("bad .linfer magic (GGUF and legacy binaries are disabled)");
    }
    if (readU32LE(buf.data() + 8) != kLinferVersion) return fail("unsupported .linfer version");
    for (size_t i = 32; i < 56; ++i) {
        if (buf[i] != 0) return fail("non-zero reserved header bytes");
    }
    if (crc32Ieee(buf.data(), 56) != readU32LE(buf.data() + 56)) return fail("header CRC-32 mismatch");

    const uint32_t num_banks = readU32LE(buf.data() + 16);
    const uint32_t num_tensors = readU32LE(buf.data() + 20);
    const uint64_t data_offset = readU64LE(buf.data() + 24);
    if (num_banks == 0 || num_banks > 32 || num_tensors < 11 || num_tensors > 512) {
        return fail("invalid bank/tensor count");
    }
    const uint64_t dir_end = 64ULL + static_cast<uint64_t>(num_banks) * 32ULL +
                             static_cast<uint64_t>(num_tensors) * 128ULL;
    if (dir_end > data_offset || data_offset > buf.size() || (data_offset % 4096ULL) != 0ULL) {
        return fail("misaligned or truncated directory");
    }
    for (size_t i = static_cast<size_t>(dir_end); i < static_cast<size_t>(data_offset); ++i) {
        if (buf[i] != 0) return fail("non-zero directory tail padding");
    }
    if (crc32Ieee(buf.data() + 64, static_cast<size_t>(dir_end - 64)) != readU32LE(buf.data() + 60)) {
        return fail("directory CRC-32 mismatch");
    }

    // 2. Parse & validate VA banks
    std::vector<VaBankEntry> banks(num_banks);
    std::unordered_map<uint32_t, VaBankEntry> bank_map;
    for (uint32_t bi = 0; bi < num_banks; ++bi) {
        const uint8_t* p = buf.data() + 64 + static_cast<size_t>(bi) * 32;
        VaBankEntry b;
        b.bank_id = readU32LE(p);
        b.residency = readU32LE(p + 4);
        b.first_layer = readU32LE(p + 8);
        b.last_layer = readU32LE(p + 12);
        b.host_offset = readU64LE(p + 16);
        b.total_bytes = readU64LE(p + 24);
        if (b.residency > 1 || b.first_layer > b.last_layer || b.total_bytes == 0 ||
            (b.host_offset % 4096ULL) != 0ULL || (b.total_bytes % 4096ULL) != 0ULL ||
            b.host_offset < data_offset || b.host_offset > buf.size() ||
            b.total_bytes > buf.size() - b.host_offset) {
            return fail("invalid VA bank descriptor");
        }
        if (bank_map.count(b.bank_id)) return fail("duplicate VA bank ID");
        for (uint32_t prev = 0; prev < bi; ++prev) {
            const auto& pb = banks[prev];
            if (!(pb.host_offset + pb.total_bytes <= b.host_offset ||
                  b.host_offset + b.total_bytes <= pb.host_offset)) {
                return fail("overlapping VA banks");
            }
        }
        banks[bi] = b;
        bank_map.emplace(b.bank_id, b);
    }

    // 3. Parse & validate tensor directory + payload CRC-32s
    const size_t tensor_base = 64 + static_cast<size_t>(num_banks) * 32;
    std::unordered_map<std::string, TensorDirEntry> tensor_map;
    std::vector<TensorDirEntry> all_entries;
    all_entries.reserve(num_tensors);

    for (uint32_t ti = 0; ti < num_tensors; ++ti) {
        const uint8_t* p = buf.data() + tensor_base + static_cast<size_t>(ti) * 128;
        size_t name_len = 64;
        bool seen_nul = false;
        for (size_t i = 0; i < 64; ++i) {
            if (p[i] == 0) {
                if (!seen_nul) {
                    name_len = i;
                    seen_nul = true;
                }
            } else if (seen_nul) {
                return fail("garbage bytes after tensor name NUL");
            }
        }
        if (name_len == 0) return fail("empty tensor name");
        TensorDirEntry t;
        t.name.assign(reinterpret_cast<const char*>(p), name_len);
        if (tensor_map.count(t.name)) return fail("duplicate tensor name");
        t.layer_idx = readU32LE(p + 64);
        t.fmt_tag = readU16LE(p + 68);
        if (readU16LE(p + 70) != 0) return fail("non-zero tensor reserved16");
        t.had_block = readU32LE(p + 72);
        t.rows = readU32LE(p + 76);
        t.cols = readU32LE(p + 80);
        t.bank_id = readU32LE(p + 84);
        t.in_bank_offset = readU64LE(p + 88);
        t.byte_len = readU64LE(p + 96);
        t.payload_crc32 = readU32LE(p + 104);
        for (size_t i = 108; i < 128; ++i) {
            if (p[i] != 0) return fail("non-zero tensor reservedTail");
        }
        if ((t.fmt_tag != kFmtF32 && t.fmt_tag != kFmtHq8Tile) || t.had_block != 0) {
            return fail("unsupported quant format in Monolith CPU plugin");
        }
        if (t.rows == 0 || t.cols == 0 || (t.in_bank_offset % 128ULL) != 0ULL) {
            return fail("invalid tensor geometry or alignment");
        }
        if (t.byte_len != expectedTiledBytes(t.fmt_tag, t.rows, t.cols)) {
            return fail("tensor byteLen mismatch");
        }
        auto bit = bank_map.find(t.bank_id);
        if (bit == bank_map.end() || t.in_bank_offset > bit->second.total_bytes ||
            t.byte_len > bit->second.total_bytes - t.in_bank_offset) {
            return fail("tensor out of VA bank bounds");
        }
        for (const auto& prev : all_entries) {
            if (prev.bank_id == t.bank_id &&
                !(prev.in_bank_offset + prev.byte_len <= t.in_bank_offset ||
                  t.in_bank_offset + t.byte_len <= prev.in_bank_offset)) {
                return fail("overlapping tensors in VA bank");
            }
        }
        t.file_offset = bit->second.host_offset + t.in_bank_offset;
        if (crc32Ieee(buf.data() + t.file_offset, static_cast<size_t>(t.byte_len)) != t.payload_crc32) {
            return fail("payload CRC-32 mismatch on " + t.name);
        }
        all_entries.push_back(t);
        tensor_map.emplace(t.name, t);
    }

    // 4. Verify Monolith dense Llama architecture (supports 8-layer 33.6M v2 and 6-layer 27.3M student)
    if ((num_tensors - 2u) % 9u != 0u) return fail("unexpected dense Llama tensor count");
    const uint32_t n_layers = (num_tensors - 2u) / 9u;
    if (n_layers < 2u || n_layers > 24u) return fail("unsupported layer count");

    auto requireMatrix = [&](const std::string& name, uint32_t r, uint32_t c, LinearWeight& dst, uint16_t& matrix_fmt) -> bool {
        auto it = tensor_map.find(name);
        if (it == tensor_map.end()) return false;
        const auto& e = it->second;
        if (e.rows != r || e.cols != c) return false;
        if (matrix_fmt == 0) matrix_fmt = e.fmt_tag;
        else if (e.fmt_tag != matrix_fmt) return false;
        dst.unpackFrom(buf.data() + e.file_offset, e.fmt_tag, r, c);
        return true;
    };

    auto requireNorm = [&](const std::string& name, std::vector<float>& dst) -> bool {
        auto it = tensor_map.find(name);
        if (it == tensor_map.end()) return false;
        const auto& e = it->second;
        if (e.rows != 1 || e.cols != kHiddenDim || e.fmt_tag != kFmtF32) return false;
        dst.resize(kHiddenDim);
        std::memcpy(dst.data(), buf.data() + e.file_offset, kHiddenDim * sizeof(float));
        return true;
    };

    uint16_t matrix_fmt = 0;
    if (!requireMatrix("model.embed_tokens.weight", kVocabSize, kHiddenDim, impl_->embed_tokens, matrix_fmt)) {
        return fail("missing or invalid model.embed_tokens.weight");
    }
    if (!requireNorm("model.norm.weight", impl_->final_norm)) {
        return fail("missing or invalid model.norm.weight");
    }

    impl_->layers.resize(n_layers);
    for (uint32_t i = 0; i < n_layers; ++i) {
        const std::string pfx = "model.layers." + std::to_string(i) + ".";
        auto& lw = impl_->layers[i];
        if (!requireNorm(pfx + "input_layernorm.weight", lw.input_norm) ||
            !requireNorm(pfx + "post_attention_layernorm.weight", lw.post_attn_norm) ||
            !requireMatrix(pfx + "self_attn.q_proj.weight", kHiddenDim, kHiddenDim, lw.q_proj, matrix_fmt) ||
            !requireMatrix(pfx + "self_attn.k_proj.weight", kKvDim, kHiddenDim, lw.k_proj, matrix_fmt) ||
            !requireMatrix(pfx + "self_attn.v_proj.weight", kKvDim, kHiddenDim, lw.v_proj, matrix_fmt) ||
            !requireMatrix(pfx + "self_attn.o_proj.weight", kHiddenDim, kHiddenDim, lw.o_proj, matrix_fmt) ||
            !requireMatrix(pfx + "mlp.gate_proj.weight", kIntermDim, kHiddenDim, lw.gate_proj, matrix_fmt) ||
            !requireMatrix(pfx + "mlp.up_proj.weight", kIntermDim, kHiddenDim, lw.up_proj, matrix_fmt) ||
            !requireMatrix(pfx + "mlp.down_proj.weight", kHiddenDim, kIntermDim, lw.down_proj, matrix_fmt)) {
            return fail("invalid layer " + std::to_string(i) + " weights");
        }
    }

    impl_->pack_sha256 = sha256Hex(buf.data(), buf.size());
    buf.clear();
    buf.shrink_to_fit();

    impl_->quant_fmt_tag = matrix_fmt;
    impl_->max_ctx = static_cast<uint32_t>(std::clamp(max_ctx, 64, static_cast<int>(kMaxSeqCap)));
    impl_->pool.resize(std::clamp(n_threads, 1, 6));
    impl_->kv_k.assign(n_layers, std::vector<float>(static_cast<size_t>(impl_->max_ctx) * kKvDim, 0.0f));
    impl_->kv_v.assign(n_layers, std::vector<float>(static_cast<size_t>(impl_->max_ctx) * kKvDim, 0.0f));
    impl_->cached_prefix.clear();
    impl_->cached_last_hidden.clear();

    impl_->num_layers.store(static_cast<int>(n_layers), std::memory_order_release);
    impl_->profile.store(impl_->tokenizer.profileId(), std::memory_order_release);
    impl_->loaded.store(true, std::memory_order_release);

    const std::string fmt_label = (matrix_fmt == kFmtHq8Tile) ? "HQ8" : "F32";
    impl_->status = "lean-infer v2 · ARM64 CPU · " + std::to_string(n_layers) + "L " + fmt_label +
                    " · tokenizer v" + std::to_string(impl_->tokenizer.profileId()) +
                    " · pack " + impl_->pack_sha256.substr(0, 12);
    return true;
}

std::vector<float> LinferScorer::scoreCandidates(
    const std::string& context_prefix,
    const std::vector<std::string>& candidates,
    int max_budget_ms,
    ScoreOutcome* outcome,
    uint64_t generation) {
    if (outcome) *outcome = ScoreOutcome::Failed;
    if (max_budget_ms <= 0) {
        if (outcome) *outcome = ScoreOutcome::Disabled;
        return {};
    }
    if (!impl_ || candidates.empty() || candidates.size() > kMaxCandidates) return {};
    for (const auto& c : candidates) {
        if (c.empty()) return {};
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(max_budget_ms);
    uint64_t effective_gen = generation;
    if (generation != 0) {
        const uint64_t cur_active = impl_->active_gen.load(std::memory_order_acquire);
        if (generation < cur_active) {
            if (outcome) *outcome = ScoreOutcome::Stale;
            return {};
        }
    } else {
        effective_gen = impl_->active_gen.fetch_add(1, std::memory_order_acq_rel) + 1;
    }

    std::unique_lock<std::mutex> lock(impl_->mu, std::try_to_lock);
    if (!lock || !isLoaded()) return {};
    if (impl_->aborted(effective_gen, deadline, outcome)) return {};

    std::string trimmed_ctx = context_prefix;
    bool had_trailing_space = false;
    while (!trimmed_ctx.empty() && trimmed_ctx.back() == ' ') {
        trimmed_ctx.pop_back();
        had_trailing_space = true;
    }
    const bool prepend_space = !trimmed_ctx.empty() && (had_trailing_space || !endsWithApostrophe(trimmed_ctx));

    // Tokenize base context and full continuations (retokenizing across the context/candidate boundary!)
    auto base_ctx = impl_->tokenizer.encode(trimmed_ctx, /*add_bos=*/true);
    if (base_ctx.empty()) return {};

    std::vector<std::vector<int32_t>> full_seqs;
    full_seqs.reserve(candidates.size());
    size_t max_len = base_ctx.size();
    for (const auto& cand : candidates) {
        const std::string full_text = trimmed_ctx + (prepend_space ? (" " + cand) : cand);
        auto seq = impl_->tokenizer.encode(full_text, /*add_bos=*/true);
        if (seq.size() < 2) return {};
        // Verify the candidate suffix alone doesn't exceed context budget
        auto cand_only = impl_->tokenizer.encode(prepend_space ? (" " + cand) : cand, false);
        if (cand_only.empty() || cand_only.size() + 1 > impl_->max_ctx) return {};
        if (seq.size() > max_len) max_len = seq.size();
        full_seqs.push_back(std::move(seq));
    }

    // Apply an identical left-crop (preserving BOS at index 0) across base_ctx and all branches if needed
    if (max_len > impl_->max_ctx) {
        const size_t drop = max_len - impl_->max_ctx;
        if (base_ctx.size() > drop + 1) {
            base_ctx.erase(base_ctx.begin() + 1, base_ctx.begin() + 1 + static_cast<ptrdiff_t>(drop));
        } else {
            base_ctx.resize(1);
        }
        for (auto& seq : full_seqs) {
            if (seq.size() <= drop + 1) return {};
            seq.erase(seq.begin() + 1, seq.begin() + 1 + static_cast<ptrdiff_t>(drop));
        }
    }

    // Find longest common conditioning prefix across base_ctx and all candidates
    // (capped at base_ctx.size() and full_seqs[i].size()-1 so every candidate scores its full continuation,
    // while backing up cleanly whenever boundary retokenization merges into the last token of base_ctx!)
    size_t lcp = base_ctx.size();
    for (size_t i = 0; i < full_seqs.size(); ++i) {
        lcp = std::min(lcp, full_seqs[i].size() - 1);
    }
    for (size_t pos = 0; pos < lcp; ++pos) {
        const int32_t t0 = base_ctx[pos];
        bool match = true;
        for (size_t b = 0; b < full_seqs.size(); ++b) {
            if (full_seqs[b][pos] != t0) {
                match = false;
                break;
            }
        }
        if (!match) {
            lcp = pos;
            break;
        }
    }
    if (lcp == 0) return {};

    std::vector<int32_t> common_prefix(full_seqs[0].begin(), full_seqs[0].begin() + static_cast<ptrdiff_t>(lcp));
    std::vector<std::vector<int32_t>> suffixes(full_seqs.size());
    for (size_t b = 0; b < full_seqs.size(); ++b) {
        suffixes[b].assign(full_seqs[b].begin() + static_cast<ptrdiff_t>(lcp), full_seqs[b].end());
    }

    return impl_->scoreBranchesLocked(common_prefix, suffixes, effective_gen, deadline, outcome);
}

std::vector<float> LinferScorer::scoreCandidateBranches(
    const std::vector<int32_t>& context_ids,
    const std::vector<std::vector<int32_t>>& branch_suffixes,
    int max_budget_ms,
    ScoreOutcome* outcome,
    uint64_t generation) {
    if (outcome) *outcome = ScoreOutcome::Failed;
    if (max_budget_ms <= 0) {
        if (outcome) *outcome = ScoreOutcome::Disabled;
        return {};
    }
    if (!impl_ || context_ids.empty() || branch_suffixes.empty() || branch_suffixes.size() > kMaxCandidates) {
        return {};
    }
    uint64_t effective_gen = generation;
    if (generation != 0) {
        if (generation < impl_->active_gen.load(std::memory_order_acquire)) {
            if (outcome) *outcome = ScoreOutcome::Stale;
            return {};
        }
    } else {
        effective_gen = impl_->active_gen.fetch_add(1, std::memory_order_acq_rel) + 1;
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(max_budget_ms);
    std::unique_lock<std::mutex> lock(impl_->mu, std::try_to_lock);
    if (!lock || !isLoaded()) return {};
    return impl_->scoreBranchesLocked(context_ids, branch_suffixes, effective_gen, deadline, outcome);
}

std::vector<float> LinferScorer::nextLogits(
    const std::vector<int32_t>& context_ids,
    int max_budget_ms,
    ScoreOutcome* outcome,
    uint64_t generation) {
    if (outcome) *outcome = ScoreOutcome::Failed;
    if (max_budget_ms <= 0) {
        if (outcome) *outcome = ScoreOutcome::Disabled;
        return {};
    }
    if (!impl_ || context_ids.empty()) return {};
    uint64_t effective_gen = generation;
    if (generation != 0) {
        if (generation < impl_->active_gen.load(std::memory_order_acquire)) {
            if (outcome) *outcome = ScoreOutcome::Stale;
            return {};
        }
    } else {
        effective_gen = impl_->active_gen.fetch_add(1, std::memory_order_acq_rel) + 1;
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(max_budget_ms);
    std::unique_lock<std::mutex> lock(impl_->mu, std::try_to_lock);
    if (!lock || !isLoaded()) return {};
    if (impl_->aborted(effective_gen, deadline, outcome)) return {};

    std::vector<int32_t> cropped = context_ids;
    if (cropped.size() > impl_->max_ctx) {
        const size_t drop = cropped.size() - impl_->max_ctx;
        cropped.erase(cropped.begin() + 1, cropped.begin() + 1 + static_cast<ptrdiff_t>(drop));
    }

    if (!impl_->ensurePrefixEvaluated(cropped, effective_gen, deadline, outcome)) return {};
    if (impl_->aborted(effective_gen, deadline, outcome)) return {};

    if (!impl_->has_cached_base_logits || impl_->cached_base_logits.size() != kVocabSize) {
        std::vector<float> norm_h(kHiddenDim);
        rmsNormBatch(impl_->cached_last_hidden.data(), impl_->final_norm.data(), 1, kHiddenDim, norm_h.data());
        impl_->cached_base_logits.resize(kVocabSize);
        linearForward(impl_->embed_tokens, norm_h.data(), 1, impl_->cached_base_logits.data(), impl_->pool);
        if (impl_->aborted(effective_gen, deadline, outcome)) {
            impl_->has_cached_base_logits = false;
            return {};
        }
        impl_->cached_base_lse = logNormalizer(impl_->cached_base_logits.data(), kVocabSize);
        impl_->has_cached_base_logits = true;
    }
    std::vector<float> logits = impl_->cached_base_logits;

    for (float v : logits) {
        if (!std::isfinite(v)) return {};
    }
    if (outcome) *outcome = ScoreOutcome::Complete;
    return logits;
}

std::vector<std::pair<std::string, float>> LinferScorer::predictNextWords(
    const std::string& context_prefix,
    int top_k,
    const Lexicon* lexicon,
    int max_budget_ms,
    uint64_t generation) {
    if (!impl_ || top_k <= 0 || max_budget_ms <= 0 || !isLoaded()) return {};

    std::string trimmed = context_prefix;
    while (!trimmed.empty() && trimmed.back() == ' ') trimmed.pop_back();
    const bool expect_space_prefix = !trimmed.empty() && !endsWithApostrophe(trimmed);

    std::vector<int32_t> ctx_ids;
    {
        std::unique_lock<std::mutex> lock(impl_->mu, std::try_to_lock);
        if (!lock || !isLoaded()) return {};
        ctx_ids = impl_->tokenizer.encode(trimmed, /*add_bos=*/true);
    }
    if (ctx_ids.empty()) return {};
    if (ctx_ids.size() >= impl_->max_ctx) {
        const size_t drop = ctx_ids.size() - (impl_->max_ctx - 4);
        ctx_ids.erase(ctx_ids.begin() + 1, ctx_ids.begin() + 1 + static_cast<ptrdiff_t>(drop));
    }

    ScoreOutcome out = ScoreOutcome::Skipped;
    auto logits = nextLogits(ctx_ids, max_budget_ms, &out, generation);
    if (logits.size() != kVocabSize || out != ScoreOutcome::Complete) return {};

    const double lse = logNormalizer(logits.data(), kVocabSize);

    // Deterministic single-pass scan of top word-starting tokens (preserves cached_prefix & cached_base_logits!)
    std::vector<int32_t> top_ids(kVocabSize - 4);
    for (uint32_t id = 4; id < kVocabSize; ++id) top_ids[id - 4] = static_cast<int32_t>(id);
    const size_t scan_k = std::min<size_t>(256, top_ids.size());
    std::partial_sort(top_ids.begin(), top_ids.begin() + static_cast<ptrdiff_t>(scan_k), top_ids.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });

    auto isKnownWholeWord = [&](const std::string& w) -> bool {
        if (!isValidCleanWordText(w)) return false;
        if (w == "I" || w == "a" || w == "à" || w == "y") return true;
        if (Lexicon::foldAscii(w).size() < 2) return false;
        return (lexicon == nullptr) || lexicon->isExactWord(w);
    };

    std::vector<std::pair<std::string, float>> completed;
    completed.reserve(static_cast<size_t>(top_k * 2));

    for (size_t i = 0; i < scan_k; ++i) {
        const int32_t tid = top_ids[i];
        const std::string& piece = impl_->tokenizer.tokenBytes(tid);
        if (piece.empty()) continue;
        std::string word;
        if (expect_space_prefix) {
            if (piece[0] != ' ' || piece.size() < 2) continue;
            word = piece.substr(1);
        } else {
            if (piece[0] == ' ') word = piece.substr(1);
            else word = piece;
        }
        if (!isKnownWholeWord(word)) continue;
        const float lp = static_cast<float>(static_cast<double>(logits[tid]) - lse);
        completed.emplace_back(std::move(word), lp);
        if (static_cast<int>(completed.size()) >= top_k * 4) break;
    }

    std::sort(completed.begin(), completed.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });

    std::vector<std::pair<std::string, float>> unique_out;
    unique_out.reserve(static_cast<size_t>(top_k));
    for (auto& item : completed) {
        const std::string low = Lexicon::toLowerUtf8(item.first);
        bool dup = false;
        for (const auto& prev : unique_out) {
            if (Lexicon::toLowerUtf8(prev.first) == low) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            unique_out.push_back(std::move(item));
            if (static_cast<int>(unique_out.size()) >= top_k) break;
        }
    }
    return unique_out;
}

bool LinferScorer::traceForward(const std::vector<int32_t>& token_ids, LayerTrace& out_trace) {
    if (!impl_ || token_ids.empty() || !isLoaded()) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->loaded.load() || token_ids.size() > impl_->max_ctx) return false;

    const uint32_t m_tok = static_cast<uint32_t>(token_ids.size());
    std::vector<float> cur(static_cast<size_t>(m_tok) * kHiddenDim);
    for (uint32_t m = 0; m < m_tok; ++m) {
        if (token_ids[m] < 0 || static_cast<uint32_t>(token_ids[m]) >= kVocabSize) return false;
        impl_->embed_tokens.extractRow(static_cast<uint32_t>(token_ids[m]),
                                       cur.data() + static_cast<size_t>(m) * kHiddenDim);
    }

    const float* last_emb = cur.data() + static_cast<size_t>(m_tok - 1) * kHiddenDim;
    out_trace.embed_l2 = l2Norm(last_emb, kHiddenDim);
    out_trace.embed_head16.assign(last_emb, last_emb + 16);
    out_trace.layer_l2.clear();
    out_trace.layer_head16.clear();

    std::vector<float> normed(static_cast<size_t>(m_tok) * kHiddenDim);
    std::vector<float> q_all(static_cast<size_t>(m_tok) * kHiddenDim);
    std::vector<float> k_all(static_cast<size_t>(m_tok) * kKvDim);
    std::vector<float> v_all(static_cast<size_t>(m_tok) * kKvDim);
    std::vector<float> attn_out(static_cast<size_t>(m_tok) * kHiddenDim);
    std::vector<float> proj_out(static_cast<size_t>(m_tok) * kHiddenDim);
    std::vector<float> gate_buf(static_cast<size_t>(m_tok) * kIntermDim);
    std::vector<float> up_buf(static_cast<size_t>(m_tok) * kIntermDim);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

    for (size_t l = 0; l < impl_->layers.size(); ++l) {
        const auto& lw = impl_->layers[l];
        rmsNormBatch(cur.data(), lw.input_norm.data(), m_tok, kHiddenDim, normed.data());
        linearForward(lw.q_proj, normed.data(), m_tok, q_all.data(), impl_->pool);
        linearForward(lw.k_proj, normed.data(), m_tok, k_all.data(), impl_->pool);
        linearForward(lw.v_proj, normed.data(), m_tok, v_all.data(), impl_->pool);

        for (uint32_t m = 0; m < m_tok; ++m) {
            impl_->applyRope(q_all.data() + static_cast<size_t>(m) * kHiddenDim, kNumQHeads, m);
            impl_->applyRope(k_all.data() + static_cast<size_t>(m) * kKvDim, kNumKvHeads, m);
        }

        std::vector<float> scores;
        for (uint32_t m = 0; m < m_tok; ++m) {
            scores.resize(m + 1);
            for (uint32_t qh = 0; qh < kNumQHeads; ++qh) {
                const uint32_t kvh = qh / (kNumQHeads / kNumKvHeads);
                const float* qv = q_all.data() + static_cast<size_t>(m) * kHiddenDim + qh * kHeadDim;
                float max_s = -std::numeric_limits<float>::infinity();
                for (uint32_t p = 0; p <= m; ++p) {
                    const float* kv = k_all.data() + static_cast<size_t>(p) * kKvDim + kvh * kHeadDim;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < kHeadDim; ++d) dot += qv[d] * kv[d];
                    const float sc = dot * attn_scale;
                    scores[p] = sc;
                    if (sc > max_s) max_s = sc;
                }
                float sum_e = 0.0f;
                for (uint32_t p = 0; p <= m; ++p) {
                    scores[p] = std::exp(scores[p] - max_s);
                    sum_e += scores[p];
                }
                const float inv_e = 1.0f / sum_e;
                float* out_h = attn_out.data() + static_cast<size_t>(m) * kHiddenDim + qh * kHeadDim;
                std::fill(out_h, out_h + kHeadDim, 0.0f);
                for (uint32_t p = 0; p <= m; ++p) {
                    const float w = scores[p] * inv_e;
                    const float* vv = v_all.data() + static_cast<size_t>(p) * kKvDim + kvh * kHeadDim;
                    for (uint32_t d = 0; d < kHeadDim; ++d) out_h[d] += w * vv[d];
                }
            }
        }

        linearForward(lw.o_proj, attn_out.data(), m_tok, proj_out.data(), impl_->pool);
        for (size_t i = 0; i < cur.size(); ++i) cur[i] += proj_out[i];

        rmsNormBatch(cur.data(), lw.post_attn_norm.data(), m_tok, kHiddenDim, normed.data());
        linearForward(lw.gate_proj, normed.data(), m_tok, gate_buf.data(), impl_->pool);
        linearForward(lw.up_proj, normed.data(), m_tok, up_buf.data(), impl_->pool);
        for (size_t i = 0; i < gate_buf.size(); ++i) {
            const float g = gate_buf[i];
            gate_buf[i] = (g / (1.0f + std::exp(-g))) * up_buf[i];
        }
        linearForward(lw.down_proj, gate_buf.data(), m_tok, proj_out.data(), impl_->pool);
        for (size_t i = 0; i < cur.size(); ++i) cur[i] += proj_out[i];

        const float* lh = cur.data() + static_cast<size_t>(m_tok - 1) * kHiddenDim;
        out_trace.layer_l2.push_back(l2Norm(lh, kHiddenDim));
        out_trace.layer_head16.emplace_back(lh, lh + 16);
    }

    std::vector<float> fn_last(kHiddenDim);
    rmsNormBatch(cur.data() + static_cast<size_t>(m_tok - 1) * kHiddenDim,
                 impl_->final_norm.data(), 1, kHiddenDim, fn_last.data());
    out_trace.final_norm_l2 = l2Norm(fn_last.data(), kHiddenDim);
    out_trace.final_norm_head16.assign(fn_last.begin(), fn_last.begin() + 16);

    std::vector<float> logits(kVocabSize);
    linearForward(impl_->embed_tokens, fn_last.data(), 1, logits.data(), impl_->pool);
    std::vector<int32_t> ids(kVocabSize);
    for (uint32_t i = 0; i < kVocabSize; ++i) ids[i] = static_cast<int32_t>(i);
    std::partial_sort(ids.begin(), ids.begin() + 16, ids.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    out_trace.top16_logits.clear();
    for (int i = 0; i < 16; ++i) {
        out_trace.top16_logits.emplace_back(ids[i], logits[ids[i]]);
    }
    return true;
}

}  // namespace monolith
