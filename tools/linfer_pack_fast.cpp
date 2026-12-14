// Fast native C++17 implementation of LeanInfer.Packer (`Packer.lean` @ 7ff756e)
// for F32 and HQ8 (`hq8Tile`) `.linfer` v2 containers targeting `sm8750-hexagon-v79`.
// Produces byte-identical containers to `linfer-pack pack <plan.json> <staged.safetensors> - <out.linfer>`
// and is validated directly by the compiled Lean binary `linfer-pack inspect`.

#include "../engine/src/sha256.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr uint32_t kMagicLo = 0x4E41454Cu;  // "LEAN"
constexpr uint32_t kMagicHi = 0x52464E49u;  // "INFR"
constexpr uint32_t kVersion = 2u;
constexpr size_t kHeaderBytes = 64u;
constexpr size_t kBankRecordBytes = 32u;
constexpr size_t kTensorRecordBytes = 128u;

// TargetProfile.sm8750HexagonV79 constants (`TargetProfile.lean:36-48`)
constexpr uint64_t kTileAlignBytes = 128ULL;
constexpr uint64_t kDirectIoPageBytes = 4096ULL;
constexpr uint64_t kVaWindowBytes = 1920ULL * 1024ULL * 1024ULL;
constexpr uint64_t kBankCap32 = std::min<uint64_t>(kVaWindowBytes, 2147483647ULL);
constexpr uint64_t kMaxPinnedRpcmemBytes = 8704ULL * 1024ULL * 1024ULL;

enum class QuantFmt : uint16_t {
    kHq8Tile = 3,
    kF32 = 6,
};

uint64_t alignUp(uint64_t v, uint64_t a) {
    return a == 0 ? v : ((v + a - 1ULL) / a) * a;
}

uint64_t padTo64(uint64_t n) {
    return ((n + 63ULL) / 64ULL) * 64ULL;
}

uint64_t tiledBytes(QuantFmt fmt, uint32_t rows, uint32_t cols) {
    if (rows == 0 || cols == 0) return 0;
    if (fmt == QuantFmt::kF32) {
        uint64_t raw = static_cast<uint64_t>(rows) * cols * 4ULL;
        return ((raw + 127ULL) / 128ULL) * 128ULL;
    }
    return (padTo64(rows) / 64ULL) * (padTo64(cols) / 64ULL) * 4224ULL;
}

void writeU16LE(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

void writeU32LE(uint8_t* p, uint32_t v) {
    writeU16LE(p, static_cast<uint16_t>(v & 0xFFFFu));
    writeU16LE(p + 2, static_cast<uint16_t>((v >> 16) & 0xFFFFu));
}

void writeU64LE(uint8_t* p, uint64_t v) {
    writeU32LE(p, static_cast<uint32_t>(v & 0xFFFFFFFFULL));
    writeU32LE(p + 4, static_cast<uint32_t>((v >> 32) & 0xFFFFFFFFULL));
}

uint16_t readU16LE(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t readU32LE(const uint8_t* p) {
    return static_cast<uint32_t>(readU16LE(p)) | (static_cast<uint32_t>(readU16LE(p + 2)) << 16);
}

uint64_t readU64LE(const uint8_t* p) {
    return static_cast<uint64_t>(readU32LE(p)) | (static_cast<uint64_t>(readU32LE(p + 4)) << 32);
}

// Exact match to `TileRef.fp16Bits` (`TileRef.lean:77-102`)
uint16_t fp16Bits(double x) {
    if (std::isnan(x)) return 0x7E00u;
    uint16_t sign = (x < 0.0) ? 0x8000u : 0u;
    double a = std::fabs(x);
    if (a == 0.0) return sign;
    if (a >= 65504.0) return sign | 0x7BFFu;
    int e = 0;
    std::frexp(a, &e);
    int ex = e - 1;
    if (ex < -14) {
        double mant = std::round(std::ldexp(a, 24));
        return sign | static_cast<uint16_t>(static_cast<uint64_t>(mant));
    }
    double frac = (std::ldexp(a, -ex) - 1.0) * 1024.0;
    uint64_t mant = static_cast<uint64_t>(std::round(frac));
    int ex2 = ex;
    uint64_t mant2 = mant;
    if (mant >= 1024ULL) {
        ex2 = ex + 1;
        mant2 = 0;
    }
    if (ex2 > 15) return sign | 0x7BFFu;
    uint16_t biased = static_cast<uint16_t>(ex2 + 15);
    return sign | static_cast<uint16_t>(biased << 10) | static_cast<uint16_t>(mant2);
}

// Exact match to `TileRef.fp16ToFloat` (`TileRef.lean:104-115`)
double fp16ToDouble(uint16_t h) {
    double sign = (h & 0x8000u) ? -1.0 : 1.0;
    int ex = (h >> 10) & 0x1Fu;
    int mantBits = h & 0x3FFu;
    double mant = static_cast<double>(mantBits);
    if (ex == 0) {
        return sign * std::ldexp(mant, -24);
    }
    if (ex == 31) {
        return mantBits == 0 ? sign * INFINITY : NAN;
    }
    return sign * std::ldexp(1.0 + mant / 1024.0, ex - 15);
}

double fp16Round(double x) {
    return fp16ToDouble(fp16Bits(x));
}

// Exact match to `Packer.f32Bits` (`Packer.lean:299-322`)
uint32_t f32Bits(double x) {
    if (std::isnan(x)) return 0x7FC00000u;
    uint32_t sign = (x < 0.0) ? 0x80000000u : 0u;
    double a = std::fabs(x);
    if (a == 0.0) return sign;
    if (a >= 3.4028235677973366e38) return sign | 0x7F800000u;
    int e = 0;
    std::frexp(a, &e);
    int ex = e - 1;
    if (ex < -126) {
        double k = std::round(std::ldexp(a, 149));
        if (k >= 8388608.0) return sign | 0x00800000u;
        return sign | static_cast<uint32_t>(static_cast<uint64_t>(k));
    }
    double frac = (std::ldexp(a, -ex) - 1.0) * 8388608.0;
    uint64_t mant = static_cast<uint64_t>(std::round(frac));
    int ex2 = ex;
    uint64_t mant2 = mant;
    if (mant >= 8388608ULL) {
        ex2 = ex + 1;
        mant2 = 0;
    }
    if (ex2 > 127) return sign | 0x7F800000u;
    return sign | (static_cast<uint32_t>(ex2 + 127) << 23) | static_cast<uint32_t>(mant2);
}

double f32BitsToDouble(uint32_t b) {
    double sign = (b & 0x80000000u) ? -1.0 : 1.0;
    int ex = (b >> 23) & 0xFFu;
    int mant = b & 0x7FFFFFu;
    if (ex == 0) return sign * std::ldexp(static_cast<double>(mant), -149);
    if (ex == 255) return mant == 0 ? sign * INFINITY : NAN;
    return sign * std::ldexp(1.0 + static_cast<double>(mant) / 8388608.0, ex - 127);
}

double bf16ToDouble(uint16_t b) {
    return f32BitsToDouble(static_cast<uint32_t>(b) << 16);
}

// HQ8 QuantGrid: levels=256, offset=-128.0, symmetric=false (`TileRef.lean:237`)
inline uint32_t hq8Encode(double s, double v) {
    double t = (s == 0.0) ? 128.0 : (v / s + 128.0);
    double r = std::round(t);
    if (r < 0.0) r = 0.0;
    else if (r > 255.0) r = 255.0;
    return static_cast<uint32_t>(static_cast<uint64_t>(r));
}

inline double hq8Sse(const double* vs, double s, const std::array<uint32_t, 64>& codes) {
    double acc = 0.0;
    for (size_t i = 0; i < 64; ++i) {
        double l = static_cast<double>(codes[i]) - 128.0;
        double d = vs[i] - s * l;
        acc += d * d;
    }
    return acc;
}

// Exact match to `quantizeGroupWeighted` with uniform weights == `QuantGrid.quantizeGroup` (`Packer.lean:68-108`)
void quantizeHq8Group64(const double* vs, uint16_t& out_scale_bits, std::array<uint32_t, 64>& out_codes) {
    double amax = 0.0;
    for (size_t i = 0; i < 64; ++i) {
        double a = std::fabs(vs[i]);
        if (a > amax) amax = a;
    }
    if (amax == 0.0) {
        out_scale_bits = fp16Bits(0.0);
        for (size_t i = 0; i < 64; ++i) out_codes[i] = hq8Encode(0.0, vs[i]);
        return;
    }
    const double maxPos = 127.0;  // level(255) = 255 - 128 = 127
    const double base = amax / maxPos;
    double best_s = fp16Round(base);
    std::array<uint32_t, 64> best_c{};
    for (size_t i = 0; i < 64; ++i) best_c[i] = hq8Encode(best_s, vs[i]);
    double best_err = hq8Sse(vs, best_s, best_c);

    for (double sgn : {1.0, -1.0}) {
        for (uint32_t k = 0; k < 33; ++k) {
            double ratio = 0.5 + 0.025 * static_cast<double>(k);
            double s = fp16Round(sgn * base * ratio);
            std::array<uint32_t, 64> codes{};
            for (size_t i = 0; i < 64; ++i) codes[i] = hq8Encode(s, vs[i]);
            double err = hq8Sse(vs, s, codes);
            if (err < best_err) {
                best_s = s;
                best_c = codes;
                best_err = err;
            }
            double num = 0.0;
            double den = 0.0;
            for (size_t i = 0; i < 64; ++i) {
                double l = static_cast<double>(codes[i]) - 128.0;
                num += vs[i] * l;
                den += l * l;
            }
            if (den > 0.0) {
                double s2 = fp16Round(num / den);
                std::array<uint32_t, 64> codes2{};
                for (size_t i = 0; i < 64; ++i) codes2[i] = hq8Encode(s2, vs[i]);
                double err2 = hq8Sse(vs, s2, codes2);
                if (err2 < best_err) {
                    best_s = s2;
                    best_c = codes2;
                    best_err = err2;
                }
            }
        }
    }
    out_scale_bits = fp16Bits(best_s);
    out_codes = best_c;
}

// 8 LSB-first bit-planes x 8 bytes = 64 bytes (`TileRef.packGroup64` lines 270-275)
void packHq8Group64(const std::array<uint32_t, 64>& codes, uint8_t* dst) {
    for (uint32_t idx = 0; idx < 64; ++idx) {
        uint32_t p = idx / 8u;
        uint32_t b = idx % 8u;
        uint32_t acc = 0;
        for (uint32_t j = 0; j < 8u; ++j) {
            acc += (((codes[8u * b + j] >> p) & 1u) << j);
        }
        dst[idx] = static_cast<uint8_t>(acc);
    }
}

// Minimal JSON helpers for PackPlan & Safetensors header
struct PlanEntry {
    std::string src;
    std::string name;
    uint32_t layer = 0;
    QuantFmt fmt = QuantFmt::kF32;
    uint32_t had_block = 0;
    uint32_t rows = 0;
    uint32_t cols = 0;
};

struct SafetensorMeta {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t begin = 0;
    uint64_t end = 0;
};

void skipWs(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
}

std::string parseJsonString(const std::string& s, size_t& i) {
    skipWs(s, i);
    if (i >= s.size() || s[i] != '"') throw std::runtime_error("Expected JSON string");
    ++i;
    std::string out;
    while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\') {
            ++i;
            if (i >= s.size()) throw std::runtime_error("Dangling escape");
        }
        out.push_back(s[i++]);
    }
    if (i >= s.size()) throw std::runtime_error("Unterminated string");
    ++i;
    return out;
}

uint64_t parseJsonUint(const std::string& s, size_t& i) {
    skipWs(s, i);
    size_t start = i;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    if (start == i) throw std::runtime_error("Expected JSON integer");
    return std::stoull(s.substr(start, i - start));
}

void skipJsonValue(const std::string& s, size_t& i) {
    skipWs(s, i);
    if (i >= s.size()) throw std::runtime_error("Unexpected EOF in JSON");
    if (s[i] == '"') {
        (void)parseJsonString(s, i);
    } else if (s[i] == '{') {
        ++i;
        skipWs(s, i);
        if (i < s.size() && s[i] == '}') { ++i; return; }
        while (true) {
            (void)parseJsonString(s, i);
            skipWs(s, i);
            if (s[i] != ':') throw std::runtime_error("Expected :");
            ++i;
            skipJsonValue(s, i);
            skipWs(s, i);
            if (s[i] == '}') { ++i; break; }
            if (s[i] != ',') throw std::runtime_error("Expected ,");
            ++i;
        }
    } else if (s[i] == '[') {
        ++i;
        skipWs(s, i);
        if (i < s.size() && s[i] == ']') { ++i; return; }
        while (true) {
            skipJsonValue(s, i);
            skipWs(s, i);
            if (s[i] == ']') { ++i; break; }
            if (s[i] != ',') throw std::runtime_error("Expected ,");
            ++i;
        }
    } else {
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
               s[i] != ' ' && s[i] != '\n' && s[i] != '\r' && s[i] != '\t') {
            ++i;
        }
    }
}

std::vector<PlanEntry> parsePlanFile(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open plan: " + path);
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    size_t i = 0;
    skipWs(s, i);
    if (s[i] != '{') throw std::runtime_error("Plan must be JSON object");
    ++i;
    std::vector<PlanEntry> out;
    while (true) {
        skipWs(s, i);
        if (s[i] == '}') break;
        std::string key = parseJsonString(s, i);
        skipWs(s, i);
        if (s[i++] != ':') throw std::runtime_error("Expected :");
        if (key == "tensors") {
            skipWs(s, i);
            if (s[i++] != '[') throw std::runtime_error("Expected [");
            skipWs(s, i);
            if (s[i] == ']') { ++i; }
            else {
                while (true) {
                    skipWs(s, i);
                    if (s[i++] != '{') throw std::runtime_error("Expected { in tensor entry");
                    PlanEntry e;
                    while (true) {
                        std::string fk = parseJsonString(s, i);
                        skipWs(s, i);
                        if (s[i++] != ':') throw std::runtime_error("Expected :");
                        if (fk == "src") e.src = parseJsonString(s, i);
                        else if (fk == "name") e.name = parseJsonString(s, i);
                        else if (fk == "layer") e.layer = static_cast<uint32_t>(parseJsonUint(s, i));
                        else if (fk == "rows") e.rows = static_cast<uint32_t>(parseJsonUint(s, i));
                        else if (fk == "cols") e.cols = static_cast<uint32_t>(parseJsonUint(s, i));
                        else if (fk == "hadBlock") e.had_block = static_cast<uint32_t>(parseJsonUint(s, i));
                        else if (fk == "fmt") {
                            std::string fn = parseJsonString(s, i);
                            if (fn == "f32") e.fmt = QuantFmt::kF32;
                            else if (fn == "hq8Tile") e.fmt = QuantFmt::kHq8Tile;
                            else throw std::runtime_error("Unsupported fmt: " + fn);
                        } else {
                            skipJsonValue(s, i);
                        }
                        skipWs(s, i);
                        if (s[i] == '}') { ++i; break; }
                        if (s[i++] != ',') throw std::runtime_error("Expected ,");
                    }
                    out.push_back(e);
                    skipWs(s, i);
                    if (s[i] == ']') { ++i; break; }
                    if (s[i++] != ',') throw std::runtime_error("Expected ,");
                }
            }
        } else {
            skipJsonValue(s, i);
        }
        skipWs(s, i);
        if (s[i] == '}') break;
        if (s[i++] != ',') throw std::runtime_error("Expected ,");
    }
    return out;
}

std::map<std::string, SafetensorMeta> parseSafetensorsHeader(const uint8_t* buf, size_t len, size_t& data_start) {
    if (len < 8) throw std::runtime_error("Truncated safetensors");
    uint64_t hdr_len = readU64LE(buf);
    if (8 + hdr_len > len) throw std::runtime_error("Invalid safetensors header length");
    data_start = 8 + static_cast<size_t>(hdr_len);
    std::string s(reinterpret_cast<const char*>(buf + 8), static_cast<size_t>(hdr_len));
    size_t i = 0;
    skipWs(s, i);
    if (s[i++] != '{') throw std::runtime_error("Safetensors header must be JSON object");
    std::map<std::string, SafetensorMeta> index;
    skipWs(s, i);
    if (s[i] == '}') return index;
    while (true) {
        std::string tname = parseJsonString(s, i);
        skipWs(s, i);
        if (s[i++] != ':') throw std::runtime_error("Expected :");
        if (tname == "__metadata__") {
            skipJsonValue(s, i);
        } else {
            skipWs(s, i);
            if (s[i++] != '{') throw std::runtime_error("Expected {");
            SafetensorMeta m;
            while (true) {
                std::string fk = parseJsonString(s, i);
                skipWs(s, i);
                if (s[i++] != ':') throw std::runtime_error("Expected :");
                if (fk == "dtype") {
                    m.dtype = parseJsonString(s, i);
                } else if (fk == "shape") {
                    skipWs(s, i);
                    if (s[i++] != '[') throw std::runtime_error("Expected [");
                    skipWs(s, i);
                    if (s[i] == ']') { ++i; }
                    else {
                        while (true) {
                            m.shape.push_back(parseJsonUint(s, i));
                            skipWs(s, i);
                            if (s[i] == ']') { ++i; break; }
                            if (s[i++] != ',') throw std::runtime_error("Expected ,");
                        }
                    }
                } else if (fk == "data_offsets") {
                    skipWs(s, i);
                    if (s[i++] != '[') throw std::runtime_error("Expected [");
                    m.begin = parseJsonUint(s, i);
                    skipWs(s, i);
                    if (s[i++] != ',') throw std::runtime_error("Expected ,");
                    m.end = parseJsonUint(s, i);
                    skipWs(s, i);
                    if (s[i++] != ']') throw std::runtime_error("Expected ]");
                } else {
                    skipJsonValue(s, i);
                }
                skipWs(s, i);
                if (s[i] == '}') { ++i; break; }
                if (s[i++] != ',') throw std::runtime_error("Expected ,");
            }
            index[tname] = m;
        }
        skipWs(s, i);
        if (s[i] == '}') break;
        if (s[i++] != ',') throw std::runtime_error("Expected ,");
    }
    return index;
}

std::vector<double> decodeSafetensor(const uint8_t* file_buf, size_t data_start, const SafetensorMeta& m) {
    const uint8_t* p = file_buf + data_start + m.begin;
    size_t byte_len = static_cast<size_t>(m.end - m.begin);
    if (m.dtype == "F16") {
        size_t n = byte_len / 2;
        std::vector<double> out(n);
        for (size_t i = 0; i < n; ++i) out[i] = fp16ToDouble(readU16LE(p + i * 2));
        return out;
    }
    if (m.dtype == "BF16") {
        size_t n = byte_len / 2;
        std::vector<double> out(n);
        for (size_t i = 0; i < n; ++i) out[i] = bf16ToDouble(readU16LE(p + i * 2));
        return out;
    }
    if (m.dtype == "F32") {
        size_t n = byte_len / 4;
        std::vector<double> out(n);
        for (size_t i = 0; i < n; ++i) out[i] = f32BitsToDouble(readU32LE(p + i * 4));
        return out;
    }
    throw std::runtime_error("Unsupported dtype: " + m.dtype);
}

std::vector<uint8_t> packTensorPayload(const PlanEntry& e, const std::vector<double>& w) {
    const uint64_t total = tiledBytes(e.fmt, e.rows, e.cols);
    std::vector<uint8_t> buf(static_cast<size_t>(total), 0);
    if (e.fmt == QuantFmt::kF32) {
        for (size_t i = 0; i < w.size(); ++i) {
            writeU32LE(buf.data() + i * 4, f32Bits(w[i]));
        }
        return buf;
    }
    // HQ8 padded to 64x64 super-tiles (`quantizeTilePadded?` in `Packer.lean:259-268`)
    const uint32_t pr = static_cast<uint32_t>(padTo64(e.rows));
    const uint32_t pc = static_cast<uint32_t>(padTo64(e.cols));
    std::vector<double> padded(static_cast<size_t>(pr) * pc, 0.0);
    for (uint32_t r = 0; r < e.rows; ++r) {
        std::memcpy(
            padded.data() + static_cast<size_t>(r) * pc,
            w.data() + static_cast<size_t>(r) * e.cols,
            e.cols * sizeof(double));
    }
    const uint32_t col_groups = pc / 64u;
    const unsigned hw_threads = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    auto worker = [&](uint32_t r_begin, uint32_t r_end) {
        for (uint32_t r = r_begin; r < r_end; ++r) {
            for (uint32_t cg = 0; cg < col_groups; ++cg) {
                const double* vs = padded.data() + static_cast<size_t>(r) * pc + cg * 64u;
                uint16_t sb = 0;
                std::array<uint32_t, 64> codes{};
                quantizeHq8Group64(vs, sb, codes);
                size_t st_base = (static_cast<size_t>(r / 64u) * col_groups + cg) * 4224u;
                size_t plane_off = st_base + static_cast<size_t>(r % 64u) * 64u;
                size_t scale_off = st_base + 4096u + static_cast<size_t>(r % 64u) * 2u;
                packHq8Group64(codes, buf.data() + plane_off);
                writeU16LE(buf.data() + scale_off, sb);
            }
        }
    };
    if (pr >= 128 && hw_threads > 1) {
        std::vector<std::thread> pool;
        for (unsigned t = 0; t < hw_threads; ++t) {
            uint32_t rb = (pr * t) / hw_threads;
            uint32_t re = (pr * (t + 1)) / hw_threads;
            pool.emplace_back(worker, rb, re);
        }
        for (auto& th : pool) th.join();
    } else {
        worker(0, pr);
    }
    return buf;
}

struct BankRecord {
    uint32_t bank_id = 0;
    uint32_t residency = 0;  // 0 = pinnedRpcmem, 1 = pagedOdirectRing
    uint32_t first_layer = 0;
    uint32_t last_layer = 0;
    uint64_t host_offset = 0;
    uint64_t total_bytes = 0;
};

struct TensorRecord {
    PlanEntry plan;
    uint32_t bank_id = 0;
    uint64_t in_bank_offset = 0;
    uint64_t byte_len = 0;
    uint32_t crc32 = 0;
    uint64_t abs_offset = 0;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: linfer_pack_fast <plan.json> <staged.safetensors> <out.linfer>\n";
        return 1;
    }
    try {
        auto plan = parsePlanFile(argv[1]);
        if (plan.empty()) throw std::runtime_error("Empty plan");

        std::ifstream sf(argv[2], std::ios::binary | std::ios::ate);
        if (!sf) throw std::runtime_error(std::string("Cannot open safetensors: ") + argv[2]);
        size_t sf_len = static_cast<size_t>(sf.tellg());
        sf.seekg(0);
        std::vector<uint8_t> sf_buf(sf_len);
        sf.read(reinterpret_cast<char*>(sf_buf.data()), static_cast<std::streamsize>(sf_len));

        size_t data_start = 0;
        auto index = parseSafetensorsHeader(sf_buf.data(), sf_buf.size(), data_start);

        // Sort entries by `(layerIdx, name)` matching `planLinferLayout?` (`Packer.lean:511-512`).
        std::vector<PlanEntry> sorted = plan;
        std::sort(sorted.begin(), sorted.end(), [](const PlanEntry& a, const PlanEntry& b) {
            if (a.layer != b.layer) return a.layer < b.layer;
            return a.name < b.name;
        });

        struct Draft {
            uint32_t first_layer = 0;
            uint32_t last_layer = 0;
            uint64_t total_bytes = 0;
            uint32_t residency = 0;
            std::vector<std::pair<uint64_t, PlanEntry>> entries;
        };

        std::vector<Draft> drafts;
        bool cur_open = false;
        uint32_t cur_first = 0;
        uint32_t cur_last = 0;
        uint64_t cur_used = 0;
        std::vector<std::pair<uint64_t, PlanEntry>> cur_entries;
        uint64_t pinned_so_far = 0;

        for (const auto& e : sorted) {
            uint64_t byte_len = tiledBytes(e.fmt, e.rows, e.cols);
            uint64_t start = alignUp(cur_used, kTileAlignBytes);
            if (cur_open && (start + byte_len > kBankCap32 || e.layer < cur_first)) {
                uint64_t total = alignUp(cur_used, kDirectIoPageBytes);
                uint32_t res = (pinned_so_far + total <= kMaxPinnedRpcmemBytes) ? 0u : 1u;
                if (res == 0u) pinned_so_far += total;
                drafts.push_back({cur_first, cur_last, total, res, cur_entries});
                cur_open = false;
                cur_used = 0;
                cur_entries.clear();
            }
            start = alignUp(cur_used, kTileAlignBytes);
            if (!cur_open) {
                cur_first = e.layer;
                cur_open = true;
            }
            if (start + byte_len > kBankCap32) throw std::runtime_error("Tensor exceeds bank cap");
            cur_last = std::max(cur_last, e.layer);
            cur_entries.push_back({start, e});
            cur_used = start + byte_len;
        }
        if (cur_open) {
            uint64_t total = alignUp(cur_used, kDirectIoPageBytes);
            uint32_t res = (pinned_so_far + total <= kMaxPinnedRpcmemBytes) ? 0u : 1u;
            drafts.push_back({cur_first, cur_last, total, res, cur_entries});
        }

        const uint64_t dir_end = kHeaderBytes + drafts.size() * kBankRecordBytes + sorted.size() * kTensorRecordBytes;
        const uint64_t data_offset = alignUp(dir_end, kDirectIoPageBytes);

        std::vector<BankRecord> banks;
        std::vector<TensorRecord> tensors;
        uint64_t host_off = data_offset;
        uint32_t bank_id = 0;
        for (const auto& d : drafts) {
            banks.push_back({bank_id, d.residency, d.first_layer, d.last_layer, host_off, d.total_bytes});
            for (const auto& p : d.entries) {
                TensorRecord tr;
                tr.plan = p.second;
                tr.bank_id = bank_id;
                tr.in_bank_offset = p.first;
                tr.byte_len = tiledBytes(tr.plan.fmt, tr.plan.rows, tr.plan.cols);
                tr.abs_offset = host_off + p.first;
                tensors.push_back(tr);
            }
            host_off += d.total_bytes;
            ++bank_id;
        }
        const uint64_t total_file_bytes = host_off;

        std::vector<uint8_t> out(static_cast<size_t>(total_file_bytes), 0);

        for (auto& tr : tensors) {
            auto it = index.find(tr.plan.src);
            if (it == index.end()) throw std::runtime_error("Missing source tensor: " + tr.plan.src);
            const auto& meta = it->second;
            if (meta.shape.size() != 2 || meta.shape[0] != tr.plan.rows || meta.shape[1] != tr.plan.cols) {
                throw std::runtime_error("Shape mismatch for " + tr.plan.src);
            }
            auto w = decodeSafetensor(sf_buf.data(), data_start, meta);
            auto payload = packTensorPayload(tr.plan, w);
            if (payload.size() != tr.byte_len) throw std::runtime_error("Payload byte length mismatch");
            tr.crc32 = monolith::crc32Ieee(payload.data(), payload.size());
            std::memcpy(out.data() + tr.abs_offset, payload.data(), payload.size());
        }

        // Encode header + bank table + tensor table (`encodeLinferDirectory?` in `LinferFormat.lean:244-292`)
        writeU32LE(out.data() + 0, kMagicLo);
        writeU32LE(out.data() + 4, kMagicHi);
        writeU32LE(out.data() + 8, kVersion);
        writeU32LE(out.data() + 12, 0u);  // flags
        writeU32LE(out.data() + 16, static_cast<uint32_t>(banks.size()));
        writeU32LE(out.data() + 20, static_cast<uint32_t>(tensors.size()));
        writeU64LE(out.data() + 24, data_offset);

        size_t off = kHeaderBytes;
        for (const auto& b : banks) {
            writeU32LE(out.data() + off + 0, b.bank_id);
            writeU32LE(out.data() + off + 4, b.residency);
            writeU32LE(out.data() + off + 8, b.first_layer);
            writeU32LE(out.data() + off + 12, b.last_layer);
            writeU64LE(out.data() + off + 16, b.host_offset);
            writeU64LE(out.data() + off + 24, b.total_bytes);
            off += kBankRecordBytes;
        }
        for (const auto& t : tensors) {
            if (t.plan.name.empty() || t.plan.name.size() > 64) {
                throw std::runtime_error("Invalid tensor name length: " + t.plan.name);
            }
            std::memcpy(out.data() + off, t.plan.name.data(), t.plan.name.size());
            writeU32LE(out.data() + off + 64, t.plan.layer);
            writeU16LE(out.data() + off + 68, static_cast<uint16_t>(t.plan.fmt));
            writeU16LE(out.data() + off + 70, 0u);
            writeU32LE(out.data() + off + 72, t.plan.had_block);
            writeU32LE(out.data() + off + 76, t.plan.rows);
            writeU32LE(out.data() + off + 80, t.plan.cols);
            writeU32LE(out.data() + off + 84, t.bank_id);
            writeU64LE(out.data() + off + 88, t.in_bank_offset);
            writeU64LE(out.data() + off + 96, t.byte_len);
            writeU32LE(out.data() + off + 104, t.crc32);
            off += kTensorRecordBytes;
        }

        uint32_t h_crc = monolith::crc32Ieee(out.data(), 56);
        uint32_t d_crc = monolith::crc32Ieee(out.data() + kHeaderBytes, static_cast<size_t>(dir_end - kHeaderBytes));
        writeU32LE(out.data() + 56, h_crc);
        writeU32LE(out.data() + 60, d_crc);

        std::ofstream of(argv[3], std::ios::binary | std::ios::trunc);
        if (!of) throw std::runtime_error(std::string("Cannot write output: ") + argv[3]);
        of.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
        of.flush();
        if (!of) throw std::runtime_error("Write failed");

        std::cout << "[linfer_pack_fast] wrote " << argv[3]
                  << " (" << out.size() << " B, banks=" << banks.size()
                  << ", tensors=" << tensors.size()
                  << ", dataOffset=" << data_offset << ")\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "linfer_pack_fast error: " << ex.what() << "\n";
        return 1;
    }
}
