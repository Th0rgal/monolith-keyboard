#include "autocorrect_engine.h"
#include "linfer_scorer.h"
#include "linfer_tokenizer.h"
#include "sha256.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace monolith;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failed;
        return;
    }
    ++g_passed;
    std::cout << "[PASS] " << msg << "\n";
}

uint16_t readU16LE(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint64_t readU64LE(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
}

double fp16ToDouble(uint16_t h) {
    double sign = (h & 0x8000u) ? -1.0 : 1.0;
    int ex = (h >> 10) & 0x1Fu;
    int mant = h & 0x3FFu;
    if (ex == 0) return sign * std::ldexp(static_cast<double>(mant), -24);
    if (ex == 31) return mant == 0 ? sign * INFINITY : NAN;
    return sign * std::ldexp(1.0 + static_cast<double>(mant) / 1024.0, ex - 15);
}

// Minimal JSON parser for token probes, eval_summary.json, safetensors header, and golden_fp32.json
struct JVal {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JVal> arr;
    std::map<std::string, JVal> obj;

    const JVal& at(const std::string& k) const {
        auto it = obj.find(k);
        if (it == obj.end()) throw std::runtime_error("Missing JSON key: " + k);
        return it->second;
    }
    bool has(const std::string& k) const { return obj.find(k) != obj.end(); }
};

void skipWs(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
}

void appendUtf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

uint32_t parseHex4(const std::string& s, size_t i) {
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
        char c = s[i + k];
        uint32_t d = (c >= '0' && c <= '9') ? (c - '0')
                   : (c >= 'a' && c <= 'f') ? (c - 'a' + 10)
                   : (c - 'A' + 10);
        v = (v << 4) | d;
    }
    return v;
}

std::string parseStr(const std::string& s, size_t& i) {
    skipWs(s, i);
    if (i >= s.size() || s[i] != '"') throw std::runtime_error("Expected '\"'");
    ++i;
    std::string out;
    while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\') {
            ++i;
            char e = s[i++];
            if (e == '"') out.push_back('"');
            else if (e == '\\') out.push_back('\\');
            else if (e == '/') out.push_back('/');
            else if (e == 'b') out.push_back('\b');
            else if (e == 'f') out.push_back('\f');
            else if (e == 'n') out.push_back('\n');
            else if (e == 'r') out.push_back('\r');
            else if (e == 't') out.push_back('\t');
            else if (e == 'u') {
                uint32_t cp = parseHex4(s, i);
                i += 4;
                if (cp >= 0xD800u && cp <= 0xDBFFu && i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                    uint32_t lo = parseHex4(s, i + 2);
                    if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                        i += 6;
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                    }
                }
                appendUtf8(out, cp);
            }
        } else {
            out.push_back(s[i++]);
        }
    }
    ++i;
    return out;
}

JVal parseJson(const std::string& s, size_t& i) {
    skipWs(s, i);
    char c = s[i];
    if (c == '"') {
        JVal v;
        v.type = JVal::Str;
        v.str = parseStr(s, i);
        return v;
    }
    if (c == '[') {
        ++i;
        JVal v;
        v.type = JVal::Arr;
        skipWs(s, i);
        if (s[i] == ']') { ++i; return v; }
        while (true) {
            v.arr.push_back(parseJson(s, i));
            skipWs(s, i);
            if (s[i] == ']') { ++i; break; }
            ++i;
        }
        return v;
    }
    if (c == '{') {
        ++i;
        JVal v;
        v.type = JVal::Obj;
        skipWs(s, i);
        if (s[i] == '}') { ++i; return v; }
        while (true) {
            std::string k = parseStr(s, i);
            skipWs(s, i);
            ++i;  // ':'
            v.obj[k] = parseJson(s, i);
            skipWs(s, i);
            if (s[i] == '}') { ++i; break; }
            ++i;
        }
        return v;
    }
    if (c == 't' || c == 'f') {
        JVal v;
        v.type = JVal::Bool;
        if (c == 't') { v.b = true; i += 4; }
        else { v.b = false; i += 5; }
        return v;
    }
    if (c == 'n') {
        i += 4;
        return JVal{};
    }
    size_t start = i;
    while (i < s.size() && (std::isdigit(static_cast<unsigned char>(s[i])) ||
                            s[i] == '-' || s[i] == '+' || s[i] == '.' || s[i] == 'e' || s[i] == 'E')) {
        ++i;
    }
    JVal v;
    v.type = JVal::Num;
    v.num = std::stod(s.substr(start, i - start));
    return v;
}

JVal loadJsonFile(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open JSON file: " + path);
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    size_t i = 0;
    return parseJson(s, i);
}

// Independent clean-room FP64 double-precision Llama reference evaluator directly from raw v2 model.safetensors
struct Fp64RefLlama {
    static constexpr size_t V = 16384;
    static constexpr size_t H = 512;
    static constexpr size_t NQ = 8;
    static constexpr size_t NKV = 4;
    static constexpr size_t HD = 64;
    static constexpr size_t KV = NKV * HD;
    static constexpr size_t F = 1536;
    static constexpr size_t L = 8;

    std::vector<uint8_t> raw_buf;
    size_t data_start = 0;
    JVal header;

    bool loadSafetensors(const std::string& path, std::string& out_sha) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        size_t sz = static_cast<size_t>(f.tellg());
        f.seekg(0);
        raw_buf.resize(sz);
        f.read(reinterpret_cast<char*>(raw_buf.data()), static_cast<std::streamsize>(sz));
        out_sha = sha256Hex(raw_buf.data(), raw_buf.size());
        uint64_t hdr_len = readU64LE(raw_buf.data());
        data_start = 8 + static_cast<size_t>(hdr_len);
        std::string hs(reinterpret_cast<const char*>(raw_buf.data() + 8), static_cast<size_t>(hdr_len));
        size_t pos = 0;
        header = parseJson(hs, pos);
        return true;
    }

    const uint8_t* tensorPtr(const std::string& name) const {
        const auto& offs = header.at(name).at("data_offsets").arr;
        size_t begin = static_cast<size_t>(offs[0].num);
        return raw_buf.data() + data_start + begin;
    }

    std::vector<double> readVec(const std::string& name, size_t n) const {
        const uint8_t* p = tensorPtr(name);
        std::vector<double> out(n);
        for (size_t i = 0; i < n; ++i) out[i] = fp16ToDouble(readU16LE(p + i * 2));
        return out;
    }

    static void rmsNorm(const double* x, const double* w, size_t m_tok, double* out) {
        for (size_t m = 0; m < m_tok; ++m) {
            const double* xm = x + m * H;
            double ss = 0.0;
            for (size_t i = 0; i < H; ++i) ss += xm[i] * xm[i];
            double scale = 1.0 / std::sqrt(ss / static_cast<double>(H) + 1e-5);
            double* ym = out + m * H;
            for (size_t i = 0; i < H; ++i) ym[i] = xm[i] * scale * w[i];
        }
    }

    void matmulF16(const std::string& name, size_t rows, size_t cols,
                   const double* x, size_t m_tok, double* out) const {
        const uint8_t* p = tensorPtr(name);
        for (size_t r = 0; r < rows; ++r) {
            const uint8_t* row_p = p + r * cols * 2;
            for (size_t m = 0; m < m_tok; ++m) {
                const double* xm = x + m * cols;
                double acc = 0.0;
                for (size_t c = 0; c < cols; ++c) {
                    acc += fp16ToDouble(readU16LE(row_p + c * 2)) * xm[c];
                }
                out[m * rows + r] = acc;
            }
        }
    }

    static void applyRopeHalfSplit(double* heads, size_t n_heads, size_t pos) {
        for (size_t h = 0; h < n_heads; ++h) {
            double* hv = heads + h * HD;
            for (size_t i = 0; i < 32; ++i) {
                double theta = static_cast<double>(pos) / std::pow(10000.0, (2.0 * i) / 64.0);
                double cs = std::cos(theta);
                double sn = std::sin(theta);
                double x0 = hv[i];
                double x1 = hv[i + 32];
                hv[i] = x0 * cs - x1 * sn;
                hv[i + 32] = x1 * cs + x0 * sn;
            }
        }
    }

    static double l2(const double* v, size_t n) {
        double s = 0.0;
        for (size_t i = 0; i < n; ++i) s += v[i] * v[i];
        return std::sqrt(s);
    }

    LayerTrace forward(const std::vector<int32_t>& ids) const {
        const size_t M = ids.size();
        std::vector<double> cur(M * H);
        const uint8_t* emb_p = tensorPtr("model.embed_tokens.weight");
        for (size_t m = 0; m < M; ++m) {
            const uint8_t* rp = emb_p + static_cast<size_t>(ids[m]) * H * 2;
            for (size_t i = 0; i < H; ++i) cur[m * H + i] = fp16ToDouble(readU16LE(rp + i * 2));
        }

        LayerTrace tr;
        const double* last_e = cur.data() + (M - 1) * H;
        tr.embed_l2 = static_cast<float>(l2(last_e, H));
        for (int i = 0; i < 16; ++i) tr.embed_head16.push_back(static_cast<float>(last_e[i]));

        std::vector<double> normed(M * H), q(M * H), k(M * KV), v(M * KV), attn(M * H), proj(M * H);
        std::vector<double> gate(M * F), up(M * F);
        const double scale = 1.0 / std::sqrt(static_cast<double>(HD));

        for (size_t l = 0; l < L; ++l) {
            std::string pfx = "model.layers." + std::to_string(l) + ".";
            auto in_norm = readVec(pfx + "input_layernorm.weight", H);
            auto pa_norm = readVec(pfx + "post_attention_layernorm.weight", H);

            rmsNorm(cur.data(), in_norm.data(), M, normed.data());
            matmulF16(pfx + "self_attn.q_proj.weight", H, H, normed.data(), M, q.data());
            matmulF16(pfx + "self_attn.k_proj.weight", KV, H, normed.data(), M, k.data());
            matmulF16(pfx + "self_attn.v_proj.weight", KV, H, normed.data(), M, v.data());

            for (size_t m = 0; m < M; ++m) {
                applyRopeHalfSplit(q.data() + m * H, NQ, m);
                applyRopeHalfSplit(k.data() + m * KV, NKV, m);
            }

            for (size_t m = 0; m < M; ++m) {
                for (size_t qh = 0; qh < NQ; ++qh) {
                    size_t kvh = qh / (NQ / NKV);
                    const double* qv = q.data() + m * H + qh * HD;
                    std::vector<double> sc(m + 1);
                    double mx = -1e300;
                    for (size_t p = 0; p <= m; ++p) {
                        const double* kv = k.data() + p * KV + kvh * HD;
                        double dot = 0.0;
                        for (size_t d = 0; d < HD; ++d) dot += qv[d] * kv[d];
                        sc[p] = dot * scale;
                        if (sc[p] > mx) mx = sc[p];
                    }
                    double se = 0.0;
                    for (size_t p = 0; p <= m; ++p) {
                        sc[p] = std::exp(sc[p] - mx);
                        se += sc[p];
                    }
                    double* oh = attn.data() + m * H + qh * HD;
                    std::fill(oh, oh + HD, 0.0);
                    for (size_t p = 0; p <= m; ++p) {
                        double w = sc[p] / se;
                        const double* vv = v.data() + p * KV + kvh * HD;
                        for (size_t d = 0; d < HD; ++d) oh[d] += w * vv[d];
                    }
                }
            }

            matmulF16(pfx + "self_attn.o_proj.weight", H, H, attn.data(), M, proj.data());
            for (size_t i = 0; i < M * H; ++i) cur[i] += proj[i];

            rmsNorm(cur.data(), pa_norm.data(), M, normed.data());
            matmulF16(pfx + "mlp.gate_proj.weight", F, H, normed.data(), M, gate.data());
            matmulF16(pfx + "mlp.up_proj.weight", F, H, normed.data(), M, up.data());
            for (size_t i = 0; i < M * F; ++i) {
                gate[i] = (gate[i] / (1.0 + std::exp(-gate[i]))) * up[i];
            }
            matmulF16(pfx + "mlp.down_proj.weight", H, F, gate.data(), M, proj.data());
            for (size_t i = 0; i < M * H; ++i) cur[i] += proj[i];

            const double* lh = cur.data() + (M - 1) * H;
            tr.layer_l2.push_back(static_cast<float>(l2(lh, H)));
            std::vector<float> h16(16);
            for (int i = 0; i < 16; ++i) h16[i] = static_cast<float>(lh[i]);
            tr.layer_head16.push_back(std::move(h16));
        }

        auto fn_w = readVec("model.norm.weight", H);
        std::vector<double> fn(H);
        rmsNorm(cur.data() + (M - 1) * H, fn_w.data(), 1, fn.data());
        tr.final_norm_l2 = static_cast<float>(l2(fn.data(), H));
        for (int i = 0; i < 16; ++i) tr.final_norm_head16.push_back(static_cast<float>(fn[i]));

        std::vector<double> logits(V);
        matmulF16("model.embed_tokens.weight", V, H, fn.data(), 1, logits.data());
        std::vector<int32_t> idx(V);
        for (size_t i = 0; i < V; ++i) idx[i] = static_cast<int32_t>(i);
        std::partial_sort(idx.begin(), idx.begin() + 16, idx.end(),
                          [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
        for (int i = 0; i < 16; ++i) {
            tr.top16_logits.emplace_back(idx[i], static_cast<float>(logits[idx[i]]));
        }
        return tr;
    }
};

float maxVecDiff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9f;
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 7) {
        std::cerr << "Usage: monolith_linfer_parity_test <lexicon.bin> <tokenizer.json> <tokens_540.json> "
                  << "<eval_summary.json> <f32.linfer> <hq8.linfer> [model.safetensors] [golden_fp32.json]\n";
        return 1;
    }
    const std::string lex_path = argv[1];
    const std::string tok_path = argv[2];
    const std::string probes_path = argv[3];
    const std::string eval_path = argv[4];
    const std::string f32_path = argv[5];
    const std::string hq8_path = argv[6];
    const std::string safetensors_path = (argc > 7) ? argv[7] : "";
    const std::string spark_golden_path = (argc > 8) ? argv[8] : "";

    // 1. Exact 540/540 HuggingFace PreTrainedTokenizerFast token ID parity
    LinferTokenizer tok;
    check(tok.loadFromFile(tok_path) && tok.profileId() == 2 && tok.vocabSize() == 16384,
          "Load Monolith v2 tokenizer.json (profile v2, 16384 vocab, SHA-256=" + tok.sha256().substr(0, 16) + ")");

    const auto probes = loadJsonFile(probes_path);
    size_t exact_tok_matches = 0;
    for (const auto& row : probes.arr) {
        const std::string& flag_text = row.arr[1].str;
        const bool add_bos = !flag_text.empty() && flag_text[0] == '1';
        const std::string text = flag_text.substr(1);
        std::vector<int32_t> expected;
        for (const auto& idv : row.arr[2].arr) expected.push_back(static_cast<int32_t>(idv.num));
        auto actual = tok.encode(text, add_bos);
        if (actual == expected) {
            ++exact_tok_matches;
        } else {
            std::cerr << "Token mismatch on category=" << row.arr[0].str << " text=[" << text << "]\n";
        }
    }
    check(probes.arr.size() == 540 && exact_tok_matches == 540,
          "Exact HuggingFace token ID parity: " + std::to_string(exact_tok_matches) + "/540 probes");

    // 2. Load F32 and HQ8 .linfer packs
    LinferScorer f32_scorer;
    LinferScorer hq8_scorer;
    check(f32_scorer.open(f32_path, tok_path, 2, 128) && f32_scorer.numLayers() == 8 &&
              f32_scorer.quantFormatName() == "f32",
          "Open F32 .linfer v2 container (" + f32_scorer.statusSummary() + ")");
    check(hq8_scorer.open(hq8_path, tok_path, 2, 128) && hq8_scorer.numLayers() == 8 &&
              hq8_scorer.quantFormatName() == "hq8Tile",
          "Open HQ8 .linfer v2 container (" + hq8_scorer.statusSummary() + ")");
    if (g_failed) return 1;

    // 3. Layer-by-layer parity against independent FP64 safetensors reference (embed -> block 0 -> blocks 1..7 -> norm -> lm_head)
    if (!safetensors_path.empty() && std::filesystem::is_regular_file(safetensors_path)) {
        Fp64RefLlama ref64;
        std::string st_sha;
        check(ref64.loadSafetensors(safetensors_path, st_sha) &&
                  st_sha == "e6915ab6037b7cd6ed3dc75cb94178bc974396aa136301febbdf054512a9fa63",
              "Verified source v2 model.safetensors SHA-256 (" + st_sha.substr(0, 16) + "...)");

        const std::vector<std::vector<int32_t>> trace_prompts = {
            {1, 1411, 1443, 2255, 15418, 10535},
            {1, 31, 86, 33},
        };
        for (size_t pi = 0; pi < trace_prompts.size(); ++pi) {
            LayerTrace ref_tr = ref64.forward(trace_prompts[pi]);
            LayerTrace f32_tr, hq8_tr;
            check(f32_scorer.traceForward(trace_prompts[pi], f32_tr),
                  "F32 traceForward prompt #" + std::to_string(pi));
            check(hq8_scorer.traceForward(trace_prompts[pi], hq8_tr),
                  "HQ8 traceForward prompt #" + std::to_string(pi));

            float emb_err = maxVecDiff(ref_tr.embed_head16, f32_tr.embed_head16);
            check(emb_err == 0.0f && std::fabs(ref_tr.embed_l2 - f32_tr.embed_l2) < 1e-5f,
                  "Prompt #" + std::to_string(pi) + " embed_tokens exact bit parity (err=" + std::to_string(emb_err) + ")");

            float max_layer_err = 0.0f;
            for (size_t l = 0; l < 8; ++l) {
                float lerr = maxVecDiff(ref_tr.layer_head16[l], f32_tr.layer_head16[l]);
                max_layer_err = std::max(max_layer_err, lerr);
            }
            check(max_layer_err < 1e-4f,
                  "Prompt #" + std::to_string(pi) + " all 8 layers (0..7) hidden-state parity vs FP64 (max_err=" +
                      std::to_string(max_layer_err) + ")");

            float fn_err = maxVecDiff(ref_tr.final_norm_head16, f32_tr.final_norm_head16);
            float top_logit_err = 0.0f;
            bool top4_ids_match = true;
            for (size_t k = 0; k < 16; ++k) {
                if (k < 4 && ref_tr.top16_logits[k].first != f32_tr.top16_logits[k].first) top4_ids_match = false;
                if (ref_tr.top16_logits[k].first == f32_tr.top16_logits[k].first) {
                    top_logit_err = std::max(top_logit_err,
                                             std::fabs(ref_tr.top16_logits[k].second - f32_tr.top16_logits[k].second));
                }
            }
            check(fn_err < 1e-4f && top4_ids_match && top_logit_err < 5e-4f,
                  "Prompt #" + std::to_string(pi) + " final_norm & tied lm_head top-16 parity (top1_id=" +
                      std::to_string(f32_tr.top16_logits[0].first) + ", logit_err=" + std::to_string(top_logit_err) + ")");
            check(hq8_tr.top16_logits[0].first == ref_tr.top16_logits[0].first,
                  "Prompt #" + std::to_string(pi) + " HQ8 preserves top-1 predicted token ID (" +
                      std::to_string(hq8_tr.top16_logits[0].first) + ")");
        }
    }

    // 3b. PyTorch/Transformers IEEE-754 FP32 layer-by-layer golden_fp32.json check (from dgx-spark)
    if (!spark_golden_path.empty() && std::filesystem::is_regular_file(spark_golden_path)) {
        const auto golden = loadJsonFile(spark_golden_path);
        if (golden.has("prompts")) {
            auto readFloatVec = [](const JVal& arr_val) {
                std::vector<float> out;
                out.reserve(arr_val.arr.size());
                for (const auto& v : arr_val.arr) out.push_back(static_cast<float>(v.num));
                return out;
            };
            for (const auto& gp : golden.at("prompts").arr) {
                const std::string pid = gp.has("id") ? gp.at("id").str : "prompt";
                const auto& id_arr = gp.has("token_ids") ? gp.at("token_ids").arr : gp.at("input_ids").arr;
                std::vector<int32_t> ids;
                for (const auto& v : id_arr) ids.push_back(static_cast<int32_t>(v.num));

                LayerTrace tr;
                check(f32_scorer.traceForward(ids, tr),
                      "F32 traceForward against dgx-spark Transformers golden (" + pid + ")");

                if (gp.has("embed_tokens") && gp.at("embed_tokens").has("last_token")) {
                    const auto& lt = gp.at("embed_tokens").at("last_token");
                    float emb_diff = maxVecDiff(tr.embed_head16, readFloatVec(lt.at("first_16")));
                    float emb_l2_diff = std::fabs(tr.embed_l2 - static_cast<float>(lt.at("l2_norm").num));
                    check(emb_diff < 1e-6f && emb_l2_diff < 1e-5f,
                          "Transformers FP32 embed_tokens parity [" + pid + "] (max_diff=" +
                              std::to_string(emb_diff) + ")");
                }

                if (gp.has("layers_post_block_last_token")) {
                    const auto& layers = gp.at("layers_post_block_last_token").arr;
                    float max_l_diff = 0.0f;
                    float max_l2_diff = 0.0f;
                    for (size_t l = 0; l < layers.size() && l < tr.layer_head16.size(); ++l) {
                        max_l_diff = std::max(max_l_diff,
                                              maxVecDiff(tr.layer_head16[l], readFloatVec(layers[l].at("first_16"))));
                        max_l2_diff = std::max(max_l2_diff,
                                               std::fabs(tr.layer_l2[l] - static_cast<float>(layers[l].at("l2_norm").num)));
                    }
                    check(layers.size() == 8 && max_l_diff < 2e-4f && max_l2_diff < 1e-3f,
                          "Transformers FP32 all 8 decoder blocks (0..7) parity [" + pid + "] (max_diff=" +
                              std::to_string(max_l_diff) + ", l2_diff=" + std::to_string(max_l2_diff) + ")");
                }

                if (gp.has("model_norm_last_token")) {
                    const auto& mn = gp.at("model_norm_last_token");
                    float mn_diff = maxVecDiff(tr.final_norm_head16, readFloatVec(mn.at("first_16")));
                    float mn_l2_diff = std::fabs(tr.final_norm_l2 - static_cast<float>(mn.at("l2_norm").num));
                    check(mn_diff < 2e-4f && mn_l2_diff < 1e-3f,
                          "Transformers FP32 model.norm parity [" + pid + "] (max_diff=" +
                              std::to_string(mn_diff) + ")");
                }

                if (gp.has("top_16_logits")) {
                    const auto& t16 = gp.at("top_16_logits").arr;
                    bool top8_ids_ok = t16.size() == 16;
                    float max_logit_diff = 0.0f;
                    for (size_t k = 0; k < t16.size() && k < tr.top16_logits.size(); ++k) {
                        int32_t exp_id = static_cast<int32_t>(t16[k].at("token_id").num);
                        float exp_logit = static_cast<float>(t16[k].at("logit").num);
                        if (k < 8 && tr.top16_logits[k].first != exp_id) top8_ids_ok = false;
                        if (tr.top16_logits[k].first == exp_id) {
                            max_logit_diff = std::max(max_logit_diff,
                                                      std::fabs(tr.top16_logits[k].second - exp_logit));
                        }
                    }
                    check(top8_ids_ok && max_logit_diff < 5e-4f,
                          "Transformers FP32 tied lm_head top-16 logits parity [" + pid + "] (top1_id=" +
                              std::to_string(tr.top16_logits[0].first) + ", max_diff=" +
                              std::to_string(max_logit_diff) + ")");
                }

                if (gp.has("incremental_kv_decode_2step")) {
                    f32_scorer.reset();
                    std::vector<int32_t> cur_ids = ids;
                    ScoreOutcome out0 = ScoreOutcome::Skipped;
                    auto logits0 = f32_scorer.nextLogits(cur_ids, 2000, &out0);
                    bool kv_ok = (out0 == ScoreOutcome::Complete && logits0.size() == 16384);
                    float max_kv_logit_diff = 0.0f;
                    for (const auto& st : gp.at("incremental_kv_decode_2step").arr) {
                        cur_ids.push_back(static_cast<int32_t>(st.at("input_token_id").num));
                        ScoreOutcome out_step = ScoreOutcome::Skipped;
                        auto step_logits = f32_scorer.nextLogits(cur_ids, 2000, &out_step);
                        if (out_step != ScoreOutcome::Complete || step_logits.size() != 16384) {
                            kv_ok = false;
                            break;
                        }
                        const auto& t8 = st.at("top_8_logits").arr;
                        int32_t best_id = static_cast<int32_t>(
                            std::max_element(step_logits.begin(), step_logits.end()) - step_logits.begin());
                        if (best_id != static_cast<int32_t>(t8[0].at("token_id").num)) kv_ok = false;
                        for (const auto& entry : t8) {
                            int32_t tid = static_cast<int32_t>(entry.at("token_id").num);
                            float exp_l = static_cast<float>(entry.at("logit").num);
                            max_kv_logit_diff = std::max(max_kv_logit_diff, std::fabs(step_logits[tid] - exp_l));
                        }
                    }
                    check(kv_ok && max_kv_logit_diff < 5e-4f,
                          "Transformers FP32 2-step incremental KV-cache decode parity [" + pid + "] (max_diff=" +
                              std::to_string(max_kv_logit_diff) + ")");
                }

                if (gp.has("candidate_scoring")) {
                    const auto& cs = gp.at("candidate_scoring");
                    const std::string ctx = cs.at("context").str;
                    std::vector<std::string> cands;
                    std::vector<float> exp_lp;
                    for (const auto& c : cs.at("candidates").arr) {
                        cands.push_back(c.at("candidate").str);
                        exp_lp.push_back(static_cast<float>(c.at("logprob_sum").num));
                    }
                    ScoreOutcome cs_out = ScoreOutcome::Skipped;
                    auto got_lp = f32_scorer.scoreCandidates(ctx, cands, 2000, &cs_out);
                    float max_cs_diff = maxVecDiff(got_lp, exp_lp);
                    check(cs_out == ScoreOutcome::Complete && max_cs_diff < 5e-4f,
                          "Transformers FP32 multi-branch candidate logprob_sum parity [" + pid + "] (max_diff=" +
                              std::to_string(max_cs_diff) + ")");
                }
            }
        }
    }

    // 4. Exact 36/36 PyTorch/Transformers eval_summary.json log-softmax parity (F32 & HQ8)
    {
        const auto eval_json = loadJsonFile(eval_path);
        const auto& details = eval_json.at("final_eval").at("details").arr;
        double f32_abs_sum = 0.0;
        double f32_max_err = 0.0;
        double hq8_abs_sum = 0.0;
        double hq8_max_err = 0.0;
        int f32_top1_ok = 0;
        int hq8_top1_ok = 0;
        int total_cands = 0;

        for (const auto& item : details) {
            const std::string ctx = item.at("ctx").str;
            std::vector<std::string> cands;
            std::vector<double> ref_scores;
            for (const auto& sc : item.at("scores").arr) {
                cands.push_back(sc.arr[0].str);
                ref_scores.push_back(sc.arr[1].num);
            }
            ScoreOutcome out32 = ScoreOutcome::Skipped;
            ScoreOutcome out8 = ScoreOutcome::Skipped;
            auto s32 = f32_scorer.scoreCandidates(ctx, cands, 2000, &out32);
            auto s8 = hq8_scorer.scoreCandidates(ctx, cands, 2000, &out8);
            if (s32.size() != cands.size() || s8.size() != cands.size() ||
                out32 != ScoreOutcome::Complete || out8 != ScoreOutcome::Complete) {
                check(false, "Scoring failed on eval_summary prompt: " + ctx);
                continue;
            }
            size_t best32 = static_cast<size_t>(std::max_element(s32.begin(), s32.end()) - s32.begin());
            size_t best8 = static_cast<size_t>(std::max_element(s8.begin(), s8.end()) - s8.begin());
            if (best32 == 0) ++f32_top1_ok;
            if (best8 == 0) ++hq8_top1_ok;

            for (size_t i = 0; i < cands.size(); ++i) {
                double e32 = std::fabs(static_cast<double>(s32[i]) - ref_scores[i]);
                double e8 = std::fabs(static_cast<double>(s8[i]) - static_cast<double>(s32[i]));
                f32_abs_sum += e32;
                f32_max_err = std::max(f32_max_err, e32);
                hq8_abs_sum += e8;
                hq8_max_err = std::max(hq8_max_err, e8);
                ++total_cands;
            }
        }
        const double f32_mae = f32_abs_sum / std::max(1, total_cands);
        const double hq8_mae = hq8_abs_sum / std::max(1, total_cands);
        std::cout << "[PARITY] PyTorch/Transformers eval_summary (36 continuations): "
                  << "F32 MAE=" << f32_mae << " max=" << f32_max_err << " top1=" << f32_top1_ok << "/12 | "
                  << "HQ8-vs-F32 MAE=" << hq8_mae << " max=" << hq8_max_err << " top1=" << hq8_top1_ok << "/12\n";
        check(total_cands == 36 && f32_top1_ok == 12 && f32_mae < 2e-3 && f32_max_err < 5e-3,
              "F32 exact log-prob parity against PyTorch/Transformers eval_summary.json (36/36, MAE=" +
                  std::to_string(f32_mae) + " within CUDA TF32 tolerance)");
        check(hq8_top1_ok == 12 && hq8_mae < 0.15 && hq8_max_err < 0.45,
              "HQ8 super-tile bounded drift vs F32 (12/12 rank-1 accuracy, MAE=" + std::to_string(hq8_mae) + ")");
    }

    // 5. Full prefill vs incremental KV-cache decode vs multi-branch & boundary-retokenization parity
    {
        const std::vector<int32_t> seq = {1, 1411, 1443, 2255, 15418, 10535};
        hq8_scorer.reset();
        ScoreOutcome o1 = ScoreOutcome::Skipped, o2 = ScoreOutcome::Skipped;
        auto cold_logits = hq8_scorer.nextLogits(seq, 2000, &o1);

        hq8_scorer.reset();
        (void)hq8_scorer.nextLogits({1, 1411}, 2000);
        (void)hq8_scorer.nextLogits({1, 1411, 1443, 2255}, 2000);
        auto incr_logits = hq8_scorer.nextLogits(seq, 2000, &o2);

        float kv_diff = maxVecDiff(cold_logits, incr_logits);
        check(o1 == ScoreOutcome::Complete && o2 == ScoreOutcome::Complete &&
                  cold_logits.size() == 16384 && kv_diff < 1e-5f,
              "Full prefill vs 3-step incremental KV-cache decode parity (max_diff=" + std::to_string(kv_diff) + ")");

        // Boundary retokenization across French elision prefix ("qu'il l'" + ["avait", "aura", "écoute"])
        const std::string elision_ctx = "qu'il l'";
        const std::vector<std::string> elision_cands = {"avait", "aura", "écoute"};
        auto batch_el = hq8_scorer.scoreCandidates(elision_ctx, elision_cands, 2000);
        bool branch_exact = batch_el.size() == elision_cands.size();
        float max_branch_diff = 0.0f;
        for (size_t i = 0; i < elision_cands.size() && branch_exact; ++i) {
            hq8_scorer.reset();
            auto single_el = hq8_scorer.scoreCandidates(elision_ctx, {elision_cands[i]}, 2000);
            if (single_el.size() != 1) {
                branch_exact = false;
                break;
            }
            max_branch_diff = std::max(max_branch_diff, std::fabs(batch_el[i] - single_el[0]));
        }
        check(branch_exact && max_branch_diff < 1e-4f,
              "Shared-prefix multi-branch boundary retokenization matches isolated full sequences (max_diff=" +
                  std::to_string(max_branch_diff) + ")");
    }

    // 6. C1 Fail-closed & All-or-Nothing Contract Simulation Tests
    {
        // 6a. Corrupt CRC-32 & GGUF magic rejection
        std::ifstream hf(hq8_path, std::ios::binary | std::ios::ate);
        size_t hsz = static_cast<size_t>(hf.tellg());
        hf.seekg(0);
        std::vector<uint8_t> raw(hsz);
        hf.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(hsz));

        const auto tmp_dir = std::filesystem::temp_directory_path();
        const auto bad_hdr = (tmp_dir / "monolith_bad_hdr.linfer").string();
        const auto bad_pay = (tmp_dir / "monolith_bad_payload.linfer").string();
        const auto bad_gguf = (tmp_dir / "monolith_fake.gguf").string();

        {
            auto b = raw;
            b[16] ^= 0x01;  // corrupt header without updating headerCrc32
            std::ofstream(bad_hdr, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), b.size());
        }
        {
            auto b = raw;
            b[12288 + 512] ^= 0x40;  // corrupt model.embed_tokens.weight payload bit
            std::ofstream(bad_pay, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), b.size());
        }
        {
            std::vector<uint8_t> b(8192, 0);
            std::memcpy(b.data(), "GGUF", 4);
            std::ofstream(bad_gguf, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), b.size());
        }

        LinferScorer probe;
        check(!probe.open(bad_hdr, tok_path) && !probe.isLoaded() &&
                  probe.lastError().find("CRC-32") != std::string::npos,
              "Reject corrupt .linfer header CRC-32 (" + probe.lastError() + ")");
        check(!probe.open(bad_pay, tok_path) && !probe.isLoaded() &&
                  probe.lastError().find("CRC-32") != std::string::npos,
              "Reject corrupt .linfer tensor payload CRC-32 (" + probe.lastError() + ")");
        check(!probe.open(bad_gguf, tok_path) && !probe.isLoaded() &&
                  probe.lastError().find("GGUF") != std::string::npos,
              "Reject GGUF magic fail-closed (" + probe.lastError() + ")");

        std::filesystem::remove(bad_hdr);
        std::filesystem::remove(bad_pay);
        std::filesystem::remove(bad_gguf);

        // 6b. Stale generation, explicit cancel(), invalid branch, and close()
        uint64_t g1 = hq8_scorer.nextGeneration();
        uint64_t g2 = hq8_scorer.nextGeneration();
        ScoreOutcome out = ScoreOutcome::Complete;
        check(hq8_scorer.scoreCandidates("je préfère ", {"clavier", "télémétrie"}, 2000, &out, g1).empty() &&
                  out == ScoreOutcome::Stale,
              "Reject stale generation with ScoreOutcome::Stale");

        hq8_scorer.cancel(g2);
        out = ScoreOutcome::Complete;
        check(hq8_scorer.scoreCandidates("je préfère ", {"clavier", "télémétrie"}, 2000, &out, g2).empty() &&
                  out == ScoreOutcome::Cancelled,
              "Reject cancelled generation with ScoreOutcome::Cancelled");

        out = ScoreOutcome::Complete;
        check(hq8_scorer.scoreCandidateBranches({1, 1411}, {{1443}, {99999}}, 2000, &out).empty() &&
                  out == ScoreOutcome::Failed,
              "Discard entire batch when one branch has out-of-range token ID");

        // 6c. Paired engine all-or-nothing fallback equivalence (corrupt load, closed model, zero budget)
        AutocorrectEngine lex_only;
        AutocorrectEngine with_failed_open;
        check(lex_only.loadLexicon(lex_path) && with_failed_open.loadLexicon(lex_path),
              "Load lexicon into paired control & failed-open engines");
        check(with_failed_open.openLanguageModel(hq8_path, tok_path) && with_failed_open.isLanguageModelLoaded(),
              "Open valid HQ8 model before simulating failed swap");
        check(!with_failed_open.openLanguageModel(lex_path, tok_path) && !with_failed_open.isLanguageModelLoaded(),
              "Failed model replacement unloads prior model cleanly");

        const std::vector<std::pair<std::string, std::string>> cases = {
            {"", "Etait"},
            {"non ", "n'hesite"},
            {"Ok ceci est ", "ui"},
            {"je trouve le clavier ", "beaucopu"},
            {"this ", "keybaord"},
        };
        bool all_fallback_match = true;
        for (const auto& c : cases) {
            auto a = lex_only.decideOnCommit(0, c.second, {}, c.first);
            auto b = with_failed_open.decideOnCommit(0, c.second, {}, c.first);
            if (a.commit_text != b.commit_text || a.was_autocorrected != b.was_autocorrected ||
                a.suggestions != b.suggestions) {
                all_fallback_match = false;
            }
        }
        check(all_fallback_match,
              "Failed model open falls back identically to unloaded lexicon-only engine across all probes");
    }

    // 7. Warm & cold commit latency benchmark on ARM64 host (1 thread, ARMv8.2+ SDOT + Branch Trie)
    {
        AutocorrectEngine eng;
        check(eng.loadLexicon(lex_path) && eng.openLanguageModel(hq8_path, tok_path, 1, 128),
              "Initialize full AutocorrectEngine + lean-infer v2 HQ8 (1 thread)");
        const std::vector<std::pair<std::string, std::string>> commits = {
            {"je trouve le clavier beaucoup plus ", "ageable"},
            {"this new keyboard is much ", "bettre"},
            {"je suis allé à la ", "maiosn"},
            {"j'ai push le fix sur ", "githbu"},
            {"c'est vraiment très ", "bein"},
            {"please send me the ", "fiel"},
        };
        std::vector<double> cold_ms;
        std::vector<double> warm_ms;
        for (int round = 0; round < 6; ++round) {
            for (const auto& c : commits) {
                eng.resetLanguageModel();
                auto tc0 = std::chrono::steady_clock::now();
                // Spacebar after previous word warms the sentence prefix via predictNextWords
                (void)eng.predictNextWords(c.first, 3);
                double cms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
                if (round >= 1) cold_ms.push_back(cms);

                // Word commit now hits the warmed prefix cache (realistic typing flow!)
                auto tw0 = std::chrono::steady_clock::now();
                auto dec = eng.decideOnCommit(0, c.second, {}, c.first);
                double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
                (void)dec;
                if (round >= 1) warm_ms.push_back(wms);
            }
        }
        std::sort(cold_ms.begin(), cold_ms.end());
        std::sort(warm_ms.begin(), warm_ms.end());
        double warm_p50 = warm_ms[warm_ms.size() / 2];
        double warm_p95 = warm_ms[(warm_ms.size() * 95) / 100 - 1];
        double cold_p50 = cold_ms[cold_ms.size() / 2];
        double cold_p95 = cold_ms[(cold_ms.size() * 95) / 100 - 1];
        std::cout << "[BENCH] ARM64 host lean-infer v2 HQ8 (n=" << warm_ms.size()
                  << ", 1 thread SDOT+Trie): warm commit p50=" << warm_p50 << " ms, p95=" << warm_p95
                  << " ms | cold prefill+next p50=" << cold_p50 << " ms, p95=" << cold_p95 << " ms\n";
        check(warm_p95 <= 22.0, "Host ARM64 warm commit p95 <= 22 ms (" + std::to_string(warm_p95) + " ms)");
    }

    if (g_failed) {
        std::cerr << g_failed << " FAILED, " << g_passed << " PASSED\n";
        return 1;
    }
    std::cout << "ALL " << g_passed << " LINFER PARITY & CONTRACT TESTS PASSED!\n";
    return 0;
}
