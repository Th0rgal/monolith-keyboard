#include "spatial_model.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>

namespace monolith {

namespace {
constexpr float kTwoPi = 6.28318530718f;

inline int idx(char c) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    if (c < 'a' || c > 'z') return -1;
    return c - 'a';
}
}  // namespace

SpatialModel::SpatialModel() {
    initDefaultQwerty();
}

void SpatialModel::initDefaultQwerty() {
    // Standard 3-row QWERTY proportions matching iOS keyboard geometry:
    // Row 0 (10 keys): q w e r t y u i o p -> centers at (i + 0.5) / 10.0, y = 0.1667
    // Row 1 (10 keys): a s d f g h j k l ' -> flush 10-col grid, centers at (i + 0.5) / 10.0, y = 0.5000
    // Row 2 ( 7 keys): z x c v b n m       -> inset 1.5 keys, centers at (i + 2.0) / 10.0, y = 0.8333
    const char* row0 = "qwertyuiop";
    const char* row1 = "asdfghjkl";
    const char* row2 = "zxcvbnm";

    for (int i = 0; row0[i]; ++i) {
        int k = idx(row0[i]);
        keys_[k].cx = (static_cast<float>(i) + 0.5f) / 10.0f;
        keys_[k].cy = 1.0f / 6.0f;
        keys_[k].mx = 0.0f;
        keys_[k].my = 0.0f;
        keys_[k].sx = 0.052f;
        keys_[k].sy = 0.150f;
        keys_[k].rho = 0.0f;
    }
    for (int i = 0; row1[i]; ++i) {
        int k = idx(row1[i]);
        keys_[k].cx = (static_cast<float>(i) + 0.5f) / 10.0f;
        keys_[k].cy = 3.0f / 6.0f;
        keys_[k].mx = 0.0f;
        keys_[k].my = 0.0f;
        keys_[k].sx = 0.052f;
        keys_[k].sy = 0.150f;
        keys_[k].rho = 0.0f;
    }
    for (int i = 0; row2[i]; ++i) {
        int k = idx(row2[i]);
        keys_[k].cx = (static_cast<float>(i) + 2.0f) / 10.0f;
        keys_[k].cy = 5.0f / 6.0f;
        keys_[k].mx = 0.0f;
        keys_[k].my = 0.0f;
        keys_[k].sx = 0.052f;
        keys_[k].sy = 0.150f;
        keys_[k].rho = 0.0f;
    }
}

const KeyGaussian& SpatialModel::keyStats(char c) const {
    int k = idx(c);
    return keys_[k >= 0 ? k : 0];
}

float SpatialModel::logProbTouchGivenKey(const TouchPoint& pt, char key) const {
    int k = idx(key);
    if (k < 0) return -14.0f;
    const auto& g = keys_[k];
    float dx = (pt.x - (g.cx + g.mx)) / std::max(g.sx, 0.02f);
    float dy = (pt.y - (g.cy + g.my)) / std::max(g.sy, 0.05f);
    float rho = std::clamp(g.rho, -0.7f, 0.7f);
    float one_m_r2 = std::max(1.0f - rho * rho, 0.25f);
    float quad = (dx * dx - 2.0f * rho * dx * dy + dy * dy) / one_m_r2;
    float log_norm = std::log(kTwoPi * g.sx * g.sy * std::sqrt(one_m_r2));
    // Clamp extreme tails so a single wild tap doesn't dominate numerical sums
    return std::max(-14.0f, -0.5f * quad - log_norm);
}

float SpatialModel::keyDistance(char a, char b) const {
    int ia = idx(a);
    int ib = idx(b);
    if (ia < 0 || ib < 0) return 5.0f;
    // Express distance in "key-width" units (1 key width = 0.10 in x, 1 row = 0.333 in y)
    float dx = (keys_[ia].cx - keys_[ib].cx) * 10.0f;
    float dy = (keys_[ia].cy - keys_[ib].cy) * 3.0f;
    return std::sqrt(dx * dx + dy * dy);
}

bool SpatialModel::isNeighbor(char a, char b) const {
    if (a == b) return true;
    // On the 10-col home row (a..l + ') above 7-col bottom row (z..m), left-diagonal neighbors
    // (a-z, s-x, d-c, f-v, g-b, h-n, j-m) sit at dx=1.5, dy=1.0 -> d=1.803, while 2-keys-apart
    // horizontal keys sit at d=2.00. 1.85f includes all true horizontal/vertical/diagonal neighbors.
    return keyDistance(a, b) <= 1.85f;
}

float SpatialModel::keyProximityLogProb(char typed_key, char target_key) const {
    int ia = idx(typed_key);
    int ib = idx(target_key);
    if (ia < 0 || ib < 0) return -7.5f;
    if (ia == ib) return -0.04f;  // log(0.96)
    float d = keyDistance(typed_key, target_key);
    // Sharp Gaussian decay in key-width units:
    // d=1.0 (direct neighbor) -> ~ -2.1
    // d=1.4 (diagonal neighbor) -> ~ -3.4
    // d=2.0 (2 keys away) -> ~ -6.2
    return std::max(-9.5f, -0.5f - 1.55f * d * d);
}

std::vector<std::pair<char, float>> SpatialModel::topKeysForTouch(const TouchPoint& pt, int k) const {
    std::vector<std::pair<char, float>> scored;
    scored.reserve(26);
    for (int i = 0; i < 26; ++i) {
        char c = static_cast<char>('a' + i);
        scored.emplace_back(c, logProbTouchGivenKey(pt, c));
    }
    std::partial_sort(
        scored.begin(),
        scored.begin() + std::min<int>(k, 26),
        scored.end(),
        [](const auto& a, const auto& b) { return a.second > b.second; });
    if (static_cast<int>(scored.size()) > k) scored.resize(k);
    return scored;
}

void SpatialModel::observeConfirmedTouch(char intended_key, float x, float y, float lr) {
    int k = idx(intended_key);
    if (k < 0) return;
    auto& g = keys_[k];
    float ox = x - g.cx;
    float oy = y - g.cy;
    // Ignore obvious outliers (> 0.9 key width away)
    if (std::fabs(ox) > 0.09f || std::fabs(oy) > 0.25f) return;
    g.mx = std::clamp((1.0f - lr) * g.mx + lr * ox, -0.035f, 0.035f);
    g.my = std::clamp((1.0f - lr) * g.my + lr * oy, -0.09f, 0.09f);
    float ex = ox - g.mx;
    float ey = oy - g.my;
    float vx = (1.0f - lr) * (g.sx * g.sx) + lr * (ex * ex);
    float vy = (1.0f - lr) * (g.sy * g.sy) + lr * (ey * ey);
    g.sx = std::clamp(std::sqrt(vx), 0.048f, 0.085f);
    g.sy = std::clamp(std::sqrt(vy), 0.135f, 0.220f);
}

bool SpatialModel::loadCalibrationJson(const std::string& json_text) {
    // Minimal zero-dependency parser for {"a":[mx,my,sx,sy,rho], ...}
    bool any = false;
    for (int i = 0; i < 26; ++i) {
        std::string needle = std::string("\"") + static_cast<char>('a' + i) + "\":[";
        auto pos = json_text.find(needle);
        if (pos == std::string::npos) continue;
        pos += needle.size();
        auto end = json_text.find(']', pos);
        if (end == std::string::npos) continue;
        std::string arr = json_text.substr(pos, end - pos);
        float vals[5] = {0, 0, 0.052f, 0.150f, 0.0f};
        int n = std::sscanf(arr.c_str(), "%f,%f,%f,%f,%f", &vals[0], &vals[1], &vals[2], &vals[3], &vals[4]);
        if (n >= 4) {
            keys_[i].mx = std::clamp(vals[0], -0.04f, 0.04f);
            keys_[i].my = std::clamp(vals[1], -0.10f, 0.10f);
            keys_[i].sx = std::clamp(vals[2], 0.048f, 0.095f);
            keys_[i].sy = std::clamp(vals[3], 0.135f, 0.240f);
            if (n == 5) keys_[i].rho = std::clamp(vals[4], -0.7f, 0.7f);
            any = true;
        }
    }
    return any;
}

std::string SpatialModel::exportCalibrationJson() const {
    std::ostringstream oss;
    oss << "{";
    for (int i = 0; i < 26; ++i) {
        if (i > 0) oss << ",";
        const auto& g = keys_[i];
        oss << "\"" << static_cast<char>('a' + i) << "\":["
            << g.mx << "," << g.my << "," << g.sx << "," << g.sy << "," << g.rho << "]";
    }
    oss << "}";
    return oss.str();
}

}  // namespace monolith
