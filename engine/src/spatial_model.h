#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace monolith {

struct TouchPoint {
    // Normalized to [0, 1] x [0, 1] across the active QWERTY letter grid
    float x = 0.0f;
    float y = 0.0f;
    char key = 0;         // nearest raw ASCII letter 'a'..'z'
    int32_t dt_ms = 0;    // delta time from previous tap
};

struct KeyGaussian {
    float cx = 0.0f;      // visual center x in [0, 1]
    float cy = 0.0f;      // visual center y in [0, 1]
    float mx = 0.0f;      // personalized mean offset x (calibrated from user logs)
    float my = 0.0f;      // personalized mean offset y
    float sx = 0.052f;    // std dev x (in normalized width units; ~half a key width)
    float sy = 0.145f;    // std dev y (in normalized height units; ~half a row height)
    float rho = 0.0f;     // x-y correlation in [-0.7, 0.7]
};

class SpatialModel {
public:
    SpatialModel();

    // Load optional per-display calibration JSON (flat key->gaussian offsets)
    bool loadCalibrationJson(const std::string& json_text);
    std::string exportCalibrationJson() const;

    // Log-likelihood log P(touch | intended key c in 'a'..'z')
    float logProbTouchGivenKey(const TouchPoint& pt, char key) const;

    // Key-to-key spatial substitution cost (0.0 for identical, negative log-prob for neighbors)
    float keyProximityLogProb(char typed_key, char target_key) const;

    // Nearest key center distance in key-width units
    float keyDistance(char a, char b) const;

    // True if b is directly adjacent to a on QWERTY
    bool isNeighbor(char a, char b) const;

    // Given a touch point, return top-k candidate keys sorted by posterior log-prob
    std::vector<std::pair<char, float>> topKeysForTouch(const TouchPoint& pt, int k = 4) const;

    // Online incremental calibration update (EMA) when a committed word confirms key c
    void observeConfirmedTouch(char intended_key, float x, float y, float learning_rate = 0.02f);

    const KeyGaussian& keyStats(char c) const;

private:
    std::array<KeyGaussian, 26> keys_{};
    void initDefaultQwerty();
};

}  // namespace monolith
