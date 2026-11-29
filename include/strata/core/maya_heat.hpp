#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace strata::core {

// Qwen's usage counter is decayed by the existing tier. Recover only the new
// observations, then keep Maya's independent heat and 256-row decay boundary.
struct MayaHeat {
    std::vector<float> heat, previous;
    std::vector<unsigned char> recent;
    double rows = 0;

    explicit MayaHeat(size_t size) : heat(size), previous(size), recent(size) {}

    void observe(const std::vector<float>& usage, int entries_per_row) {
        if (usage.size() != heat.size() || entries_per_row <= 0)
            throw std::invalid_argument("Maya usage shape");
        double entries = 0;
        for (size_t i = 0; i < usage.size(); ++i) {
            if (!std::isfinite(usage[i]) || usage[i] < 0)
                throw std::invalid_argument("Maya usage must be finite and nonnegative");
            const float delta = usage[i] >= previous[i] ? usage[i] - previous[i] : usage[i];
            heat[i] += delta;
            recent[i] = delta > 0;
            entries += delta;
        }
        rows += entries / entries_per_row;
        if (rows >= 256) {
            for (float& h : heat) h *= 0.9f;
            rows = 0;
        }
    }

    void after_decay(const std::vector<float>& usage) { previous = usage; }
    static bool admit(float in, float out) { return in > 1.25f * out + 1.0f; }
};

}  // namespace strata::core
