#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

namespace strata::prefill {

struct PairWaveLayout {
    struct Slice { int64_t from, to, rows; };
    std::array<int64_t, 2> front{}, back{};
    std::array<Slice, 4> join{};
};

// The two prefixes must fit beyond the suffix rows in the same residual allocation.
// Before joining, the physical order is [suffix A, suffix B, prefix A, prefix B].
inline bool pair_wave_layout(int64_t a, int64_t b, int64_t rows, PairWaveLayout& w) {
    if (a < 2 || b < 2 || a > INT32_MAX || b > INT32_MAX ||
        rows < 2 || rows > (a + b) / 2) return false;
    const int64_t fa = std::clamp(rows * a / (a + b), std::max<int64_t>(1, rows - b + 1),
                                  std::min(rows - 1, a - 1));
    const int64_t fb = rows - fa, sa = a - fa, sb = b - fb;
    w.front = {fa, fb};
    w.back = {sa, sb};
    w.join = {{{sa + sb, 0, fa}, {0, fa, sa}, {sa + sb + fa, a, fb}, {sa, a + fb, sb}}};
    return true;
}

struct PairTapRange { int64_t skip, count, base, lane_rows; };

// Each partial tile writes the same absolute tap rows as a single joined forward.
inline PairTapRange pair_tap_range(int64_t pos, int64_t count, int64_t full_pos, int64_t full_count,
                                   int64_t first, int64_t lane_base, bool enabled) {
    const int64_t skip = enabled ? std::clamp<int64_t>(first - pos, 0, count) : count;
    const int64_t full_skip = enabled ? std::clamp<int64_t>(first - full_pos, 0, full_count) : full_count;
    return {skip, count - skip, lane_base + (skip == count ? 0 : pos + skip - full_pos - full_skip), full_count - full_skip};
}

} // namespace strata::prefill
