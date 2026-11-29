#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace strata::core {

struct RouteRefillLayer {
    int64_t routes = 0, before = 0, after = 0;
    int replaced = 0;
};

struct RouteRefillPlan {
    std::vector<int32_t> target;  // flattened expert index in the same order as the loan
    std::vector<RouteRefillLayer> layers;
};

inline bool route_refill_tail(const std::array<int64_t, 2>& count, const std::array<int64_t, 2>& processed,
                              int tail, int top_k, const std::vector<std::array<int64_t, 2>>& counts) {
    if (tail < 32 || top_k <= 0 || counts.empty()) return false;
    for (size_t lane = 0; lane < count.size(); ++lane) {
        if (processed[lane] > count[lane] || processed[lane] <= 0 || count[lane] < tail) return false;
        const int64_t rows = processed[lane] - (count[lane] - tail);
        // Keep the old placement when BPAIR stopped before the prompt's near-final tokens.
        if (rows < (3 * tail + 3) / 4) return false;
        for (const auto& layer : counts)
            if (layer[lane] != rows * top_k) return false;
    }
    return true;
}

// 'core' has all loan slots masked. Each borrowed slot keeps its original layer (and byte size).
// has_copy verifies a stable CPU copy for both participants. No host ownership transfers occur.
template<class HasCopy>
bool plan_route_refill(const std::vector<int32_t>& core, const std::vector<std::pair<int32_t, int32_t>>& loan,
                       int experts, int slots, const std::vector<float>& heat, HasCopy has_copy,
                       RouteRefillPlan& plan) {
    if (experts <= 0 || slots <= 0 || loan.empty() || core.empty() || core.size() != heat.size() ||
        core.size() % experts || core.size() > INT32_MAX) return false;
    const size_t layers = core.size() / experts;
    std::vector<uint8_t> used_slot(slots, 0), original(core.size(), 0);
    std::vector<std::vector<size_t>> borrowed(layers);
    RouteRefillPlan result;
    result.layers.resize(layers);
    for (size_t key = 0; key < core.size(); ++key) {
        const int slot = core[key];
        const float value = heat[key];
        if (!std::isfinite(value) || value < 0 || value > (1 << 24) || std::floor(value) != value ||
            slot < -1 || slot >= slots || (slot >= 0 && used_slot[slot]++)) return false;
        auto& stats = result.layers[key / experts];
        stats.routes += static_cast<int64_t>(value);
        if (slot >= 0) stats.before += static_cast<int64_t>(value);
    }
    for (size_t row = 0; row < loan.size(); ++row) {
        const auto [key, slot] = loan[row];
        if (key < 0 || static_cast<size_t>(key) >= core.size() || slot < 0 || slot >= slots ||
            used_slot[slot]++ || core[key] != -1 || original[key]++ || !has_copy(key)) return false;
        result.target.push_back(key);
        borrowed[key / experts].push_back(row);
        result.layers[key / experts].before += static_cast<int64_t>(heat[key]);
    }
    if (std::find(used_slot.begin(), used_slot.end(), 0) != used_slot.end()) return false;
    for (size_t layer = 0; layer < layers; ++layer) {
        auto& stats = result.layers[layer];
        stats.after = stats.before;
        auto& victims = borrowed[layer];
        if (victims.empty()) continue;
        std::vector<int32_t> candidates;
        // Four additional real routes (or one quarter of the layer's mean) support a change.
        const int64_t margin = std::max<int64_t>(4, (stats.routes + 4LL * experts - 1) / (4LL * experts));
        for (int expert = 0; expert < experts; ++expert) {
            const int32_t key = static_cast<int32_t>(layer * experts + expert);
            if (core[key] < 0 && !original[key] && heat[key] >= margin && has_copy(key)) candidates.push_back(key);
        }
        std::sort(candidates.begin(), candidates.end(), [&](int32_t a, int32_t b) {
            return heat[a] != heat[b] ? heat[a] > heat[b] : a < b;
        });
        std::sort(victims.begin(), victims.end(), [&](size_t a, size_t b) {
            const float left = heat[loan[a].first], right = heat[loan[b].first];
            // For equal route counts retain the earlier physical slot from the prior placement.
            return left != right ? left < right : loan[a].second > loan[b].second;
        });
        for (size_t rank = 0; rank < std::min(victims.size(), candidates.size()); ++rank) {
            const size_t row = victims[rank];
            const int32_t in = candidates[rank];
            const int64_t gain = static_cast<int64_t>(heat[in]) - static_cast<int64_t>(heat[loan[row].first]);
            if (gain < margin) break;
            result.target[row] = in;
            stats.after += gain;
            ++stats.replaced;
        }
    }
    plan = std::move(result);
    return true;
}

enum class RouteRefillResult { selected, original, failed };

// All slots remain masked throughout. A cancellation or a failed transfer restores every original slot, including
// those that still contain workspace. Publish either complete assignment only after a successful stream drain.
template<class Copy, class Drain, class Cancel>
RouteRefillResult copy_route_refill(size_t slots, Copy copy, Drain drain, Cancel cancelled) {
    size_t row = 0;
    for (; row < slots && !cancelled(); ++row)
        if (!copy(row, true)) break;
    const bool landed = drain();
    if (row == slots && landed && !cancelled()) return RouteRefillResult::selected;
    for (row = 0; row < slots; ++row) {
        if (!copy(row, false)) {
            drain();
            return RouteRefillResult::failed;
        }
    }
    return drain() ? RouteRefillResult::original : RouteRefillResult::failed;
}

}  // namespace strata::core
