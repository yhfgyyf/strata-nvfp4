#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace strata::program {

// Leave the longer lane's suffix to its native continuation only when the two
// prompt lengths differ materially and the independent reader can cover that suffix.
inline int paired_short_first(std::array<int64_t, 2>& rows, int64_t peer_rows, int64_t max_suffix, int64_t fill_cap = 0) {
    const int long_lane = rows[1] > rows[0] ? 1 : 0;
    const int64_t short_n = rows[1-long_lane], long_n = rows[long_lane];
    if (peer_rows < 2 || short_n < 4096 || long_n - short_n < std::max<int64_t>(4096, short_n / 3) ||
        peer_rows >= short_n || long_n - peer_rows > max_suffix) return -1;
    int64_t take = peer_rows;
    if (fill_cap > short_n + peer_rows) {
        take = std::min(short_n - 1, fill_cap - short_n);
    }
    rows[long_lane] = take;
    return long_lane;
}

// Cumulative exclusive row ends. Each sequence must own >= 1 row in every sweep.
// Caller passes only valid checkpoint positions; each end is always included.
inline std::vector<std::array<int64_t, 2>> paired_chunk_plan(std::array<int64_t, 2> lengths,
    std::array<std::vector<int64_t>, 2> cuts, int64_t cap) {
    std::vector<std::array<int64_t, 2>> chunks;
    if (cap < 2 || lengths[0] <= 0 || lengths[1] <= 0 ||
        lengths[0] > INT32_MAX || lengths[1] > INT32_MAX) return {};
    std::array<size_t, 2> next{};
    std::array<int64_t, 2> pos{};
    for (int i = 0; i < 2; ++i) {
        auto& c = cuts[i];
        if (std::any_of(c.begin(), c.end(), [&](int64_t t) { return t <= 0 || t > lengths[i]; })) return {};
        c.push_back(lengths[i]);
        std::sort(c.begin(), c.end());
        c.erase(std::unique(c.begin(), c.end()), c.end());
    }
    while (pos != lengths) {
        std::array<int64_t, 2> take{}, left{};
        for (int i = 0; i < 2; ++i) {
            if (next[i] >= cuts[i].size()) return {};
            take[i] = cuts[i][next[i]] - pos[i];
            left[i] = lengths[i] - pos[i];
        }
        // The closer boundary determines the fraction advanced. Nearby boundaries in
        // different requests share a sweep. Both final positions must coincide in time.
        const int early = take[0] * left[1] <= take[1] * left[0] ? 0 : 1;
        const int other = 1 - early;
        if (take[early] < left[early]) {
            const int64_t proportional = std::max<int64_t>(1, take[early] * left[other] / left[early]);
            const bool near_cut = take[other] != left[other] && take[other] - proportional <= cap / 8;
            if (!near_cut) take[other] = std::min(proportional, left[other] - 1);
        }
        const int64_t total = take[0] + take[1];
        const int64_t parts = (total + cap - 1) / cap;
        if (parts < 1 || std::min(take[0], take[1]) < parts) return {};
        for (int64_t part = 1; part <= parts; ++part) {
            const int64_t rows = total * part / parts;
            const int64_t a = rows * take[0] / total;
            const std::array<int64_t, 2> end{pos[0] + a, pos[1] + rows - a};
            if (!chunks.empty() && (end[0] <= chunks.back()[0] || end[1] <= chunks.back()[1])) return {};
            if (end[0] <= pos[0] || end[1] <= pos[1]) return {};
            chunks.push_back(end);
        }
        pos = chunks.back();
        for (int i = 0; i < 2; ++i) if (pos[i] == cuts[i][next[i]]) ++next[i];
    }
    return chunks;
}

} // namespace strata::program
