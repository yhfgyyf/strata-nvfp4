#pragma once

#include "strata/core/maya_heat.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace strata::core {

struct ShortExpertMove {
    int32_t hot, cold, low, high;  // routing keys and original physical slots, high = -1 for a CPU expert
    float gain;
};

enum class ShortTransfer { applied, restored, failed };

// Submission may fail after earlier copies were queued. Drain all submitted work before restoring from
// the original CPU images. Metadata can be published only for a completely applied wave.
template<class Copy, class Drain>
ShortTransfer transfer_short_wave(int count, Copy copy, Drain drain) {
    for (bool restore : {false, true}) {
        bool ok = true;
        for (int i = 0; ok && i < count; ++i) ok = copy(i, restore);
        if (drain() && ok) return restore ? ShortTransfer::restored : ShortTransfer::applied;
    }
    return ShortTransfer::failed;
}

// The current short prompt has completed. Only its observed tail counts enter this same-layer choice.
// An incoming expert always has a pinned source. A slot that a future, larger loan could overwrite
// keeps both host copies. Deep permanent slots may exchange ownership of one host copy.
template<class Pinned>
bool short_expert_plan(const std::vector<int32_t>& map, const std::vector<float>& hits, int experts, int slots,
                       int cutoff, int permanent, int limit, Pinned pinned, std::vector<ShortExpertMove>& moves) {
    moves.clear();
    if (experts <= 0 || slots <= 0 || permanent < 0 || cutoff < permanent || cutoff > slots ||
        limit <= 0 || map.empty() || map.size() != hits.size() || map.size() % experts) return false;
    std::vector<uint8_t> occupied(slots);
    for (size_t i = 0; i < map.size(); ++i)
        if (!std::isfinite(hits[i]) || hits[i] < 0 || map[i] < -1 || map[i] >= slots ||
            (map[i] >= 0 && occupied[map[i]]++)) return false;
    std::vector<int> incoming, outgoing;
    for (int base = 0; base < (int) map.size(); base += experts) {
        incoming.clear(); outgoing.clear();
        for (int k = base; k < base + experts; ++k) {
            const int slot = map[k];
            if (slot >= 0 && slot < cutoff) {
                if (slot < permanent || pinned(k)) outgoing.push_back(k);
            } else if (hits[k] > 0 && pinned(k)) incoming.push_back(k);
        }
        std::sort(incoming.begin(), incoming.end(), [&](int a, int b) {
            return hits[a] != hits[b] ? hits[a] > hits[b] : a < b;
        });
        std::sort(outgoing.begin(), outgoing.end(), [&](int a, int b) {
            return hits[a] != hits[b] ? hits[a] < hits[b] : a < b;
        });
        for (size_t i = 0; i < std::min(incoming.size(), outgoing.size()); ++i) {
            const int hot = incoming[i], cold = outgoing[i];
            if (!MayaHeat::admit(hits[hot], hits[cold])) break;
            moves.push_back({hot, cold, map[cold], map[hot], hits[hot] - hits[cold]});
        }
    }
    std::sort(moves.begin(), moves.end(), [](const ShortExpertMove& a, const ShortExpertMove& b) {
        return a.gain != b.gain ? a.gain > b.gain : a.hot < b.hot;
    });
    if ((int) moves.size() > limit) moves.resize(limit);
    return true;
}

}  // namespace strata::core
