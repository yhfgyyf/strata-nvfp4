#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::program {

inline int64_t root_checkpoint_boundary(int64_t system_tokens, int64_t min_tokens, int64_t chunk) {
    if (min_tokens <= 0 || system_tokens < min_tokens) return -1;
    const int64_t boundary = chunk > 1 ? system_tokens - system_tokens % chunk : system_tokens;
    return boundary >= min_tokens ? boundary : -1;
}

inline int64_t message_checkpoint_boundary(const std::vector<int64_t>& ids, int64_t resume,
        int64_t turn_at, int64_t turn_token, int64_t min_prefix = 8192, int64_t max_tail = 1024) {
    if (resume < 0 || turn_token < 0 || turn_at <= resume || turn_at >= int64_t(ids.size()) ||
        ids[std::size_t(turn_at)] != turn_token || min_prefix < 0 || max_tail <= 0) return -1;
    for (int64_t i = turn_at - 1; i > resume; --i) {
        if (turn_at - i > max_tail) return -1;
        if (ids[std::size_t(i)] == turn_token) return i >= min_prefix ? i : -1;
    }
    return -1;
}

} // namespace strata::program
