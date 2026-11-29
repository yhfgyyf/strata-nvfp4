#pragma once

#include <cstdint>

namespace strata::core {

// Diagnostic FNV-1a over token IDs (one uint32 word per token). No token text or individual IDs are logged.
struct TokenDelivery {
    static constexpr uint64_t initial = 14695981039346656037ull;
    static uint64_t add_id(uint64_t value, int32_t id) { return (value ^ (uint32_t) id) * 1099511628211ull; }
    uint64_t hash = initial, extended = initial;
    int64_t count = 0, next = -1;
    int32_t last = -1;
    bool contiguous = true;

    void append(int64_t pos, int32_t token) {
        if (next >= 0 && next != pos) contiguous = false;
        next = pos + 1;
        hash = add_id(hash, token);
        extended = add_id(extended, token);
        last = token;
        ++count;
    }
    template<class Ids> bool context_ok(const Ids& consumed) const {
        if (!count) return true;
        uint64_t state = initial;
        for (auto id : consumed) state = add_id(state, (int32_t) id);
        return add_id(state, last) == extended && (int64_t) consumed.size() == next;
    }
};

} // namespace strata::core
