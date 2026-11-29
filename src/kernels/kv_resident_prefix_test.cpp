#include "strata/kernels/kv_stream.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace k = strata::kernels;

namespace {
void require(bool ok, const char* message) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", message); std::exit(1); }
}

struct Slot {
    static constexpr int logical = 262144, resident = 65536, page = 4;
    std::vector<int32_t> table, reverse, stamp, ref;
    k::KvStreamMap map;

    Slot() : table(logical/page), reverse(resident/page), stamp(resident/page), ref(resident/page) {
        map.page_table = table.data(); map.slot_block = reverse.data();
        map.slot_stamp = stamp.data(); map.slot_ref = ref.data();
        map.n_blocks = (int64_t)table.size(); map.n_slots = (int64_t)reverse.size();
    }
    void reset(bool prefix) {
        for (int64_t b = 0; b < map.n_blocks; ++b) k::kv_reset_block(map, b, prefix);
    }
    void check(bool prefix) const {
        for (int64_t b = 0; b < map.n_blocks; ++b) {
            const int32_t expected = prefix && b < map.n_slots ? (int32_t)b : -1;
            require(table[(size_t)b] == expected, "logical page mapping");
            if (b < map.n_slots) {
                require(reverse[(size_t)b] == expected, "physical page mapping");
                require(stamp[(size_t)b] == -1 && ref[(size_t)b] == 0, "reset CLOCK state");
            }
        }
    }
};
}

int main() {
    constexpr int64_t R = Slot::resident, L = Slot::logical;
    static_assert(k::kv_prefix_fits(0, 0, R) && k::kv_prefix_fits(R - 1, 1, R));
    static_assert(!k::kv_prefix_fits(R, 1, R) && k::kv_prefix_fits(R, L - R, L));
    static_assert(!k::kv_prefix_fits(-1, 1, R) && !k::kv_prefix_fits(0, -1, R));
    static_assert(!k::kv_prefix_fits(std::numeric_limits<int64_t>::max(), 1, R));
    static_assert(k::kv_stream_max_group(R / Slot::page, 2051) == 7);
    static_assert(k::kv_stream_max_group(2*R / Slot::page, 2051) == 8);
    static_assert(k::kv_stream_max_group(2050, 2051) == 1 && k::kv_stream_max_group(4102, 2051) == 2);
    static_assert(k::kv_stream_max_group(16384, 0) == 1);
    std::array<int32_t, 8*k::kStepCount> steps{};
    for (int i = 0; i < 8; ++i) steps[i*k::kStepCount + k::kStepNKv] = (int32_t)(R - 7 + i);
    require(k::kv_queries_fit_prefix(steps.data(), 8, R), "verify window ending at R");
    steps[3*k::kStepCount + k::kStepNKv] = R + 1;
    require(!k::kv_queries_fit_prefix(steps.data(), 8, R), "middle query exceeds R");
    steps[3*k::kStepCount + k::kStepNKv] = (int32_t)L;
    require(!k::kv_queries_fit_prefix(steps.data(), 8, R), "full logical length uses CLOCK");
    steps[3*k::kStepCount + k::kStepNKv] = (int32_t)R - 1;
    require(k::kv_queries_fit_prefix(steps.data(), 8, R), "rolled-back query fits again");

    Slot a, b;
    a.reset(true); b.reset(false);
    a.check(true); b.check(false);
    // Another slot may still have a live full-length CLOCK map while A restores its own short history.
    b.table.back() = 0; b.reverse[0] = (int32_t)b.map.n_blocks - 1;
    a.reset(false); a.check(false);
    a.reset(true); a.check(true);
    require(b.table.back() == 0 && b.reverse[0] == b.map.n_blocks - 1, "slot resets remain independent");
    b.reset(true); b.check(true);
    std::puts("PASS 262144/65536, two maps, eight causal rows, boundary and rollback");
}
