#include "strata/core/route_refill.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <set>

namespace {
void require(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

void scenarios() {
    using namespace strata::core;
    constexpr int experts = 8, slots = 6;
    // Two core owners, four borrowed slots. Each layer has a different expert blob length.
    std::vector<int32_t> core(2 * experts, -1);
    core[0] = 0; core[8] = 1;
    std::vector<std::pair<int32_t, int32_t>> loan{{1, 2}, {2, 5}, {9, 3}, {10, 4}};
    std::vector<float> heat{8,1,1,10,10,3,0,0, 5,5,6,7,20,10,0,0};
    std::vector<std::vector<uint8_t>> host(core.size()), device(slots);
    const std::array<size_t, 2> blob_bytes{19, 59};
    for (size_t key = 0; key < host.size(); ++key)
        host[key].assign(blob_bytes[key / experts], static_cast<uint8_t>(7 + key));
    const auto immutable = host;
    std::set<int32_t> absent{12};
    auto has_copy = [&](int32_t key) { return !absent.count(key); };
    RouteRefillPlan plan;
    require(plan_route_refill(core, loan, experts, slots, heat, has_copy, plan), "plan from masked loan");
    require(plan.target == std::vector<int32_t>{4,3,13,10}, "stable ties, old priority, missing host and weak evidence");
    require(plan.layers[0].replaced == 2 && plan.layers[0].before == 10 && plan.layers[0].after == 28 &&
            plan.layers[1].replaced == 1 && plan.layers[1].before == 16 && plan.layers[1].after == 21,
            "per-layer route coverage");
    for (int scenario = 0; scenario < 6; ++scenario) {
        auto map = core;
        std::vector<std::pair<int, int>> queued;
        int calls = 0, drains = 0;
        auto copy = [&](size_t row, bool selected) {
            ++calls;
            const auto [old, slot] = loan[row];
            const int key = selected ? plan.target[row] : old;
            require(map == core && host == immutable, "no ownership is published before drain");
            require(old / experts == key / experts && host[key].size() == blob_bytes[old / experts],
                    "physical slot format is the original layer format");
            if ((scenario == 3 || scenario == 5) && calls == 2) return false;
            if (scenario == 5 && !selected) return false;
            queued.emplace_back(key, slot);
            return true;
        };
        auto drain = [&] {
            ++drains;
            for (auto [key, slot] : queued) device[slot] = host[key];
            queued.clear();
            return !(scenario == 4 && drains == 1);
        };
        auto cancelled = [&] { return scenario == 1 || (scenario == 2 && calls >= 2); };
        auto result = copy_route_refill(loan.size(), copy, drain, cancelled);
        if (scenario == 5) {
            require(result == RouteRefillResult::failed && map == core && queued.empty(), "unrecoverable DMA stays masked");
            continue;
        }
        const bool selected = result == RouteRefillResult::selected;
        require(selected == (scenario == 0), "cancel and transfer failures restore original owners");
        require(scenario != 0 || (calls == slots-2 && drains == 1), "one copy per borrowed slot and one drain");
        for (size_t row = 0; row < loan.size(); ++row) {
            auto [old, slot] = loan[row];
            const int key = selected ? plan.target[row] : old;
            require(device[slot] == host[key] && map[key] < 0, "raw expert bytes match new unique ownership");
            map[key] = slot;
        }
        std::set<int32_t> owners;
        std::vector<std::pair<int32_t, int32_t>> next;
        for (size_t key = 0; key < map.size(); ++key) {
            if (map[key] >= 0) require(owners.insert(map[key]).second, "one owner per physical slot");
            if (map[key] >= 2) { next.emplace_back(key, map[key]); map[key] = -1; }
        }
        require(owners.size() == slots && host == immutable, "all physical slots and host copies survive");
        RouteRefillPlan next_plan;
        require(plan_route_refill(map, next, experts, slots, heat, has_copy, next_plan), "next relend uses current owners");
        if (selected) for (size_t i = 0; i < next.size(); ++i)
            require(next[i].first == next_plan.target[i], "repeating identical prompt retains current hot owners");
    }
    auto broken = loan;
    broken.back().second = 2;
    require(!plan_route_refill(core, broken, experts, slots, heat, has_copy, plan), "duplicate physical slot rejected");
    absent.insert(9);
    require(!plan_route_refill(core, loan, experts, slots, heat, has_copy, plan), "missing old RAM copy declines plan");
    std::vector<std::array<int64_t, 2>> entries(2, {2550, 2520});
    require(route_refill_tail({30000, 33000}, {29999,32996}, 256,10,entries), "complete measured real tails");
    --entries[1][0];
    require(!route_refill_tail({30000,33000},{29999,32996},256,10,entries), "missing lane/layer routes decline");
    require(!route_refill_tail({30000,33000},{29999,32000},256,10,entries), "partial early BPAIR declines");
}

void full_geometry() {
    using namespace strata::core;
    constexpr int layers = 48, experts = 512, slots_per_layer = 256, borrowed_per_layer = 145;
    const int slots = layers * slots_per_layer;
    std::vector<int32_t> map(layers * experts, -1);
    for (int layer = 0; layer < layers; ++layer)
        for (int expert = 0; expert < slots_per_layer; ++expert)
            map[layer * experts + expert] = layer * slots_per_layer + expert;
    const auto original = map;
    uint32_t seed = 1001;
    for (int round = 0; round < 5; ++round) {
        std::vector<float> heat(map.size());
        for (int layer = 0; layer < layers; ++layer)
            for (int route = 0; route < 2 * 251 * 10; ++route) {
                seed = 1664525u * seed + 1013904223u;
                const int expert = ((seed >> 21) + 37 * layer + 53 * round) % experts;
                ++heat[layer * experts + expert];
            }
        std::vector<std::pair<int32_t, int32_t>> loan;
        for (size_t key = 0; key < map.size(); ++key)
            if (map[key] >= 0 && map[key] % slots_per_layer >= slots_per_layer - borrowed_per_layer) {
                loan.emplace_back(key, map[key]); map[key] = -1;
            }
        RouteRefillPlan plan;
        require(plan_route_refill(map, loan, experts, slots, heat, [](int) { return true; }, plan),
                "full 48-layer stable route plan");
        int replacements = 0;
        for (const auto& layer : plan.layers) {
            require(layer.routes == 5020 && layer.after >= layer.before, "every layer accounts for both real tail sizes");
            replacements += layer.replaced;
        }
        require(replacements > 0, "measured candidates qualify at realistic geometry");
        for (size_t row = 0; row < loan.size(); ++row) map[plan.target[row]] = loan[row].second;
        std::vector<uint8_t> unique(slots);
        for (size_t key = 0; key < map.size(); ++key) {
            if (original[key] >= 0 && original[key] % slots_per_layer < slots_per_layer - borrowed_per_layer)
                require(map[key] == original[key], "original nonborrowed core retained over five relends");
            if (map[key] >= 0) require(++unique[map[key]] == 1, "unique slot ownership at realistic geometry");
        }
        require(std::accumulate(unique.begin(), unique.end(), 0) == slots, "full cache ownership after relend");
    }
}
}
int main() {
    scenarios();
    full_geometry();
    std::puts("PASS route refill: layer sizes, unique ownership, immutable CPU mirrors, coverage, cancellation, failed DMA, relend");
}
