// Private expert audit. Exercise all history/residency classes and inject independent ownership/byte errors.
#include "strata/artifact/modelopt_experts.hpp"
#include "strata/core/expert_audit.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>

namespace {
using namespace strata::core;

bool ownership() {
    constexpr int layers = 2, experts = 32, slots = 6;
    const std::vector<uint64_t> widths{64, 97};
    std::vector<int32_t> map(layers * experts, -1);
    std::vector<uintptr_t> host(map.size());
    for (int l = 0; l < layers; ++l) for (int e = 0; e < experts; ++e) {
        const int key = l * experts + e;
        if (e < slots) map[key] = l * slots + e;
        if (e >= 2) host[key] = 4096 + 128 * key;
    }
    ExpertAudit trace(map, layers * slots);
    auto swap = [&](int layer, int old, int next, bool route) {
        old += layer * experts; next += layer * experts;
        const int32_t slot = map[old];
        if (!host[old]) std::swap(host[old], host[next]); // Maya staged exchange into a core-only victim
        map[old] = -1; map[next] = slot;
        trace.assign(slot, next, route);
    };
    for (int l = 0; l < layers; ++l) {
        swap(l, 3, 9, true);
        swap(l, 1, 11, false);
        swap(l, 9, 12, false); // a prior route promotion becomes an adaptive eviction
        swap(l, 4, 13, true);
    }
    std::string error;
    ExpertAuditSelection sample, full, again;
    auto select = [&](const auto& gpu, const auto& cpu, const auto& addresses, bool all, ExpertAuditSelection& result) {
        return expert_audit_select(trace, cpu, gpu, addresses, widths, experts, all, result, error);
    };
    if (!select(map, map, host, true, full) || full.keys.size() != map.size() ||
        !select(map, map, host, false, sample) || !select(map, map, host, false, again) ||
        sample.keys != again.keys || sample.keys.size() >= full.keys.size() || sample.trace_disagrees) return false;
    auto bins = [&](const std::vector<int32_t>& keys) {
        std::array<bool, layers * ExpertAudit::groups * 3> seen{};
        for (int key : keys) {
            const size_t residency = map[key] < 0 ? 0 : host[key] ? 1 : 2;
            for (int group = 0; group < ExpertAudit::groups; ++group)
                if (trace.classes(key) & (1u << group))
                    seen[(key / experts * ExpertAudit::groups + group) * 3 + residency] = true;
        }
        return seen;
    };
    if (bins(sample.keys) != bins(full.keys) || std::find(sample.counts.begin(), sample.counts.end(), 0) != sample.counts.end() ||
        trace.classes(9) != ((1u << ExpertAudit::route_in) | (1u << ExpertAudit::adapt_out))) return false;
    auto bad = map;
    bad[0] = -1;
    if (select(bad, map, host, false, again) || select(bad, bad, host, false, again)) return false;
    bad = map; bad[2] = map[0];
    if (select(bad, bad, host, false, again)) return false;
    bad = map; std::swap(bad[0], bad[experts]);
    if (select(bad, bad, host, false, again)) return false;
    bad = map; bad[2] = -1; // mirrored but the physical cache slot has no owner
    if (select(bad, bad, host, false, again)) return false;
    auto addresses = host;
    addresses[3] = host[4] + widths[0] - 1;
    if (select(map, map, addresses, false, again)) return false;
    addresses = host; addresses[4] = 0;
    if (select(map, map, addresses, false, again)) return false;
    trace.slot_owner[map[0]] = 3; // detect an unobserved adaptive transition separately from byte mismatches
    return select(map, map, host, false, again) && again.trace_disagrees == 1;
}

bool independent_reference(const std::filesystem::path& temp) {
    using strata::modelopt::ExpertIndex;
    constexpr size_t experts = 2, weights = 2560 * 640 / 2, scales = weights / 8, projection = weights + scales + 4;
    constexpr size_t blob = 3 * (weights + scales) + 16;
    std::vector<uint8_t> original(10 + 3 * experts * projection);
    constexpr uint64_t header = 2;
    std::memcpy(original.data(), &header, sizeof(header));
    original[8] = '{'; original[9] = '}';
    const auto path = temp / "original.idx";
    std::ofstream stream(path);
    stream << "strata-modelopt-experts-v1\n1 2 2560 640 1\n" << original.size() << " 2 "
           << strata::modelopt::header_checksum(original.data() + 8, 2) << "\nfake.safetensors\n";
    for (size_t p = 0; p < experts * 3; ++p) {
        const size_t offset = 10 + p * projection;
        stream << "0 " << offset << " 0 " << offset + weights << " 0 " << offset + weights + scales << '\n';
        for (size_t i = 0; i < weights; ++i) original[offset + i] = static_cast<uint8_t>((i * 17 + p * 31) >> 2);
        for (size_t i = 0; i < scales; ++i) original[offset + weights + i] = (i + 23 * p) % 127;
        const float global = (p + 1) / 16.0f;
        std::memcpy(original.data() + offset + weights + scales, &global, sizeof(global));
    }
    stream.close();
    if (!stream) return false;
    std::vector<uint8_t> live_shard = original, live(blob), oracle(blob);
    std::string error;
    auto open = [&](ExpertIndex& ix, const std::vector<uint8_t>& shard) {
        return ix.open(path.string(), 1, experts, 2560, 640, [&](const auto&, uint64_t& bytes, auto&) {
            bytes = shard.size(); return shard.data();
        }, error);
    };
    ExpertIndex active, reopened;
    if (!open(active, live_shard) || !open(reopened, original)) return false;
    for (size_t e = 0; e < experts; ++e) {
        if (!active.copy(e, live.data()) || !reopened.copy_reference(e, oracle.data()) ||
            expert_audit_first_difference(oracle.data(), live.data(), blob) != blob) return false;
        for (size_t at : std::array<size_t, 5>{0, 5, blob / 2, blob - 6, blob - 1}) {
            live[at] ^= 1;
            if (expert_audit_first_difference(oracle.data(), live.data(), blob) != at) return false;
            live[at] ^= 1;
        }
    }
    // A corrupted live tensor must not contaminate the freshly opened scalar reference.
    live_shard[10 + 3 * projection] ^= 1;
    return active.copy(1, live.data()) && reopened.copy_reference(1, oracle.data()) &&
           expert_audit_first_difference(oracle.data(), live.data(), blob) == 4;
}
}

int main() {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto temp = std::filesystem::temp_directory_path() / ("strata-expert-audit-" + std::to_string(stamp));
    if (!std::filesystem::create_directory(temp)) return 1;
    const bool ok = ownership() && independent_reference(temp);
    std::filesystem::remove_all(temp);
    if (!ok) { std::fputs("expert audit fixture failed\n", stderr); return 1; }
    std::puts("PASS expert audit: two layers, overlapping mirrors and slots, route/Maya history, all strata, independent ModelOpt scalar, five payload corruptions");
}
