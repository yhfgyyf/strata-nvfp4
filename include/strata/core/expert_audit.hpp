#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

struct ExpertAudit {
    enum Group { kept, route_in, route_out, adapt_in, adapt_out, groups };
    static constexpr std::array<const char*, groups> names{
        "kept", "route_in", "route_out", "adaptive_in", "adaptive_out"};
    std::vector<uint8_t> history;
    std::vector<int32_t> slot_owner;
    std::vector<int32_t> initial_owner;

    ExpertAudit(const std::vector<int32_t>& map, size_t slots) : history(map.size()), slot_owner(slots, -1) {
        for (size_t key = 0; key < map.size(); ++key)
            if (map[key] >= 0 && size_t(map[key]) < slots) slot_owner[map[key]] = key;
        initial_owner = slot_owner;
    }
    void assign(int32_t slot, int32_t key, bool route) {
        if (slot < 0 || size_t(slot) >= slot_owner.size() || key < 0 || size_t(key) >= history.size()) return;
        const int32_t old = slot_owner[slot];
        if (old == key) return;
        if (old >= 0) history[old] |= 1u << (route ? route_out : adapt_out);
        history[key] |= 1u << (route ? route_in : adapt_in);
        slot_owner[slot] = key;
    }
    uint8_t classes(size_t key) const { return history[key] ? history[key] : uint8_t(1u << kept); }
};

struct ExpertAuditSelection {
    std::vector<int32_t> keys;
    size_t trace_disagrees = 0;
    std::array<size_t, ExpertAudit::groups> counts{};
};

inline size_t expert_audit_first_difference(const uint8_t* reference, const uint8_t* candidate, size_t bytes) {
    if (std::memcmp(reference, candidate, bytes) == 0) return bytes;
    size_t at = 0;
    while (at < bytes && reference[at] == candidate[at]) ++at;
    return at;
}

inline bool expert_audit_select(const ExpertAudit& trace, const std::vector<int32_t>& map,
                                const std::vector<int32_t>& device_map, const std::vector<uintptr_t>& host,
                                const std::vector<uint64_t>& layer_bytes, int experts, bool full,
                                ExpertAuditSelection& out, std::string& error) {
    if (map.size() != device_map.size() || map.size() != host.size() || map.size() != trace.history.size() ||
        map.empty() || experts <= 0 || map.size() % experts || layer_bytes.size() != map.size() / experts) {
        error = "incompatible owner table sizes"; return false;
    }
    std::vector<uint8_t> physical(trace.slot_owner.size());
    std::vector<std::pair<uintptr_t, int32_t>> mirrors;
    ExpertAuditSelection result;
    std::vector<std::array<uint32_t, ExpertAudit::groups * 3>> best_hash(map.size() / experts);
    std::vector<std::array<int32_t, ExpertAudit::groups * 3>> best_key(map.size() / experts);
    for (auto& h : best_hash) h.fill(UINT32_MAX);
    for (auto& k : best_key) k.fill(-1);
    for (size_t key = 0; key < map.size(); ++key) {
        const int32_t slot = map[key];
        if (slot != device_map[key] || slot < -1 || (slot >= 0 && size_t(slot) >= physical.size())) {
            error = "GPU/CPU ownership mismatch or invalid physical slot at expert " + std::to_string(key) +
                    " host_slot=" + std::to_string(slot) + " device_slot=" + std::to_string(device_map[key]);
            return false;
        }
        if (slot >= 0) {
            if (physical[slot]++) { error = "duplicate GPU slot at expert " + std::to_string(key); return false; }
            if (trace.initial_owner[slot] < 0 || size_t(trace.initial_owner[slot]) / experts != key / experts) {
                error = "GPU slot changed layer at expert " + std::to_string(key); return false;
            }
            result.trace_disagrees += trace.slot_owner[slot] != static_cast<int32_t>(key);
        } else if (!host[key]) { error = "no GPU or CPU copy at expert " + std::to_string(key); return false; }
        const uint64_t bytes = layer_bytes[key / experts];
        if (!bytes || bytes > std::numeric_limits<uintptr_t>::max() - host[key]) {
            error = "invalid CPU expert width at expert " + std::to_string(key); return false;
        }
        if (host[key]) mirrors.emplace_back(host[key], static_cast<int32_t>(key));
        if (full) { result.keys.push_back(key); continue; }
        const int residency = slot < 0 ? 0 : host[key] ? 1 : 2;
        uint32_t hash = static_cast<uint32_t>(key) + 0x9e3779b9u;
        hash ^= hash >> 16; hash *= 0x7feb352du; hash ^= hash >> 15; hash *= 0x846ca68bu; hash ^= hash >> 16;
        for (int group = 0; group < ExpertAudit::groups; ++group) {
            if (!(trace.classes(key) & (1u << group))) continue;
            const size_t bin = group * 3 + residency, layer = key / experts;
            if (best_key[layer][bin] < 0 || hash < best_hash[layer][bin]) {
                best_hash[layer][bin] = hash;
                best_key[layer][bin] = static_cast<int32_t>(key);
            }
        }
    }
    if (std::find(physical.begin(), physical.end(), 0) != physical.end()) { error = "unclaimed GPU slot"; return false; }
    std::sort(mirrors.begin(), mirrors.end());
    for (size_t i = 1; i < mirrors.size(); ++i) {
        const auto [prev, key] = mirrors[i - 1];
        if (mirrors[i].first - prev < layer_bytes[key / experts]) {
            error = "overlapping CPU expert spans at experts " + std::to_string(key) + "," +
                    std::to_string(mirrors[i].second); return false;
        }
    }
    if (!full) {
        for (auto& layer : best_key) for (int key : layer) if (key >= 0) result.keys.push_back(key);
        std::sort(result.keys.begin(), result.keys.end());
        result.keys.erase(std::unique(result.keys.begin(), result.keys.end()), result.keys.end());
    }
    for (int key : result.keys)
        for (int group = 0; group < ExpertAudit::groups; ++group) result.counts[group] += bool(trace.classes(key) & (1u << group));
    out = std::move(result);
    return true;
}
}
