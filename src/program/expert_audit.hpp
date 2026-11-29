#pragma once

#include "strata/core/expert_audit.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

namespace strata::program {

// Private stdin diagnostic. Model reference has fresh, independent shard mappings and always uses scalar unpack.
inline bool audit_expert_bytes(const std::string& pack, int layers, int experts, const core::ExpertAudit& trace,
                               const std::vector<int32_t>& owners, const int32_t* gpu_owners,
                               const core::ExpertCache& cache, const core::FileExpertSource& src, bool full,
                               std::string& output) {
    std::vector<int32_t> device_map(owners.size());
    auto copy = [&](void* to, const void* from, size_t n, cudaMemcpyKind kind) {
        const auto status = cudaMemcpy(to, from, n, kind);
        if (status == cudaSuccess) return true;
        output = std::string("expert audit copy: ") + cudaGetErrorString(status);
        return false;
    };
    if (!copy(device_map.data(), gpu_owners, owners.size() * sizeof(int32_t), cudaMemcpyDeviceToHost)) return false;
    const auto& layout = kernels::cpu::expert_layout();
    std::vector<uint64_t> widths(layers);
    for (int layer = 0; layer < layers; ++layer) widths[layer] = layout.blob_bytes(layer);
    std::vector<uintptr_t> host(owners.size());
    size_t cache_lookup_diff = 0;
    for (size_t key = 0; key < owners.size(); ++key) {
        const uint8_t* mirror = src.resident_blob(key / experts, key % experts);
        const size_t bytes = widths[key / experts];
        if (mirror && !src.within_resident_allocation(mirror, bytes)) {
            output = "CPU expert extends beyond its allocation at expert " + std::to_string(key); return false;
        }
        const int32_t slot = owners[key];
        if (slot >= 0 && slot < cache.slots() && cache.slot_offset(slot + 1) - cache.slot_offset(slot) < bytes) {
            output = "physical GPU slot too small at expert " + std::to_string(key); return false;
        }
        host[key] = reinterpret_cast<uintptr_t>(mirror);
        cache_lookup_diff += cache.slot_of(key / experts, key % experts) != owners[key];
    }
    core::ExpertAuditSelection selection;
    if (!core::expert_audit_select(trace, owners, device_map, host, widths, experts, full, selection, output)) return false;
    core::FileExpertSource reference;
    if (!reference.open(pack, layers, experts, output) || !reference.modelopt_mode()) {
        if (output.empty()) output = "could not reopen original ModelOpt expert index";
        return false;
    }
    std::vector<uint8_t> raw(layout.max_blob), got(layout.max_blob);
    size_t gpu_blobs = 0, host_blobs = 0, aliases = 0;
    uint64_t gpu_bytes = 0, host_bytes = 0;
    for (int32_t key : selection.keys) {
        const int32_t layer = key / experts, expert = key % experts, slot = owners[key];
        const size_t bytes = layout.blob_bytes(layer);
        if (bytes == 0 || bytes > raw.size() || !reference.copy_modelopt_reference(layer, expert, raw.data())) {
            output = "invalid original tensor payload at expert " + std::to_string(key);
            return false;
        }
        auto compare = [&](const uint8_t* candidate, const char* tier) {
            const size_t at = core::expert_audit_first_difference(raw.data(), candidate, bytes);
            if (at == bytes) return true;
            output = std::string(tier) + " differs from original layer=" + std::to_string(layer) +
                     " expert=" + std::to_string(expert) + " slot=" + std::to_string(slot) +
                     " classes=" + std::to_string(trace.classes(key)) + " byte=" + std::to_string(at) +
                     " expected=" + std::to_string(raw[at]) + " actual=" + std::to_string(candidate[at]);
            return false;
        };
        if (slot >= 0) {
            if (!copy(got.data(), cache.device_slot(slot), bytes, cudaMemcpyDeviceToHost)) return false;
            if (!compare(got.data(), "GPU slot")) return false;
            ++gpu_blobs; gpu_bytes += bytes;
        }
        if (host[key]) {
            auto* bytes_on_host = reinterpret_cast<const uint8_t*>(host[key]);
            if (!compare(bytes_on_host, "CPU complement")) return false;
            ++host_blobs; host_bytes += bytes;
            const uint8_t* alias = src.device_alias(layer, expert);
            if (src.pcie_layer(layer) && src.pinned(layer, expert)) {
#if defined(CUDART_VERSION) && !defined(__HIP_PLATFORM_AMD__)
                cudaPointerAttributes attributes{};
                const auto status = cudaPointerGetAttributes(&attributes, bytes_on_host);
                if (!alias || status != cudaSuccess || attributes.devicePointer != alias ||
                    attributes.hostPointer != bytes_on_host) {
                    output = "GPU alias disagrees with CUDA pointer mapping at expert " + std::to_string(key);
                    return false;
                }
                ++aliases;
#else
                (void) alias;
                output = "mapped expert alias diagnostics require the CUDA runtime";
                return false;
#endif
            }
        }
    }
    output = std::string(full ? "FULL" : "SAMPLE") + " keys=" + std::to_string(selection.keys.size()) +
             " GPU=" + std::to_string(gpu_blobs) + " GPU_bytes=" + std::to_string(gpu_bytes) +
             " CPU=" + std::to_string(host_blobs) + " CPU_bytes=" + std::to_string(host_bytes) +
             " aliases=" + std::to_string(aliases) + " structural_keys=" + std::to_string(owners.size()) +
             " historical_lookup_diff=" + std::to_string(cache_lookup_diff) +
             " transition_trace_diff=" + std::to_string(selection.trace_disagrees);
    for (size_t i = 0; i < selection.counts.size(); ++i)
        output += " " + std::string(core::ExpertAudit::names[i]) + "=" + std::to_string(selection.counts[i]);
    return selection.trace_disagrees == 0;
}
}
