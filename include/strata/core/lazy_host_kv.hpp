#pragma once

#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/kv_q4.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <mutex>
#include <new>
#include <string>
#include <vector>
#if defined(__linux__) && !defined(STRATA_USE_HIP)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::core {

// Each array has one stable UVA and independent, page-aligned CUDA registrations.
// A published band remains mapped until all GPU users of that session's discarded history have completed.
class LazyHostKv {
public:
    static constexpr int64_t band_cells = 4096;
    inline static std::atomic<uint64_t> total_pinned{0};

    LazyHostKv() = default;
    LazyHostKv(const LazyHostKv&) = delete;
    LazyHostKv& operator=(const LazyHostKv&) = delete;

    ~LazyHostKv() {
#if defined(__linux__) && !defined(STRATA_USE_HIP)
        for (size_t band = registered_.size(); band > 0; --band) release_band(band - 1);
        for (size_t array = 0; array < base_.size(); ++array) {
            // A driver unable to release a registration may still DMA into it. Reserve that VA until exit.
            const auto live = [&](uint8_t mask) { return mask & (1u << array); };
            if (base_[array] && std::none_of(registered_.begin(), registered_.end(), live))
                munmap(base_[array], reserved_[array]);
        }
#endif
    }

    bool open(int64_t cells, int64_t heads, int64_t dim, kernels::KvHostPools& host, std::string& error,
              kernels::KvFormat format = kernels::kKvInt8) {
#if defined(__linux__) && !defined(STRATA_USE_HIP)
        int device = 0, identity = 0;
        if (cudaGetDevice(&device) != cudaSuccess ||
            cudaDeviceGetAttribute(&identity, cudaDevAttrCanUseHostPointerForRegisteredMem, device) != cudaSuccess ||
            !identity) {
            error = "lazy host KV requires identity-mapped registered host pointers";
            return false;
        }
        if (max_cells_ || cells <= 0 || heads <= 0 || dim <= 0 || dim % 64 ||
            dim > std::numeric_limits<int>::max() || heads > std::numeric_limits<int64_t>::max() / dim ||
            (format != kernels::kKvInt8 && format != kernels::kKvHybrid)) {
            error = "lazy host KV: invalid or already initialized geometry";
            return false;
        }
        const size_t codes = static_cast<size_t>(heads * dim);
        bytes_per_cell_ = {codes, codes, codes / 32, codes / 32};
        arrays_ = format == kernels::kKvHybrid ? 3 : 4;
        // Keep the same array indices as the conversation snapshot K, V, K scale, V scale.
        if (format == kernels::kKvHybrid) {
            bytes_per_cell_[1] = size_t(heads) * kernels::kv_q4_bytes_per_head(int(dim));
            bytes_per_cell_[3] = 0;
        }
        const long page = sysconf(_SC_PAGESIZE);
        for (size_t i = 0; i < arrays_; ++i) {
            const size_t bytes = bytes_per_cell_[i];
            if (page <= 0 || bytes > SIZE_MAX / band_cells || bytes * band_cells % page ||
                static_cast<uint64_t>(cells) > (SIZE_MAX - page + 1) / bytes) {
                error = "lazy host KV: unaligned or oversized host band";
                return false;
            }
        }
        max_cells_ = cells;
        try {
            registered_.resize(band_count(cells), 0);
        } catch (const std::bad_alloc&) {
            error = "lazy host KV: cannot allocate registration bookkeeping";
            return false;
        }
        for (size_t array = 0; array < arrays_; ++array) {
            const size_t bytes = static_cast<size_t>(cells) * bytes_per_cell_[array];
            reserved_[array] = (bytes + page - 1) / page * page;
            void* p = mmap(nullptr, reserved_[array], PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p == MAP_FAILED) {
                error = "lazy host KV: cannot reserve host virtual addresses";
                return false;
            }
            base_[array] = static_cast<uint8_t*>(p);
        }
        // Capture can stage its dummy position zero before the first request.
        if (!ensure(1, error)) return false;
        host = {};
        host.k_q = reinterpret_cast<int8_t*>(base_[0]);
        host.k_scale = reinterpret_cast<uint16_t*>(base_[2]);
        if (format == kernels::kKvHybrid) {
            host.v_q4 = base_[1];
        } else {
            host.v_q = reinterpret_cast<int8_t*>(base_[1]);
            host.v_scale = reinterpret_cast<uint16_t*>(base_[3]);
        }
        return true;
#else
        (void)cells; (void)heads; (void)dim; (void)host; (void)format;
        error = "lazy host KV requires Linux CUDA";
        return false;
#endif
    }

    bool ensure(int64_t cells, std::string& error) {
#if defined(__linux__) && !defined(STRATA_USE_HIP)
        if (cells < 0 || cells > max_cells_) {
            error = "lazy host KV: extent exceeds logical context";
            return false;
        }
        if (cells <= covered()) return true;
        std::lock_guard guard(mutex_);
        const size_t first = band_count(covered());
        const size_t end = band_count(cells);
        for (size_t band = first; band < end; ++band) {
            for (size_t array = 0; array < arrays_; ++array) {
                if (register_array(array, band, error)) continue;
                for (size_t undo = band + 1; undo > first; --undo) release_band(undo - 1);
                return false;
            }
        }
        if (end > first) publish(end);
        return true;
#else
        (void)cells;
        error = "lazy host KV requires Linux CUDA";
        return false;
#endif
    }

    // Caller owns the session and has fenced accesses to the retired bands. Retain its graph capture band.
    bool trim(int64_t cells) {
#if defined(__linux__) && !defined(STRATA_USE_HIP)
        std::lock_guard guard(mutex_);
        const size_t before = band_count(covered());
        const size_t keep = std::max<size_t>(1, band_count(std::max<int64_t>(0, cells)));
        if (keep >= before) return true;
        publish(keep);
        bool ok = true;
        for (size_t band = before; band > keep; --band) {
            if (!release_band(band - 1)) ok = false;
        }
        return ok;
#else
        (void)cells;
        return true;
#endif
    }

    int64_t covered() const { return covered_.load(std::memory_order_acquire); }

    size_t transfer_limit(size_t array, size_t offset) const {
        const size_t bytes = bytes_per_cell_[array] * band_cells;
        return bytes - offset % bytes;
    }

private:
#if defined(__linux__) && !defined(STRATA_USE_HIP)
    static size_t band_count(int64_t cells) {
        return cells > 0 ? 1 + static_cast<size_t>(cells - 1) / band_cells : 0;
    }

    void publish(size_t count) {
        const auto cells = std::min<uint64_t>(max_cells_, count * static_cast<uint64_t>(band_cells));
        covered_.store(static_cast<int64_t>(cells), std::memory_order_release);
    }

    void* address(size_t array, size_t band) const {
        return base_[array] + band * band_cells * bytes_per_cell_[array];
    }

    size_t length(size_t array, size_t band) const {
        const size_t step = band_cells * bytes_per_cell_[array];
        return std::min(step, reserved_[array] - band * step);
    }

    void discard(size_t array, size_t band) {
        if (madvise(address(array, band), length(array, band), MADV_DONTNEED))
            std::fprintf(stderr, "strata: lazy host KV could not discard released pages\n");
    }

    bool register_array(size_t array, size_t band, std::string& error) {
        void* host = address(array, band);
        const uint8_t bit = uint8_t(1u << array);
        cudaError_t status = cudaSuccess;
        if (!(registered_[band] & bit)) {
            status = cudaHostRegister(host, length(array, band), cudaHostRegisterMapped | cudaHostRegisterPortable);
            if (status == cudaSuccess) {
                registered_[band] |= bit;
                total_pinned.fetch_add(length(array, band), std::memory_order_relaxed);
            } else {
                discard(array, band);
            }
        }
        void* device = nullptr;
        if (status == cudaSuccess) status = cudaHostGetDevicePointer(&device, host, 0);
        if (status == cudaSuccess && device == host) return true;
        error = "lazy host KV: registering band " + std::to_string(band) + " array " + std::to_string(array) +
                " (" + (status == cudaSuccess ? "nonidentity device pointer" : cudaGetErrorString(status)) + ")";
        cudaGetLastError();
        return false;
    }

    bool release_band(size_t band) {
        bool ok = true;
        for (size_t array = 0; array < base_.size(); ++array) {
            const uint8_t bit = uint8_t(1u << array);
            if (!(registered_[band] & bit)) continue;
            const auto status = cudaHostUnregister(address(array, band));
            if (status != cudaSuccess) {
                std::fprintf(stderr, "strata: lazy host KV retaining registration after unregister error: %s\n",
                             cudaGetErrorString(status));
                cudaGetLastError();
                ok = false;
                continue;
            }
            registered_[band] &= ~bit;
            total_pinned.fetch_sub(length(array, band), std::memory_order_relaxed);
            discard(array, band);
        }
        return ok;
    }
#endif
    std::array<uint8_t*, 4> base_{};
    std::array<size_t, 4> bytes_per_cell_{}, reserved_{};
    std::vector<uint8_t> registered_;
    size_t arrays_ = 4;
    int64_t max_cells_ = 0;
    std::mutex mutex_;
    std::atomic<int64_t> covered_{0};
};
}  // namespace strata::core
