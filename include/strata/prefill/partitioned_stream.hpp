#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <string>

namespace strata::prefill {

// This stream limits the long, ordinary prompt kernels to a subset of the same GPU.
// The short verifier's graphs retain the resources of the streams on which they were captured.
class PartitionedStream {
public:
    PartitionedStream() = default;
    PartitionedStream(const PartitionedStream&) = delete;
    PartitionedStream& operator=(const PartitionedStream&) = delete;
    ~PartitionedStream() { close(); }
    cudaStream_t stream() const { return stream_; }
    unsigned total_sms() const { return total_; }
    unsigned prompt_sms() const { return assigned_; }

    bool open(int device, unsigned reserve, int priority, std::string& err, bool* fatal = nullptr) {
        if (fatal) *fatal = false;
#if !defined(STRATA_USE_HIP) && defined(CUDART_VERSION) && CUDART_VERSION >= 13010
        const auto pending = cudaPeekAtLastError();
        if (pending == cudaErrorNotReady) (void) cudaGetLastError(); // a preceding nonblocking query
        else if (pending != cudaSuccess) {
            err = std::string("previous CUDA operation: ") + cudaGetErrorString(pending);
            if (fatal) *fatal = true;
            return false;
        }
        close();
        auto checked = [&](cudaError_t result, const char* operation) {
            if (result == cudaSuccess) return true;
            err = std::string(operation) + ": " + cudaGetErrorString(result);
            const bool unavailable = result == cudaErrorMemoryAllocation || result == cudaErrorNotSupported ||
                result == cudaErrorNotPermitted || result == cudaErrorInvalidValue || result == cudaErrorNoDevice ||
                result == cudaErrorInvalidResourceType || result == cudaErrorInvalidResourceConfiguration;
            close();
            if (unavailable) (void) cudaGetLastError();
            else if (fatal) *fatal = true;
            return false;
        };
        cudaDevResource all{}, part{}, remaining{}, actual{};
        if (!checked(cudaDeviceGetDevResource(device, &all, cudaDevResourceTypeSm), "SM resources")) return false;
        total_ = all.sm.smCount;
        const unsigned alignment = std::max(1u, all.sm.smCoscheduledAlignment);
        const unsigned target = reserve < total_ ? (total_ - reserve) / alignment * alignment : 0;
        if (!reserve || !target || target < all.sm.minSmPartitionSize) {
            err = "requested reserve leaves too few prompt SMs"; return false;
        }
        unsigned groups = 1;
        if (!checked(cudaDevSmResourceSplitByCount(&part, &groups, &all, &remaining, 0, target), "SM partition")) return false;
        if (groups != 1 || !part.sm.smCount || part.sm.smCount > target) {
            err = "SM partition could not leave the requested reserve"; return false;
        }
        cudaDevResourceDesc_t descriptor{};
        cudaExecutionContext_t context{};
        cudaStream_t stream{};
        if (!checked(cudaDevResourceGenerateDesc(&descriptor, &part, 1), "SM descriptor") ||
            !checked(cudaGreenCtxCreate(&context, descriptor, device, 0), "prompt execution context")) return false;
        ctx_ = context;
        if (!checked(cudaExecutionCtxStreamCreate(&stream, ctx_, cudaStreamNonBlocking, priority), "prompt stream")) return false;
        stream_ = stream;
        if (!checked(cudaStreamGetDevResource(stream_, &actual, cudaDevResourceTypeSm), "prompt stream resources")) return false;
        if (actual.sm.smCount != part.sm.smCount) {
            err = "prompt stream SM count differs from its partition"; close(); return false;
        }
        assigned_ = actual.sm.smCount;
        return true;
#else
        (void) device; (void) reserve; (void) priority;
        err = "SM partitions require CUDA runtime 13.1 or newer";
        return false;
#endif
    }

private:
    cudaStream_t stream_ = nullptr;
    unsigned total_ = 0, assigned_ = 0;
#if !defined(STRATA_USE_HIP) && defined(CUDART_VERSION) && CUDART_VERSION >= 13010
    cudaExecutionContext_t ctx_ = nullptr;
#endif
    void close() {
        if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }
#if !defined(STRATA_USE_HIP) && defined(CUDART_VERSION) && CUDART_VERSION >= 13010
        if (ctx_) { cudaExecutionCtxDestroy(ctx_); ctx_ = nullptr; }
#endif
        assigned_ = total_ = 0;
    }
};

} // namespace strata::prefill
