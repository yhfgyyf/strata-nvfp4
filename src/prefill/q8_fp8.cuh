// Opt-in SM89 prompt projections using unlocked FP8 E4M3 -> FP32 cuBLASLt.
// Supports Q8_0, FP16, and BF16 weights/activations with cached static weight scales
// and cached cuBLASLt heuristics.
#pragma once

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <tuple>
#include <unordered_map>

namespace strata::prefill::q8_fp8 {

enum class SrcKind { kQ8_0, kF16, kBF16 };

inline bool projection(int64_t n, int64_t k) {
    // Allow all aligned dense Q8_0 projections (attention, GDN, shared experts)
    return n >= 256 && k >= 256 && (n % 16 == 0) && (k % 32 == 0);
}

inline bool bf16_projection(int64_t n, int64_t k) {
    return n >= 64 && k >= 64 && (n % 16 == 0) && (k % 32 == 0);
}

inline void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "prefill FP8: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

constexpr int threads = 256;

template<SrcKind Kind>
__global__ void tensor_scale(const void* __restrict__ source, int count, float* __restrict__ scale) {
    float peak = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        if constexpr (Kind == SrcKind::kQ8_0) {
            const auto* block = static_cast<const uint8_t*>(source) + static_cast<size_t>(i) * 34;
            peak = fmaxf(peak, fabsf(__half2float(*reinterpret_cast<const __half*>(block))) * 128.0f);
        } else if constexpr (Kind == SrcKind::kF16) {
            const uint4 v = static_cast<const uint4*>(source)[i];
            const __half2* h2 = reinterpret_cast<const __half2*>(&v);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float2 x = __half22float2(h2[u]);
                peak = fmaxf(peak, fmaxf(fabsf(x.x), fabsf(x.y)));
            }
        } else {
            const uint4 v = static_cast<const uint4*>(source)[i];
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float2 x = __bfloat1622float2(b2[u]);
                peak = fmaxf(peak, fmaxf(fabsf(x.x), fabsf(x.y)));
            }
        }
    }
    __shared__ float warps[threads / 32];
    const int lane = threadIdx.x & 31;
    for (int step = 16; step; step >>= 1)
        peak = fmaxf(peak, __shfl_down_sync(0xffffffff, peak, step));
    if (lane == 0) warps[threadIdx.x >> 5] = peak;
    __syncthreads();
    if (threadIdx.x < 32) {
        peak = lane < threads / 32 ? warps[lane] : 0.0f;
        for (int step = 16; step; step >>= 1)
            peak = fmaxf(peak, __shfl_down_sync(0xffffffff, peak, step));
        if (lane == 0) atomicMax(reinterpret_cast<unsigned*>(scale), __float_as_uint(peak * (1.0f / 448.0f)));
    }
}

template<SrcKind Kind>
__global__ void quantize(const void* __restrict__ source, const float* __restrict__ scale,
                         uint32_t* __restrict__ output, int groups) {
    const float sc = *scale;
    const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
    if constexpr (Kind == SrcKind::kQ8_0) {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= groups) return;
        const auto* block = static_cast<const uint8_t*>(source) + static_cast<size_t>(i >> 3) * 34;
        const float d = __half2float(*reinterpret_cast<const __half*>(block)) * inv;
        const auto* words = reinterpret_cast<const uint16_t*>(block + 2 + (i & 7) * 4);
        const uint16_t a = words[0], b = words[1];
        const float2 lo = make_float2(static_cast<int8_t>(a) * d, static_cast<int8_t>(a >> 8) * d);
        const float2 hi = make_float2(static_cast<int8_t>(b) * d, static_cast<int8_t>(b >> 8) * d);
        const unsigned qa = __nv_cvt_float2_to_fp8x2(lo, __NV_SATFINITE, __NV_E4M3);
        const unsigned qb = __nv_cvt_float2_to_fp8x2(hi, __NV_SATFINITE, __NV_E4M3);
        output[i] = qa | (qb << 16);
    } else {
        // 8 elements -> 2 uint32_t (uint2) per thread via 16-byte uint4 load
        const int g2 = groups >> 1;
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= g2) return;
        const uint4 v = static_cast<const uint4*>(source)[i];
        uint2 out2;
        if constexpr (Kind == SrcKind::kF16) {
            const __half2* h2 = reinterpret_cast<const __half2*>(&v);
            const float2 f0 = __half22float2(h2[0]), f1 = __half22float2(h2[1]);
            const float2 f2 = __half22float2(h2[2]), f3 = __half22float2(h2[3]);
            out2.x = (unsigned)__nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv, f0.y * inv), __NV_SATFINITE, __NV_E4M3) |
                     ((unsigned)__nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv, f1.y * inv), __NV_SATFINITE, __NV_E4M3) << 16);
            out2.y = (unsigned)__nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv, f2.y * inv), __NV_SATFINITE, __NV_E4M3) |
                     ((unsigned)__nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv, f3.y * inv), __NV_SATFINITE, __NV_E4M3) << 16);
        } else {
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
            const float2 f0 = __bfloat1622float2(b2[0]), f1 = __bfloat1622float2(b2[1]);
            const float2 f2 = __bfloat1622float2(b2[2]), f3 = __bfloat1622float2(b2[3]);
            out2.x = (unsigned)__nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv, f0.y * inv), __NV_SATFINITE, __NV_E4M3) |
                     ((unsigned)__nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv, f1.y * inv), __NV_SATFINITE, __NV_E4M3) << 16);
            out2.y = (unsigned)__nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv, f2.y * inv), __NV_SATFINITE, __NV_E4M3) |
                     ((unsigned)__nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv, f3.y * inv), __NV_SATFINITE, __NV_E4M3) << 16);
        }
        reinterpret_cast<uint2*>(output)[i] = out2;
    }
}

struct WeightScaleCache {
    static constexpr size_t kCap = 8192;
    std::mutex mu;
    float* pool = nullptr;
    size_t used = 0;
    std::unordered_map<uint64_t, float*> map;

    float* lookup_or_alloc(const void* ptr, int elems, bool& is_new) {
        std::lock_guard<std::mutex> lk(mu);
        if (!pool) {
            if (cudaMalloc(&pool, kCap * sizeof(float)) != cudaSuccess) {
                cudaGetLastError();
                is_new = true;
                return nullptr;
            }
        }
        const uint64_t key = (reinterpret_cast<uintptr_t>(ptr) ^ (static_cast<uint64_t>(elems) * 0x9E3779B97F4A7C15ULL));
        auto it = map.find(key);
        if (it != map.end()) {
            is_new = false;
            return it->second;
        }
        if (used >= kCap) {
            is_new = true;
            return nullptr;
        }
        float* slot = pool + used++;
        map.emplace(key, slot);
        is_new = true;
        return slot;
    }
};

inline WeightScaleCache& weight_scale_cache() {
    static WeightScaleCache c;
    return c;
}

struct AlgoKey {
    int64_t n, k, rows, ldy;
    bool operator==(const AlgoKey& o) const { return n == o.n && k == o.k && rows == o.rows && ldy == o.ldy; }
};
struct AlgoKeyHash {
    size_t operator()(const AlgoKey& a) const {
        return std::hash<int64_t>{}(a.n) ^ (std::hash<int64_t>{}(a.k) << 1) ^
               (std::hash<int64_t>{}(a.rows) << 2) ^ (std::hash<int64_t>{}(a.ldy) << 3);
    }
};

inline bool get_cached_algo(cublasLtHandle_t lt, cublasLtMatmulDescOpaque_t* op,
                            cublasLtMatrixLayoutOpaque_t* wl, cublasLtMatrixLayoutOpaque_t* xl,
                            cublasLtMatrixLayoutOpaque_t* yl, int64_t n, int64_t k, int64_t rows, int64_t ldy,
                            size_t ws_bytes, cublasLtMatmulAlgo_t& out) {
    static std::mutex mu;
    static std::unordered_map<AlgoKey, cublasLtMatmulAlgo_t, AlgoKeyHash> cache;
    const AlgoKey key{n, k, rows, ldy};
    {
        std::lock_guard<std::mutex> lk(mu);
        auto it = cache.find(key);
        if (it != cache.end()) {
            out = it->second;
            return true;
        }
    }
    cublasLtMatmulPreferenceOpaque_t pref;
    if (cublasLtMatmulPreferenceInit(&pref) != CUBLAS_STATUS_SUCCESS) return false;
    cublasLtMatmulPreferenceSetAttribute(&pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
    cublasLtMatmulHeuristicResult_t res{};
    int returned = 0;
    if (cublasLtMatmulAlgoGetHeuristic(lt, op, wl, xl, yl, yl, &pref, 1, &res, &returned) != CUBLAS_STATUS_SUCCESS ||
        returned < 1) {
        return false;
    }
    out = res.algo;
    {
        std::lock_guard<std::mutex> lk(mu);
        if (cache.size() < 4096) cache.emplace(key, out);
    }
    return true;
}

template<SrcKind Kind>
inline void pack(const void* src, float* scale, uint8_t* dst, int elems, cudaStream_t stream, bool skip_scale = false) {
    if (!skip_scale) {
        check_cuda(cudaMemsetAsync(scale, 0, sizeof(float), stream));
        const int count = elems / (Kind == SrcKind::kQ8_0 ? 32 : 8);
        tensor_scale<Kind><<<std::min(512, (count + threads - 1) / threads), threads, 0, stream>>>(src, count, scale);
    }
    const int groups = elems / 4;
    const int launch_n = (Kind == SrcKind::kQ8_0) ? groups : (groups >> 1);
    quantize<Kind><<<(launch_n + threads - 1) / threads, threads, 0, stream>>>(
        src, scale, reinterpret_cast<uint32_t*>(dst), groups);
    check_cuda(cudaGetLastError());
}


struct alignas(16) Q80K32TilePf {
    uint16_t d[16];
    uint4    qs[32];
};

__global__ void tensor_scale_q8_k32(const Q80K32TilePf* __restrict__ tiles, int ntiles, float* __restrict__ scale) {
    float peak = 0.0f;
    const int total = ntiles * 16;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const int t = i >> 4;
        const int r = i & 15;
        const float d = __half2float(*reinterpret_cast<const __half*>(&tiles[t].d[r]));
        peak = fmaxf(peak, fabsf(d) * 128.0f);
    }
    __shared__ float warps[threads / 32];
    const int lane = threadIdx.x & 31;
    for (int step = 16; step; step >>= 1) peak = fmaxf(peak, __shfl_down_sync(0xffffffff, peak, step));
    if (lane == 0) warps[threadIdx.x >> 5] = peak;
    __syncthreads();
    if (threadIdx.x < 32) {
        peak = lane < threads / 32 ? warps[lane] : 0.0f;
        for (int step = 16; step; step >>= 1) peak = fmaxf(peak, __shfl_down_sync(0xffffffff, peak, step));
        if (lane == 0) atomicMax(reinterpret_cast<unsigned*>(scale), __float_as_uint(peak * (1.0f / 448.0f)));
    }
}

__device__ __forceinline__ uint32_t cvt_s8x4_to_fp8x4(uint32_t w, float d) {
    const float2 lo = make_float2(static_cast<int8_t>(w) * d, static_cast<int8_t>(w >> 8) * d);
    const float2 hi = make_float2(static_cast<int8_t>(w >> 16) * d, static_cast<int8_t>(w >> 24) * d);
    const unsigned qa = __nv_cvt_float2_to_fp8x2(lo, __NV_SATFINITE, __NV_E4M3);
    const unsigned qb = __nv_cvt_float2_to_fp8x2(hi, __NV_SATFINITE, __NV_E4M3);
    return qa | (qb << 16);
}

__global__ void quantize_q8_k32(const Q80K32TilePf* __restrict__ tiles, const float* __restrict__ scale,
                                uint32_t* __restrict__ output, int n, int k) {
    const float sc = *scale;
    const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
    const int nb = k >> 5;
    const int nr = n >> 4;
    const int tile_idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (tile_idx >= nr * nb) return;
    const int row_tile = tile_idx / nb;
    const int kbx = tile_idx - row_tile * nb;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const Q80K32TilePf* tile = tiles + tile_idx;
    const uint4 wq = __ldg(&tile->qs[lane]);
    const float d0 = __half2float(*reinterpret_cast<const __half*>(&tile->d[gid])) * inv;
    const float d1 = __half2float(*reinterpret_cast<const __half*>(&tile->d[gid + 8])) * inv;
    const int k4 = k >> 2;
    const size_t r0 = static_cast<size_t>(row_tile * 16 + gid) * k4 + kbx * 8 + tid4;
    const size_t r1 = static_cast<size_t>(row_tile * 16 + gid + 8) * k4 + kbx * 8 + tid4;
    output[r0]     = cvt_s8x4_to_fp8x4(wq.x, d0);
    output[r1]     = cvt_s8x4_to_fp8x4(wq.y, d1);
    output[r0 + 4] = cvt_s8x4_to_fp8x4(wq.z, d0);
    output[r1 + 4] = cvt_s8x4_to_fp8x4(wq.w, d1);
}

inline void pack_q8_k32(const void* weights, float* scale, uint8_t* output, int n, int k,
                        cudaStream_t stream, bool reuse_scale) {
    const int ntiles = (n / 16) * (k / 32);
    const auto* tiles = static_cast<const Q80K32TilePf*>(weights);
    if (!reuse_scale) {
        check_cuda(cudaMemsetAsync(scale, 0, sizeof(float), stream));
        const int blocks = std::min((ntiles * 16 + threads - 1) / threads, 1024);
        tensor_scale_q8_k32<<<blocks, threads, 0, stream>>>(tiles, ntiles, scale);
    }
    quantize_q8_k32<<<(ntiles + 7) / 8, 256, 0, stream>>>(tiles, scale, reinterpret_cast<uint32_t*>(output), n, k);
}

__device__ __forceinline__ uint2 cvt_s8x4_to_f16x4(uint32_t w, float d) {
    const __half2 h0 = __floats2half2_rn(static_cast<int8_t>(w) * d, static_cast<int8_t>(w >> 8) * d);
    const __half2 h1 = __floats2half2_rn(static_cast<int8_t>(w >> 16) * d, static_cast<int8_t>(w >> 24) * d);
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h0);
    out.y = *reinterpret_cast<const uint32_t*>(&h1);
    return out;
}

__global__ void dequant_q8_k32_f16_kernel(const Q80K32TilePf* __restrict__ tiles, int r0_tile,
                                          int nr_slice, int nb, uint16_t* __restrict__ out_f16) {
    const int tile_local = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (tile_local >= nr_slice * nb) return;
    const int rt_local = tile_local / nb;
    const int kbx = tile_local - rt_local * nb;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const Q80K32TilePf* tile = tiles + static_cast<size_t>(r0_tile + rt_local) * nb + kbx;
    const uint4 wq = __ldg(&tile->qs[lane]);
    const float d0 = __half2float(*reinterpret_cast<const __half*>(&tile->d[gid]));
    const float d1 = __half2float(*reinterpret_cast<const __half*>(&tile->d[gid + 8]));
    const int k4 = nb * 8;
    uint2* out2 = reinterpret_cast<uint2*>(out_f16);
    const size_t o0 = static_cast<size_t>(rt_local * 16 + gid) * k4 + kbx * 8 + tid4;
    const size_t o1 = static_cast<size_t>(rt_local * 16 + gid + 8) * k4 + kbx * 8 + tid4;
    out2[o0]     = cvt_s8x4_to_f16x4(wq.x, d0);
    out2[o1]     = cvt_s8x4_to_f16x4(wq.y, d1);
    out2[o0 + 4] = cvt_s8x4_to_f16x4(wq.z, d0);
    out2[o1 + 4] = cvt_s8x4_to_f16x4(wq.w, d1);
}

inline void dequant_k32_to_f16(const void* weights, int64_t r0, int64_t n, int64_t k, uint16_t* dst, cudaStream_t stream) {
    const int nb = static_cast<int>(k / 32);
    const int nr_slice = static_cast<int>(n / 16);
    const int ntiles = nr_slice * nb;
    dequant_q8_k32_f16_kernel<<<(ntiles + 7) / 8, 256, 0, stream>>>(
        static_cast<const Q80K32TilePf*>(weights), static_cast<int>(r0 / 16), nr_slice, nb, dst);
}

template<SrcKind WKind, SrcKind XKind>
inline cublasStatus_t run_typed(cublasLtHandle_t lt, const uint16_t* x, const void* weights, float* y,
                                int64_t t, int64_t n, int64_t k, int64_t ldy, void* scratch,
                                int64_t scratch_bytes, void* workspace, size_t ws_bytes, cudaStream_t stream,
                                bool cache_w_scale = true, void* ext_xq = nullptr, int64_t ext_xq_bytes = 0,
                                bool reuse_xq = false, bool k32_weights = false, bool* used_ext = nullptr) {
    constexpr int64_t alignment = 256;
    if (!lt || !x || !weights || !y || !scratch || t <= 0 || n <= 0 || k <= 0 ||
        k % 32 != 0 || n % 16 != 0 || n > INT_MAX / k || ldy < n || ldy % 4 != 0 ||
        reinterpret_cast<uintptr_t>(x) % 16 != 0 ||
        reinterpret_cast<uintptr_t>(weights) % (WKind == SrcKind::kQ8_0 ? alignof(__half) : 16) != 0 ||
        reinterpret_cast<uintptr_t>(y) % 16 != 0 || reinterpret_cast<uintptr_t>(scratch) % 16 != 0)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    const int64_t weight_bytes = n * k;
    if (scratch_bytes < alignment + weight_bytes) return CUBLAS_STATUS_NOT_SUPPORTED;
    const bool use_ext = ext_xq != nullptr && (t * k <= INT_MAX) && (ext_xq_bytes >= alignment + t * k);
    if (used_ext) *used_ext = use_ext;

    int64_t tile_rows = t;
    const int64_t x_offset = (alignment + weight_bytes + alignment - 1) / alignment * alignment;
    if (!use_ext) {
        if (scratch_bytes <= x_offset) return CUBLAS_STATUS_NOT_SUPPORTED;
        const int64_t capacity = std::min((scratch_bytes - x_offset) / k, INT_MAX / k);
        tile_rows = std::min(t, capacity / 16 * 16);
        if (tile_rows < 1) return CUBLAS_STATUS_NOT_SUPPORTED;
    }

    auto* scratch_scale = static_cast<float*>(scratch);
    float* activation_scale = use_ext ? static_cast<float*>(ext_xq) : (scratch_scale + 1);
    float* weight_scale = scratch_scale;
    bool w_scale_new = true;
    if (cache_w_scale) {
        if (float* cached = weight_scale_cache().lookup_or_alloc(weights, static_cast<int>(weight_bytes), w_scale_new)) {
            weight_scale = cached;
        }
    }
    auto* wq = static_cast<uint8_t*>(scratch) + alignment;
    auto* xq = use_ext ? (static_cast<uint8_t*>(ext_xq) + alignment) : (static_cast<uint8_t*>(scratch) + x_offset);
    cublasLtMatmulDescOpaque_t op;
    cublasLtMatrixLayoutOpaque_t w_layout, x_layout, y_layout;
    const cublasOperation_t trans = CUBLAS_OP_T;
    cublasStatus_t status = cublasLtMatmulDescInit(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    status = cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans));
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    status = cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                            &weight_scale, sizeof(weight_scale));
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    status = cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                            &activation_scale, sizeof(activation_scale));
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    status = cublasLtMatrixLayoutInit(&w_layout, CUDA_R_8F_E4M3, k, n, k);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    if constexpr (WKind == SrcKind::kQ8_0) {
        if (k32_weights) pack_q8_k32(weights, weight_scale, wq, static_cast<int>(n), static_cast<int>(k), stream, !w_scale_new);
        else pack<WKind>(weights, weight_scale, wq, static_cast<int>(weight_bytes), stream, !w_scale_new);
    } else {
        pack<WKind>(weights, weight_scale, wq, static_cast<int>(weight_bytes), stream, !w_scale_new);
    }
    const float one = 1.0f, zero = 0.0f;
    for (int64_t start = 0; start < t; start += tile_rows) {
        const int64_t rows = std::min(t - start, tile_rows);
        status = cublasLtMatrixLayoutInit(&x_layout, CUDA_R_8F_E4M3, k, rows, k);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        status = cublasLtMatrixLayoutInit(&y_layout, CUDA_R_32F, n, rows, ldy);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        if (!(use_ext && reuse_xq)) pack<XKind>(x + start * k, activation_scale, xq, static_cast<int>(rows * k), stream, false);
        float* out = y + start * ldy;
        cublasLtMatmulAlgo_t algo{};
        const bool have_algo = get_cached_algo(lt, &op, &w_layout, &x_layout, &y_layout, n, k, rows, ldy, ws_bytes, algo);
        status = cublasLtMatmul(lt, &op, &one, wq, &w_layout, xq, &x_layout, &zero,
                                out, &y_layout, out, &y_layout, have_algo ? &algo : nullptr,
                                workspace, ws_bytes, stream);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
    }
    return CUBLAS_STATUS_SUCCESS;
}

inline cublasStatus_t run(cublasLtHandle_t lt, const uint16_t* x, const void* weights, float* y,
                          int64_t t, int64_t n, int64_t k, int64_t ldy, void* scratch,
                          int64_t scratch_bytes, void* workspace, size_t ws_bytes, cudaStream_t stream,
                          void* ext_xq = nullptr, int64_t ext_xq_bytes = 0, bool reuse_xq = false,
                          bool k32_weights = false, bool* used_ext = nullptr) {
    return run_typed<SrcKind::kQ8_0, SrcKind::kF16>(lt, x, weights, y, t, n, k, ldy, scratch, scratch_bytes, workspace, ws_bytes, stream, true,
                                                    ext_xq, ext_xq_bytes, reuse_xq, k32_weights, used_ext);
}

inline cublasStatus_t run_bf16(cublasLtHandle_t lt, const uint16_t* x, const uint16_t* weights, float* y,
                               int64_t t, int64_t n, int64_t k, int64_t ldy, void* scratch,
                               int64_t scratch_bytes, void* workspace, size_t ws_bytes, cudaStream_t stream) {
    return run_typed<SrcKind::kBF16, SrcKind::kBF16>(lt, x, weights, y, t, n, k, ldy, scratch, scratch_bytes, workspace, ws_bytes, stream, true);
}

inline cublasStatus_t run_f16(cublasLtHandle_t lt, const uint16_t* x, const uint16_t* weights, float* y,
                              int64_t t, int64_t n, int64_t k, int64_t ldy, void* scratch,
                              int64_t scratch_bytes, void* workspace, size_t ws_bytes, cudaStream_t stream) {
    return run_typed<SrcKind::kF16, SrcKind::kF16>(lt, x, weights, y, t, n, k, ldy, scratch, scratch_bytes, workspace, ws_bytes, stream, false);
}


__global__ void scale_and_inject_bf16(const uint16_t* __restrict__ x, const uint16_t* __restrict__ wi,
                                      float* __restrict__ y_inj, float* __restrict__ scale,
                                      int rows, int k) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int k8 = k >> 3;
    const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t) r * k);
    const uint4* w0 = reinterpret_cast<const uint4*>(wi + (size_t) 0 * k);
    const uint4* w1 = reinterpret_cast<const uint4*>(wi + (size_t) 1 * k);
    const uint4* w2 = reinterpret_cast<const uint4*>(wi + (size_t) 2 * k);
    const uint4* w3 = reinterpret_cast<const uint4*>(wi + (size_t) 3 * k);
    float peak = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int c = threadIdx.x; c < k8; c += blockDim.x) {
        const uint4 xv = xr[c];
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const uint4 v0 = __ldg(&w0[c]);
        const uint4 v1 = __ldg(&w1[c]);
        const uint4 v2 = __ldg(&w2[c]);
        const uint4 v3 = __ldg(&w3[c]);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
        const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&v3);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float2 xf = __bfloat1622float2(xb[u]);
            peak = fmaxf(peak, fmaxf(fabsf(xf.x), fabsf(xf.y)));
            const float2 f0 = __bfloat1622float2(b0[u]);
            const float2 f1 = __bfloat1622float2(b1[u]);
            const float2 f2 = __bfloat1622float2(b2[u]);
            const float2 f3 = __bfloat1622float2(b3[u]);
            a0 = fmaf(xf.x, f0.x, fmaf(xf.y, f0.y, a0));
            a1 = fmaf(xf.x, f1.x, fmaf(xf.y, f1.y, a1));
            a2 = fmaf(xf.x, f2.x, fmaf(xf.y, f2.y, a2));
            a3 = fmaf(xf.x, f3.x, fmaf(xf.y, f3.y, a3));
        }
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int step = 16; step; step >>= 1) {
        peak = fmaxf(peak, __shfl_down_sync(0xffffffff, peak, step));
        a0 += __shfl_down_sync(0xffffffff, a0, step);
        a1 += __shfl_down_sync(0xffffffff, a1, step);
        a2 += __shfl_down_sync(0xffffffff, a2, step);
        a3 += __shfl_down_sync(0xffffffff, a3, step);
    }
    __shared__ float sp[8], sa0[8], sa1[8], sa2[8], sa3[8];
    if (lane == 0) {
        sp[warp] = peak; sa0[warp] = a0; sa1[warp] = a1; sa2[warp] = a2; sa3[warp] = a3;
    }
    __syncthreads();
    if (warp == 0) {
        peak = lane < 8 ? sp[lane] : 0.0f;
        a0 = lane < 8 ? sa0[lane] : 0.0f;
        a1 = lane < 8 ? sa1[lane] : 0.0f;
        a2 = lane < 8 ? sa2[lane] : 0.0f;
        a3 = lane < 8 ? sa3[lane] : 0.0f;
#pragma unroll
        for (int step = 4; step; step >>= 1) {
            peak = fmaxf(peak, __shfl_down_sync(0xffffffff, peak, step));
            a0 += __shfl_down_sync(0xffffffff, a0, step);
            a1 += __shfl_down_sync(0xffffffff, a1, step);
            a2 += __shfl_down_sync(0xffffffff, a2, step);
            a3 += __shfl_down_sync(0xffffffff, a3, step);
        }
        if (lane == 0) {
            float4 out = make_float4(a0, a1, a2, a3);
            *reinterpret_cast<float4*>(y_inj + (size_t) r * 4) = out;
            atomicMax(reinterpret_cast<unsigned*>(scale), __float_as_uint(peak * (1.0f / 448.0f)));
        }
    }
}

inline cublasStatus_t run_bf16_with_inject(cublasLtHandle_t lt, const uint16_t* x, const uint16_t* weights,
                                           const uint16_t* wi, float* y, float* y_inj,
                                           int64_t t, int64_t n, int64_t k, void* scratch,
                                           int64_t scratch_bytes, void* workspace, size_t ws_bytes,
                                           cudaStream_t stream, void* ext_xq = nullptr, int64_t ext_xq_bytes = 0) {
    if ((k & 7) != 0 || t < 1 || n < 1) return CUBLAS_STATUS_NOT_SUPPORTED;
    constexpr int64_t alignment = 256;
    const int64_t weight_bytes = n * k;
    if (weight_bytes > INT_MAX) return CUBLAS_STATUS_NOT_SUPPORTED;
    if (scratch_bytes < alignment + weight_bytes) return CUBLAS_STATUS_NOT_SUPPORTED;
    const bool use_ext = ext_xq != nullptr && (t * k <= INT_MAX) && (ext_xq_bytes >= alignment + t * k);
    int64_t tile_rows = t;
    const int64_t x_offset = (alignment + weight_bytes + alignment - 1) / alignment * alignment;
    if (!use_ext) {
        if (scratch_bytes <= x_offset) return CUBLAS_STATUS_NOT_SUPPORTED;
        const int64_t capacity = std::min((scratch_bytes - x_offset) / k, INT_MAX / k);
        tile_rows = std::min(t, capacity / 16 * 16);
        if (tile_rows < 1) return CUBLAS_STATUS_NOT_SUPPORTED;
    }

    auto* scratch_scale = static_cast<float*>(scratch);
    float* activation_scale = use_ext ? static_cast<float*>(ext_xq) : (scratch_scale + 1);
    float* weight_scale = scratch_scale;
    bool w_scale_new = true;
    if (float* cached = weight_scale_cache().lookup_or_alloc(weights, static_cast<int>(weight_bytes), w_scale_new)) {
        weight_scale = cached;
    }
    auto* wq = static_cast<uint8_t*>(scratch) + alignment;
    auto* xq = use_ext ? (static_cast<uint8_t*>(ext_xq) + alignment) : (static_cast<uint8_t*>(scratch) + x_offset);
    cublasLtMatmulDescOpaque_t op;
    cublasLtMatrixLayoutOpaque_t w_layout, x_layout, y_layout;
    const cublasOperation_t trans = CUBLAS_OP_T;
    cublasStatus_t status = cublasLtMatmulDescInit(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    status = cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans));
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    status = cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                            &weight_scale, sizeof(weight_scale));
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    status = cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                            &activation_scale, sizeof(activation_scale));
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    status = cublasLtMatrixLayoutInit(&w_layout, CUDA_R_8F_E4M3, k, n, k);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    pack<SrcKind::kBF16>(weights, weight_scale, wq, static_cast<int>(weight_bytes), stream, !w_scale_new);
    const float one = 1.0f, zero = 0.0f;
    for (int64_t start = 0; start < t; start += tile_rows) {
        const int64_t rows = std::min(t - start, tile_rows);
        status = cublasLtMatrixLayoutInit(&x_layout, CUDA_R_8F_E4M3, k, rows, k);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        status = cublasLtMatrixLayoutInit(&y_layout, CUDA_R_32F, n, rows, n);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        check_cuda(cudaMemsetAsync(activation_scale, 0, sizeof(float), stream));
        scale_and_inject_bf16<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
            x + start * k, wi, y_inj + start * 4, activation_scale, static_cast<int>(rows), static_cast<int>(k));
        const int groups = static_cast<int>((rows * k) / 4);
        const int g2 = groups >> 1;
        quantize<SrcKind::kBF16><<<(g2 + threads - 1) / threads, threads, 0, stream>>>(
            x + start * k, activation_scale, reinterpret_cast<uint32_t*>(xq), groups);
        float* out = y + start * n;
        cublasLtMatmulAlgo_t algo{};
        const bool have_algo = get_cached_algo(lt, &op, &w_layout, &x_layout, &y_layout, n, k, rows, n, ws_bytes, algo);
        status = cublasLtMatmul(lt, &op, &one, wq, &w_layout, xq, &x_layout, &zero,
                                out, &y_layout, out, &y_layout, have_algo ? &algo : nullptr,
                                workspace, ws_bytes, stream);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
    }
    return CUBLAS_STATUS_SUCCESS;
}

}  // namespace strata::prefill::q8_fp8
