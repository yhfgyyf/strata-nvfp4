// Opt-in SM89 prompt projections. Keep Q8_0 weights in the decode cache and
// reuse the prompt's dequant scratch for the two transient E4M3 matrices.
#pragma once

#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::prefill::q8_fp8 {

inline bool projection(int64_t n, int64_t k) {
    // attn_qkv, attn_gate, attn_q, ssm_out and attn_output. Other Q8_0
    // consumers of Gemm::native include draft projections.
    return (k == 2560 && (n == 10240 || n == 6144 || n == 12288)) ||
           (k == 6144 && n == 2560);
}

inline void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "prefill Q8_0 FP8: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

constexpr int threads = 256;

// A Q8_0 block is a half scale and 32 signed bytes. Using 128*abs(d) as
// its bound also covers negative scales and a -128 code.
template<bool Q8>
__global__ void tensor_scale(const void* source, int count, float* scale) {
    float peak = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        if constexpr (Q8) {
            const auto* block = static_cast<const uint8_t*>(source) + static_cast<size_t>(i) * 34;
            peak = fmaxf(peak, fabsf(__half2float(*reinterpret_cast<const __half*>(block))) * 128.0f);
        } else {
            const float2 x = __half22float2(static_cast<const __half2*>(source)[i]);
            peak = fmaxf(peak, fmaxf(fabsf(x.x), fabsf(x.y)));
        }
    }
    __shared__ float warps[threads / 32];
    const int lane = threadIdx.x % 32;
    for (int step = 16; step; step >>= 1)
        peak = fmaxf(peak, __shfl_down_sync(0xffffffff, peak, step));
    if (lane == 0) warps[threadIdx.x / 32] = peak;
    __syncthreads();
    if (threadIdx.x < 32) {
        peak = lane < threads / 32 ? warps[lane] : 0.0f;
        for (int step = 16; step; step >>= 1)
            peak = fmaxf(peak, __shfl_down_sync(0xffffffff, peak, step));
        if (lane == 0) atomicMax(reinterpret_cast<unsigned*>(scale), __float_as_uint(peak / 448.0f));
    }
}

template<bool Q8>
__global__ void quantize(const void* source, const float* scale, uint32_t* output, int groups) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= groups) return;
    const float inv = *scale > 0.0f ? 1.0f / *scale : 0.0f;
    float2 lo, hi;
    if constexpr (Q8) {
        const auto* block = static_cast<const uint8_t*>(source) + static_cast<size_t>(i / 8) * 34;
        const float d = __half2float(*reinterpret_cast<const __half*>(block)) * inv;
        // Blocks are only 2-byte aligned.
        const auto* words = reinterpret_cast<const uint16_t*>(block + 2 + (i % 8) * 4);
        const uint16_t a = words[0], b = words[1];
        lo = make_float2(static_cast<int8_t>(a) * d, static_cast<int8_t>(a >> 8) * d);
        hi = make_float2(static_cast<int8_t>(b) * d, static_cast<int8_t>(b >> 8) * d);
    } else {
        const auto* x = static_cast<const __half2*>(source) + static_cast<size_t>(i) * 2;
        lo = __half22float2(x[0]);
        hi = __half22float2(x[1]);
        lo = make_float2(lo.x * inv, lo.y * inv);
        hi = make_float2(hi.x * inv, hi.y * inv);
    }
    const unsigned a = __nv_cvt_float2_to_fp8x2(lo, __NV_SATFINITE, __NV_E4M3);
    const unsigned b = __nv_cvt_float2_to_fp8x2(hi, __NV_SATFINITE, __NV_E4M3);
    output[i] = a | (b << 16);
}

template<bool Q8>
inline void pack(const void* src, float* scale, uint8_t* dst, int elems, cudaStream_t stream) {
    check_cuda(cudaMemsetAsync(scale, 0, sizeof(float), stream));
    const int count = elems / (Q8 ? 32 : 2);
    tensor_scale<Q8><<<std::min(512, (count + threads - 1) / threads), threads, 0, stream>>>(src, count, scale);
    quantize<Q8><<<(elems / 4 + threads - 1) / threads, threads, 0, stream>>>(
        src, scale, reinterpret_cast<uint32_t*>(dst), elems / 4);
    check_cuda(cudaGetLastError());
}

inline cublasStatus_t run(cublasLtHandle_t lt, const uint16_t* x, const void* weights, float* y,
                          int64_t t, int64_t n, int64_t k, int64_t ldy, void* scratch,
                          int64_t scratch_bytes, void* workspace, size_t ws_bytes, cudaStream_t stream) {
    constexpr int64_t alignment = 256;
    if (!lt || !x || !weights || !y || !scratch || t <= 0 || n <= 0 || k <= 0 ||
        k % 32 != 0 || n > INT_MAX / k || ldy < n || ldy % 4 != 0 ||
        reinterpret_cast<uintptr_t>(x) % alignof(__half2) != 0 ||
        reinterpret_cast<uintptr_t>(weights) % alignof(__half) != 0 ||
        reinterpret_cast<uintptr_t>(y) % 16 != 0 || reinterpret_cast<uintptr_t>(scratch) % 16 != 0)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    const int64_t weight_bytes = n * k;
    const int64_t x_offset = (alignment + weight_bytes + alignment - 1) / alignment * alignment;
    if (scratch_bytes <= x_offset) return CUBLAS_STATUS_NOT_SUPPORTED;
    const int64_t capacity = std::min((scratch_bytes - x_offset) / k, INT_MAX / k);
    const int64_t tile_rows = std::min(t, capacity / 16 * 16);
    if (tile_rows < 1) return CUBLAS_STATUS_NOT_SUPPORTED;
    auto* weight_scale = static_cast<float*>(scratch);
    float* activation_scale = weight_scale + 1;
    auto* wq = static_cast<uint8_t*>(scratch) + alignment;
    auto* xq = static_cast<uint8_t*>(scratch) + x_offset;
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
    pack<true>(weights, weight_scale, wq, static_cast<int>(weight_bytes), stream);
    const float one = 1.0f, zero = 0.0f;
    for (int64_t start = 0; start < t; start += tile_rows) {
        const int64_t rows = std::min(t - start, tile_rows);
        status = cublasLtMatrixLayoutInit(&x_layout, CUDA_R_8F_E4M3, k, rows, k);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        status = cublasLtMatrixLayoutInit(&y_layout, CUDA_R_32F, n, rows, ldy);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        pack<false>(x + start * k, activation_scale, xq, static_cast<int>(rows * k), stream);
        float* out = y + start * ldy;
        status = cublasLtMatmul(lt, &op, &one, wq, &w_layout, xq, &x_layout, &zero,
                                out, &y_layout, out, &y_layout, nullptr, workspace, ws_bytes, stream);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
    }
    return CUBLAS_STATUS_SUCCESS;
}

}  // namespace strata::prefill::q8_fp8
