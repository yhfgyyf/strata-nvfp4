// NVFP4 grouped W4A16 for CUDA SM80+: donor Marlin conversion/MMA with Strata's
// original expert blob and device plan. No checkpoint rewrite or FP4 activations.
// Included inside the iq_kernels.cu anonymous namespace after its legacy kernels.
#if !defined(__HIPCC__)
#include "nvfp4_marlin_primitives.cuh"

__device__ __forceinline__ half nvfp4_group_scale(uint8_t x) {
    if (x == 0 || x == 0x7f) return __float2half_rn(0.0f);
    const int exponent = (x >> 3) & 15;
    if (exponent == 0) return __float2half_rn((float) (x & 7) * (1.0f / 512.0f));
    return __ushort_as_half((uint16_t) (((x & 0x7f) << 7) + 0x2000));
}

// One lane obtains k=2*(lane%4), k+1 and k+8, k+9 for one weight row.
// The original blob stores low/high halves of each 16-value NVFP4 group.
template<bool FastValues = false>
__device__ __forceinline__ void nvfp4_mma_row(const block_nvfp4* row, int k16, int k2,
                                            uint32_t (&values)[2]) {
    const block_nvfp4& block = row[k16 / 64];
    const int sub = (k16 % 64) / 16;
    const uint16_t packed = *(const uint16_t*) (block.qs + sub * 8 + k2);
    half2 fragment[2];
    half scale_value;
    if constexpr (FastValues) {
        // All E2M1 magnitudes have zero low FP16 byte. Two PRMT instructions
        // select both high bytes directly; nibble bit 3 is the separate sign.
        const uint32_t input = packed;
        const uint32_t signs = __byte_perm(input, 0, 0x1404);
        const uint32_t lo = __byte_perm(0x3e3c3800, 0x46444240, (input & 0x0707) << 4)
                          | ((signs << 4) & 0x80008000);
        const uint32_t hi = __byte_perm(0x3e3c3800, 0x46444240, input & 0x7070)
                          | (signs & 0x80008000);
        fragment[0] = *reinterpret_cast<const half2*>(&lo);
        fragment[1] = *reinterpret_cast<const half2*>(&hi);
        const uint32_t x = block.d[sub], mag = x & 127;
        const uint32_t bits = mag < 8 ? __byte_perm(0x1e1c1800, 0x23222120, mag) << 8
                                      : (mag << 7) + 0x2000;
        scale_value = __ushort_as_half((uint16_t) (x == 0x7f ? 0 : bits));
    } else {
        const uint32_t q = ((uint32_t) (packed & 255) << 8) | ((uint32_t) (packed & 0xff00) << 16);
        nvfp4_marlin::dequant_pair(q, fragment);
        scale_value = nvfp4_group_scale(block.d[sub]);
    }
    const half2 scale = __half2half2(scale_value);
    fragment[0] = __hmul2(fragment[0], scale);
    fragment[1] = __hmul2(fragment[1], scale);
    values[0] = *reinterpret_cast<const uint32_t*>(&fragment[0]);
    values[1] = *reinterpret_cast<const uint32_t*>(&fragment[1]);
}

__device__ __forceinline__ void nvfp4_mma_activation(const float* row, int k,
                                                   uint32_t (&values)[2]) {
    const half2 low = row ? __floats2half2_rn(row[k], row[k + 1]) : __float2half2_rn(0.0f);
    const half2 high = row ? __floats2half2_rn(row[k + 8], row[k + 9]) : __float2half2_rn(0.0f);
    values[0] = *reinterpret_cast<const uint32_t*>(&low);
    values[1] = *reinterpret_cast<const uint32_t*>(&high);
}

__global__ void __launch_bounds__(128) nvfp4_fused_gu_swiglu_kernel(
    const unsigned long long* ptr, const int32_t* starts, const int32_t* groups,
    const int32_t* tokens, const float* x, NativeExpertLayout L, float* hidden) {
#if __CUDA_ARCH__ >= 800
    const int group = blockIdx.y;
    if (group >= *groups) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r0 = (blockIdx.x * 4 + warp) * 16 + (lane >> 2), r1 = r0 + 8;
    if (r1 >= L.n_ff) return;  // host dispatch only accepts n_ff divisible by 64
    const int k2 = (lane & 3) * 2;
    const uint8_t* blob = (const uint8_t*) ptr[group];
    const auto* gate0 = (const block_nvfp4*) (blob + r0 * L.gu_row);
    const auto* gate1 = (const block_nvfp4*) (blob + r1 * L.gu_row);
    const auto* up0 = (const block_nvfp4*) (blob + L.up_off + r0 * L.gu_row);
    const auto* up1 = (const block_nvfp4*) (blob + L.up_off + r1 * L.gu_row);
    const float* scales = (const float*) (blob + L.tail_off);
    for (int e0 = starts[group]; e0 < starts[group + 1]; e0 += 8) {
        const int e1 = min(e0 + 8, starts[group + 1]);
        const int read_entry = e0 + (lane >> 2);
        const float* activation = read_entry < e1 ? x + (size_t) tokens[read_entry] * L.n_embd : nullptr;
        float g[4] = {}, u[4] = {};
        for (int k = 0; k < L.n_embd; k += 16) {
            uint32_t ga0[2], ga1[2], ua0[2], ua1[2], b[2];
            nvfp4_mma_row(gate0, k, k2, ga0); nvfp4_mma_row(gate1, k, k2, ga1);
            nvfp4_mma_row(up0, k, k2, ua0); nvfp4_mma_row(up1, k, k2, ua1);
            const uint32_t ga[4] = {ga0[0], ga1[0], ga0[1], ga1[1]};
            const uint32_t ua[4] = {ua0[0], ua1[0], ua0[1], ua1[1]};
            nvfp4_mma_activation(activation, k + k2, b);
            nvfp4_marlin::mma(ga, b, g); nvfp4_marlin::mma(ua, b, u);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int entry = e0 + (lane & 3) * 2 + (i & 1);
            if (entry < e1) {
                const float gate = g[i] * scales[0], up = u[i] * scales[1];
                const float h = (gate / (1.0f + __expf(-gate))) * up;
                hidden[(size_t) entry * L.n_ff + (i < 2 ? r0 : r1)] = __half2float(__float2half_rn(h));
            }
        }
    }
#endif
}

// Each warp computes eight output features of both projections for up to eight entries of
// one expert. The first eight A rows hold gate weights, the next eight hold the matching up
// weights. They share the same B fragment and issue one MMA per k16.
template<int ChunkK = 512>
__global__ void __launch_bounds__(128) nvfp4_fused_gu_staged_mma_kernel(
    const unsigned long long* ptr, const int32_t* starts, const int32_t* groups,
    const int32_t* tokens, const float* x, NativeExpertLayout L, float* hidden) {
#if __CUDA_ARCH__ >= 800
    const int group = blockIdx.y;
    if (group >= *groups) return;
    const int begin = starts[group], end = starts[group + 1];
    if (begin >= end) return;
    static_assert(ChunkK == 256 || ChunkK == 512);
    constexpr int chunk_k = ChunkK, row_bytes = chunk_k / 64 * sizeof(block_nvfp4);
    constexpr int shared_stride = row_bytes + (ChunkK == 512 ? 16 : 0), stage_bytes = 16 * shared_stride;
    extern __shared__ __align__(16) uint8_t tiles[];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int base_row = (blockIdx.x * 4 + warp) * 8;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(ptr[group]);
    const uint8_t* gate = blob + base_row * L.gu_row;
    const float* scales = reinterpret_cast<const float*>(blob + L.tail_off);
    uint8_t* tile = tiles + warp * (2 * stage_bytes);
    auto preload = [&](int chunk) {
        uint8_t* dst = tile + (chunk % 2) * stage_bytes;
        // Each 288-byte panel of one row starts aligned in the original NVFP4 blob.
        for (int v = lane; v < 16 * (row_bytes / 16); v += 32) {
            const int r = v / (row_bytes / 16), col = (v % (row_bytes / 16)) * 16;
            const uint8_t* row = gate + (r % 8) * L.gu_row + (r >= 8 ? L.up_off : 0);
            uint8_t* to = dst + r * shared_stride + col;
            const uint8_t* from = row + chunk * row_bytes + col;
            if ((reinterpret_cast<uintptr_t>(gate) & 15) == 0) {
                const unsigned address = (unsigned) __cvta_generic_to_shared(to);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                             "r"(address), "l"(from) : "memory");
            } else {
                for (int j = 0; j < 16; ++j) to[j] = from[j];
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    const int feature = lane / 4, k2 = (lane % 4) * 2;
    for (int e0 = begin; e0 < end; e0 += 8) {
        const int read = e0 + feature;
        const float* activation = read < end ? x + (size_t) tokens[read] * L.n_embd : nullptr;
        float c[4] = {};
        __syncwarp();
        preload(0);
        for (int chunk = 0; chunk < 2560 / chunk_k; ++chunk) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncwarp();
            if (chunk + 1 < 2560 / chunk_k) preload(chunk + 1);
            const uint8_t* panel = tile + (chunk % 2) * stage_bytes;
            const auto* g = reinterpret_cast<const block_nvfp4*>(panel + feature * shared_stride);
            const auto* u = reinterpret_cast<const block_nvfp4*>(panel + (feature + 8) * shared_stride);
            for (int k = 0; k < chunk_k; k += 16) {
                uint32_t gw[2], uw[2], b[2];
                nvfp4_mma_row(g, k, k2, gw);
                nvfp4_mma_row(u, k, k2, uw);
                const uint32_t a[4] = {gw[0], uw[0], gw[1], uw[1]};
                nvfp4_mma_activation(activation, chunk * chunk_k + k + k2, b);
                nvfp4_marlin::mma(a, b, c);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int entry = e0 + (lane % 4) * 2 + i;
            if (entry < end) {
                const float gate_value = c[i] * scales[0], up_value = c[i + 2] * scales[1];
                const float h = (gate_value / (1.0f + __expf(-gate_value))) * up_value;
                hidden[(size_t) entry * L.n_ff + base_row + feature] = __half2float(__float2half_rn(h));
            }
        }
    }
#endif
}

template<bool StageWeights = false, bool FastValues = false>
__global__ void __launch_bounds__(128) nvfp4_fused_down_kernel(
    const unsigned long long* ptr, const int32_t* starts, const int32_t* groups,
    const int32_t* destinations, const float* hidden, NativeExpertLayout L, float* out) {
#if __CUDA_ARCH__ >= 800
    const int group = blockIdx.y;
    if (group >= *groups) return;
    if constexpr (StageWeights)
        if (starts[group] >= starts[group + 1]) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r0 = (blockIdx.x * 4 + warp) * 16 + (lane >> 2), r1 = r0 + 8;
    if (r1 >= L.n_embd) return;
    const int k2 = (lane & 3) * 2;
    const uint8_t* blob = (const uint8_t*) ptr[group];
    const auto* row0 = (const block_nvfp4*) (blob + L.down_off + r0 * L.d_row);
    const auto* row1 = (const block_nvfp4*) (blob + L.down_off + r1 * L.d_row);
    if constexpr (StageWeights) {
        // A 640-wide NVFP4 row occupies 360 bytes. Sixteen contiguous rows
        // begin on a 16-byte boundary even though odd-numbered rows do not.
        constexpr int tile_bytes = 16 * (640 / 64) * sizeof(block_nvfp4);
        extern __shared__ __align__(16) uint8_t tiles[];
        uint8_t* tile = tiles + warp * tile_bytes;
        const uint8_t* rows = blob + L.down_off + (blockIdx.x * 4 + warp) * 16 * L.d_row;
        if ((reinterpret_cast<uintptr_t>(rows) & 15) == 0) {
            for (int off = lane * 16; off < tile_bytes; off += 32 * 16) {
                const unsigned address = (unsigned) __cvta_generic_to_shared(tile + off);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(address), "l"(rows + off) : "memory");
            }
            asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
        } else {
            for (int off = lane; off < tile_bytes; off += 32) tile[off] = rows[off];
        }
        __syncwarp();
        row0 = (const block_nvfp4*) (tile + (lane >> 2) * L.d_row);
        row1 = (const block_nvfp4*) (tile + ((lane >> 2) + 8) * L.d_row);
    }
    const float scale = ((const float*) (blob + L.tail_off))[2];
    for (int e0 = starts[group]; e0 < starts[group + 1]; e0 += 8) {
        const int e1 = min(e0 + 8, starts[group + 1]);
        const int read_entry = e0 + (lane >> 2);
        const float* activation = read_entry < e1 ? hidden + (size_t) read_entry * L.n_ff : nullptr;
        float c[4] = {};
        for (int k = 0; k < L.n_ff; k += 16) {
            uint32_t a0[2], a1[2], b[2];
            nvfp4_mma_row<FastValues>(row0, k, k2, a0);
            nvfp4_mma_row<FastValues>(row1, k, k2, a1);
            const uint32_t a[4] = {a0[0], a1[0], a0[1], a1[1]};
            nvfp4_mma_activation(activation, k + k2, b);
            nvfp4_marlin::mma(a, b, c);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int entry = e0 + (lane & 3) * 2 + (i & 1);
            if (entry < e1)
                out[(size_t) destinations[entry] * L.n_embd + (i < 2 ? r0 : r1)] = c[i] * scale;
        }
    }
#endif
}

// Small MoE groups do not fill an 8-token MMA tile. Decode four FP4 weights per
// lane with the same Marlin half2 primitive and reuse them for two entries.
// Gate/up and FP16 hidden conversion are fused. The down projection still uses
// the donor's tensor-core primitive.
// The unused gate/up scratch fits at least cap_entries / 2 residual rows. Only
// convert referenced rows; a caller may allocate x for fewer rows than its graph capacity.
__global__ void __launch_bounds__(128) nvfp4_group_round_activations(
    const int32_t* starts, const int32_t* groups, const int32_t* tokens,
    const float* x, int n, float* rounded) {
    if (*groups <= 0) return;
    const int t = blockIdx.x, n_ent = starts[*groups];
    int used = 0;
    for (int e = threadIdx.x; e < n_ent; e += blockDim.x)
        if (tokens[e] == t) used = 1;
    if (!__syncthreads_or(used)) return;
    for (int i = threadIdx.x * 2; i < n; i += 2 * blockDim.x) {
        const size_t offset = (size_t) t * n + i;
        const float2 pair = __half22float2(__floats2half2_rn(x[offset], x[offset + 1]));
        rounded[offset] = pair.x;
        rounded[offset + 1] = pair.y;
    }
}

template<bool Async = false, bool Rounded = false, bool FastValues = false>
__global__ void __launch_bounds__(128) nvfp4_fused_gu_small_kernel(
    const unsigned long long* ptr, const int32_t* starts, const int32_t* groups,
    const int32_t* tokens, const float* x, NativeExpertLayout L, float* hidden,
    const float* rounded = nullptr, int rounded_rows = 0) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    extern __shared__ __align__(16) uint8_t stage[];
    const int row = blockIdx.x * 4 + warp;
    if (row >= L.n_ff) return;
    for (int group = blockIdx.y; group < *groups; group += gridDim.y) {
        const uint8_t* blob = (const uint8_t*) ptr[group];
        const auto* gate_row = (const block_nvfp4*) (blob + row * L.gu_row);
        const auto* up_row = (const block_nvfp4*) (blob + L.up_off + row * L.gu_row);
        const float* scales = (const float*) (blob + L.tail_off);
        auto preload = [&](int chunk, int buffer) {
            if constexpr (Async) {
#if __CUDA_ARCH__ >= 800
                if (lane < 18) { // 512 input elements = eight 36-byte NVFP4 blocks.
                    for (int which = 0; which < 2; ++which) {
                        void* dst = stage + ((buffer * 4 + warp) * 2 + which) * 288 + lane * 16;
                        const uint8_t* src = reinterpret_cast<const uint8_t*>(which ? up_row : gate_row) + chunk * 288 + lane * 16;
                        const unsigned address = (unsigned) __cvta_generic_to_shared(dst);
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(address), "l"(src) : "memory");
                    }
                }
                asm volatile("cp.async.commit_group;" ::: "memory");
#endif
            }
        };
        for (int e0 = starts[group]; e0 < starts[group + 1]; e0 += 2) {
            const int count = min(2, starts[group + 1] - e0);
            const float* a0 = x + (size_t) tokens[e0] * L.n_embd;
            const float* a1 = count > 1 ? x + (size_t) tokens[e0 + 1] * L.n_embd : a0;
            bool prepared = false;
            if constexpr (Rounded) {
                const int t0 = tokens[e0], t1 = count > 1 ? tokens[e0 + 1] : t0;
                // Indices outside the auxiliary scratch still read x and round in registers.
                prepared = unsigned(t0) < unsigned(rounded_rows) && unsigned(t1) < unsigned(rounded_rows);
                if (prepared) {
                    a0 = rounded + (size_t) t0 * L.n_embd;
                    a1 = rounded + (size_t) t1 * L.n_embd;
                }
            }
            float g[2] = {}, u[2] = {};
            if constexpr (Async) { __syncwarp(); preload(0, 0); }
            for (int tile = 0; tile < L.n_embd; tile += 128) {
                const int k = tile + (lane >> 2) * 16, k2 = (lane & 3) * 2;
                uint32_t gw[2], uw[2];
                if constexpr (Async) {
#if __CUDA_ARCH__ >= 800
                    const int chunk = tile / 512, buffer = chunk & 1;
                    if (tile % 512 == 0) {
                        asm volatile("cp.async.wait_group 0;" ::: "memory");
                        __syncwarp();
                        if (tile + 512 < L.n_embd) preload(chunk + 1, buffer ^ 1);
                    }
                    const auto* sg = reinterpret_cast<const block_nvfp4*>(stage + (buffer * 4 + warp) * 576);
                    const auto* su = reinterpret_cast<const block_nvfp4*>(stage + (buffer * 4 + warp) * 576 + 288);
                    nvfp4_mma_row<FastValues>(sg, k % 512, k2, gw);
                    nvfp4_mma_row<FastValues>(su, k % 512, k2, uw);
#endif
                } else {
                    nvfp4_mma_row<FastValues>(gate_row, k, k2, gw);
                    nvfp4_mma_row<FastValues>(up_row, k, k2, uw);
                }
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const float2 gate = __half22float2(*reinterpret_cast<const half2*>(&gw[half]));
                    const float2 up = __half22float2(*reinterpret_cast<const half2*>(&uw[half]));
                    const int offset = k + k2 + half * 8;
                    const float2 ax0 = prepared ? make_float2(a0[offset], a0[offset + 1])
                                                : __half22float2(__floats2half2_rn(a0[offset], a0[offset + 1]));
                    g[0] = fmaf(gate.x, ax0.x, g[0]); g[0] = fmaf(gate.y, ax0.y, g[0]);
                    u[0] = fmaf(up.x, ax0.x, u[0]); u[0] = fmaf(up.y, ax0.y, u[0]);
                    if (count > 1) {
                        const float2 ax1 = prepared ? make_float2(a1[offset], a1[offset + 1])
                                                    : __half22float2(__floats2half2_rn(a1[offset], a1[offset + 1]));
                        g[1] = fmaf(gate.x, ax1.x, g[1]); g[1] = fmaf(gate.y, ax1.y, g[1]);
                        u[1] = fmaf(up.x, ax1.x, u[1]); u[1] = fmaf(up.y, ax1.y, u[1]);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                if (i < count) {
                    const float gate = warp_sum(g[i]) * scales[0], up = warp_sum(u[i]) * scales[1];
                    if (lane == 0) {
                        const float h = (gate / (1.0f + __expf(-gate))) * up;
                        hidden[(size_t) (e0 + i) * L.n_ff + row] = __half2float(__float2half_rn(h));
                    }
                }
            }
        }
    }
}

// Two output features share one load of each activation pair. Each dot product
// keeps the small kernel's lane mapping, FMA order and warp-sum tree.
template<bool FastValues>
__global__ void __launch_bounds__(128) nvfp4_fused_gu_two_features_kernel(
    const unsigned long long* ptr, const int32_t* starts, const int32_t* groups,
    const int32_t* tokens, const float* x, NativeExpertLayout L, float* hidden,
    const float* rounded, int rounded_rows) {
#if __CUDA_ARCH__ >= 800
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = (blockIdx.x * 4 + warp) * 2;
    if (row + 1 >= L.n_ff) return;
    extern __shared__ __align__(16) uint8_t storage[];
    uint8_t* panel = storage + warp * 2 * 4 * 288;
    for (int g = blockIdx.y; g < *groups; g += gridDim.y) {
        const int begin = starts[g], end = starts[g + 1];
        if (begin >= end) continue;
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(ptr[g]);
        const uint8_t* gate = blob + row * L.gu_row;
        const float* scales = reinterpret_cast<const float*>(blob + L.tail_off);
        auto preload = [&](int chunk) {
            if (lane < 18) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
#pragma unroll
                    for (int up = 0; up < 2; ++up) {
                        uint8_t* dest = panel + ((chunk % 2) * 4 + r * 2 + up) * 288 + lane * 16;
                        const uint8_t* source = gate + r * L.gu_row + up * L.up_off + chunk * 288 + lane * 16;
                        if ((reinterpret_cast<uintptr_t>(gate) & 15) == 0) {
                            const unsigned address = (unsigned) __cvta_generic_to_shared(dest);
                            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                                         "r"(address), "l"(source) : "memory");
                        } else {
                            for (int j = 0; j < 16; ++j) dest[j] = source[j];
                        }
                    }
                }
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };
        for (int e0 = begin; e0 < end; e0 += 2) {
            const bool two = e0 + 1 < end;
            const int t0 = tokens[e0], t1 = two ? tokens[e0 + 1] : t0;
            const bool prepared = unsigned(t0) < unsigned(rounded_rows) && unsigned(t1) < unsigned(rounded_rows);
            const float* source = prepared ? rounded : x;
            const float* a0 = source + (size_t) t0 * L.n_embd;
            const float* a1 = source + (size_t) t1 * L.n_embd;
            float ga[2][2] = {}, ua[2][2] = {};
            __syncwarp();
            preload(0);
            for (int tile = 0; tile < 2560; tile += 128) {
                const int chunk = tile / 512, k = tile + (lane / 4) * 16, k2 = (lane % 4) * 2;
                if (tile % 512 == 0) {
                    asm volatile("cp.async.wait_group 0;" ::: "memory");
                    __syncwarp();
                    if (chunk < 4) preload(chunk + 1);
                }
                uint32_t gw[2][2], uw[2][2];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const uint8_t* w = panel + ((chunk % 2) * 4 + r * 2) * 288;
                    nvfp4_mma_row<FastValues>(reinterpret_cast<const block_nvfp4*>(w), k % 512, k2, gw[r]);
                    nvfp4_mma_row<FastValues>(reinterpret_cast<const block_nvfp4*>(w + 288), k % 512, k2, uw[r]);
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int off = k + k2 + h * 8;
                    auto pair = [&](const float* a) {
                        return prepared ? make_float2(a[off], a[off + 1])
                                        : __half22float2(__floats2half2_rn(a[off], a[off + 1]));
                    };
                    const float2 ax0 = pair(a0);
                    const float2 ax1 = two ? pair(a1) : ax0;
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const float2 wg = __half22float2(*reinterpret_cast<const half2*>(&gw[r][h]));
                        const float2 wu = __half22float2(*reinterpret_cast<const half2*>(&uw[r][h]));
                        ga[r][0] = fmaf(wg.x, ax0.x, ga[r][0]); ga[r][0] = fmaf(wg.y, ax0.y, ga[r][0]);
                        ua[r][0] = fmaf(wu.x, ax0.x, ua[r][0]); ua[r][0] = fmaf(wu.y, ax0.y, ua[r][0]);
                        if (two) {
                            ga[r][1] = fmaf(wg.x, ax1.x, ga[r][1]); ga[r][1] = fmaf(wg.y, ax1.y, ga[r][1]);
                            ua[r][1] = fmaf(wu.x, ax1.x, ua[r][1]); ua[r][1] = fmaf(wu.y, ax1.y, ua[r][1]);
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int e = 0; e < 2; ++e) if (!e || two) {
                    const float gate_value = warp_sum(ga[r][e]) * scales[0], up = warp_sum(ua[r][e]) * scales[1];
                    if (!lane) {
                        const float h = (gate_value / (1.0f + __expf(-gate_value))) * up;
                        hidden[(size_t) (e0 + e) * L.n_ff + row + r] = __half2float(__float2half_rn(h));
                    }
                }
            }
        }
    }
#endif
}
#endif  // CUDA; HIP keeps its existing implementation
