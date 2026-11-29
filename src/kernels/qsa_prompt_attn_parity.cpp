// src/kernels/qsa_prompt_attn_parity.cpp - perf-review D-1: the tensor-core prompt attention (qsa_prompt_attn.hpp)
// against the FP32 kernel it replaces (`qsa_decode_attn_batch`) and an FP64 host reference (GPU, synthetic, no model).
//
// Int8, FP16 and Q4_0 pools with random codes, scales and queries; selections shaped like the prompt path's (the 2,051
// widest, a recent window plus older cells that drift slowly from one query to the next, so neighbours share most
// of them as they do in a real prompt; short contexts take every cell). Checks:
//   1. against FP64, the new kernel's error is no larger than a small multiple of the old kernel's (both FP32 math);
//   2. the new and old outputs agree to a relative 1e-4 of the output scale;
// then times both over a prompt chunk (the old one in batches of 32, as prefill.cpp calls it).
// HIP builds (S6): the same checks for the RDNA4 matrix-core kernel (STRATA_HIP_WMMA), skipped (77) off gfx12.
// Usage: qsa_prompt_attn_parity [context=32768] [queries=2048] [reps=5]
// SM89 INT8 v3 bitwise comparison and alternating operator timing: --i8v3-banks [context] [queries] [reps].
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/kv_q4.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T) + 64), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
float h2f(uint16_t b) { __half h; *reinterpret_cast<uint16_t*>(&h) = b; return __half2float(h); }
uint16_t f2h(float f) { __half h = __float2half(f); return *reinterpret_cast<uint16_t*>(&h); }

#ifdef STRATA_QSA_I8V3_PROBE
// Only the operator fixture instantiates two-part arithmetic. The production binary accepts the two exact arms.
int resident_probe(int mode, int64_t ctx, int64_t nq, int reps, const k::QsaShapes& s, int64_t cap,
                   const std::vector<float>& q, const std::vector<int8_t>& kq, const std::vector<int8_t>& vq,
                   const std::vector<uint16_t>& ks, const std::vector<uint16_t>& vs, const std::vector<int32_t>& table,
                   const std::vector<int32_t>& ids, const std::vector<int32_t>& steps, const k::QsaAttnPools& pl,
                   const float* d_q, const int32_t* d_ids, const int32_t* d_steps) {
    const int64_t heads = s.n_head, kvheads = s.n_head_kv, hd = s.head_dim, page = s.page_size;
    const bool identity = mode != 2;
    const char* layout = identity ? "identity" : "shuffled";
    std::vector<int64_t> samples{0, 1, 2, 3, 4, 5, 6, 7, nq / 2, nq - 1};
    samples.erase(std::remove_if(samples.begin(), samples.end(), [&](auto i) { return i >= nq; }), samples.end());
    std::sort(samples.begin(), samples.end());
    samples.erase(std::unique(samples.begin(), samples.end()), samples.end());
    std::vector<double> refs(samples.size() * heads * hd);
    for (size_t si = 0; si < samples.size(); ++si) {
        const int64_t qi = samples[si], width = steps[qi * k::kStepCount + k::kStepWidth];
        for (int64_t h = 0; h < heads && width; ++h) {
            std::vector<int64_t> rows(width);
            std::vector<double> weights(width);
            const float* query = q.data() + (qi * heads + h) * hd;
            for (int c = 0; c < width; ++c) {
                const int cell = ids[qi * cap + c];
                if (cell < 0 || cell >= steps[qi * k::kStepCount + k::kStepNKv]) {
                    std::fprintf(stderr, "invalid oracle cell\n");
                    return 1;
                }
                rows[c] = (table[cell / page] * kvheads + h / (heads / kvheads)) * page + cell % page;
                double dot = 0;
                for (int d0 = 0; d0 < hd; d0 += 64) {
                    const double sc = h2f(ks[rows[c] * (hd / 64) + d0 / 64]);
                    for (int d = d0; d < d0 + 64; ++d) dot += query[d] * (kq[rows[c] * hd + d] * sc);
                }
                weights[c] = dot / std::sqrt((double) hd);
            }
            const double maximum = *std::max_element(weights.begin(), weights.end());
            double l = 0;
            for (double& w : weights) { w = std::exp(w - maximum); l += w; }
            double* ref = refs.data() + (si * heads + h) * hd;
            for (int c = 0; c < width; ++c) for (int d0 = 0; d0 < hd; d0 += 64) {
                const double a = weights[c] / l * h2f(vs[rows[c] * (hd / 64) + d0 / 64]);
                for (int d = d0; d < d0 + 64; ++d) ref[d] += vq[rows[c] * hd + d] * a;
            }
        }
    }
    float* out = nullptr;
    ck(cudaMalloc(&out, q.size() * sizeof(float)), "resident probe output");
    std::vector<float> golden(q.size()), value(q.size());
    cudaEvent_t begin, end;
    ck(cudaEventCreate(&begin), "timer");
    ck(cudaEventCreate(&end), "timer");
    k::qsa_prompt_attn_set_i8v3_banks(1);
    k::qsa_prompt_attn_set_imma(1);
    auto launch = [&](int arm) {
        k::qsa_prompt_attn_set_i8v3_identity(arm);
        if (!k::qsa_prompt_attn_batch(d_q, pl, d_ids, d_steps, cap, s, out, nq, nullptr, identity ? ctx : 0)) {
            std::fprintf(stderr, "resident dispatch refused pools\n");
            std::exit(2);
        }
        const int took = k::qsa_prompt_attn_probe_last();
        if (took != (identity ? arm : 0)) {
            std::fprintf(stderr, "wrong resident dispatch: requested %d, observed %d\n", arm, took);
            std::exit(2);
        }
    };
    const std::vector<int> arms = mode == 4 ? std::vector<int>{0, 17} : mode == 3 ? std::vector<int>{0, 16} : mode == 2 ?
                                  std::vector<int>{0, 3, 4, 16} : std::vector<int>{0, 3, 4};
    bool ok = true;
    for (int arm : arms) {
        ck(cudaMemset(out, 0xff, q.size() * sizeof(float)), "poison resident output");
        launch(arm);
        auto& data = arm ? value : golden;
        ck(cudaMemcpy(data.data(), out, q.size() * sizeof(float), cudaMemcpyDeviceToHost), "resident output");
        const bool approximate = identity && (arm == 16 || arm == 17);
        size_t bit_diff = 0, nonfinite = 0, outside = 0, ref_outside = 0;
        double max_delta = 0, max_ref = 0, sumsq = 0;
        for (size_t i = 0; i < data.size(); ++i) {
            const double delta = std::fabs((double) data[i] - golden[i]);
            max_delta = std::max(max_delta, delta);
            sumsq += delta * delta;
            bit_diff += std::memcmp(&data[i], &golden[i], sizeof(float)) != 0;
            nonfinite += !std::isfinite(data[i]) || !std::isfinite(golden[i]);
            outside += delta > 2e-4 * (1 + std::fabs((double) golden[i]));
        }
        for (size_t si = 0; si < samples.size(); ++si) for (int h = 0; h < heads; ++h) for (int d = 0; d < hd; ++d) {
            const double ref = refs[(si * heads + h) * hd + d];
            const double err = std::fabs(data[(samples[si] * heads + h) * hd + d] - ref);
            max_ref = std::max(max_ref, err);
            ref_outside += err > (approximate ? 2e-4 : 2e-5) * (1 + std::fabs(ref));
        }
        int regs = 0, shared = 0, active = 0, reserved = 0;
        ck(static_cast<cudaError_t>(k::qsa_prompt_attn_probe_resources(identity ? arm : 0, &regs, &shared, &active, &reserved)),
           "resident footprint");
        std::printf("I8V3_RESIDENT layout=%s ctx=%lld queries=%lld cap=%lld requested=%d actual=%d regs=%d "
                    "shared=%d reserved=%d active=%d floats=%zu bitdiff=%zu nonfinite=%zu out_of_tol=%zu "
                    "maxdelta=%.9g rms=%.9g refcoords=%zu refmax=%.9g ref_out_of_tol=%zu\n", layout,
                    (long long) ctx, (long long) nq, (long long) cap, arm, identity ? arm : 0, regs, shared, reserved, active,
                    data.size(), bit_diff, nonfinite, outside, max_delta, std::sqrt(sumsq / data.size()), refs.size(), max_ref,
                    ref_outside);
        ok = ok && nonfinite == 0 && ref_outside == 0 && (approximate ? outside == 0 : bit_diff == 0);
    }
    if (ok && identity) {
        std::vector<std::vector<float>> timings(arms.size());
        for (int round = 0; round < 4; ++round) for (size_t k = 0; k < arms.size(); ++k) {
            const size_t a = (k + round) % arms.size();
            const int arm = arms[a];
            ck(cudaEventRecord(begin), "time start");
            for (int n = 0; n < reps; ++n) launch(arm);
            ck(cudaEventRecord(end), "time end");
            ck(cudaEventSynchronize(end), "time sync");
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, begin, end), "time elapsed");
            timings[a].push_back(ms / reps);
            std::printf("RESIDENT_TIME round=%d arm=%d ms=%.6f\n", round, arm, ms / reps);
        }
        for (size_t a = 0; a < arms.size(); ++a) {
            auto& v = timings[a];
            std::sort(v.begin(), v.end());
            std::printf("RESIDENT_MEDIAN arm=%d min=%.6f median=%.6f max=%.6f\n", arms[a], v[0], (v[1] + v[2]) * 0.5, v[3]);
        }
    }
    ck(cudaEventDestroy(begin), "timer");
    ck(cudaEventDestroy(end), "timer");
    ck(cudaFree(out), "free output");
    return ok ? 0 : 1;
}
#endif

int run(int fmt, int64_t ctx, int64_t nq, int reps, bool compare_banks = false, int resident_mode = 0) {   // fmt 1 int8, 0 fp16, 2 q4_0
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (fmt == 2) {   // mode 4 (Q4_0 KV) runs on sm_80 and newer only: below that the dispatcher keeps the old kernel
        int dev = 0, major = 0;
        ck(cudaGetDevice(&dev), "device");
        ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "cc");
        if (major < 8) {
            std::printf("SKIP q4_0 ctx %lld: the tensor-core kernel takes Q4_0 KV on sm_80+ only (this device: sm_%d)\n",
                        (long long) ctx, major);
            return 0;
        }
    }
#endif
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t HD = s.head_dim, NKV = s.n_head_kv, NH = s.n_head, PS = s.page_size;
    const int64_t pages = (ctx + PS - 1) / PS, rows = pages * NKV * PS;
    std::mt19937 rng(1234 + fmt);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> code(-127, 127);
    std::uniform_real_distribution<float> sc(0.005f, 0.03f);
    // pools; page table a shuffled permutation (the readers must follow it)
    std::vector<int8_t> kq, vq;
    std::vector<uint16_t> ks, vs, kh, vh;
    std::vector<uint8_t> k4, v4;   // q4_0: 8 blocks of {fp16 d, 16 code bytes} per row (kv_q4.hpp)
    constexpr int64_t B4 = 18, ROW4 = 8 * B4;
    if (fmt == 2) {
        std::uniform_int_distribution<int> byte(0, 255);
        // the scales as a q4_0 pool holds them: signed (ggml's d = max / -8) and spread over two decades, so a chunk's
        // cells mix signs and magnitudes (a positive-only bound on them overflowed FP16 on real K/V)
        std::uniform_real_distribution<float> lg(std::log(0.01f), std::log(1.0f));
        auto sc4 = [&](std::mt19937& r) { return std::exp(lg(r)) * (byte(r) & 1 ? -1.0f : 1.0f); };
        k4.resize(rows * ROW4); v4.resize(rows * ROW4);
        for (auto* pool : {&k4, &v4})
            for (int64_t b = 0; b < rows * 8; ++b) {
                const uint16_t d = f2h(sc4(rng));
                std::memcpy(pool->data() + b * B4, &d, 2);
                for (int j = 0; j < 16; ++j) (*pool)[b * B4 + 2 + j] = (uint8_t) byte(rng);
            }
    } else if (fmt == 1) {
        kq.resize(rows * HD); vq.resize(rows * HD); ks.resize(rows * 4); vs.resize(rows * 4);
        for (auto& x : kq) x = (int8_t) code(rng);
        for (auto& x : vq) x = (int8_t) code(rng);
        for (auto& x : ks) x = f2h(sc(rng));
        for (auto& x : vs) x = f2h(sc(rng));
    } else {
        kh.resize(rows * HD); vh.resize(rows * HD);
        for (auto& x : kh) x = f2h(nd(rng) * 1.5f);
        for (auto& x : vh) x = f2h(nd(rng));
    }
    std::vector<int32_t> table(pages);
    for (int64_t i = 0; i < pages; ++i) table[i] = (int32_t) i;
    if (resident_mode == 0 || resident_mode == 2) {
        std::shuffle(table.begin(), table.end(), rng);
        if (resident_mode == 2 && pages > 1 && std::is_sorted(table.begin(), table.end())) std::swap(table[0],table[1]);
    }
    // queries at positions ctx - nq .. ctx - 1
    const int64_t cap = k::qsa_selection_width(ctx, s);
    std::vector<int32_t> ids((size_t) (nq * cap), 0), steps((size_t) (nq * k::kStepCount), 0);
    std::vector<float> q((size_t) (nq * NH * HD));
    for (auto& x : q) x = nd(rng) * 2.0f;
    std::vector<int32_t> old_cells;
    for (int64_t i = 0; i < nq; ++i) {
        const int64_t pos = ctx - nq + i, nkv = pos + 1;
        const int64_t w = k::qsa_selection_width(nkv, s);
        int32_t* sel = ids.data() + i * cap;
        steps[i * k::kStepCount + k::kStepPos] = (int32_t)pos;
        steps[i * k::kStepCount + k::kStepNKv] = (int32_t)nkv;
        steps[i * k::kStepCount + k::kStepNBid] = (int32_t)(nkv / PS);
        steps[i * k::kStepCount + k::kStepWidth] = (int32_t) w;
        if (w == nkv) {
            for (int64_t c = 0; c < w; ++c) sel[c] = (int32_t) c;
            continue;
        }
        const int64_t recent = 512, older = w - recent;
        if ((int64_t) old_cells.size() != older) {   // the older cells: a set that drifts ~3% per query
            std::vector<int32_t> all((size_t) (nkv - recent));
            for (int64_t c = 0; c < nkv - recent; ++c) all[c] = (int32_t) c;
            std::shuffle(all.begin(), all.end(), rng);
            old_cells.assign(all.begin(), all.begin() + older);
        } else {
            std::uniform_int_distribution<int64_t> pick(0, older - 1), any(0, nkv - recent - 1);
            for (int r = 0; r < older / 32; ++r) {
                const int32_t c = (int32_t) any(rng);
                if (std::find(old_cells.begin(), old_cells.end(), c) == old_cells.end()) old_cells[pick(rng)] = c;
            }
        }
        std::vector<int32_t> v(old_cells);
        for (int64_t c = nkv - recent; c < nkv; ++c) v.push_back((int32_t) c);
        std::sort(v.begin(), v.end());
        std::copy(v.begin(), v.end(), sel);
    }
    // QA_SAME=1 (S23 probe): every query reads the same first-w cells - the best case of any K/V sharing between queries
    // (all loads hit the caches); QA_SAME=2: query i reads a window of w cells at i / 4 * 64 (neighbours share ~90%)
    if (const char* sm = std::getenv("QA_SAME")) {
        const int mode = std::atoi(sm);
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t w = steps[i * k::kStepCount + k::kStepWidth], nkv = ctx - nq + i + 1;
            if (w == nkv) continue;
            if (mode == 3 || mode == 4) {   // 3: w random cells per query (no overlap beyond chance); 4: a 4-query group shares
                // one random set of w - 512 cells (the union of 4 queries = 1x), the last 512 cells recent
                std::mt19937 r3((unsigned) (mode == 3 ? i : i / 4) * 2654435761u + 7);
                std::vector<int32_t> all((size_t) (nkv - 512));
                for (int64_t c = 0; c < nkv - 512; ++c) all[c] = (int32_t) c;
                std::shuffle(all.begin(), all.end(), r3);
                std::vector<int32_t> v(all.begin(), all.begin() + (w - 512));
                for (int64_t c = nkv - 512; c < nkv; ++c) v.push_back((int32_t) c);
                std::sort(v.begin(), v.end());
                std::copy(v.begin(), v.end(), ids.data() + i * cap);
                continue;
            }
            const int64_t base = mode == 1 ? 0 : std::min<int64_t>(i / 4 * 64, nkv - w);
            for (int64_t c = 0; c < w; ++c) ids[i * cap + c] = (int32_t) (base + c);
        }
    }
    // QA_DUMP=<file> QA_LAYER=n (S23 probe): the engine's own selections (STRATA_QSA_DUMP records {layer, pos0, T, cap} +
    // T*cap cells): the last record of that layer, whose T must be nq and pos0 + T ctx
    if (const char* df = std::getenv("QA_DUMP")) {
        const int want = std::getenv("QA_LAYER") ? std::atoi(std::getenv("QA_LAYER")) : 3;
        std::FILE* f = std::fopen(df, "rb");
        if (!f) { std::fprintf(stderr, "QA_DUMP: cannot open\n"); std::exit(2); }
        int32_t h[4];
        long at = -1;
        while (std::fread(h, 4, 4, f) == 4) {
            const long data = std::ftell(f);
            if (h[0] == want && h[2] == nq && h[1] + h[2] == ctx && h[3] == cap) at = data;
            std::fseek(f, (long) h[2] * h[3] * 4, SEEK_CUR);
        }
        if (at < 0) { std::fprintf(stderr, "QA_DUMP: no record for layer %d, T %lld, ctx %lld\n", want, (long long) nq, (long long) ctx); std::exit(2); }
        std::fseek(f, at, SEEK_SET);
        if (std::fread(ids.data(), 4, ids.size(), f) != ids.size()) std::exit(2);
        std::fclose(f);
        for (int grp : {2, 4, 8, 16}) {   // the union of `grp` neighbouring queries' cells against grp x the width
            double su = 0, sw = 0;
            for (int64_t i0 = 0; i0 + grp <= nq; i0 += grp * 16) {
                std::vector<int32_t> u;
                for (int g2 = 0; g2 < grp; ++g2) {
                    const int64_t w = steps[(i0 + g2) * k::kStepCount + k::kStepWidth];
                    u.insert(u.end(), ids.begin() + (i0 + g2) * cap, ids.begin() + (i0 + g2) * cap + w);
                    sw += (double) w;
                }
                std::sort(u.begin(), u.end());
                su += (double) (std::unique(u.begin(), u.end()) - u.begin());
            }
            std::printf("QA_DUMP overlap: %d-query groups read %.2fx the cells of one query (%.1f%% of %d x)\n", grp,
                        su * grp / sw, 100.0 * su / sw, grp);
        }
    }
    // Small fixtures exercise empty, sub-tile, tile and tile-plus-one masks, uniform softmax and
    // sharp tied maxima. Long fixtures retain the serving geometry and ordinarily distributed operands.
    if (resident_mode && ctx <= 2111 && !std::getenv("QA_DUMP")) {
        const int widths[] = {0,1,2,31,32,33};
        for (int i=0; i<6 && i<nq; ++i) {
            const int n=std::min<int>(widths[i],steps[i*k::kStepCount+k::kStepNKv]);
            steps[i*k::kStepCount+k::kStepWidth]=n;
            for (int c=0;c<n;++c) ids[i*cap+c]=c;
        }
        if (nq>2 && ctx>1) for (int h=0;h<NKV;++h) {
            const int64_t row=(table[0]*NKV+h)*PS;
            std::copy_n(kq.data()+row*HD, HD, kq.data()+(row+1)*HD);
            std::copy_n(ks.data()+row*(HD/64), HD/64, ks.data()+(row+1)*(HD/64));
            for(int g=0;g<NH/NKV;++g) for(int d=0;d<HD;++d)
                q[(2*NH+h*(NH/NKV)+g)*HD+d]=32.0f*kq[row*HD+d]*h2f(ks[row*(HD/64)+d/64]);
        }
        if (nq>3) std::fill(q.begin()+3*NH*HD,q.begin()+4*NH*HD,0.f);
        if (nq>4) for (int d=0;d<NH*HD;++d) q[4*NH*HD+d]*=16.f;
    }
    k::QsaAttnPools pl;
    if (fmt == 2) { pl.k_q4 = up(k4); pl.v_q4 = up(v4); }
    else if (fmt == 1) { pl.k_q = up(kq); pl.v_q = up(vq); pl.k_scale = up(ks); pl.v_scale = up(vs); }
    else { pl.k_pool = up(kh); pl.v_pool = up(vh); }
    // a q4_0 value: block d / 32 of the row, element j = d % 32 in the low nibble of byte j (j < 16), else the high
    // nibble of byte j - 16, minus 8, times the block's scale
    auto q4v = [&](const std::vector<uint8_t>& pool, int64_t row, int64_t d) {
        const uint8_t* blk = pool.data() + row * ROW4 + (d / 32) * B4;
        uint16_t sc;
        std::memcpy(&sc, blk, 2);
        const int j = (int) (d % 32);
        const int code = j < 16 ? (blk[2 + j] & 0x0F) : (blk[2 + j - 16] >> 4);
        return (double) (code - 8) * h2f(sc);
    };
    pl.page_table = up(table);
    const int32_t* d_ids = up(ids);
    const int32_t* d_steps = up(steps);
    const float* d_q = up(q);
#ifdef STRATA_QSA_I8V3_PROBE
    if (resident_mode) {
        const int result=resident_probe(resident_mode,ctx,nq,reps,s,cap,q,kq,vq,ks,vs,table,ids,steps,pl,d_q,d_ids,d_steps);
        cudaFree((void*)pl.k_q);cudaFree((void*)pl.v_q);cudaFree((void*)pl.k_scale);cudaFree((void*)pl.v_scale);
        cudaFree((void*)pl.page_table);cudaFree((void*)d_q);cudaFree((void*)d_ids);cudaFree((void*)d_steps);
        return result;
    }
#endif
    float *d_old = nullptr, *d_new = nullptr, *scratch = nullptr;
    const int64_t batch = 32;
    ck(cudaMalloc(&d_old, nq * NH * HD * 4), "malloc");
    ck(cudaMalloc(&d_new, nq * NH * HD * 4), "malloc");
    ck(cudaMalloc(&scratch, batch * k::qsa_decode_attn_scratch_floats(cap, s) * 4), "malloc");
    auto old_run = [&]() {
        for (int64_t t0 = 0; t0 < nq; t0 += batch)
            k::qsa_decode_attn_batch(d_q + t0 * NH * HD, pl, d_ids + t0 * cap, d_steps + t0 * k::kStepCount, cap, s,
                                     scratch, d_old + t0 * NH * HD, std::min(batch, nq - t0), nullptr);
    };
    // int8 KV: v2 here, and the fork's INT8-MMA kernel (STRATA_PROMPT_ATTN_IMMA) checked and timed below beside it
    if (fmt == 1) k::qsa_prompt_attn_set_imma(0);
    auto new_run = [&]() {
        if (!k::qsa_prompt_attn_batch(d_q, pl, d_ids, d_steps, cap, s, d_new, nq, nullptr)) {
            std::fprintf(stderr, "qsa_prompt_attn_batch refused the pools\n");
            std::exit(2);
        }
    };
    float* d_im = nullptr;
    ck(cudaMalloc(&d_im, nq * NH * HD * 4), "malloc");
    auto imma_run = [&]() {
        k::qsa_prompt_attn_set_imma(1);
        const bool ok = k::qsa_prompt_attn_batch(d_q, pl, d_ids, d_steps, cap, s, d_im, nq, nullptr);
        k::qsa_prompt_attn_set_imma(0);
        if (!ok) { std::fprintf(stderr, "qsa_prompt_attn_batch refused the pools (imma)\n"); std::exit(2); }
    };
    old_run();
    new_run();
    if (compare_banks) k::qsa_prompt_attn_set_i8v3_banks(0);
    if (fmt == 1) imma_run();
    ck(cudaDeviceSynchronize(), "run");
    std::vector<float> o((size_t) (nq * NH * HD)), nw(o.size()), im(fmt == 1 ? o.size() : 0);
    if (fmt == 1) ck(cudaMemcpy(im.data(), d_im, im.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(o.data(), d_old, o.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(nw.data(), d_new, nw.size() * 4, cudaMemcpyDeviceToHost), "down");
    {   // a hash of the new kernel's output bits (bitwise A/B of two builds / switches)
        uint64_t hh = 1469598103934665603ull;
        for (float x : nw) { uint32_t u; std::memcpy(&u, &x, 4); hh = (hh ^ u) * 1099511628211ull; }
        std::printf("NEWHASH %016llx\n", (unsigned long long) hh);
    }
    // 1. FP64 reference on a sample of queries
    double err_old = 0, err_new = 0, err_im = 0, ref_scale = 0;
    for (int64_t i = 0; i < nq; i += std::max<int64_t>(1, nq / 16)) {
        const int64_t w = steps[i * k::kStepCount + k::kStepWidth];
        const int32_t* sel = ids.data() + i * cap;
        for (int64_t h = 0; h < NH; ++h) {
            const int64_t kvh = h / (NH / NKV);
            std::vector<double> sco((size_t) w);
            double mx = -1e300;
            for (int64_t c = 0; c < w; ++c) {
                const int64_t cell = sel[c], row = ((int64_t) table[cell / PS] * NKV + kvh) * PS + cell % PS;
                double a = 0;
                for (int64_t d = 0; d < HD; ++d) {
                    const double kv = fmt == 2 ? q4v(k4, row, d)
                                      : fmt == 1 ? (double) kq[row * HD + d] * h2f(ks[row * 4 + d / 64]) : h2f(kh[row * HD + d]);
                    a += (double) q[(i * NH + h) * HD + d] * kv;
                }
                sco[c] = a / 16.0;
                mx = std::max(mx, sco[c]);
            }
            double l = 0;
            for (auto& x : sco) { x = std::exp(x - mx); l += x; }
            for (int64_t d = 0; d < HD; ++d) {
                double a = 0;
                for (int64_t c = 0; c < w; ++c) {
                    const int64_t cell = sel[c], row = ((int64_t) table[cell / PS] * NKV + kvh) * PS + cell % PS;
                    const double vv = fmt == 2 ? q4v(v4, row, d)
                                      : fmt == 1 ? (double) vq[row * HD + d] * h2f(vs[row * 4 + d / 64]) : h2f(vh[row * HD + d]);
                    a += sco[c] * vv;
                }
                const double r = a / l;
                const size_t at = (size_t) ((i * NH + h) * HD + d);
                ref_scale = std::max(ref_scale, std::fabs(r));
                err_old = std::max(err_old, std::fabs(o[at] - r));
                err_new = std::max(err_new, std::fabs(nw[at] - r));
                if (fmt == 1) err_im = std::max(err_im, std::fabs(im[at] - r));
            }
        }
    }
    // 2. new vs old everywhere
    double diff = 0, scale = 0;
    for (size_t i = 0; i < o.size(); ++i) {
        diff = std::max(diff, (double) std::fabs(o[i] - nw[i]));
        scale = std::max(scale, (double) std::fabs(o[i]));
    }
    // 3. speed
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    float ms_old = 0, ms_new = 0;
    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r) old_run();
    cudaEventRecord(e1);
    ck(cudaEventSynchronize(e1), "time");
    cudaEventElapsedTime(&ms_old, e0, e1);
    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r) new_run();
    cudaEventRecord(e1);
    ck(cudaEventSynchronize(e1), "time");
    cudaEventElapsedTime(&ms_new, e0, e1);
    bool ok_im = true;
    if (fmt == 1) {   // the INT8-MMA kernel: the same bounds as v2's, against FP64 and against v2
        double d_iv = 0;
        for (size_t i = 0; i < o.size(); ++i) d_iv = std::max(d_iv, (double) std::fabs(im[i] - nw[i]));
        float ms_im = 0, ms_v2 = 0;
        for (int round = 0; round < 2; ++round) {   // alternating, v2 then imma, twice; the second round counts
            cudaEventRecord(e0);
            for (int r = 0; r < reps; ++r) new_run();
            cudaEventRecord(e1);
            ck(cudaEventSynchronize(e1), "time");
            cudaEventElapsedTime(&ms_v2, e0, e1);
            cudaEventRecord(e0);
            for (int r = 0; r < reps; ++r) imma_run();
            cudaEventRecord(e1);
            ck(cudaEventSynchronize(e1), "time");
            cudaEventElapsedTime(&ms_im, e0, e1);
        }
        ok_im = err_im <= std::max(4.0 * err_old, 1e-6 * ref_scale) && d_iv <= 1e-4 * scale;
        std::printf("%s int8 IMMA ctx %lld, %lld queries: vs FP64 %.3g (v2 %.3g, FP32 %.3g); IMMA vs v2 %.3g (%.2g of scale); "
                    "v2 %.3f -> IMMA %.3f ms per chunk (%.2fx)\n", ok_im ? "PASS" : "FAIL", (long long) ctx, (long long) nq,
                    err_im, err_new, err_old, d_iv, d_iv / scale, ms_v2 / reps, ms_im / reps, ms_v2 / ms_im);
    }
    if (compare_banks) {
        k::qsa_prompt_attn_set_i8v3_banks(1);
        ck(cudaMemset(d_im, 0xff, im.size() * sizeof(float)), "poison candidate output");
        imma_run();
        std::vector<float> output(im.size());
        ck(cudaMemcpy(output.data(), d_im, im.size() * sizeof(float), cudaMemcpyDeviceToHost), "bank output");
        size_t different = 0, nonfinite = 0;
        for (size_t i = 0; i < im.size(); ++i) {
            different += std::memcmp(&output[i], &im[i], sizeof(float)) != 0;
            nonfinite += !std::isfinite(im[i]) || !std::isfinite(output[i]);
        }
        std::vector<float> samples[2];
        for (int round = 0; round < 6; ++round) for (int order = 0; order < 2; ++order) {
            const int arm = (round + order) % 2;
            k::qsa_prompt_attn_set_i8v3_banks(arm);
            ck(cudaEventRecord(e0), "bank timer start");
            for (int r = 0; r < reps; ++r) imma_run();
            ck(cudaEventRecord(e1), "bank timer stop");
            ck(cudaEventSynchronize(e1), "bank timer sync");
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, e0, e1), "bank elapsed");
            samples[arm].push_back(ms / reps);
            std::printf("I8V3_BANKS_SAMPLE round=%d arm=%d ms=%.6f\n", round, arm, ms / reps);
        }
        float medians[2];
        for (int arm = 0; arm < 2; ++arm) {
            std::sort(samples[arm].begin(), samples[arm].end());
            medians[arm] = (samples[arm][2] + samples[arm][3]) / 2;
        }
        std::printf("I8V3_BANKS ctx=%lld queries=%lld cap=%lld outputs=%zu different=%zu nonfinite=%zu "
                    "original_ms=%.6f banks_ms=%.6f speedup=%.4f\n", (long long)ctx, (long long)nq,
                    (long long)cap, im.size(), different, nonfinite, medians[0], medians[1], medians[0]/medians[1]);
        ok_im = ok_im && different == 0 && nonfinite == 0;
        k::qsa_prompt_attn_set_i8v3_banks(-1);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    k::qsa_prompt_attn_set_imma(-1);
    cudaFree(d_im);
    const bool ok1 = err_new <= std::max(4.0 * err_old, 1e-6 * ref_scale) && ok_im;
    const bool ok2 = diff <= 1e-4 * scale;
    std::printf("%s %s ctx %lld, %lld queries: vs FP64 old %.3g new %.3g (output scale %.3g); new vs old %.3g (%.2g of "
                "scale); %.3f -> %.3f ms per chunk (%.2fx)\n",
                ok1 && ok2 ? "PASS" : "FAIL", fmt == 2 ? "q4_0" : fmt == 1 ? "int8" : "fp16", (long long) ctx, (long long) nq, err_old,
                err_new, ref_scale, diff, diff / scale, ms_old / reps, ms_new / reps, ms_old / ms_new);
    cudaFree((void*) d_ids); cudaFree((void*) d_steps); cudaFree((void*) d_q); cudaFree(d_old); cudaFree(d_new);
    cudaFree(scratch);
    cudaFree((void*) pl.k_q); cudaFree((void*) pl.v_q); cudaFree((void*) pl.k_scale); cudaFree((void*) pl.v_scale);
    cudaFree((void*) pl.k_pool); cudaFree((void*) pl.v_pool); cudaFree((void*) pl.page_table);
    cudaFree((void*) pl.k_q4); cudaFree((void*) pl.v_q4);
    return ok1 && ok2 ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
#ifdef STRATA_QSA_I8V3_PROBE
    if (argc == 6 && !std::strcmp(argv[1], "--i8v3-banks") &&
        (!std::strcmp(argv[2], "identity") || !std::strcmp(argv[2], "identity16") ||
         !std::strcmp(argv[2], "identity-p16") || !std::strcmp(argv[2], "shuffled"))) {
        const int64_t ctx=std::atoll(argv[3]),nq=std::atoll(argv[4]);const int reps=std::atoi(argv[5]);
        if(ctx<1 || ctx>262144 || nq<1 || nq>ctx || reps<1) return 2;
        int dev,major,minor;ck(cudaGetDevice(&dev),"device");ck(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,dev),"major");
        ck(cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,dev),"minor");
        if(major!=8 || minor!=9) return 77;
        const int mode = !std::strcmp(argv[2], "identity-p16") ? 4 : !std::strcmp(argv[2], "identity16") ? 3 :
                         argv[2][0] == 'i' ? 1 : 2;
        return run(1,ctx,nq,reps,false,mode);
    }
#endif
    if (argc > 1 && std::strcmp(argv[1], "--i8v3-banks") == 0) {
        const int64_t ctx = argc > 2 ? std::atoll(argv[2]) : 32768;
        const int64_t nq = argc > 3 ? std::atoll(argv[3]) : 2048;
        const int reps = argc > 4 ? std::atoi(argv[4]) : 3;
        if (ctx < 1 || ctx > 262144 || nq < 1 || nq > ctx || reps < 1 || argc > 5) return 2;
        int dev = 0, major = 0, minor = 0;
        ck(cudaGetDevice(&dev), "device");
        ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "major");
        ck(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev), "minor");
        std::printf("I8V3_BANKS device=%d sm=%d%d\n", dev, major, minor);
        if (major != 8 || minor != 9) return 77;
        if (std::getenv("STRATA_QSA_WARP") || std::getenv("STRATA_PROMPT_ATTN_V1") || std::getenv("STRATA_EMULATE_CC")) {
            std::fprintf(stderr, "run the SM89 comparison with native v3 dispatch\n");
            return 2;
        }
        return run(1, ctx, nq, reps, true);
    }
#if defined(__HIP_PLATFORM_AMD__)
    // S6: on AMD the kernel under test is the RDNA4 matrix-core one (opt-in in the engine); other cards skip
    {
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess) return 2;
        if (std::strncmp(prop.gcnArchName, "gfx12", 5) != 0 && std::strncmp(prop.gcnArchName, "gfx11", 5) != 0) {
            std::printf("SKIP: %s is not gfx11 / gfx12 (the matrix-core prompt attention)\n", prop.gcnArchName);
            return 77;
        }
#if defined(_WIN32)
        _putenv_s("STRATA_HIP_WMMA", "1");
#else
        setenv("STRATA_HIP_WMMA", "1", 1);
#endif
    }
#endif
    const int64_t ctx = argc > 1 ? std::atoll(argv[1]) : 32768;
    const int64_t nq = argc > 2 ? std::atoll(argv[2]) : 2048;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 5;
    int fails = 0;
    fails += run(1, ctx, nq, reps);
#if !defined(__HIP_PLATFORM_AMD__)
    fails += run(0, ctx, nq, reps);   // FP16 KV: the RDNA4 kernel takes int8 KV only
    fails += run(2, ctx, nq, reps);   // Q4_0 KV (mode 4)
    fails += run(2, 1500, std::min<int64_t>(nq, 1500), reps);
#endif
    fails += run(1, 1500, std::min<int64_t>(nq, 1500), reps);   // short context: the selection is every cell
    fails += run(1, 2100, std::min<int64_t>(nq, 256), reps);    // the identity-to-sparse edge
    std::printf("FAILURES: %d\n", fails);
    return fails;
}
