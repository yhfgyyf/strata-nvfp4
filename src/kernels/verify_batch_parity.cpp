// src/kernels/verify_batch_parity.cpp - the verify window's one-launch forms (the hyper-connection write, the PLE post-ops) against the per-token launches they
// replace, bitwise.
//
//     build/verify_batch_parity
//
// 1. native_gr_post_multi against n native_gr_post calls (the hyper-connection write before the PLE block).
// 2. native_ple_postops_batch_snap (STRATA_DF_PLE) against the per-token loop of the verify window: per token
//    native_ple_postops, ple_history_advance and a copy of the history (the commit's snapshot); the results, the final
//    history and every snapshot, for windows of 2..8 tokens.
// GPU, synthetic, no model.
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/native_gr_postops.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("CUDA: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

// The set-up copies and fills run on the legacy default stream, which does NOT order work on the non-blocking stream
// the kernels run on (and cudaMemset / a pageable cudaMemcpy may return before the device has finished them): each
// one is completed here, or a kernel could read its inputs - or have its outputs overwritten - while they land.
template <typename T>
T* dalloc(size_t n, int fill = 0) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, fill, n * sizeof(T) + 64), "memset");
    ck(cudaDeviceSynchronize(), "memset sync");
    return p;
}

template <typename T>
std::vector<T> read(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "read");
    return h;
}

template <typename T>
T* upload(const std::vector<T>& h) {
    T* d = dalloc<T>(h.size());
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    ck(cudaDeviceSynchronize(), "upload sync");
    return d;
}

void report(const char* what, bool ok) {
    std::printf("%-64s %s\n", what, ok ? "bitwise equal" : "DIFFERENT");
    if (!ok) ++g_fail;
}

// ---- 1. the hyper-connection write
void gr_post(cudaStream_t s) {
    const int N = 2560, HC = 4;
    std::mt19937 rng(12);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int n : {2, 4, 8}) {
        std::vector<float> r((size_t) n * HC * N), bo((size_t) n * N), inj((size_t) n * HC);
        for (auto& x : r) x = nd(rng);
        for (auto& x : bo) x = nd(rng);
        for (auto& x : inj) x = 3.f * nd(rng);
        float* r0 = upload(r);
        float* r1 = upload(r);
        float* d_bo = upload(bo);
        float* d_inj = upload(inj);
        for (int t = 0; t < n; ++t)
            k::native_gr_post(r0 + (size_t) t * HC * N, d_bo + (size_t) t * N, d_inj + (size_t) t * HC,
                              r0 + (size_t) t * HC * N, N, HC, s);
        k::native_gr_post_multi(r1, d_bo, d_inj, r1, N, HC, n, (long long) HC * N, N, HC, s);
        ck(cudaStreamSynchronize(s), "gr post");
        char what[128];
        std::snprintf(what, sizeof what, "native_gr_post_multi, %d tokens (in place)", n);
        report(what, read(r0, r.size()) == read(r1, r.size()));
        cudaFree(r0); cudaFree(r1); cudaFree(d_bo); cudaFree(d_inj);
    }
}

// ---- 2. the PLE post-ops of a window, with the commit's history snapshots
void ple(cudaStream_t s) {
    constexpr int N = k::NG_N_EMBD, D = k::NG_HC_DIM, HS = k::NG_HIST * k::NG_HC_DIM;
    std::mt19937 rng(13);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> nk(D), nq(D), nc(D);
    for (auto* v : {&nk, &nq, &nc})
        for (auto& x : *v) x = 1.f + 0.1f * nd(rng);
    std::vector<uint16_t> conv((size_t) 4 * D);
    for (auto& x : conv) x = k::f16_from_f32(0.3f * nd(rng));
    k::PleWeights w;
    w.norm_key = upload(nk);
    w.norm_query = upload(nq);
    w.norm_conv = upload(nc);
    w.conv1d_f16 = upload(conv);
    std::vector<float> hist0((size_t) HS);
    for (auto& x : hist0) x = nd(rng);
    for (int n : {2, 3, 4, 8}) {
        std::vector<float> key((size_t) n * D), hid((size_t) n * D), val((size_t) n * N);
        for (auto& x : key) x = 4.f * nd(rng);
        for (auto& x : hid) x = nd(rng);
        for (auto& x : val) x = nd(rng);
        // per token, as the verify window's loop: native_ple_postops (ple_block_projected's buffers), the history
        // advance and the snapshot copy
        float* key0 = upload(key);
        float* hid0 = upload(hid);
        float* val0 = upload(val);
        float* hist_a = upload(hist0);
        float* snap_a = dalloc<float>((size_t) n * HS);
        float *q = dalloc<float>(D), *nrm = dalloc<float>(D), *g = dalloc<float>(4), *gd = dalloc<float>(D);
        float* cv = dalloc<float>(D);
        for (int t = 0; t < n; ++t) {
            k::NativePlePostopsBuffers b{q, nrm, g, gd, nrm, cv, hid0 + (size_t) t * D};
            k::native_ple_postops(key0 + (size_t) t * D, hid0 + (size_t) t * D, val0 + (size_t) t * N, hist_a, w, b, s);
            k::ple_history_advance(hist_a, nrm, s);
            ck(cudaMemcpyAsync(snap_a + (size_t) t * HS, hist_a, (size_t) HS * 4, cudaMemcpyDeviceToDevice, s), "snap");
        }
        // the window's one pass
        float* key1 = upload(key);
        float* hid1 = upload(hid);
        float* val1 = upload(val);
        float* hist_b = upload(hist0);
        float* snap_b = dalloc<float>((size_t) n * HS);
        float *qn = dalloc<float>((size_t) n * D), *gated = dalloc<float>((size_t) n * D), *gate = dalloc<float>((size_t) n * 4);
        k::native_ple_postops_batch_snap(key1, hid1, val1, hist_b, w, qn, gated, gate, n, snap_b, s);
        ck(cudaStreamSynchronize(s), "ple");
        char what[128];
        std::snprintf(what, sizeof what, "native_ple_postops_batch_snap, %d tokens: results", n);
        report(what, read(hid0, hid.size()) == read(hid1, hid.size()));
        std::snprintf(what, sizeof what, "native_ple_postops_batch_snap, %d tokens: history", n);
        report(what, read(hist_a, (size_t) HS) == read(hist_b, (size_t) HS));
        std::snprintf(what, sizeof what, "native_ple_postops_batch_snap, %d tokens: snapshots", n);
        report(what, read(snap_a, (size_t) n * HS) == read(snap_b, (size_t) n * HS));
        for (float* p : {key0, hid0, val0, hist_a, snap_a, q, nrm, g, gd, cv, key1, hid1, val1, hist_b, snap_b, qn, gated,
                         gate})
            cudaFree(p);
    }
}

// Replay the slot verifier's grouped score, selection and attention calls at different positions.
// Each slot has its own index, K/V and page permutation. The first plan exercises the full eight-row
// window; the uneven one moves the second slot's starting offset and leaves four rows untouched.
void slot_qsa(cudaStream_t stream) {
    const auto s = k::qsa_real_shapes();
    constexpr int rows = 8;
    constexpr int cells = 42048;
    const int pages = cells / s.page_size;
    const int blocks = 262144 / s.idx_block + 2;  // capacity of the production score array
    const int pooled_rows = cells / s.idx_block + 1;
    const int qwidth = s.n_head * s.head_dim;
    const int iwidth = s.idx_n_head * s.idx_dim;
    const int cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const size_t stride = k::qsa_decode_attn_scratch_floats(cap, s);
    std::mt19937 rng(451);
    auto floats = [&](size_t count) {
        std::vector<float> host(count);
        std::uniform_real_distribution<float> real(-1.f, 1.f);
        for (float& v : host) v = real(rng);
        return upload(host);
    };
    const size_t kv_bytes = (size_t)cells * s.n_head_kv * s.head_dim;
    std::vector<int8_t> codes(4 * kv_bytes);
    for (auto& c : codes) c = (int8_t) ((int)(rng() % 255) - 127);
    int8_t* kv = upload(codes);
    std::vector<uint16_t> scales(4 * kv_bytes / 64);
    for (auto& sc : scales) sc = k::f16_from_f32((1.f + (rng() % 8)) / 128.f);
    uint16_t* scale = upload(scales);
    std::vector<int32_t> page_ids(2 * pages);
    for (int b = 0; b < 2; ++b) {
        auto begin = page_ids.begin() + b * pages;
        for (int i = 0; i < pages; ++i) begin[i] = i;
        std::shuffle(begin, begin + pages, rng);
    }
    int32_t* table = upload(page_ids);
    float* pooled = floats(2ull * pooled_rows * s.idx_dim);
    float* dead = floats(2 * s.idx_dim);
    float* q = floats(rows * qwidth);
    float* qi = floats(rows * iwidth);
    float* scratch = dalloc<float>(rows * stride);
    int32_t* step = dalloc<int32_t>(rows * k::kStepCount);
    const size_t nscores = (size_t)rows * blocks, nids = (size_t)rows * cap, nout = rows * qwidth;
    float* scores = dalloc<float>(2 * nscores);
    int32_t* ids = dalloc<int32_t>(2 * nids);
    float* out = dalloc<float>(2 * nout);
    for (const auto width : {std::array<int, 2>{4,4}, std::array<int, 2>{1,3}}) {
        cudaGraphExec_t exe[2]{};
        for (int grouped = 0; grouped < 2; ++grouped) {
            ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "QSA capture");
            int offset = 0;
            for (int b = 0; b < 2; ++b) {
                k::QsaAttnPools p;
                p.k_q = kv + 2*b*kv_bytes; p.v_q = p.k_q + kv_bytes;
                p.k_scale = scale + 2*b*(kv_bytes/64); p.v_scale = p.k_scale + kv_bytes/64;
                p.page_table = table + b*pages;
                const int n = grouped ? width[b] : 1;
                for (int end = offset + width[b]; offset < end; offset += n) {
                    const auto* st = step + offset * k::kStepCount;
                    float* sc = scores + grouped*nscores + (size_t)offset*blocks;
                    int32_t* ix = ids + grouped*nids + (size_t)offset*cap;
                    k::qsa_block_scores(pooled + (size_t)b*pooled_rows*s.idx_dim, dead + b*s.idx_dim,
                                        qi + offset*iwidth, st, n, blocks, s, sc, stream);
                    k::qsa_block_topk(sc, st, n, blocks, cap, s, ix, stream);
                    k::qsa_decode_attn_batch(q + offset*qwidth, p, ix, st, cap, s, scratch + offset*stride,
                                             out + grouped*nout + offset*qwidth, n, stream);
                }
            }
            cudaGraph_t graph = nullptr;
            ck(cudaStreamEndCapture(stream, &graph), "QSA end capture");
            ck(cudaGraphInstantiate(&exe[grouped], graph, 0), "QSA instantiate");
            ck(cudaGraphDestroy(graph), "QSA destroy graph");
        }
        for (const auto pos : {std::array<int, 2>{1,2050}, std::array<int, 2>{16878,28541},
                               std::array<int, 2>{41838,129}}) {
            std::vector<int32_t> hstep(rows * k::kStepCount);
            int offset = 0;
            for (int b = 0; b < 2; ++b)
                for (int j = 0; j < width[b]; ++j, ++offset)
                    k::qsa_step_fill(hstep.data() + offset*k::kStepCount, pos[b] + j, s);
            ck(cudaMemcpyAsync(step, hstep.data(), hstep.size()*4, cudaMemcpyHostToDevice, stream), "QSA steps");
            ck(cudaMemsetAsync(scores, 0x5a, 2*nscores*4, stream), "QSA scores fill");
            ck(cudaMemsetAsync(ids, 0x5a, 2*nids*4, stream), "QSA ids fill");
            ck(cudaMemsetAsync(out, 0x5a, 2*nout*4, stream), "QSA output fill");
            for (auto graph : exe) ck(cudaGraphLaunch(graph, stream), "QSA replay");
            ck(cudaStreamSynchronize(stream), "QSA replay sync");
            const auto selections = read(ids, 2*nids);
            bool causal = true;
            for (int t = 0; t < offset; ++t) {
                const int* st = hstep.data() + t*k::kStepCount;
                for (int i = 0; i < st[k::kStepWidth]; ++i) {
                    const int id = selections[nids + (size_t)t*cap + i];
                    if (id < 0 || id >= st[k::kStepNKv]) causal = false;
                }
            }
            const auto sc = read(scores, 2*nscores);
            const auto attn = read(out, 2*nout);
            char label[100];
            std::snprintf(label, sizeof(label), "slot QSA widths %d+%d, positions %d/%d (scores, ids, attention)",
                          width[0], width[1], pos[0], pos[1]);
            report(label, causal && !std::memcmp(sc.data(), sc.data()+nscores, nscores*4) &&
                          !std::memcmp(selections.data(), selections.data()+nids, nids*4) &&
                          !std::memcmp(attn.data(), attn.data()+nout, nout*4));
        }
        for (auto graph : exe) ck(cudaGraphExecDestroy(graph), "QSA destroy executable");
    }
    cudaFree(kv); cudaFree(scale); cudaFree(table); cudaFree(pooled); cudaFree(dead);
    cudaFree(q); cudaFree(qi); cudaFree(scratch); cudaFree(step); cudaFree(scores); cudaFree(ids); cudaFree(out);
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    ck(cudaGetDeviceProperties(&prop, dev), "props");
    std::printf("verify_batch_parity: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    cudaStream_t s = nullptr;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    gr_post(s);
    ple(s);
    slot_qsa(s);
    std::printf("verify_batch_parity: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
