// The accepted GDN state at both positions of a two-token window. No model is required.
#include "strata/core/verify_commit.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace k = strata::kernels;
using strata::core::verify_inline_commit;

bool check_policy() {
    int n = 0;
    for (int rows = 1; rows <= k::kVerifyMaxT; ++rows)
        for (unsigned mode = 0; mode < 16; ++mode) {
            bool got = verify_inline_commit(rows, mode & 1, mode & 2, mode & 4, mode & 8);
            if (got != (rows == 1 && mode == 8)) return false;
            ++n;
        }
    std::printf("verify_commit_policy PASS (%d combinations)\n", n);
    return true;
}

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
        std::exit(2);
    }
}

template<class T>
struct Buffer {
    T* p = nullptr;
    size_t n;
    explicit Buffer(size_t count) : n(count) { check(cudaMalloc(&p, n * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    void set(const T* host, size_t count, cudaStream_t stream) {
        check(cudaMemcpyAsync(p, host, count * sizeof(T), cudaMemcpyHostToDevice, stream));
        check(cudaStreamSynchronize(stream));
    }
    std::vector<T> read(size_t count, size_t offset = 0) const {
        std::vector<T> out(count);
        check(cudaMemcpy(out.data(), p + offset, count * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
};

struct Checkpoint {
    std::vector<float> state, conv, output;
    std::vector<unsigned char> quant;
};

template<class T>
bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

constexpr int state_dim = 128, hk = 2, hv = 4;
constexpr int value_dim = hv * state_dim, channels = (2 * hk + hv) * state_dim;
constexpr int max_rows = k::kVerifyMaxT;
constexpr float eps = 1e-6f;

struct Window {
    Buffer<float> state{state_dim * value_dim}, conv{3 * channels};
    Buffer<float> qkv{channels * max_rows}, conv_w{4 * channels}, h{channels * max_rows};
    Buffer<float> gate{hv * max_rows}, beta{hv * max_rows}, z{value_dim * max_rows}, gamma{state_dim};
    Buffer<float> output{max_rows * value_dim}, dummy{max_rows * value_dim};
    Buffer<unsigned char> quant{k::native_q8_1_bytes(value_dim, max_rows)};
    Buffer<int32_t> kept{1};
    std::vector<float> initial_state, initial_conv;
    cudaStream_t stream = nullptr;

    Window() {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        std::mt19937 rng(17);
        std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
        auto fill = [&](Buffer<float>& b, float scale, float bias = 0.0f) {
            std::vector<float> host(b.n);
            for (float& v : host) v = bias + scale * unit(rng);
            b.set(host.data(), host.size(), stream);
            return host;
        };
        initial_state = fill(state, 0.3f);
        initial_conv = fill(conv, 0.7f);
        fill(qkv, 0.8f); fill(conv_w, 0.5f); fill(z, 0.7f); fill(gamma, 0.1f, 1.0f);
        fill(gate, 0.5f, -0.7f); fill(beta, 0.4f, 0.5f);
    }
    ~Window() { cudaStreamDestroy(stream); }
    void reset() {
        state.set(initial_state.data(), state.n, stream);
        conv.set(initial_conv.data(), conv.n, stream);
    }
    void record(int base, int rows, bool inline_commit, bool fused) {
        const int32_t one = 1;
        kept.set(&one, 1, stream);
        k::gdn_conv_l2_multi(conv.p, qkv.p + base * channels, conv_w.p, h.p, channels,
                             2 * hk, eps, rows, stream, 0, inline_commit);
        k::gdn_step_norm_multi(state.p, h.p, channels, gate.p + base * hv, beta.p + base * hv,
                               z.p + base * value_dim, gamma.p, eps, output.p, hk, hv, rows,
                               inline_commit ? kept.p : nullptr, stream, 0, fused ? quant.p : nullptr);
        if (!fused) k::native_quantize_q8_1(output.p, quant.p, value_dim, rows, stream);
    }
    void commit(int base, int32_t count) {
        kept.set(&count, 1, stream);
        k::gdn_conv_commit(conv.p, qkv.p + base * channels, channels, kept.p, stream);
        k::gdn_step_norm_multi(state.p, h.p, channels, gate.p + base * hv, beta.p + base * hv,
                               z.p + base * value_dim, gamma.p, eps, dummy.p, hk, hv, max_rows,
                               kept.p, stream, max_rows);
    }
    Checkpoint checkpoint(int row) const {
        check(cudaStreamSynchronize(stream));
        const size_t qbytes = k::native_q8_1_bytes(value_dim);
        return {state.read(state.n), conv.read(conv.n), output.read(value_dim, row * value_dim),
                quant.read(qbytes, row * qbytes)};
    }
};

bool check_gpu() {
    Window w;
    std::array<Checkpoint, 2> expected;
    for (int keep : {1, 2}) {
        w.reset();
        w.record(0, 2, false, false);
        w.commit(0, keep);
        expected[keep - 1] = w.checkpoint(keep - 1);
    }
    int matches = 0;
    for (bool fused : {false, true}) for (bool enabled : {false, true})
        for (bool pipeline : {false, true}) for (bool migrate : {false, true}) {
            w.reset();
            for (int token : {0, 1}) {
                const bool batch = migrate && token == 1;
                const bool in_place = verify_inline_commit(1, batch, pipeline, fused, enabled);
                w.record(token, 1, in_place, fused && !batch);
                if (!in_place) w.commit(token, 1);
                auto got = w.checkpoint(0);
                const auto& want = expected[token];
                const bool st = same(got.state, want.state), cv = same(got.conv, want.conv);
                const bool y = same(got.output, want.output), q = same(got.quant, want.quant);
                if (!st || !cv || !y || !q) {
                    std::fprintf(stderr, "GDN checkpoint %d qfuse=%d one_token=%d pipeline=%d migrate=%d "
                                         "state=%d conv=%d output=%d q8_1=%d\n",
                                 token + 1, fused, enabled, pipeline, migrate, st, cv, y, q);
                    return false;
                }
                ++matches;
            }
        }
    // The former fused scalar advanced neither history. Verify that both
    // differences are observable before trusting this synthetic checkpoint.
    w.reset(); w.record(0, 1, false, true);
    auto missing = w.checkpoint(0);
    if (same(missing.state, expected[0].state) || same(missing.conv, expected[0].conv)) return false;
    // The former unfused pipeline advanced a one-row window twice.
    w.reset(); w.record(0, 1, true, false); w.commit(0, 1);
    auto doubled = w.checkpoint(0);
    if (same(doubled.state, expected[0].state) || same(doubled.conv, expected[0].conv)) return false;
    std::printf("verify_commit_parity PASS (%d bitwise checkpoints; missing/double commits detected)\n", matches);
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    if (!check_policy()) return 1;
    if (argc == 2 && std::strcmp(argv[1], "--cpu") == 0) return 0;
    if (argc != 1) return 2;
    return check_gpu() ? 0 : 1;
}
