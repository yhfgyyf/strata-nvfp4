// CPU regression for the ModelOpt-to-Strata layout used during expert loads.
#include "strata/artifact/modelopt_experts.hpp"

#include <array>
#include <cstdio>

namespace {
template<class Repack>
bool check(Repack&& repack) {
    constexpr size_t blocks = 257;
    std::array<uint8_t, blocks * 32> weights;
    std::array<uint8_t, blocks * 4> scales;
    std::array<uint8_t, blocks * 36> actual{};
    uint32_t state = 0x27ae41f3u;
    for (auto& byte : weights) {
        state = state * 1664525 + 1013904223;
        byte = static_cast<uint8_t>(state >> 24);
    }
    for (size_t i = 0; i < scales.size(); ++i) scales[i] = static_cast<uint8_t>(i % 127);
    repack(weights.data(), scales.data(), blocks, actual.data());
    for (size_t b = 0; b < blocks; ++b) {
        for (size_t group = 0; group < 4; ++group) {
            if (actual[b * 36 + group] != scales[b * 4 + group]) return false;
            for (size_t i = 0; i < 16; ++i) {
                const uint8_t raw_pair = weights[b * 32 + group * 8 + i / 2];
                const uint8_t rt_pair = actual[b * 36 + 4 + group * 8 + i % 8];
                if (((raw_pair >> (4 * (i % 2))) & 15) != ((rt_pair >> (4 * (i / 8))) & 15)) return false;
            }
        }
    }
    return true;
}
} // namespace

int main() {
    if (!check(strata::modelopt::repack_scalar)) return 1;
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    if (__builtin_cpu_supports("avx2") && !check(strata::modelopt::repack_avx2)) return 1;
#endif
    std::puts("ModelOpt NVFP4 expert layout matches all source codes and block scales");
}
