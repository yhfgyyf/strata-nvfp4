// Raw NVIDIA ModelOpt NVFP4 tensor spans. The file index records source
// addresses. The in-memory 36-byte tiles retain all E2M1 codes and scales.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define STRATA_MODELOPT_AVX2 1
#endif

namespace strata::modelopt {

struct Projection {
    const uint8_t* weight;
    const uint8_t* scales;
    const uint8_t* global_scale;
};

inline uint32_t header_checksum(const uint8_t* data, size_t len) {
    // Adler-32 over the safetensors JSON header, as in zlib.adler32 in the indexer.
    uint32_t a = 1, b = 0;
    while (len) {
        const size_t chunk = std::min<size_t>(len, 5552);
        for (size_t i = 0; i < chunk; ++i) { a += *data++; b += a; }
        a %= 65521;
        b %= 65521;
        len -= chunk;
    }
    return (b << 16) | a;
}

inline void repack_scalar(const uint8_t* weight, const uint8_t* scales, size_t blocks, uint8_t* dst) {
    for (size_t b = 0; b < blocks; ++b, weight += 32, scales += 4, dst += 36) {
        std::memcpy(dst, scales, 4);
        for (size_t group = 0; group < 4; ++group) {
            for (size_t pair = 0; pair < 4; ++pair) {
                const uint8_t a = weight[8 * group + pair];
                const uint8_t z = weight[8 * group + 4 + pair];
                dst[4 + 8 * group + 2 * pair]     = (a & 15) | (z << 4);
                dst[4 + 8 * group + 2 * pair + 1] = (a >> 4) | (z & 0xf0);
            }
        }
    }
}

#if defined(STRATA_MODELOPT_AVX2)
__attribute__((target("avx2")))
inline void repack_avx2(const uint8_t* weight, const uint8_t* scales, size_t blocks, uint8_t* dst) {
    const __m128i pairs = _mm_setr_epi8(0,4,1,5,2,6,3,7,8,12,9,13,10,14,11,15);
    const __m256i shuffle = _mm256_broadcastsi128_si256(pairs);
    const __m256i middle = _mm256_set1_epi16(0x00f0);
    for (size_t b = 0; b < blocks; ++b, weight += 32, scales += 4, dst += 36) {
        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(weight));
        const __m256i p = _mm256_shuffle_epi8(q, shuffle);
        // Interleave the nibbles of each 16-bit pair [3,2,1,0] -> [3,1,2,0].
        const __m256i swap = _mm256_and_si256(_mm256_xor_si256(p, _mm256_srli_epi16(p, 4)), middle);
        const __m256i packed = _mm256_xor_si256(p, _mm256_xor_si256(swap, _mm256_slli_epi16(swap, 4)));
        std::memcpy(dst, scales, 4);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 4), packed);
    }
}
#endif

class ExpertIndex {
public:
    // map_file adds an immutable mapping owned by the caller; both the size and
    // the current safetensors header must match before a single span is used.
    template<class MapFile>
    bool open(const std::string& path, int64_t layers, int64_t experts, int64_t hidden, int64_t ff,
              MapFile&& map_file, std::string& err) {
        std::ifstream in(path);
        std::string magic;
        int64_t l, e, h, f, nfiles;
        if (!std::getline(in, magic) || magic != "strata-modelopt-experts-v1" ||
            !(in >> l >> e >> h >> f >> nfiles) || l != layers || e != experts || h != hidden || f != ff ||
            l <= 0 || l > 48 || e <= 0 || e > 512 || h != 2560 || f != 640 || nfiles <= 0 || nfiles > 1024) {
            err = "incompatible ModelOpt expert index " + path;
            return false;
        }
        struct Shard { const uint8_t* base; uint64_t bytes, first; };
        std::vector<Shard> shards;
        for (int64_t i = 0; i < nfiles; ++i) {
            uint64_t bytes, header;
            uint32_t checksum;
            std::string filename;
            if (!(in >> bytes >> header >> checksum)) { err = "incomplete ModelOpt file table"; return false; }
            in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
            if (!std::getline(in, filename) || filename.empty()) { err = "missing ModelOpt shard path"; return false; }
            uint64_t mapped = 0;
            const uint8_t* base = map_file(filename, mapped, err);
            if (!base) return false;
            uint64_t actual_header = 0;
            if (mapped >= 8) std::memcpy(&actual_header, base, 8); // safetensors is little endian; SM89 host is x86
            if (mapped != bytes || mapped < 8 || header > 100000000 || header > mapped - 8 ||
                header != actual_header || header_checksum(base + 8, static_cast<size_t>(header)) != checksum) {
                err = "ModelOpt shard/header changed; regenerate the expert index for " + filename;
                return false;
            }
            shards.push_back({base, mapped, 8 + header});
        }
        const uint64_t elements = static_cast<uint64_t>(hidden * ff);
        auto span = [&](uint64_t bytes) -> const uint8_t* {
            uint64_t shard, offset;
            if (!(in >> shard >> offset) || shard >= shards.size()) return nullptr;
            const Shard& s = shards[shard];
            if (offset < s.first || offset > s.bytes || bytes > s.bytes - offset) return nullptr;
            return s.base + offset;
        };
        std::vector<Projection> projections(static_cast<size_t>(3 * layers * experts));
        for (Projection& p : projections) {
            p.weight = span(elements / 2);
            p.scales = span(elements / 16);
            p.global_scale = span(4);
            if (!p.weight || !p.scales || !p.global_scale) {
                err = "invalid or incomplete ModelOpt expert tensor span in " + path;
                return false;
            }
        }
        std::string extra;
        if (in >> extra) { err = "extra rows in ModelOpt expert index " + path; return false; }
        roles_ = std::move(projections);
        blocks_ = static_cast<size_t>(elements / 64);
        return true;
    }

    template<class Callback>
    void advise(size_t expert, Callback&& cb) const {
        for (size_t role = 0; role < 3; ++role) {
            const Projection& p = roles_[3 * expert + role];
            cb(p.weight, blocks_ * 32);
            cb(p.scales, blocks_ * 4);
        }
    }

    bool copy(size_t expert, uint8_t* dst) const { return assemble<false>(expert, dst); }
    bool copy_reference(size_t expert, uint8_t* dst) const { return assemble<true>(expert, dst); }

private:
    template<bool scalar>
    bool assemble(size_t expert, uint8_t* dst) const {
        if (!dst || expert >= roles_.size() / 3) return false;
        float tail[4] = {};
        for (size_t role = 0; role < 3; ++role) {
            const Projection& p = roles_[3 * expert + role];
            std::memcpy(&tail[role], p.global_scale, sizeof(float));
            if (!std::isfinite(tail[role]) || tail[role] <= 0 ||
                std::any_of(p.scales, p.scales + blocks_ * 4, [](uint8_t s) { return s >= 127; })) return false;
#if defined(STRATA_MODELOPT_AVX2)
            if (!scalar && __builtin_cpu_supports("avx2")) repack_avx2(p.weight, p.scales, blocks_, dst);
            else
#endif
                repack_scalar(p.weight, p.scales, blocks_, dst);
            dst += blocks_ * 36;
        }
        std::memcpy(dst, tail, sizeof(tail));
        return true;
    }

    size_t blocks_ = 0;
    std::vector<Projection> roles_;
};

}  // namespace strata::modelopt

#undef STRATA_MODELOPT_AVX2
