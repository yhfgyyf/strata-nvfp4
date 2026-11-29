#pragma once

// Byte-addressable compatibility tensors backed by the immutable source safetensors.
// The only stored data in raw-dense.index are source/layout descriptors and the universal
// BF16 exp lookup. Original rows and converted bytes live only for a bounded upload.
#include "strata/kernels/f16_bits.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sys/stat.h>
#endif

namespace strata {

inline constexpr const char* kDirectDenseIndex = "raw-dense.index";
inline constexpr const char* kDirectDenseMarker = "@strata-raw-dense-direct";

class DirectDense {
    struct Shard {
        std::string path;
        uint64_t bytes;
        int64_t mtime_ns;
        std::ifstream input;
    };
    struct Tensor {
        uint32_t type, dtype, file, scale_file;
        uint64_t offset, scale_offset, destination;
        uint32_t src_rows, cols, rows, first, axis, prefix, groups, copies, unit, op, scale_width;
        uint32_t src_width() const { return dtype == 1 ? 4 : dtype == 2 ? 1 : 2; }
        uint32_t block() const { return type == 8 ? 32 : 1; }
        uint32_t block_bytes() const { return type == 8 ? 34 : type == 0 ? 4 : 2; }
        uint64_t bytes() const { return uint64_t(rows) * cols / block() * block_bytes(); }
        // Destination V heads [copy, key-head, element] point into original [key-head, copy, element].
        uint32_t permute(uint32_t i) const {
            if (i < prefix) return i;
            const uint32_t head = (i - prefix) / unit;
            return prefix + ((head % groups) * copies + head / groups) * unit + (i - prefix) % unit;
        }
        uint32_t row(uint32_t r) const { return first + (axis == 1 ? permute(r) : r); }
    };
    template<class T> static T take(std::istream& s) {
        T v{};
        if (!s.read(reinterpret_cast<char*>(&v), sizeof(v))) throw std::runtime_error("truncated raw dense index");
        return v;
    }
    static std::string string(std::istream& s) {
        const auto n = take<uint32_t>(s);
        if (!n || n > 65536) throw std::runtime_error("invalid raw dense index string");
        std::string v(n, '\0');
        if (!s.read(&v[0], n) || v.find('\0') != std::string::npos) throw std::runtime_error("invalid raw dense name");
        return v;
    }
    static bool fits(uint64_t start, uint64_t elements, uint32_t width, uint64_t limit) {
        return start <= limit && elements <= (limit - start) / width;
    }
    static float bf16(uint16_t bits) {
        uint32_t u = uint32_t(bits) << 16;
        float f; std::memcpy(&f, &u, 4); return f;
    }
    static const std::array<float, 256>& fp8_table() {
        static const std::array<float, 256> table = [] {
            std::array<float, 256> a{};
            for (unsigned i = 0; i < 256; ++i) {
                unsigned m = i & 7, e = (i >> 3) & 15;
                float f = std::ldexp(float(e ? 8 + m : m), e ? int(e) - 10 : -9);
                if ((i & 127) == 127) f = std::numeric_limits<float>::quiet_NaN();
                a[i] = (i & 128) ? -f : f;
            }
            return a;
        }();
        return table;
    }
    void source(uint32_t id, uint64_t at, void* out, size_t n) {
        auto& s = shards_[id];
        if (!s.input.is_open()) {
            s.input.open(s.path, std::ios::binary);
            if (!s.input || std::filesystem::file_size(s.path) != s.bytes)
                throw std::runtime_error("raw dense shard changed: " + s.path);
#if defined(__linux__)
            struct stat st{};
            if (::stat(s.path.c_str(), &st) || st.st_mtim.tv_sec * int64_t(1000000000) + st.st_mtim.tv_nsec != s.mtime_ns)
                throw std::runtime_error("raw dense shard identity changed: " + s.path);
#endif
        }
        if (!s.input.seekg(at) || !s.input.read(static_cast<char*>(out), n))
            throw std::runtime_error("short raw dense read from " + s.path);
    }
    float scale(const Tensor& t, size_t index) const {
        const uint8_t* p = scales_.data() + index * t.scale_width;
        float x;
        if (t.scale_width == 4) std::memcpy(&x, p, 4);
        else { uint16_t b; std::memcpy(&b, p, 2); x = bf16(b); }
        if (!(x > 0) || !std::isfinite(x)) throw std::runtime_error("invalid raw dense FP8 scale");
        return x;
    }
    float value(const Tensor& t, const uint8_t* p, float mult) const {
        float x;
        if (t.dtype == 2) x = fp8_table()[*p] * mult;
        else if (t.dtype == 1) std::memcpy(&x, p, 4);
        else {
            uint16_t v; std::memcpy(&v, p, 2);
            if (t.op == 2 && (v & 0x7f80) == 0x7f80) throw std::runtime_error("nonfinite GDN A_log");
            x = t.dtype == 3 ? kernels::f32_from_f16(v) : t.op == 2 ? exp_[v] : bf16(v);
        }
        if (t.op == 1) x += 1.0f;
        if (!std::isfinite(x)) throw std::runtime_error("nonfinite raw dense value");
        return x;
    }
    static void q8(const float* x, uint8_t* out) {
        float max = 0.0f;
        for (int i = 0; i < 32; ++i) max = std::max(max, std::fabs(x[i]));
        const float d = max / 127.0f, inv = d == 0.0f ? 0.0f : 1.0f / d;
        const uint16_t h = kernels::f16_from_f32(d);
        std::memcpy(out, &h, 2);
        for (int i = 0; i < 32; ++i) out[i + 2] = static_cast<int8_t>(std::round(x[i] * inv));
    }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    // Four groups of eight values, one ggml Q8_0 block. Fractional parts are compared to 0.5
    // before adding the integer increment: adding 0.5 to the float first rounds some ties up.
    template<bool FP8> __attribute__((target("avx2")))
    static void q8_blocks(const uint8_t* src, size_t count, float mult, uint8_t* out) {
        const auto mask = _mm256_set1_epi32(0x7fffffff);
        const float* table = FP8 ? fp8_table().data() : nullptr;
        for (size_t at = 0; at < count; at += 32, out += 34) {
            __m256 x[4], max = _mm256_setzero_ps();
            __m256i invalid = _mm256_setzero_si256();
            for (int j = 0; j < 4; ++j) {
                if constexpr (FP8) {
                    auto raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + at + j * 8));
                    x[j] = _mm256_mul_ps(_mm256_i32gather_ps(table, _mm256_cvtepu8_epi32(raw), 4), _mm256_set1_ps(mult));
                } else {
                    auto raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (at + j * 8) * 2));
                    x[j] = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
                }
                auto abs = _mm256_and_si256(_mm256_castps_si256(x[j]), mask);
                invalid = _mm256_or_si256(invalid, _mm256_cmpgt_epi32(abs, _mm256_set1_epi32(0x7f7fffff)));
                max = _mm256_max_ps(max, _mm256_castsi256_ps(abs));
            }
            if (!_mm256_testz_si256(invalid, invalid)) throw std::runtime_error("nonfinite raw Q8 input");
            __m128 m = _mm_max_ps(_mm256_castps256_ps128(max), _mm256_extractf128_ps(max, 1));
            m = _mm_max_ps(m, _mm_movehl_ps(m, m));
            const float d = _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps(m, m, 0x55))) / 127.0f;
            const uint16_t h = kernels::f16_from_f32(d);
            std::memcpy(out, &h, 2);
            const __m256 inv = _mm256_set1_ps(d == 0 ? 0.f : 1.f / d);
            for (int j = 0; j < 4; ++j) {
                __m256 z = _mm256_mul_ps(x[j], inv);
                __m256 abs = _mm256_and_ps(z, _mm256_castsi256_ps(mask));
                __m256i whole = _mm256_cvttps_epi32(abs);
                __m256 frac = _mm256_sub_ps(abs, _mm256_cvtepi32_ps(whole));
                auto inc = _mm256_castps_si256(_mm256_cmp_ps(frac, _mm256_set1_ps(0.5f), _CMP_GE_OQ));
                auto q = _mm256_sign_epi32(_mm256_sub_epi32(whole, inc), _mm256_castps_si256(z));
                auto q16 = _mm_packs_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(out + 2 + 8 * j), _mm_packs_epi16(q16, q16));
            }
        }
    }
#endif
    void convert(const Tensor& t, const uint8_t* in, size_t count, float mult, uint8_t* out) const {
        const unsigned stride = t.src_width();
        if (t.type == 8) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            static const bool avx = __builtin_cpu_supports("avx2");
            if (avx && !t.op) {
                if (t.dtype == 0) return q8_blocks<false>(in, count, mult, out);
                if (t.dtype == 2) return q8_blocks<true>(in, count, mult, out);
            }
#endif
            float block[32];
            for (size_t i = 0; i < count; i += 32, out += 34) {
                for (size_t j = 0; j < 32; ++j) block[j] = value(t, in + (i + j) * stride, mult);
                q8(block, out);
            }
            return;
        }
        for (size_t i = 0; i < count; ++i) {
            float x = value(t, in + i * stride, mult);
            if (t.type == 0) std::memcpy(out + i * 4, &x, 4);
            else {
                uint16_t h;
                if (t.type == 1) h = kernels::f16_from_f32(x);
                else {
                    uint32_t bits; std::memcpy(&bits, &x, 4);
                    h = uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
                }
                std::memcpy(out + i * 2, &h, 2);
            }
        }
    }

public:
    explicit DirectDense(const std::filesystem::path& file) {
        std::ifstream in(file, std::ios::binary);
        char magic[8];
        if (!in.read(magic, 8) || std::memcmp(magic, "STRDSN01", 8)) throw std::runtime_error("invalid raw dense index");
        const auto files = take<uint32_t>(in);
        if (!files || files > 65536) throw std::runtime_error("invalid raw dense shard count");
        for (uint32_t i = 0; i < files; ++i) {
            auto path = string(in); auto bytes = take<uint64_t>(in); auto time = take<int64_t>(in);
            shards_.push_back({std::move(path), bytes, time, {}});
        }
        const auto count = take<uint32_t>(in);
        if (!count || count > (1u << 20)) throw std::runtime_error("invalid raw dense tensor count");
        bool needs_exp = false;
        for (uint32_t i = 0; i < count; ++i) {
            const auto name = string(in);
            Tensor t{};
            for (auto p : {&t.type, &t.dtype, &t.file, &t.scale_file}) *p = take<uint32_t>(in);
            for (auto p : {&t.offset, &t.scale_offset, &t.destination}) *p = take<uint64_t>(in);
            for (auto p : {&t.src_rows, &t.cols, &t.rows, &t.first, &t.axis, &t.prefix, &t.groups, &t.copies,
                           &t.unit, &t.op, &t.scale_width}) *p = take<uint32_t>(in);
            const uint64_t source_elems = uint64_t(t.src_rows) * t.cols;
            const bool region = (t.rows && t.cols && t.first <= t.src_rows && t.rows <= t.src_rows - t.first);
            const bool type = (t.type == 0 || t.type == 1 || t.type == 8 || t.type == 30) && t.dtype <= 3;
            if (!region || !type || t.file >= files || t.cols % t.block() || t.axis > 2 ||
                t.op > 2 || (t.op == 2 && t.dtype != 0) || !t.groups || !t.copies || !t.unit ||
                (t.axis && (uint64_t(t.groups) * t.copies > UINT32_MAX / t.unit ||
                 t.prefix + uint64_t(t.groups) * t.copies * t.unit != (t.axis == 1 ? t.rows : t.cols))) ||
                (t.axis == 2 && (t.prefix % t.block() || t.unit % t.block())) ||
                !fits(t.offset, source_elems, t.src_width(), shards_[t.file].bytes) ||
                !fits(0, uint64_t(t.rows) * t.cols / t.block(), t.block_bytes(), UINT64_MAX))
                throw std::runtime_error("invalid raw dense source geometry: " + name);
            const uint64_t cells = ((uint64_t(t.src_rows) + 127) / 128) * ((uint64_t(t.cols) + 127) / 128);
            if (t.dtype == 2 && (t.scale_file >= files || (t.scale_width != 2 && t.scale_width != 4) ||
                !fits(t.scale_offset, cells, t.scale_width, shards_[t.scale_file].bytes)))
                throw std::runtime_error("invalid raw dense scale span: " + name);
            if (t.destination != extent_ || t.bytes() > UINT64_MAX - extent_ - 31 || !tensors_.emplace(name, t).second)
                throw std::runtime_error("invalid raw dense directory: " + name);
            extent_ += (t.bytes() + 31) & ~uint64_t(31);
            needs_exp |= t.op == 2;
        }
        if (take<uint32_t>(in) != unsigned(needs_exp)) throw std::runtime_error("invalid raw dense exp lookup");
        if (needs_exp) {
            exp_.resize(65536);
            if (!in.read(reinterpret_cast<char*>(exp_.data()), 65536 * 4)) throw std::runtime_error("truncated exp lookup");
        }
        if (in.peek() != std::char_traits<char>::eof()) throw std::runtime_error("trailing raw dense index data");
    }
    uint64_t extent() const { return extent_; }
    size_t count() const { return tensors_.size(); }
    bool matches(const std::string& name, uint32_t type, uint64_t offset, uint64_t bytes) const {
        const auto it = tensors_.find(name);
        return it != tensors_.end() && it->second.type == type && it->second.destination == offset && it->second.bytes() == bytes;
    }
    void read(const std::string& name, uint64_t offset, size_t n, void* destination) {
        const auto& t = tensors_.at(name);
        const auto block = t.block(), bb = t.block_bytes(), sw = t.src_width();
        if (offset > t.bytes() || n > t.bytes() - offset || offset % bb || n % bb)
            throw std::runtime_error("unaligned raw dense range: " + name);
        if (!n) return;
        const uint64_t begin = offset / bb * block, end = begin + n / bb * block;
        auto* dst = static_cast<uint8_t*>(destination);
        if (t.dtype == 0 && t.type == 30 && !t.op && !t.axis) {
            source(t.file, t.offset + (uint64_t(t.first) * t.cols + begin) * 2, dst, n);
            for (size_t i = 0; i < n; i += 2) {
                uint16_t h; std::memcpy(&h, dst + i, 2);
                if ((h & 0x7f80) == 0x7f80) throw std::runtime_error("nonfinite raw BF16: " + name);
            }
            return;
        }
        const uint32_t r0 = uint32_t(begin / t.cols), last = uint32_t((end - 1) / t.cols);
        const uint64_t row_bytes = uint64_t(t.cols) * sw;
        raw_.resize((uint64_t(last) - r0 + 1) * row_bytes);
        for (uint32_t r = r0; ; ) {
            uint32_t next = r;
            const uint32_t physical = t.row(r);
            while (next < last && (!t.axis || t.axis == 2 || t.row(next + 1) == physical + (next + 1 - r))) ++next;
            source(t.file, t.offset + uint64_t(physical) * row_bytes, raw_.data() + uint64_t(r - r0) * row_bytes,
                   uint64_t(next - r + 1) * row_bytes);
            if (next == last) break;
            r = next + 1;
        }
        const uint64_t scale_cols = (uint64_t(t.cols) + 127) / 128;
        if (t.dtype == 2 && scaled_ != &t) {
            scales_.resize(((uint64_t(t.src_rows) + 127) / 128) * scale_cols * t.scale_width);
            source(t.scale_file, t.scale_offset, scales_.data(), scales_.size());
            scaled_ = &t;
        }
        for (uint64_t pos = begin; pos < end;) {
            const uint32_t r = uint32_t(pos / t.cols), c = uint32_t(pos % t.cols);
            const uint32_t physical = t.axis == 2 ? t.permute(c) : c;
            uint64_t run = std::min<uint64_t>(end - pos, t.cols - c);
            if (t.axis == 2) run = std::min<uint64_t>(run, c < t.prefix ? t.prefix - c : t.unit - (c - t.prefix) % t.unit);
            float mult = 1.0f;
            if (t.dtype == 2) {
                run = std::min<uint64_t>(run, 128 - physical % 128);
                mult = scale(t, uint64_t(t.row(r) / 128) * scale_cols + physical / 128);
            }
            convert(t, raw_.data() + (uint64_t(r - r0) * t.cols + physical) * sw, run, mult, dst);
            dst += run / block * bb;
            pos += run;
        }
    }
private:
    std::vector<Shard> shards_;
    std::map<std::string, Tensor> tensors_;
    std::vector<uint8_t> raw_, scales_;
    std::vector<float> exp_;
    const Tensor* scaled_ = nullptr;
    uint64_t extent_ = 0;
};

}  // namespace strata
