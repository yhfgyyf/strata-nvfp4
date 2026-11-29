#pragma once

#include "strata/core/layout.hpp"
#include "strata/kernels/ngram.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::core {

class WeightTable;
class NativeDense;
class NativeHead;
class NativeEmbed;

struct PleSafetensorsInfo {
    std::string file_path;
    uint64_t data_offset = 0;
    uint64_t n_rows = 0;
    uint32_t rows_per_shard = 0;
    float scale = 1.0f;
    std::vector<uint32_t> shard_map;
    strata::kernels::PleConsts consts{};
    bool has_consts = false;
};

struct SafetensorsTensor {
    int shard = -1;
    uint64_t file_offset = 0;
    uint64_t bytes = 0;
    std::string dtype;
    std::vector<int64_t> shape;
};

struct Nvfp4ProjSpan {
    int w_shard = -1, s_shard = -1, s2_shard = -1;
    uint64_t w_off = 0, w_bytes = 0;
    uint64_t s_off = 0, s_bytes = 0;
    uint64_t s2_off = 0;
};

class SafetensorsModel {
public:
    SafetensorsModel() = default;
    ~SafetensorsModel();
    SafetensorsModel(const SafetensorsModel&) = delete;
    SafetensorsModel& operator=(const SafetensorsModel&) = delete;

    static bool is_safetensors_dir(const std::string& dir);

    bool open(const std::string& dir, std::string& err);
    void close();

    const std::string& dir() const { return dir_; }
    const ModelGeometry& geometry() const { return geom_; }
    int64_t top_k() const { return top_k_; }
    int64_t vocab_size() const { return vocab_size_; }
    double rope_theta() const { return rope_theta_; }
    const PleSafetensorsInfo& ple_info() const { return ple_; }
    bool has_ple() const { return !ple_.file_path.empty(); }

    // Repack one NVFP4 routed expert (gate + up + down + 16B tail) bit-exact into dst_blob (2,764,816 B).
    bool read_nvfp4_expert(int64_t layer, int64_t expert, uint8_t* dst_blob, std::string& err) const;

    // Release OS page cache for expert shards (keeps host RAM clean during startup load).
    void release_expert_shard_pages() const;

    // Compute exact DeviceArena pool_bytes needed for non-native dense tensors.
    bool dense_pool_bytes(uint64_t& out, std::string& err) const;

    // Load NativeEmbed (BF16 host), WeightTable (GPU arena), NativeDense (Q8_0 on GPU), NativeHead (Q8_0 on GPU)
    // directly from raw safetensors shards with zero disk conversion.
    bool load_dense_all(WeightTable& wt, void* arena_base, uint64_t arena_bytes,
                        NativeDense& nd, NativeHead& nh, NativeEmbed& ne,
                        std::string& err) const;

    const SafetensorsTensor* find(const std::string& name) const;
    bool pread_tensor(const SafetensorsTensor& t, void* dst, std::string& err) const;

private:
    std::string dir_;
    ModelGeometry geom_{};
    int64_t top_k_ = 10;
    int64_t vocab_size_ = 248320;
    double rope_theta_ = 10000000.0;
    PleSafetensorsInfo ple_{};

    std::vector<std::string> shard_paths_;
    std::vector<int> shard_fds_;
    std::vector<uint64_t> shard_sizes_;
    std::unordered_map<std::string, SafetensorsTensor> tensors_;

    // Flat index: ((layer * n_expert + expert) * 3 + role), role 0=gate, 1=up, 2=down
    std::vector<Nvfp4ProjSpan> experts_;
};

}  // namespace strata::core
