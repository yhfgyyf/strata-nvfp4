#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/f16_bits.hpp"
#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <utility>

namespace strata::ngram {

// The trained table is split by logical shard number. Safetensors may store
// them in a different order on disk. Only the JSON header and one scale are read.
inline void modelopt_ple_directory(const uint8_t* file, uint64_t size, uint64_t& data_start,
                                   std::vector<TensorInfo>& tensors, std::map<std::string, MetaValue>& meta) {
    using Json = nlohmann::json;
    if (size < 8) throw std::runtime_error("truncated safetensors header");
    uint64_t length = 0;
    std::memcpy(&length, file, sizeof(length));
    if (!length || length > 100000000 || length > size - 8) throw std::runtime_error("invalid safetensors header length");
    data_start = 8 + length;
    const Json header = Json::parse(file + 8, file + data_start);
    if (!header.is_object()) throw std::runtime_error("expected a safetensors directory");
    const std::string prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
    auto integer = [](const Json& n) -> uint64_t {
        if (!n.is_number_unsigned()) throw std::runtime_error("invalid unsigned safetensors dimension or offset");
        return n.get<uint64_t>();
    };
    auto span = [&](const Json& entry) {
        const auto& offsets = entry.at("data_offsets");
        if (!offsets.is_array() || offsets.size() != 2) throw std::runtime_error("invalid PLE data offsets");
        const uint64_t begin = integer(offsets[0]), end = integer(offsets[1]);
        if (begin > end || end > size - data_start) throw std::runtime_error("PLE data outside safetensors payload");
        return std::pair<uint64_t, uint64_t>(begin, end);
    };
    constexpr size_t shards = 128, width = 160;
    std::array<std::pair<uint64_t, size_t>, shards> order;
    uint64_t rows = 0;
    for (size_t i = 0; i < shards; ++i) {
        const auto& s = header.at(prefix + "shard_" + std::to_string(i) + ".weight");
        const auto& shape = s.at("shape");
        if (s.at("dtype") != "F8_E4M3" || !shape.is_array() || shape.size() != 2 || integer(shape[1]) != width)
            throw std::runtime_error("expected 160 E4M3 values per PLE row");
        const uint64_t count = integer(shape[0]);
        if (count == 0 || count > UINT32_MAX / shards || (i && rows != count))
            throw std::runtime_error("incompatible ModelOpt PLE shard size");
        const auto [start, end] = span(s);
        if (end - start != count * width) throw std::runtime_error("PLE row count differs from stored byte count");
        rows = count;
        order[i] = {start, i};
    }
    std::sort(order.begin(), order.end());
    auto& shard_map = meta["strata.ple.shard_map"];
    shard_map.type = MetaType::ARRAY;
    shard_map.elem = MetaType::U32;
    shard_map.count = shards;
    shard_map.items.resize(shards);
    for (size_t i = 0; i < shards; ++i) {
        if (order[i].first - order.front().first != i * rows * width)
            throw std::runtime_error("ModelOpt PLE shards are not contiguous");
        shard_map.items[order[i].second].u = i;
    }
    const auto& scalar = header.at(prefix + "weight_scale");
    const auto& shape = scalar.at("shape");
    if (!shape.is_array() || !(shape.empty() || (shape.size() == 1 && integer(shape[0]) == 1)))
        throw std::runtime_error("expected one ModelOpt PLE scale");
    const auto [start, end] = span(scalar);
    const uint64_t table_end = order.back().first + rows * width;
    if (end > order.front().first && start < table_end) throw std::runtime_error("PLE scale overlaps table");
    const auto& dtype = scalar.at("dtype");
    float scale;
    uint32_t type;
    if (dtype == "F32" && end - start == sizeof(float)) {
        std::memcpy(&scale, file + data_start + start, sizeof(scale));
        type = 0;
    } else if ((dtype == "BF16" || dtype == "F16") && end - start == 2) {
        uint16_t bits;
        std::memcpy(&bits, file + data_start + start, sizeof(bits));
        if (dtype == "F16") {
            scale = kernels::f32_from_f16(bits);
            type = 1;
        } else {
            const uint32_t extended = uint32_t(bits) << 16;
            std::memcpy(&scale, &extended, sizeof(scale));
            type = 30;
        }
    } else {
        throw std::runtime_error("unsupported ModelOpt PLE scale type or size");
    }
    if (!std::isfinite(scale) || scale <= 0) throw std::runtime_error("invalid ModelOpt PLE scale");
    tensors.push_back({"per_layer_token_embd.weight", {width, rows * shards}, 24, order.front().first});
    tensors.push_back({prefix + "weight_scale", {1}, type, start});
    auto& count = meta["strata.ple.rows_per_shard"];
    count.type = MetaType::U64; count.u = rows;
    auto& fmt = meta["strata.ple.format"];
    fmt.type = MetaType::STRING; fmt.s = "f8_e4m3";
    auto& factor = meta["strata.ple.scale"];
    factor.type = MetaType::F32; factor.f = scale;
}
}  // namespace strata::ngram
