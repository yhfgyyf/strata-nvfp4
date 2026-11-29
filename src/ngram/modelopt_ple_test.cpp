#include "modelopt_ple_header.hpp"
#include <iostream>

namespace {
using Json = nlohmann::json;
constexpr unsigned shards = 128, rows = 3, width = 160;
const std::string prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";

std::vector<uint8_t> make_file(const Json& header) {
    std::string text = header.dump();
    const uint64_t n = text.size();
    std::vector<uint8_t> bytes(8 + n + 2 + shards * rows * width);
    std::memcpy(bytes.data(), &n, 8);
    std::memcpy(bytes.data() + 8, text.data(), n);
    bytes[8 + n] = 0x80;
    bytes[8 + n + 1] = 0x3f;
    return bytes;
}

void directory(const std::vector<uint8_t>& bytes) {
    uint64_t base;
    std::vector<strata::TensorInfo> tensors;
    std::map<std::string, strata::MetaValue> meta;
    strata::ngram::modelopt_ple_directory(bytes.data(), bytes.size(), base, tensors, meta);
    const auto& mapping = meta.at("strata.ple.shard_map");
    if (tensors.at(0).offset != 2 || tensors[0].shape != std::vector<uint64_t>{width, rows * shards} ||
        meta.at("strata.ple.scale").num() != 1.0 || meta.at("strata.ple.rows_per_shard").u != rows)
        throw std::logic_error("unexpected table or scale");
    for (unsigned physical = 0; physical < shards; ++physical)
        if (mapping.items.at((physical * 19 + 7) % shards).u != physical) throw std::logic_error("wrong shard permutation");
}

bool rejects(const Json& header) {
    try { directory(make_file(header)); }
    catch (const std::logic_error&) { throw; }
    catch (const std::exception&) { return true; }
    return false;
}
}

int main() {
    Json header;
    const std::string scale = prefix + "weight_scale";
    header[scale] = {{"dtype", "BF16"}, {"shape", {1}}, {"data_offsets", {0, 2}}};
    for (unsigned i = 0; i < shards; ++i) {
        const auto logical = (i * 19 + 7) % shards;
        header[prefix + "shard_" + std::to_string(logical) + ".weight"] = {
            {"dtype", "F8_E4M3"}, {"shape", {rows, width}}, {"data_offsets", {2 + i * rows * width, 2 + (i + 1) * rows * width}}};
    }
    try {
        directory(make_file(header));
        const std::string a = prefix + "shard_0.weight", b = prefix + "shard_1.weight";
        auto damaged = header;
        damaged[a]["data_offsets"] = header[b]["data_offsets"];
        if (!rejects(damaged)) return 1;
        damaged = header; damaged.erase(b);
        if (!rejects(damaged)) return 1;
        damaged = header; damaged[scale]["data_offsets"] = {3, 5};
        if (!rejects(damaged)) return 1;
        damaged = header; damaged[a]["shape"] = {rows, width - 1};
        if (!rejects(damaged)) return 1;
        damaged = header; damaged[a]["data_offsets"] = {-1, 5};
        if (!rejects(damaged)) return 1;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
    std::cout << "ModelOpt PLE scale, reversed physical order and malformed directories passed\n";
}
