// CPU-only original-source verification. The engine itself has no OpenSSL dependency.
#include "strata/artifact/gguf_reader.hpp"
#include <openssl/evp.h>
#include <cstdio>
#include <memory>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    try {
        strata::GgufFile file(argv[1]);
        const auto* source = file.get("strata.raw.source_index_sha256");
        if (!file.direct_dense() || !source) throw std::runtime_error("expected a direct model.stidx");
        std::printf("SOURCE %s\n", source->s.c_str());
        std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
        for (const auto& t : file.tensors()) {
            const uint64_t n = strata::tensor_payload_bytes(t);
            if (!ctx || !EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) ||
                !file.visit_tensor(t, n, [&](const uint8_t* p, uint64_t, size_t len) { return EVP_DigestUpdate(ctx.get(), p, len) == 1; }))
                throw std::runtime_error("failed to hash " + t.name);
            unsigned char digest[EVP_MAX_MD_SIZE]; unsigned int size = 0;
            if (!EVP_DigestFinal_ex(ctx.get(), digest, &size) || size != 32) throw std::runtime_error("failed to finish hash");
            std::printf("%s %s %llu %llu ", t.name.c_str(), t.type_name(), (unsigned long long)t.offset, (unsigned long long)n);
            for (unsigned i = 0; i < size; ++i) std::printf("%02x", digest[i]);
            std::printf("\n");
        }
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "direct dense: %s\n", e.what()); return 1; }
}
