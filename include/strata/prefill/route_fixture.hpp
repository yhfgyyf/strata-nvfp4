#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace strata::prefill {

// A private, one-layer operator replay. Metadata and local token row indices come from the already completed host plan.
inline void capture_mmq_routes(int64_t layer, int64_t tokens, int64_t top, int group, const std::vector<int32_t>& order,
                               const int32_t* bounds, const int32_t* src, int64_t rows) {
    static const char* path = std::getenv("STRATA_MMQ_ROUTE_CAPTURE");
    if (!path || !*path || layer != 15 || rows != tokens * top || tokens <= 0) return;
    static const int64_t target = [] { const char* t = std::getenv("STRATA_MMQ_ROUTE_CAPTURE_T"); return t ? std::atoll(t) : 28211; }();
    if (tokens != target || order.empty() || bounds[0] != 0 || bounds[order.size()] != rows) return;
    static std::atomic_flag attempted{};
    if (attempted.test_and_set(std::memory_order_relaxed)) return;
    FILE* f = std::fopen(path, "wbx");
    if (!f) { std::fprintf(stderr, "strata MMQ fixture: cannot create %s\n", path); return; }
    const std::array<int32_t, 6> header{(int32_t)layer, (int32_t)tokens, (int32_t)top, group, (int32_t)order.size(), (int32_t)rows};
    auto write = [&](const void* data, size_t bytes) { return std::fwrite(data, 1, bytes, f) == bytes; };
    bool ok = write("SM89GU1\0", 8) && write(header.data(), header.size() * sizeof(int32_t)) &&
              write(order.data(), order.size() * sizeof(int32_t)) && write(bounds, (order.size() + 1) * sizeof(int32_t)) &&
              write(src, rows * sizeof(int32_t));
    ok = std::fclose(f) == 0 && ok;
    std::fprintf(stderr, "strata MMQ fixture: %s layer=%lld tokens=%lld routed=%lld experts=%zu path=%s\n",
                 ok ? "complete" : "incomplete", (long long)layer, (long long)tokens, (long long)rows, order.size(), path);
}
}
