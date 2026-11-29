#pragma once

#include <charconv>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strata {

inline constexpr std::string_view kRawDenseMemfd = "@strata-raw-dense-memfd";

inline bool raw_dense_runtime_pack(const std::filesystem::path& pack) {
    const char* dir = std::getenv("STRATA_RAW_DENSE_DIR");
    if (!dir || !*dir) return false;
    std::error_code ec;
    return std::filesystem::equivalent(dir, pack.empty() ? "." : pack, ec);
}

// Only the sealed upload buffer inherited from the raw launcher can serve
// runtime metadata. An ordinary open file or a recycled descriptor is invalid.
inline int raw_dense_fd() {
#if defined(__linux__)
    const char* value = std::getenv("STRATA_RAW_DENSE_FD");
    if (value) {
        const std::string_view s(value);
        int fd = -1;
        const auto parsed = std::from_chars(s.data(), s.data() + s.size(), fd);
        if (parsed.ec == std::errc{} && parsed.ptr == s.data() + s.size() && fd >= 3) {
            const int seals = ::fcntl(fd, F_GET_SEALS);
            constexpr int required = F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL;
            if (seals >= 0 && (seals & required) == required) return fd;
        }
    }
#endif
    return -1;
}

inline std::string raw_dense_file(const std::filesystem::path& pack) {
    if (!raw_dense_runtime_pack(pack)) return (pack / "dense.bin").string();
    const int fd = raw_dense_fd();
    return fd >= 0 ? "/proc/self/fd/" + std::to_string(fd) : "";
}

inline void release_raw_dense(const std::filesystem::path& pack) {
#if defined(__linux__)
    if (raw_dense_runtime_pack(pack)) {
        const int fd = raw_dense_fd();
        if (fd >= 0) {
            ::unsetenv("STRATA_RAW_DENSE_FD");
            ::close(fd);
        }
    }
#else
    (void) pack;
#endif
}

inline std::string dense_identity_file(const std::filesystem::path& pack) {
    if (std::filesystem::exists(pack / "raw-dense.index")) return (pack / "raw-dense.index").string();
    return (pack / (raw_dense_runtime_pack(pack) ? "raw-dense.sha256" : "dense.bin")).string();
}

}  // namespace strata
