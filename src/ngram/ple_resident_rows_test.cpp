#include "ple_resident_rows.hpp"

#include <array>
#include <fstream>
#include <iostream>
#include <sys/resource.h>

namespace {
using strata::ngram::PleResidentRows;
namespace fs = std::filesystem;
constexpr uint32_t shards = 128, width = 160, per = 103, rows = shards * per;
constexpr uint64_t base = 193;

void check(bool ok, const char* reason) {
    if (!ok) throw std::logic_error(reason);
}

uint8_t byte_at(uint32_t row, size_t col, uint8_t seed) {
    return uint8_t(row * 13 + (row >> 8) + col * 3 + seed);
}

void write_table(const fs::path& file, uint8_t seed) {
    std::ofstream out(file, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.seekp(base);
    std::array<uint8_t, width> data;
    for (uint32_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < width; ++c) data[c] = byte_at(r, c, seed);
        out.write(reinterpret_cast<const char*>(data.data()), data.size());
    }
}

void run(const fs::path& dir) {
    const auto file = dir / "weights";
    write_table(file, 0);
    auto open = [&] { return PleResidentRows::open(file.string(), base, rows, width); };
    ::unsetenv("STRATA_PLE_LOCK_RESIDENT");
    ::setenv("STRATA_PLE_RESIDENT_MIB", "0", 1);
    check(!open(), "zero budget allocated model weights");
    ::setenv("STRATA_PLE_RESIDENT_MIB", "1", 1);
    auto bank = open();
    constexpr uint32_t kept = (1U << 20) / (shards * width);
    check(bank && bank->bytes() == kept * shards * width, "incorrect resident budget");
    check(open() == bank, "the two readers allocated independent copies");
    for (uint32_t r = 0; r < rows; ++r) {
        const auto* p = bank->find(r);
        check((p != nullptr) == (r % per < kept), "wrong shard or row boundary");
        if (p) for (size_t c = 0; c < width; ++c) check(p[c] == byte_at(r, c, 0), "wrong row value");
    }
    check(!bank->find(rows) && !bank->find(UINT32_MAX), "row overflow");
    check(!PleResidentRows::open(file.string(), base, rows - 1, width), "non-sharded table admitted");
    struct rlimit limit{};
    if (::getrlimit(RLIMIT_MEMLOCK, &limit) == 0 && limit.rlim_cur >= bank->bytes()) {
        ::setenv("STRATA_PLE_LOCK_RESIDENT", "1", 1);
        auto locked = open();
        check(locked != bank && open() == locked, "locked reader reused a pageable bank or duplicated the lock");
        check(std::memcmp(locked->find(0), bank->find(0), width) == 0, "locking changed a row");
        ::unsetenv("STRATA_PLE_LOCK_RESIDENT");
    }
    ::setenv("STRATA_PLE_RESIDENT_MIB", "3", 1);
    const auto all = open();
    const auto* last = all->find(rows - 1);
    check(last && last[width - 1] == byte_at(rows - 1, width - 1, 0), "short aligned read at EOF lost the final row");
    ::setenv("STRATA_PLE_RESIDENT_MIB", "1", 1);
    const auto mtime = fs::last_write_time(file);
    auto other = dir / "replacement";
    write_table(other, 11);
    fs::last_write_time(other, mtime);
    fs::rename(other, file);
    auto fresh = open();
    check(fresh && fresh != bank && fresh->find(0)[0] == 11 && bank->find(0)[0] == 0,
          "a replaced file reused the old weights");
    fs::resize_file(file, base + rows * uint64_t(width) - 1);
    bool rejected = false;
    try { (void)open(); } catch (const std::runtime_error&) { rejected = true; }
    check(rejected, "a truncated table was reused");
}
}

int main() {
    auto pattern = (std::filesystem::temp_directory_path() / "strata-resident-XXXXXX").string();
    const auto* dir = ::mkdtemp(pattern.data());
    if (!dir) return 2;
    int status = 0;
    try { run(dir); }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; status = 1; }
    std::filesystem::remove_all(dir);
    return status;
}
