#pragma once

#include "strata/platform/direct_file.hpp"
#include "strata/platform/memory.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#ifndef _WIN32
#include <sys/stat.h>
#endif

namespace strata::ngram {

// A fixed fraction of each physical FP8 shard can live in RAM from model load.
// The selection is identical for all prompts and for the independent suffix reader.
class PleResidentRows {
public:
    static std::shared_ptr<const PleResidentRows> open(const std::string& path, uint64_t base,
                                                       uint64_t rows, uint32_t row_bytes) {
        const char* setting = std::getenv("STRATA_PLE_RESIDENT_MIB");
        if (!setting || !*setting || row_bytes != kRowBytes || !rows || rows % kShards != 0) return {};
        uint64_t mib = 0;
        const char* end = setting + std::strlen(setting);
        const auto parsed = std::from_chars(setting, end, mib);
        if (parsed.ec != std::errc() || parsed.ptr != end || mib > (SIZE_MAX >> 20))
            throw std::runtime_error("STRATA_PLE_RESIDENT_MIB must be a nonnegative memory size");
        const uint64_t per = rows / kShards;
        const uint64_t keep = std::min(per, (mib << 20) / (kShards * kRowBytes));
        if (keep == 0) return {};
        const char* lock_setting = std::getenv("STRATA_PLE_LOCK_RESIDENT");
        const bool lock_rows = lock_setting && std::strcmp(lock_setting, "1") == 0;
        const auto file = std::filesystem::canonical(path);
        const auto identity = identify(file);
        if (base > identity.size || rows > (identity.size - base) / kRowBytes)
            throw std::runtime_error("resident PLE rows exceed file bounds");
        static std::mutex mutex;
        static std::weak_ptr<const PleResidentRows> previous;
        std::lock_guard<std::mutex> lock(mutex);
        if (auto p = previous.lock(); p && p->path_ == file && p->file_ == identity && p->base_ == base &&
            p->per_shard_ == per && p->kept_rows_ == keep && (!lock_rows || p->locked_bytes_ == p->bytes())) return p;
        auto result = std::shared_ptr<PleResidentRows>(new PleResidentRows(file, identity, base, per, keep));
        if (lock_rows) {
            const auto locked = platform::lock_resident(result->data_.get(), result->bytes());
            result->locked_bytes_ = locked.locked_bytes;
            if (!locked.ok || locked.locked_bytes != result->bytes())
                throw std::runtime_error("could not lock the requested PLE resident rows: " + locked.note);
        }
        result->read_prefixes();
        if (!(identify(file) == identity))
            throw std::runtime_error("PLE file changed during load");
        std::fprintf(stderr, "PLE loaded %llu immutable bytes, first %llu of %llu rows in each of %u shards, %llu page-locked bytes\n",
                     (unsigned long long)result->bytes(), (unsigned long long)keep, (unsigned long long)per, kShards,
                     (unsigned long long)result->locked_bytes_);
        previous = result;
        return result;
    }

    const uint8_t* find(uint32_t row) const {
        const uint64_t shard = row / per_shard_;
        const uint64_t within = row - shard * per_shard_;
        if (shard >= kShards || within >= kept_rows_) return nullptr;
        return data_.get() + (shard * kept_rows_ + within) * kRowBytes;
    }

    size_t bytes() const { return size_t(kShards * kept_rows_ * kRowBytes); }

    ~PleResidentRows() {
        if (locked_bytes_) platform::unlock_resident(data_.get(), locked_bytes_);
    }

private:
    static constexpr uint32_t kShards = 128, kRowBytes = 160;
    using Data = std::unique_ptr<uint8_t, decltype(&platform::DirectFile::free_aligned)>;
    static Data allocate(size_t bytes) {
        auto* p = static_cast<uint8_t*>(platform::DirectFile::alloc_aligned(bytes));
        if (!p) throw std::bad_alloc();
        return Data(p, &platform::DirectFile::free_aligned);
    }
    struct Identity {
        std::filesystem::file_time_type mtime;
        uint64_t size, device, inode;
        bool operator==(const Identity& o) const {
            return mtime == o.mtime && size == o.size && device == o.device && inode == o.inode;
        }
    };
    static Identity identify(const std::filesystem::path& file) {
#ifdef _WIN32
        return {std::filesystem::last_write_time(file), std::filesystem::file_size(file), 0, 0};
#else
        struct stat st{};
        if (::stat(file.c_str(), &st) || st.st_size < 0) throw std::runtime_error("cannot stat PLE source");
        return {std::filesystem::last_write_time(file), uint64_t(st.st_size), uint64_t(st.st_dev), uint64_t(st.st_ino)};
#endif
    }
    PleResidentRows(const std::filesystem::path& file, Identity identity,
                    uint64_t base, uint64_t per, uint64_t keep)
        : path_(file), file_(identity), base_(base), per_shard_(per), kept_rows_(keep), data_(allocate(bytes())) {}
    void read_prefixes() {
        platform::DirectFile source;
        std::string err;
        if (!source.open(path_.string(), err, true)) throw std::runtime_error("resident PLE source: " + err);
        constexpr size_t block = 4u << 20, page = platform::DirectFile::alignment();
        auto buffer = allocate(block);
        const size_t segment = size_t(kept_rows_ * kRowBytes);
        for (uint64_t shard = 0; shard < kShards; ++shard) {
            const uint64_t start = base_ + shard * per_shard_ * kRowBytes;
            for (size_t done = 0; done < segment;) {
                const uint64_t pos = start + done;
                const size_t skip = pos % page, take = std::min(segment - done, block - skip);
                const uint32_t read = uint32_t((skip + take + page - 1) / page * page);
                platform::Completion result{};
                if (!source.submit(pos - skip, buffer.get(), read, 0, err) ||
                    source.wait(&result, 1, -1) != 1 || !result.ok || result.bytes < skip + take)
                    throw std::runtime_error("read of resident PLE rows failed at " + std::to_string(pos) + ": " + err);
                std::memcpy(data_.get() + shard * segment + done, buffer.get() + skip, take);
                done += take;
            }
        }
    }
    std::filesystem::path path_;
    Identity file_;
    uint64_t base_, per_shard_, kept_rows_;
    Data data_;
    uint64_t locked_bytes_ = 0;
};

}  // namespace strata::ngram
