#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <condition_variable>
#include <future>
#include <functional>
#include <mutex>
#include <vector>

namespace strata::prefill {

// Request-owned FP8 PLE rows. The producer reads a separate file queue into pageable
// memory; it never touches a GPU allocation, the main reader or either session.
class PromptSuffix {
public:
    using Read = std::function<bool(const int32_t*, int64_t, std::array<int32_t, 2>, uint8_t*)>;
    PromptSuffix(const int64_t* prompt, int64_t first, int64_t end, size_t stride)
        : first_(first), previous_{(int32_t) prompt[first-2], (int32_t) prompt[first-1]},
          ids_(prompt + first, prompt + end), stride_(stride) {}
    ~PromptSuffix() {
        cancel_.store(true);
        if (work_.valid()) work_.wait();
    }
    void start(int64_t tile, Read read) {
        if (tile < 1 || work_.valid()) return;
        done_.store(false);
        try {
            work_ = std::async(std::launch::async, [this, tile, read = std::move(read)] {
                try {
                    bytes_.resize(ids_.size() * stride_);
                    for (int64_t at = 0; at < (int64_t) ids_.size() && !cancel_.load(); at += tile) {
                        const auto n = std::min<int64_t>(tile, (int64_t) ids_.size() - at);
                        if (!read(ids_.data() + at, n, before(at), bytes_.data() + (size_t) at * stride_)) break;
                        { std::lock_guard lock(mu_); ready_.store(at + n, std::memory_order_release); }
                        cv_.notify_all();
                    }
                } catch (...) { /* fall back to the ordinary gather for any unpublished rows */ }
                { std::lock_guard lock(mu_); done_.store(true, std::memory_order_release); }
                cv_.notify_all();
            });
        } catch (...) { done_.store(true); }
    }
    bool covers(int64_t pos, int64_t count) const {
        return pos >= first_ && count > 0 && count <= (int64_t) ids_.size() && pos - first_ <= (int64_t) ids_.size() - count;
    }
    bool pending(int64_t pos, int64_t count) const {
        return covers(pos, count) && !done_.load(std::memory_order_acquire) &&
               ready_.load(std::memory_order_acquire) < pos - first_ + count;
    }
    void wait(int64_t pos, int64_t count) {
        std::unique_lock lock(mu_);
        cv_.wait(lock, [&] { return !pending(pos, count); });
    }
    bool matches(const int64_t* ids, int64_t pos, int64_t count, const int32_t* prev) const {
        if (!covers(pos, count)) return false;
        const int64_t at = pos - first_;
        return ready_.load(std::memory_order_acquire) >= at + count &&
               before(at) == std::array<int32_t, 2>{prev[0], prev[1]} && std::equal(ids, ids + count, ids_.begin() + at);
    }
    bool copy(const int64_t* ids, int64_t pos, int64_t count, const int32_t* prev, uint8_t* dst) const {
        if (!matches(ids, pos, count, prev)) return false;
        const int64_t at = pos - first_;
        std::memcpy(dst, bytes_.data() + (size_t) at * stride_, (size_t) count * stride_);
        return true;
    }
    int64_t ready() const { return ready_.load(); }
private:
    std::array<int32_t, 2> before(int64_t at) const {
        return {at > 1 ? ids_[(size_t) at-2] : (at ? previous_[1] : previous_[0]),
                at ? ids_[(size_t) at-1] : previous_[1]};
    }
    int64_t first_;
    std::array<int32_t, 2> previous_;
    std::vector<int32_t> ids_;
    size_t stride_;
    std::vector<uint8_t> bytes_;
    std::atomic<int64_t> ready_{0};
    std::atomic<bool> done_{true}, cancel_{false};
    std::mutex mu_;
    std::condition_variable cv_;
    std::future<void> work_;
};

} // namespace strata::prefill
