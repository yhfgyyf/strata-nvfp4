// Linux UAPI adapter for a single batch reader. The queue and its page slots have one owner.
#pragma once

#if defined(__linux__) && __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <fcntl.h>
#endif

// FAST_POLL appeared after IORING_OP_READ; older build headers use the regular pread backend.
#if defined(IORING_FEAT_FAST_POLL) && defined(SYS_io_uring_setup) && defined(SYS_io_uring_enter)
#define STRATA_PLE_LINUX_RING 1
#include "strata/platform/direct_file.hpp"
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <string>

namespace strata::ngram {

class LinuxPageRing {
public:
    LinuxPageRing() = default;
    LinuxPageRing(const LinuxPageRing&) = delete;
    LinuxPageRing& operator=(const LinuxPageRing&) = delete;
    ~LinuxPageRing() {
        // A failed ring may still hold references to these dedicated anonymous pages.
        // Removing the mapping lets Linux reclaim them when all kernel references retire.
        if (ring_ >= 0) ::close(ring_);
        if (file_ >= 0) ::close(file_);
        if (queues_ != MAP_FAILED) munmap(queues_, queues_bytes_);
        if (sqes_ != MAP_FAILED) munmap(sqes_, sqes_bytes_);
        if (slab_ != MAP_FAILED) munmap(slab_, slab_bytes_);
    }

    bool open(const std::string& path, uint32_t depth, std::string& err) {
        struct io_uring_params p{};
        ring_ = static_cast<int>(syscall(SYS_io_uring_setup, depth, &p));
        if (ring_ < 0) { err = std::strerror(errno); return false; }
        if (!(p.features & IORING_FEAT_SINGLE_MMAP)) { err = "kernel lacks SINGLE_MMAP"; return false; }
        if (!(p.features & IORING_FEAT_FAST_POLL)) {
            // Kernels predating FAST_POLL may support only READV. Query READ before accepting this backend.
            constexpr unsigned ops = IORING_OP_READ + 1;
            alignas(io_uring_probe) unsigned char storage[sizeof(io_uring_probe) + ops * sizeof(io_uring_probe_op)]{};
            auto* probe = reinterpret_cast<io_uring_probe*>(storage);
            auto* entries = reinterpret_cast<io_uring_probe_op*>(storage + sizeof(io_uring_probe));
            if (syscall(SYS_io_uring_register, ring_, IORING_REGISTER_PROBE, probe, ops) < 0 ||
                probe->ops_len <= IORING_OP_READ || entries[IORING_OP_READ].op != IORING_OP_READ ||
                !(entries[IORING_OP_READ].flags & IO_URING_OP_SUPPORTED)) {
                err = "kernel lacks IORING_OP_READ"; return false;
            }
        }
        file_ = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (file_ < 0) { err = std::strerror(errno); return false; }
        queues_bytes_ = std::max(p.sq_off.array + size_t(p.sq_entries) * sizeof(uint32_t),
                                 p.cq_off.cqes + size_t(p.cq_entries) * sizeof(io_uring_cqe));
        sqes_bytes_ = size_t(p.sq_entries) * sizeof(io_uring_sqe);
        slab_bytes_ = size_t(depth) * platform::DirectFile::alignment();
        queues_ = mmap(nullptr, queues_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, ring_, IORING_OFF_SQ_RING);
        if (queues_ == MAP_FAILED) { err = std::strerror(errno); return false; }
        sqes_ = mmap(nullptr, sqes_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, ring_, IORING_OFF_SQES);
        if (sqes_ == MAP_FAILED) { err = std::strerror(errno); return false; }
        slab_ = mmap(nullptr, slab_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (slab_ == MAP_FAILED) { err = std::strerror(errno); return false; }
        auto word = [&](size_t off) { return reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(queues_) + off); };
        sq_head_ = word(p.sq_off.head); sq_tail_ = word(p.sq_off.tail); sq_mask_ = *word(p.sq_off.ring_mask);
        sq_array_ = word(p.sq_off.array);
        cq_head_ = word(p.cq_off.head); cq_tail_ = word(p.cq_off.tail); cq_mask_ = *word(p.cq_off.ring_mask);
        cqes_ = reinterpret_cast<io_uring_cqe*>(word(p.cq_off.cqes));
        return true;
    }
    uint8_t* slab() const { return static_cast<uint8_t*>(slab_); }

    bool queue(uint64_t offset, uint32_t slot, std::string& err) {
        const uint32_t tail = __atomic_load_n(sq_tail_, __ATOMIC_RELAXED);
        if (tail - __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE) > sq_mask_) {
            err = "PLE io_uring submission queue is full"; return false;
        }
        const uint32_t index = tail & sq_mask_;
        auto& op = static_cast<io_uring_sqe*>(sqes_)[index];
        op = {};
        op.opcode = IORING_OP_READ;
        op.fd = file_;
        op.off = offset;
        op.addr = reinterpret_cast<uintptr_t>(slab() + size_t(slot) * platform::DirectFile::alignment());
        op.len = platform::DirectFile::alignment();
        op.user_data = slot;
        sq_array_[index] = index;
        __atomic_store_n(sq_tail_, tail + 1, __ATOMIC_RELEASE);
        return true;
    }

    int wait(platform::Completion* out, uint32_t max, std::string& err) {
        const uint32_t head = __atomic_load_n(cq_head_, __ATOMIC_RELAXED);
        for (;;) {
            const uint32_t submit = __atomic_load_n(sq_tail_, __ATOMIC_RELAXED) - __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
            const bool ready = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE) != head;
            if (submit || !ready) {
                long n = syscall(SYS_io_uring_enter, ring_, submit, ready ? 0u : 1u,
                                 ready ? 0u : unsigned(IORING_ENTER_GETEVENTS), nullptr, 0);
                if (n < 0 && errno == EINTR) continue;
                if (n < 0) { err = std::string("PLE io_uring_enter: ") + std::strerror(errno); return -1; }
            }
            // A partial submission leaves the remaining SQEs in the queue for the next enter.
            const uint32_t n = std::min(max, __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE) - head);
            if (!n) continue;
            for (uint32_t i = 0; i < n; ++i) {
                const io_uring_cqe& c = cqes_[(head + i) & cq_mask_];
                out[i] = {c.user_data, c.res < 0 ? 0u : uint32_t(c.res), c.res >= 0};
            }
            __atomic_store_n(cq_head_, head + n, __ATOMIC_RELEASE);
            return static_cast<int>(n);
        }
    }
private:
    int ring_ = -1, file_ = -1;
    void *queues_ = MAP_FAILED, *sqes_ = MAP_FAILED, *slab_ = MAP_FAILED;
    size_t queues_bytes_ = 0, sqes_bytes_ = 0, slab_bytes_ = 0;
    uint32_t *sq_head_ = nullptr, *sq_tail_ = nullptr, *sq_array_ = nullptr, sq_mask_ = 0;
    uint32_t *cq_head_ = nullptr, *cq_tail_ = nullptr, cq_mask_ = 0;
    io_uring_cqe* cqes_ = nullptr;
};

} // namespace strata::ngram
#endif
