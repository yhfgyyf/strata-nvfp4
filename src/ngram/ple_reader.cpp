// src/ngram/ple_reader.cpp - see include/strata/ngram/ple_reader.hpp.
#include "strata/ngram/ple_reader.hpp"
#include "ple_linux_ring.hpp"
#include "ple_resident_rows.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <numeric>
#include <thread>
#include <unordered_map>
#if defined(__linux__)
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace strata::ngram {

using platform::Completion;
using platform::DirectFile;
using platform::now_us;

double ReaderStats::percentile(double q) const {
    if (read_us.empty()) return 0.0;
    std::vector<float> v(read_us);
    const size_t k = std::min(v.size() - 1, (size_t) (q * (double) (v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + (ptrdiff_t) k, v.end());
    return v[k];
}

namespace {

constexpr size_t LATENCY_RING = 65536;
constexpr uint32_t WAYS = 8;
constexpr uint32_t EMPTY = 0xFFFFFFFFu;

struct ThreadFaults {
    long minor = -1, major = -1;
    static ThreadFaults sample() {
#if defined(__linux__)
        rusage usage{};
        if (getrusage(RUSAGE_THREAD, &usage) == 0) return {usage.ru_minflt, usage.ru_majflt};
#endif
        return {};
    }
};

/// Set-associative row cache: 8 ways per set, round-robin replacement inside a set. Bounded by construction.
struct RowCache {
    uint64_t sets = 0;
    uint32_t rb = ROW_BYTES;        // bytes per row
    std::vector<uint32_t> keys;     // sets * WAYS
    std::vector<uint8_t> data;      // sets * WAYS * rb
    std::vector<uint8_t> next;      // per-set replacement pointer
    uint64_t used = 0;
    // Same sets and replacement order, with payload slots allocated contiguously as rows arrive.
    // In a cold, sparse cache this touches only occupied bytes of the reserved payload.
    struct Entry { uint32_t key, payload_slot; };
    std::unique_ptr<Entry[]> entries;
    std::unique_ptr<uint8_t[]> payload;
    bool compact = false;
    bool prepare_pages = false, metadata_prepared = false;
    size_t prepared_rows = 0;

    void init(uint64_t rows, uint32_t row_bytes = ROW_BYTES, int mode = 0) {
        sets = rows / WAYS;
        rb = row_bytes;
        const uint64_t slots = sets * WAYS;
        compact = mode > 0 && slots > 0 && slots <= UINT32_MAX;
        prepare_pages = compact && mode >= 2;
        metadata_prepared = false;
        prepared_rows = 0;
        if (compact) {
            std::vector<uint32_t>().swap(keys);
            std::vector<uint8_t>().swap(data);
            entries.reset(new Entry[slots]);         // next[set] guards all uninitialized slots
            payload.reset(new uint8_t[slots * rb]); // every slot is fully written before a hit
        } else {
            entries.reset();
            payload.reset();
            keys.assign(slots, EMPTY);
            data.assign(slots * rb, 0);
        }
        next.assign(sets, 0);
        used = 0;
    }
    static uint64_t mix(uint32_t r) {
        uint64_t x = r * 0x9E3779B97F4A7C15ull;
        return x ^ (x >> 29);
    }
    // Called only by read_batch, after its disk workers start. The allocations stay fixed for the
    // table's lifetime; prefaulting changes neither row contents nor the state observed by ticket readers.
    size_t prepare(size_t occupied, size_t pages) {
#if defined(__linux__) && defined(MADV_POPULATE_WRITE)
        static const size_t os_page = (size_t) sysconf(_SC_PAGESIZE);
        if (!prepare_pages || !os_page || os_page == SIZE_MAX) return 0;
        auto populate = [&](void* address, size_t bytes) -> size_t {
            const uintptr_t first = (uintptr_t(address) + os_page - 1) / os_page * os_page;
            const uintptr_t end = (uintptr_t(address) + bytes) / os_page * os_page;
            if (end <= first) return 0;
            return madvise(reinterpret_cast<void*>(first), end - first, MADV_POPULATE_WRITE) == 0 ? end - first : 0;
        };
        size_t populated = 0;
        const size_t slots = size_t(sets) * WAYS;
        const size_t meta_bytes = slots * sizeof(Entry);
        // Only a large random request is likely to use almost every metadata page.
        if (!metadata_prepared && pages >= 4 * ((meta_bytes + os_page - 1) / os_page)) {
            populated = populate(entries.get(), meta_bytes);
            metadata_prepared = populated > 0;
        }
        const size_t first = std::max(occupied, prepared_rows);
        const size_t end = occupied + std::min(pages, slots - occupied);
        if (end > first) {
            const size_t newly_populated = populate(payload.get() + first * rb, (end - first) * rb);
            if (newly_populated) prepared_rows = end;
            populated += newly_populated;
        }
        return populated;
#else
        (void) occupied;
        (void) pages;
        return 0;
#endif
    }
    const Entry* compact_find(uint64_t set, uint32_t row) const {
        const uint32_t count = std::min<uint32_t>(next[set], WAYS);
        const Entry* bucket = entries.get() + set * WAYS;
        for (uint32_t w = 0; w < count; ++w)
            if (bucket[w].key == row) return bucket + w;
        return nullptr;
    }
    const uint8_t* find(uint32_t row) const {
        if (sets == 0 || row == EMPTY) return nullptr;
        const uint64_t s = mix(row) % sets;
        if (compact) {
            const Entry* hit = compact_find(s, row);
            return hit ? payload.get() + uint64_t(hit->payload_slot) * rb : nullptr;
        }
        for (uint32_t w = 0; w < WAYS; ++w)
            if (keys[s * WAYS + w] == row) return &data[(s * WAYS + w) * rb];
        return nullptr;
    }
    void insert(uint32_t row, const uint8_t* bytes) {
        if (sets == 0 || row == EMPTY) return;
        const uint64_t s = mix(row) % sets;
        if (compact) {
            if (compact_find(s, row)) return;
            // next is the occupied count through the first fill. After that, [WAYS, 2*WAYS)
            // stores a full bucket and the same next victim as the legacy round robin.
            const uint32_t state = next[s];
            Entry& dst = entries[s * WAYS + state % WAYS];
            if (state < WAYS) dst.payload_slot = (uint32_t) used++;
            dst.key = row;
            next[s] = (uint8_t) (state < WAYS ? state + 1 : WAYS + ((state + 1) % WAYS));
            std::memcpy(payload.get() + uint64_t(dst.payload_slot) * rb, bytes, rb);
            return;
        }
        if (find(row) != nullptr) return;
        uint32_t w = next[s];
        next[s] = (uint8_t) ((w + 1) % WAYS);
        if (keys[s * WAYS + w] == EMPTY) ++used;
        keys[s * WAYS + w] = row;
        std::memcpy(&data[(s * WAYS + w) * rb], bytes, rb);
    }
};

struct Use {
    uint32_t row;
    uint32_t in_page;      // byte offset of the row inside the read buffer
    uint8_t* dst;
};

struct Job {
    uint64_t offset = 0;   // aligned file offset
    uint32_t length = 0;   // PAGE or 2 * PAGE (a row that straddles a page boundary)
    uint32_t ticket = 0;
    std::vector<Use> uses;
    double issued_us = 0;
    bool keepalive = false;// no rows and no ticket: it only keeps the SSD awake (`set_keepalive`)
};

struct TicketState {
    uint32_t pending = 0;  // jobs not yet completed
};

/// One `read_batch` request, shared with the batch readers. Job j reads the page at `off[j]` and serves the rows
/// uses[begin[j] .. begin[j+1]) (row indices, ascending; a row across a page boundary is a use of both pages); jobs
/// are numbered in the order of their first row.
struct BatchJobs {
    const uint32_t* rows = nullptr;
    uint8_t* out = nullptr;
    uint32_t rb = 0;
    uint64_t table_offset = 0;
    const uint64_t* off = nullptr;
    const uint32_t* order = nullptr;              // optional physical-disk order when no prefix callback is needed
    const uint32_t* begin = nullptr;
    const uint32_t* uses = nullptr;
    size_t n_jobs = 0;
    size_t per_group = 1;                         // jobs per completion group
    std::atomic<size_t> next{0};                  // the next job to read
    std::unique_ptr<std::atomic<uint32_t>[]> left;// jobs not yet done, per group
    std::atomic<bool> failed{false};
};

/// A batch reader: its own handle (completions to its own port) and read buffers.
struct BatchReader {
    DirectFile file;
#if defined(STRATA_PLE_LINUX_RING)
    std::unique_ptr<LinuxPageRing> ring;
#endif
    uint8_t* slab = nullptr;                      // depth slots of a page
    std::vector<uint32_t> slot_job;
    std::vector<double> issued;
    std::vector<float> lat;                       // read latencies of the current request
    uint64_t bytes = 0;
    uint64_t reads = 0;
    double first_us = 0, last_us = 0;
    std::string error;
    std::thread th;

    bool ring_active() const {
#if defined(STRATA_PLE_LINUX_RING)
        return bool(ring);
#else
        return false;
#endif
    }
    uint8_t* pages() const {
#if defined(STRATA_PLE_LINUX_RING)
        if (ring) return ring->slab();
#endif
        return slab;
    }
    bool submit(uint64_t offset, uint32_t slot, std::string& err) {
#if defined(STRATA_PLE_LINUX_RING)
        if (ring) return ring->queue(offset, slot, err);
#endif
        return file.submit(offset, slab + size_t(slot) * PAGE, PAGE, slot, err);
    }
    int wait(Completion* out, int max, std::string& err) {
#if defined(STRATA_PLE_LINUX_RING)
        if (ring) {
            const int n = ring->wait(out, max, err);
            if (n < 0) ring.reset();
            return n;
        }
#else
        (void) err;
#endif
        return file.wait(out, max, -1);
    }
};

}  // namespace

// THREADING. With `io_thread` (the default) one worker thread owns every DirectFile call: it submits queued jobs
// and reaps completions, so `issue` on the caller's thread only builds jobs and wakes it (~11 us per ReadFile
// no longer lands on the host loop). `mu` guards everything below except `file`, which only the worker touches
// (plus `wake`, which is thread-safe). Without `io_thread` the caller does all of it, as before.
struct PleReader::Impl {
    DirectFile file;
    uint64_t table_offset = 0;
    uint64_t n_rows = 0;
    uint32_t row_bytes = ROW_BYTES;
    uint32_t max_inflight = 0;
    uint8_t* slab = nullptr;              // max_inflight slots of 2 pages
    std::vector<uint32_t> free_slots;
    std::vector<Job> inflight;            // indexed by slot
    std::vector<Completion> delayed;      // completed but held back by fault injection
    std::deque<Job> queue;                // not yet submitted
    std::unordered_map<uint32_t, TicketState> tickets;
    uint32_t next_ticket = 1;
    RowCache cache;
    std::shared_ptr<const PleResidentRows> resident;
    ReaderStats stats;
    size_t ring_pos = 0;
    double delay_us = 0;
    std::string error;
    // the keep-alive (`set_keepalive`), steady-clock microseconds; `keep_us` 0 = off
    double keep_us = 0;
    double keep_window_us = 0;
    double last_issue_us = 0;             // the last `issue`
    double last_read_us = 0;              // the last read that went out, rows or keep-alive
    uint64_t rng = 0x9E3779B97F4A7C15ull;

    bool threaded = false;
    bool stop = false;
    std::mutex mu;
    std::condition_variable cv_work;      // worker: there is something to submit
    std::condition_variable cv_done;      // collectors: a ticket may have completed
    std::thread worker;

    // the batch readers (`set_batch_readers`): `bmu` guards the fields below it; `bcall` makes one request at a time
    std::string path;
    std::vector<std::unique_ptr<BatchReader>> readers;
    uint32_t batch_depth = 0;
    std::mutex bcall;
    std::mutex bmu;
    std::condition_variable bcv_work;     // readers: a request was posted (`bgen`) or `bstop`
    std::condition_variable bcv_done;     // the caller: a group completed, a read failed, or every reader is idle
    uint64_t bgen = 0;
    unsigned bactive = 0;
    bool bstop = false;
    bool batch_trace = false;
    BatchJobs* bcur = nullptr;
    // the request's scratch, kept between requests
    std::vector<uint32_t> b_missed, b_ent, b_job_of, b_begin, b_cur, b_uses, b_order;
    std::vector<uint64_t> b_off, b_map;

    void reader_loop(BatchReader& r, uint64_t seen) {   // `seen`: the request count when the reader was made
        std::unique_lock<std::mutex> lk(bmu);
        for (;;) {
            bcv_work.wait(lk, [&] { return bstop || bgen != seen; });
            if (bstop) return;
            seen = bgen;
            BatchJobs* b = bcur;
            lk.unlock();
            run_reads(r, *b);
            lk.lock();
            if (--bactive == 0) bcv_done.notify_all();
        }
    }

    /// One reader's share of a request: jobs from the shared counter, `batch_depth` in flight, until none is left.
    void run_reads(BatchReader& r, BatchJobs& b) {
        if (batch_trace) r.first_us = now_us();
        uint32_t live = 0;
        auto fail = [&](const std::string& e) {
            if (r.error.empty()) r.error = e;
            b.failed.store(true);
            { std::lock_guard<std::mutex> lk(bmu); }
            bcv_done.notify_all();
        };
        auto go = [&](uint32_t s) {
            if (b.failed.load()) return;
            const size_t ordinal = b.next.fetch_add(1);
            if (ordinal >= b.n_jobs) return;
            const size_t j = b.order ? b.order[ordinal] : ordinal;
            r.slot_job[s] = (uint32_t) j;
            r.issued[s] = now_us();
            std::string e;
            if (!r.submit(b.off[j], s, e)) { fail(e); return; }
            ++r.reads;
            ++live;
        };
        const uint32_t slots = (uint32_t) r.slot_job.size();
        for (uint32_t s = 0; s < slots; ++s) go(s);
        std::vector<uint32_t> finished;
        Completion got[64];
        while (live > 0) {
            std::string err;
            const int n = r.wait(got, 64, err);
            if (n < 0) { fail(err); break; }
            finished.clear();
            for (int i = 0; i < n; ++i) {
                if (got[i].tag == DirectFile::WAKE_TAG || got[i].tag >= slots) continue;
                const uint32_t s = (uint32_t) got[i].tag, j = r.slot_job[s];
                --live;
                r.lat.push_back((float) (now_us() - r.issued[s]));
                r.bytes += got[i].bytes;
                bool ok = got[i].ok;
                if (!ok) fail("PleReader: a table read failed");
                const uint8_t* buf = r.pages() + (size_t) s * PAGE;
                const uint64_t lo = b.off[j];
                for (uint32_t u = b.begin[j]; ok && u < b.begin[j + 1]; ++u) {
                    // the part of the row this page holds (all of it, or one side of a page boundary)
                    const uint32_t i_row = b.uses[u];
                    const uint64_t at = b.table_offset + (uint64_t) b.rows[i_row] * b.rb;
                    const uint64_t a = std::max(at, lo), e = std::min(at + b.rb, lo + PAGE);
                    if (e > lo + got[i].bytes) { fail("PleReader: short read inside the table"); ok = false; break; }
                    std::memcpy(b.out + (size_t) i_row * b.rb + (a - at), buf + (a - lo), (size_t) (e - a));
                }
                if (ok) finished.push_back(j);
                go(s);
            }
            if (finished.empty()) continue;
            bool group_done = false;
            for (uint32_t j : finished) group_done |= b.left[j / b.per_group].fetch_sub(1) == 1;
            if (group_done) {
                { std::lock_guard<std::mutex> lk(bmu); }
                bcv_done.notify_all();
            }
        }
        if (batch_trace) r.last_us = now_us();
    }

    void stop_readers() {
        {
            std::lock_guard<std::mutex> lk(bmu);
            bstop = true;
        }
        bcv_work.notify_all();
        for (auto& r : readers) {
            if (r->th.joinable()) r->th.join();
            r->file.close();
            DirectFile::free_aligned(r->slab);
        }
        readers.clear();
        bstop = false;
    }

    uint8_t* slot_buf(uint32_t s) { return slab + (size_t) s * 2 * PAGE; }
    bool busy() const { return free_slots.size() < max_inflight || !delayed.empty(); }

    void cancel_queued() {
        for (const Job& job : queue) {
            auto it = tickets.find(job.ticket);
            if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
        }
        queue.clear();
    }

    void record_latency(double us) {
        stats.read_us_sum += us;
        if (stats.read_us.size() < LATENCY_RING) stats.read_us.push_back((float) us);
        else stats.read_us[ring_pos++ % LATENCY_RING] = (float) us;
    }

    bool pump() {
        while (!queue.empty() && !free_slots.empty()) {
            const uint32_t s = free_slots.back();
            free_slots.pop_back();
            inflight[s] = std::move(queue.front());
            queue.pop_front();
            Job& j = inflight[s];
            j.issued_us = now_us();
            std::string kerr;             // a keep-alive read that cannot go out must not fail the reader
            if (!file.submit(j.offset, slot_buf(s), j.length, s, j.keepalive ? kerr : error)) {
                if (j.keepalive) {                 // no more of them: the SSD may sleep as before
                    keep_us = 0;
                    j.keepalive = false;
                    free_slots.push_back(s);
                    continue;
                }
                j.uses.clear();
                auto it = tickets.find(j.ticket);
                if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
                free_slots.push_back(s);
                cancel_queued();
                return false;
            }
            last_read_us = j.issued_us;
            if (!j.keepalive) {                    // a keep-alive read counts when it completes (`finish`)
                stats.submit_us += now_us() - j.issued_us;
                ++stats.reads;
            }
        }
        return true;
    }

    /// When the next keep-alive read is due, or < 0 when none is: it is off, the reader failed, or no rows
    /// were asked for within the window (then the SSD may sleep; the next `issue` re-arms it).
    double keepalive_due(double now) const {
        if (keep_us <= 0 || !error.empty() || last_issue_us <= 0 || now - last_issue_us > keep_window_us) return -1;
        return last_read_us + keep_us;
    }

    /// One page of the table, a different one each time, so the SSD really reads (not its controller's buffer).
    void queue_keepalive() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        const uint64_t first = table_offset / PAGE, end = (table_offset + n_rows * (uint64_t) row_bytes) / PAGE;
        Job j;
        j.offset = (first + (end > first ? rng % (end - first) : 0)) * PAGE;
        j.length = PAGE;
        j.keepalive = true;
        queue.push_back(std::move(j));
    }

    bool finish(const Completion& c) {
        const uint32_t s = (uint32_t) c.tag;
        if (s >= inflight.size()) {
            error = "PleReader: invalid table-read completion";
            cancel_queued();
            return false;
        }
        Job& j = inflight[s];
        if (j.keepalive) {                         // no rows: it counts once it is done, with how long it took;
            if (c.ok) {                            // a failed one turns the keep-alive off, not the reader
                ++stats.keepalive_reads;
                stats.keepalive_us_max = std::max(stats.keepalive_us_max, now_us() - j.issued_us);
            } else {
                keep_us = 0;
            }
            j.keepalive = false;
            free_slots.push_back(s);
            return error.empty() ? pump() : true;
        }
        if (!c.ok) {
            error = "PleReader: a table read failed";
            cancel_queued();
            j.uses.clear();
            auto it = tickets.find(j.ticket);
            if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
            free_slots.push_back(s);
            return false;
        }
        record_latency(now_us() - j.issued_us);
        stats.bytes += c.bytes;
        const uint8_t* buf = slot_buf(s);
        for (const Use& u : j.uses) {
            if (u.in_page + row_bytes > c.bytes) {
                error = "PleReader: short read inside the table";
                cancel_queued();
                j.uses.clear();
                auto it = tickets.find(j.ticket);
                if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
                free_slots.push_back(s);
                return false;
            }
        }
        for (const Use& u : j.uses) {
            std::memcpy(u.dst, buf + u.in_page, row_bytes);
            cache.insert(u.row, buf + u.in_page);
        }
        auto it = tickets.find(j.ticket);
        if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
        j.uses.clear();
        free_slots.push_back(s);
        return error.empty() ? pump() : true;
    }

    /// Completions (or wake packets) just returned by `file.wait`, applying fault injection.
    bool process(const Completion* got, int n) {
        bool ok = true;
        for (int i = 0; i < n; ++i) {
            if (got[i].tag == DirectFile::WAKE_TAG) continue;
            if (got[i].tag >= inflight.size()) {
                error = "PleReader: invalid table-read completion";
                cancel_queued();
                ok = false;
                continue;
            }
            if (delay_us > 0 && now_us() - inflight[(uint32_t) got[i].tag].issued_us < delay_us) {
                delayed.push_back(got[i]);
                ++stats.late_injected;
                continue;
            }
            if (!finish(got[i])) ok = false;   // drain the rest of this batch so no completed slot is stranded
        }
        return ok;
    }

    bool release_delayed() {
        const double now = now_us();
        for (size_t i = 0; i < delayed.size();) {
            if (now - inflight[(uint32_t) delayed[i].tag].issued_us >= delay_us) {
                const Completion c = delayed[i];
                delayed.erase(delayed.begin() + (ptrdiff_t) i);
                if (!finish(c)) return false;
            } else {
                ++i;
            }
        }
        return true;
    }

    /// Caller-thread mode: process whatever has completed; blocks up to `timeout_ms` for the first completion.
    bool drain(int timeout_ms) {
        Completion got[64];
        if (!delayed.empty()) {
            if (!release_delayed()) return false;
            timeout_ms = 0;                        // keep polling the held completions
        }
        const int n = file.wait(got, 64, timeout_ms);
        return process(got, n);
    }

    void worker_loop() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            // Idle: wait for work. While rows are being asked for, the wait ends in time for a keep-alive read.
            while (!(stop || !queue.empty() || busy())) {
                const double now = now_us();
                const double due = keepalive_due(now);
                if (due < 0) cv_work.wait(lk);
                else if (now >= due) queue_keepalive();
                else cv_work.wait_for(lk, std::chrono::microseconds(std::max<int64_t>(1000, (int64_t) (due - now))));
            }
            if (stop && !busy()) break;
            if (error.empty() && !pump() && error.empty()) error = "PleReader: submit failed";
            if (!delayed.empty() && !release_delayed() && error.empty()) error = "PleReader: read failed";
            if (!error.empty()) {
                cv_done.notify_all();
                if (!busy()) { cv_work.wait(lk, [&] { return stop; }); break; }
            }
            if (!busy()) { cv_done.notify_all(); continue; }
            // Block in the port WITHOUT the lock, so `issue` can queue work; `issue` wakes us with a packet.
            const int timeout = delayed.empty() ? -1 : 0;
            lk.unlock();
            Completion got[64];
            const int n = file.wait(got, 64, timeout);
            lk.lock();
            if (!process(got, n) && error.empty()) error = "PleReader: read failed";
            cv_done.notify_all();
        }
    }
};

PleReader::PleReader() : impl_(new Impl) {}
PleReader::~PleReader() {
    close();
    delete impl_;
}

bool PleReader::open(const std::string& path, uint64_t table_offset, uint64_t n_rows, uint32_t max_inflight,
                     uint64_t cache_rows, std::string& err, bool io_thread, uint32_t row_bytes, bool defer_resident_rows) {
    close();
    if (max_inflight == 0 || max_inflight > 1024) { err = "PleReader: max_inflight must be 1..1024"; return false; }
    if (row_bytes == 0 || row_bytes > PAGE) { err = "PleReader: row_bytes must be 1..4096"; return false; }
    if (cache_rows / WAYS * WAYS > SIZE_MAX / std::max<size_t>(row_bytes, sizeof(RowCache::Entry))) {
        err = "PleReader: row cache size overflow"; return false;
    }
    if (!impl_->file.open(path, err)) return false;
    impl_->path = path;
    impl_->row_bytes = row_bytes;
    const char* trace = std::getenv("STRATA_PLE_BATCH_TRACE");
    impl_->batch_trace = trace && std::atoi(trace) != 0;
    if (table_offset > impl_->file.size() || n_rows > (impl_->file.size() - table_offset) / row_bytes) {
        err = "PleReader: the table extends past the end of " + path;
        close();
        return false;
    }
    impl_->table_offset = table_offset;
    impl_->n_rows = n_rows;
    impl_->max_inflight = max_inflight;
    impl_->slab = (uint8_t*) DirectFile::alloc_aligned((size_t) max_inflight * 2 * PAGE);
    if (impl_->slab == nullptr) { err = "PleReader: cannot allocate read buffers"; close(); return false; }
    impl_->inflight.assign(max_inflight, Job{});
    impl_->free_slots.clear();
    for (uint32_t s = max_inflight; s-- > 0;) impl_->free_slots.push_back(s);
    const char* pack = std::getenv("STRATA_PLE_COMPACT_CACHE");
    if (!defer_resident_rows && !load_resident_rows(err)) { close(); return false; }
    try {
        impl_->cache.init(cache_rows, row_bytes, pack ? std::atoi(pack) : 0);
    } catch (const std::exception& e) {
        err = std::string("PleReader: cannot allocate row cache: ") + e.what();
        close();
        return false;
    }
    impl_->error.clear();
    impl_->keep_us = 0;
    impl_->last_issue_us = impl_->last_read_us = 0;
    impl_->rng = 0x9E3779B97F4A7C15ull ^ (uint64_t) now_us();
    if (impl_->rng == 0) impl_->rng = 1;
    reset_stats();
    impl_->stop = false;
    impl_->threaded = io_thread;
    if (io_thread) {
        try {
            impl_->worker = std::thread([this] { impl_->worker_loop(); });
        } catch (const std::exception& e) {
            err = std::string("PleReader: cannot create I/O worker: ") + e.what();
            close();
            return false;
        } catch (...) {
            err = "PleReader: cannot create I/O worker";
            close();
            return false;
        }
    }
    return true;
}

void PleReader::close() {
    Impl& m = *impl_;
    {
        std::lock_guard<std::mutex> call(m.bcall);   // after a batch request still running
        m.stop_readers();
    }
    if (m.worker.joinable()) {
        {
            std::lock_guard<std::mutex> lk(m.mu);
            m.stop = true;
            m.queue.clear();                       // unsubmitted work is dropped; in-flight reads still drain
        }
        m.cv_work.notify_all();
        m.file.wake();
        m.worker.join();
    }
    // Outstanding reads must finish before their buffers are released (caller-thread mode, or a worker that
    // stopped on an error).
    if (m.file.is_open()) {
        while (m.free_slots.size() < m.max_inflight) {
            Completion c[64];
            const int n = m.file.wait(c, 64, -1);
            if (n == 0) break;
            for (int i = 0; i < n; ++i)
                if (c[i].tag != DirectFile::WAKE_TAG) m.free_slots.push_back((uint32_t) c[i].tag);
        }
    }
    m.file.close();
    DirectFile::free_aligned(m.slab);
    m.slab = nullptr;
    m.queue.clear();
    m.tickets.clear();
    m.delayed.clear();
    m.inflight.clear();
    m.free_slots.clear();
    m.cache.init(0);
    m.resident.reset();
    m.threaded = false;
    m.stop = false;
    m.keep_us = 0;
    m.last_issue_us = m.last_read_us = 0;
}

bool PleReader::is_open() const { return impl_->file.is_open(); }
uint32_t PleReader::row_bytes() const { return impl_->row_bytes; }

bool PleReader::load_resident_rows(std::string& err) {
    if (!is_open()) { err = "PleReader: cannot warm a closed reader"; return false; }
    try {
        impl_->resident = PleResidentRows::open(impl_->path, impl_->table_offset, impl_->n_rows, impl_->row_bytes);
        return true;
    } catch (const std::exception& e) {
        err = std::string("PleReader: cannot load resident rows: ") + e.what();
        return false;
    }
}

PleReader::Ticket PleReader::issue(const uint32_t* rows, size_t n, uint8_t* out_raw) {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.threaded) lk.lock();
    const uint32_t id = m.next_ticket++;
    if (m.next_ticket == 0) m.next_ticket = 1;
    const double now = now_us();
    const bool rearm = m.keep_us > 0 && (m.last_issue_us <= 0 || now - m.last_issue_us > m.keep_window_us);
    m.last_issue_us = now;
    TicketState& ts = m.tickets[id];
    if (!m.error.empty()) return Ticket{id};  // the worker has stopped issuing reads; collect reports the failure
    std::unordered_map<uint64_t, size_t> by_page;     // aligned offset -> index in `jobs`
    std::vector<Job> jobs;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t rb = m.row_bytes;
        uint8_t* dst = out_raw + i * rb;
        ++m.stats.requests;
        if (rows[i] >= m.n_rows) {
            std::memset(dst, 0, rb);
            continue;
        }
        if (const uint8_t* stable = m.resident ? m.resident->find(rows[i]) : nullptr) {
            std::memcpy(dst, stable, rb);
            ++m.stats.cache_hits;
            ++m.stats.resident_hits;
            continue;
        }
        if (const uint8_t* hit = m.cache.find(rows[i])) {
            std::memcpy(dst, hit, rb);
            ++m.stats.cache_hits;
            continue;
        }
        const uint64_t at = m.table_offset + (uint64_t) rows[i] * rb;
        const uint64_t first = at / PAGE * PAGE;
        const uint32_t length = (uint32_t) ((at + rb - 1) / PAGE * PAGE - first + PAGE);
        auto f = by_page.find(first);
        if (f != by_page.end()) {
            Job& j = jobs[f->second];
            j.length = std::max(j.length, length);
            j.uses.push_back(Use{rows[i], (uint32_t) (at - first), dst});
            ++m.stats.dedup_rows;
            continue;
        }
        by_page.emplace(first, jobs.size());
        Job j;
        j.offset = first;
        j.length = length;
        j.ticket = id;
        j.uses.push_back(Use{rows[i], (uint32_t) (at - first), dst});
        jobs.push_back(std::move(j));
    }
    // Sorted by offset: prefill chunks then read the SSD in near-sequential order.
    std::sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) { return a.offset < b.offset; });
    ts.pending = (uint32_t) jobs.size();
    const bool has_jobs = ts.pending > 0;
    for (Job& j : jobs) m.queue.push_back(std::move(j));
    if (m.threaded) {
        lk.unlock();
        if (has_jobs) {
            m.cv_work.notify_one();
            m.file.wake();                         // in case the worker is blocked in the port
        } else if (rearm) {
            m.cv_work.notify_one();                // the keep-alive had lapsed: start it again
        }
    } else if (!m.pump() && m.error.empty()) {
        m.error = "PleReader: submit failed";
    }
    return Ticket{id};
}

bool PleReader::collect(Ticket t, std::string& err) {
    Impl& m = *impl_;
    const double start = now_us();
    if (m.threaded) {
        std::unique_lock<std::mutex> lk(m.mu);
        auto it = m.tickets.find(t.id);
        if (it == m.tickets.end()) { err = "PleReader: unknown ticket"; return false; }
        m.cv_done.wait(lk, [&] {
            const auto current = m.tickets.find(t.id);
            return current == m.tickets.end() || current->second.pending == 0;
        });
        it = m.tickets.find(t.id);
        if (it == m.tickets.end()) { err = "PleReader: unknown ticket"; return false; }
        if (!m.error.empty()) { err = m.error; m.tickets.erase(it); return false; }
        m.stats.wait_us += now_us() - start;
        m.tickets.erase(it);
        return true;
    }
    auto it = m.tickets.find(t.id);
    if (it == m.tickets.end()) { err = "PleReader: unknown ticket"; return false; }
    while (it->second.pending > 0) {
        const bool drained = m.drain(-1);
        if (!drained && m.error.empty()) m.error = "PleReader: read failed";
        it = m.tickets.find(t.id);
        if (it == m.tickets.end()) { err = "PleReader: unknown ticket"; return false; }
    }
    if (!m.error.empty()) { err = m.error; m.tickets.erase(it); return false; }
    m.stats.wait_us += now_us() - start;
    m.tickets.erase(it);
    return true;
}

bool PleReader::set_batch_readers(unsigned k, std::string& err) {
    Impl& m = *impl_;
    std::lock_guard<std::mutex> call(m.bcall);
    m.stop_readers();
    if (k == 0) return true;
    if (!m.file.is_open()) { err = "PleReader: not open"; return false; }
    m.batch_depth = std::max<uint32_t>(8, m.max_inflight / k);
    const char* depth_env = std::getenv("STRATA_PLE_URING_DEPTH");
    const int ring_depth = depth_env ? std::clamp(std::atoi(depth_env), 0, 128) : 0;
    unsigned rings = 0;
    std::string unavailable;
    for (unsigned i = 0; i < k; ++i) {
        auto r = std::make_unique<BatchReader>();
        if (!r->file.open(m.path, err, true)) { m.readers.push_back(std::move(r)); m.stop_readers(); return false; }
        uint32_t slots = m.batch_depth;
        if (ring_depth && unavailable.empty()) {
#if defined(STRATA_PLE_LINUX_RING)
            auto ring = std::make_unique<LinuxPageRing>();
            if (ring->open(m.path, (uint32_t) ring_depth, unavailable)) {
                r->ring = std::move(ring);
                slots = (uint32_t) ring_depth;
                ++rings;
            }
#else
            unavailable = "Linux io_uring UAPI unavailable";
#endif
#if defined(__linux__)
            if (!unavailable.empty() && k < 16) {
                k = 16;  // Each pread fallback reader can keep only one I/O outstanding.
                m.batch_depth = std::max<uint32_t>(8, m.max_inflight / k);
                slots = m.batch_depth;
            }
#endif
        }
        r->slab = (uint8_t*) DirectFile::alloc_aligned((size_t) slots * PAGE);
        r->slot_job.assign(slots, 0);
        r->issued.assign(slots, 0.0);
        const bool have = r->slab != nullptr;
        m.readers.push_back(std::move(r));
        if (!have) { err = "PleReader: cannot allocate batch read buffers"; m.stop_readers(); return false; }
    }
    if (ring_depth || m.batch_trace) std::fprintf(stderr,
        "PLE batch readers=%u io_uring_rings=%u depth_per_ring=%d direct_readers=%u fallback=%s\n",
        k, rings, rings ? ring_depth : 0, k - rings, unavailable.empty() ? "none" : unavailable.c_str());
    uint64_t g0;
    {
        std::lock_guard<std::mutex> lk(m.bmu);
        g0 = m.bgen;
    }
    try {
        for (auto& r : m.readers) {
            BatchReader* p = r.get();
            p->th = std::thread([&m, p, g0] { m.reader_loop(*p, g0); });
        }
    } catch (const std::exception& e) {
        err = std::string("PleReader: cannot create a batch reader: ") + e.what();
        m.stop_readers();
        return false;
    }
    return true;
}

unsigned PleReader::batch_readers() const { return (unsigned) impl_->readers.size(); }

bool PleReader::read_batch(const uint32_t* rows, size_t n, uint8_t* out_raw, std::string& err,
                           const std::function<void(size_t)>& ready) {
    return read_batch(rows, n, out_raw, err, ready, nullptr);
}

bool PleReader::read_batch(const uint32_t* rows, size_t n, uint8_t* out_raw, std::string& err,
                           const std::function<void(size_t)>& ready, const PleReader* donor) {
    Impl& m = *impl_;
    const double entered = m.batch_trace ? now_us() : 0;
    std::unique_lock<std::mutex> call(m.bcall);
    const double acquired = m.batch_trace ? now_us() : 0;
    // (pages and rows are 32-bit in the request's tables)
    if (m.readers.empty() || 2 * (uint64_t) n >= 0xFFFFFFFFull ||
        (m.table_offset + m.n_rows * (uint64_t) m.row_bytes) / PAGE >= 0xFFFFFFFFull) {
        call.unlock();
        const Ticket t = issue(rows, n, out_raw);
        if (!collect(t, err)) return false;
        if (ready) ready(n);
        return true;
    }
    const uint32_t rb = m.row_bytes;
    // the rows the cache holds (and out-of-range rows: zeros), as `issue` serves them
    m.b_missed.clear();
    bool rearm = false;
    size_t zeros = 0;
    size_t resident_hits = 0;
    uint64_t cache_before = 0;
    double scan_lock_us = 0, insert_lock_us = 0;
    ThreadFaults scan_start, scanned_faults;
    long insert_minor = 0, insert_major = 0;
    {
        if (m.batch_trace) scan_start = ThreadFaults::sample();
        std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
        if (m.threaded) lk.lock();
        const double now = now_us();
        if (m.batch_trace) scan_lock_us = now - acquired;
        rearm = m.keep_us > 0 && (m.last_issue_us <= 0 || now - m.last_issue_us > m.keep_window_us);
        m.last_issue_us = now;
        m.stats.requests += n;
        cache_before = m.cache.used;
        // No cache entries can appear while this snapshot is locked. Invalid IDs still produce zero bytes.
        const bool probe = !m.cache.compact || cache_before > 0;
        if (m.cache.compact) m.b_missed.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            uint8_t* dst = out_raw + i * rb;
            if (rows[i] >= m.n_rows) { std::memset(dst, 0, rb); ++zeros; continue; }
            if (const uint8_t* stable = m.resident ? m.resident->find(rows[i]) : nullptr) {
                std::memcpy(dst, stable, rb);
                ++m.stats.cache_hits;
                ++m.stats.resident_hits;
                ++resident_hits;
                continue;
            }
            if (const uint8_t* hit = probe ? m.cache.find(rows[i]) : nullptr) {
                std::memcpy(dst, hit, rb);
                ++m.stats.cache_hits;
                continue;
            }
            m.b_missed.push_back((uint32_t) i);
        }
    }
    size_t borrowed_hits = 0, donor_busy = 0;
    if (donor && donor != this && !m.b_missed.empty()) {
        Impl& src = *donor->impl_;
        // Non-threaded ticket readers do not use their queue mutex for cache access.
        if (src.threaded && src.row_bytes == rb && src.table_offset == m.table_offset &&
            src.n_rows == m.n_rows && m.file.same_file(src.file)) {
            constexpr size_t slice = 128;
            size_t keep = 0;
            for (size_t first = 0; first < m.b_missed.size(); first += slice) {
                const size_t end = std::min(first + slice, m.b_missed.size());
                std::unique_lock<std::mutex> lock(src.mu, std::try_to_lock);
                if (!lock.owns_lock()) donor_busy += end - first;
                const bool probe = lock.owns_lock() && src.cache.used > 0;
                for (size_t i = first; i < end; ++i) {
                    const uint32_t pos = m.b_missed[i];
                    if (const uint8_t* hit = probe ? src.cache.find(rows[pos]) : nullptr) {
                        std::memcpy(out_raw + size_t(pos) * rb, hit, rb);
                        ++borrowed_hits;
                    } else {
                        m.b_missed[keep++] = pos;
                    }
                }
            }
            m.b_missed.resize(keep);
            if (borrowed_hits) {
                std::unique_lock<std::mutex> lock(m.mu, std::defer_lock);
                if (m.threaded) lock.lock();
                m.stats.cache_hits += borrowed_hits;
            }
        }
    }
    if (m.batch_trace) scanned_faults = ThreadFaults::sample();
    const double scanned = m.batch_trace ? now_us() : 0;
    if (rearm) m.cv_work.notify_one();
    // one 4 KiB read per page, numbered in the order of the first row that needs it. A row across a page boundary
    // is a use of both pages, each copying its part: 8 KiB reads cost this drive far more than two pages (3% of
    // them took the 32K prompt's reads from ~970K to ~735K a second)
    const size_t nm = m.b_missed.size();
    size_t ne = nm;   // (row, page) uses: a row on two pages counts twice
    for (size_t k = 0; k < nm; ++k) ne += (m.table_offset + (uint64_t) rows[m.b_missed[k]] * rb) % PAGE + rb > PAGE;
    int bits = 1;
    while (((size_t) 1 << bits) < 2 * ne) ++bits;   // the page map stays at most half full
    const size_t cap = (size_t) 1 << bits;
    m.b_map.assign(cap, ~0ull);                     // page << 32 | job
    m.b_off.clear();
    m.b_begin.clear();
    m.b_ent.resize(ne);
    m.b_job_of.resize(ne);
    uint64_t dedup = 0;
    for (size_t k = 0, e = 0; k < nm; ++k) {
        const uint64_t at = m.table_offset + (uint64_t) rows[m.b_missed[k]] * rb;
        for (uint64_t page = at / PAGE; page <= (at + rb - 1) / PAGE; ++page, ++e) {
            size_t h = (size_t) ((page * 0x9E3779B97F4A7C15ull) >> (64 - bits));
            while (m.b_map[h] != ~0ull && (m.b_map[h] >> 32) != page) h = (h + 1) & (cap - 1);
            uint32_t j;
            if (m.b_map[h] != ~0ull) {
                j = (uint32_t) m.b_map[h];
                ++dedup;
            } else {
                j = (uint32_t) m.b_off.size();
                m.b_map[h] = page << 32 | j;
                m.b_off.push_back(page * PAGE);
                m.b_begin.push_back(0);
            }
            m.b_ent[e] = m.b_missed[k];
            m.b_job_of[e] = j;
            ++m.b_begin[j];
        }
    }
    const size_t nj = m.b_off.size();
    double cache_insert_us = 0;
    size_t prepared_bytes = 0;
    double prepare_us = 0;
    auto trace = [&](double prepared, uint64_t reads, uint64_t bytes, double reader_us, bool ok) {
        unsigned rings = 0;
        for (const auto& r : m.readers) rings += r->ring_active();
        std::fprintf(stderr, "STRATA_PLE_BATCH {\"start_us\":%.0f,\"done_us\":%.0f,\"rows\":%zu,\"cache_hits\":%zu,\"zero_rows\":%zu,"
            "\"missed_occurrences\":%zu,\"straddles\":%zu,\"unique_pages\":%zu,\"reads\":%llu,\"bytes\":%llu,"
            "\"batch_readers\":%zu,\"active_rings\":%u,\"prefix_callback\":%d,\"queue_ms\":%.3f,"
            "\"cache_scan_ms\":%.3f,\"plan_ms\":%.3f,\"reader_ms\":%.3f,\"cache_insert_ms\":%.3f,"
            "\"compact_cache\":%d,\"cache_prepare_ms\":%.3f,\"cache_prepared_bytes\":%zu,"
            "\"cache_rows_before\":%llu,\"cache_rows_after\":%llu,\"resident_hits\":%zu,\"resident_bytes\":%zu,"
            "\"cache_scan_lock_ms\":%.3f,\"cache_insert_lock_ms\":%.3f,"
            "\"scan_minflt\":%ld,\"scan_majflt\":%ld,\"insert_minflt\":%ld,\"insert_majflt\":%ld,"
            "\"borrowed_hits\":%zu,\"donor_busy_rows\":%zu,\"wall_ms\":%.3f,\"ok\":%d}\n",
            entered, now_us(), n, n - nm - zeros, zeros, nm, ne - nm, nj, (unsigned long long) reads, (unsigned long long) bytes,
            m.readers.size(), rings, ready ? 1 : 0, (acquired - entered)/1000, (scanned - acquired)/1000,
            (prepared - scanned)/1000, reader_us/1000, cache_insert_us/1000,
            m.cache.prepare_pages ? 2 : (m.cache.compact ? 1 : 0), prepare_us/1000, prepared_bytes,
            (unsigned long long) cache_before, (unsigned long long) (nj ? m.cache.used : cache_before),
            resident_hits, m.resident ? m.resident->bytes() : size_t(0),
            scan_lock_us/1000, insert_lock_us/1000,
            scan_start.minor < 0 ? -1L : scanned_faults.minor - scan_start.minor,
            scan_start.major < 0 ? -1L : scanned_faults.major - scan_start.major,
            scan_start.minor < 0 ? -1L : insert_minor, scan_start.major < 0 ? -1L : insert_major,
            borrowed_hits, donor_busy, (now_us() - entered)/1000, ok ? 1 : 0);
    };
    m.b_begin.push_back(0);
    m.b_cur.resize(nj);
    for (size_t j = 0, sum = 0; j <= nj; ++j) {   // counts -> starts, and each job's cursor
        const uint32_t c = m.b_begin[j];
        m.b_begin[j] = (uint32_t) sum;
        if (j < nj) m.b_cur[j] = (uint32_t) sum;
        sum += c;
    }
    m.b_uses.resize(ne);
    for (size_t e = 0; e < ne; ++e) m.b_uses[m.b_cur[m.b_job_of[e]]++] = m.b_ent[e];
    if (nj == 0) {
        if (ready) ready(n);
        if (m.batch_trace) trace(now_us(), 0, 0, 0, true);
        return true;
    }
    BatchJobs b;
    b.rows = rows;
    b.out = out_raw;
    b.rb = rb;
    b.table_offset = m.table_offset;
    b.off = m.b_off.data();
    if (!ready) {
        m.b_order.resize(nj);
        std::iota(m.b_order.begin(), m.b_order.end(), 0u);
        std::sort(m.b_order.begin(), m.b_order.end(), [&](uint32_t a, uint32_t c) { return b.off[a] < b.off[c]; });
        b.order = m.b_order.data();
    }
    b.begin = m.b_begin.data();
    b.uses = m.b_uses.data();
    b.n_jobs = nj;
    b.per_group = std::max<size_t>(64, (nj + 47) / 48);   // ~48 steps of `ready`
    const size_t ng = (nj + b.per_group - 1) / b.per_group;
    b.left.reset(new std::atomic<uint32_t>[ng]);
    for (size_t g = 0; g < ng; ++g) b.left[g].store((uint32_t) std::min(b.per_group, nj - g * b.per_group));
    for (auto& r : m.readers) {
        r->lat.clear();
        r->bytes = r->reads = 0;
        r->error.clear();
    }
    const double start = now_us();
    {
        std::lock_guard<std::mutex> lk(m.bmu);
        m.bcur = &b;
        m.bactive = (unsigned) m.readers.size();
        ++m.bgen;
    }
    m.bcv_work.notify_all();
    // With a ready callback the caller must stay available to release the first completed prefix.
    if (m.cache.prepare_pages && !ready) {
        const double prepare_start = m.batch_trace ? now_us() : 0;
        prepared_bytes = m.cache.prepare(size_t(cache_before), std::min(nj, nm));
        if (m.batch_trace) prepare_us = now_us() - prepare_start;
    }
    size_t cached = 0;   // b_missed[0, cached) are in the row cache
    for (size_t g = 0; g < ng; ++g) {
        {
            std::unique_lock<std::mutex> lk(m.bmu);
            m.bcv_done.wait(lk, [&] { return b.left[g].load() == 0 || b.failed.load(); });
        }
        if (b.failed.load()) break;
        const size_t jn = (g + 1) * b.per_group;
        const size_t rows_in = jn < nj ? m.b_uses[m.b_begin[jn]] : n;   // every row before job jn's first is in
        if (m.cache.sets > 0) {   // the rows read so far go to the row cache too, as `finish` puts them
            const double cache_start = m.batch_trace ? now_us() : 0;
            ThreadFaults start_faults;
            if (m.batch_trace) start_faults = ThreadFaults::sample();
            std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
            if (m.threaded) lk.lock();
            if (m.batch_trace) insert_lock_us += now_us() - cache_start;
            for (; cached < nm && m.b_missed[cached] < rows_in; ++cached)
                m.cache.insert(rows[m.b_missed[cached]], out_raw + (size_t) m.b_missed[cached] * rb);
            if (m.batch_trace) {
                const auto end_faults = ThreadFaults::sample();
                insert_minor += end_faults.minor - start_faults.minor;
                insert_major += end_faults.major - start_faults.major;
                cache_insert_us += now_us() - cache_start;
            }
        }
        if (ready) ready(rows_in);
    }
    {
        std::unique_lock<std::mutex> lk(m.bmu);   // no reader may touch `b` after this
        m.bcv_done.wait(lk, [&] { return m.bactive == 0; });
        m.bcur = nullptr;
    }
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.threaded) lk.lock();
    uint64_t batch_reads = 0, batch_bytes = 0;
    double first = m.batch_trace ? now_us() : 0, last = 0;
    for (auto& r : m.readers) {
        for (float us : r->lat) m.record_latency(us);
        batch_bytes += r->bytes;
        batch_reads += r->reads;
        if (m.batch_trace && r->reads) {
            first = std::min(first, r->first_us);
            last = std::max(last, r->last_us);
        }
        if (err.empty() && !r->error.empty()) err = r->error;
    }
    m.stats.bytes += batch_bytes;
    m.stats.reads += batch_reads;
    if (m.batch_trace) trace(start, batch_reads, batch_bytes, std::max(0.0, last - first), !b.failed.load());
    m.stats.dedup_rows += dedup;
    m.stats.wait_us += now_us() - start;
    m.last_read_us = now_us();
    if (b.failed.load()) {
        if (err.empty()) err = "PleReader: a table read failed";
        return false;
    }
    return true;
}

void PleReader::set_keepalive(double period_ms, double window_s) {
    Impl& m = *impl_;
    {
        std::lock_guard<std::mutex> lk(m.mu);
        m.keep_us = m.threaded && period_ms > 0 ? period_ms * 1000.0 : 0.0;
        m.keep_window_us = window_s > 0 ? window_s * 1e6 : 0.0;
    }
    m.cv_work.notify_all();
}

void PleReader::set_injected_delay_us(double delay_us) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->delay_us = delay_us < 0 ? 0 : delay_us;
}
const ReaderStats& PleReader::stats() const { return impl_->stats; }
ReaderStats PleReader::snapshot() const {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.threaded) lk.lock();
    return m.stats;
}
void PleReader::reset_stats() {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.threaded) lk.lock();                     // the worker may be counting a keep-alive read
    m.stats = ReaderStats{};
    m.ring_pos = 0;
}
uint64_t PleReader::cache_capacity() const { return impl_->cache.sets * WAYS; }
uint64_t PleReader::cache_size() const {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lock(m.mu, std::defer_lock);
    if (m.threaded) lock.lock();
    return m.cache.used;
}

}  // namespace strata::ngram
