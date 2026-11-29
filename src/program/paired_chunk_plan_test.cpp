#include "strata/program/paired_chunk_plan.hpp"
#include "strata/prefill/prompt_suffix.hpp"
#include "strata/prefill/peer_work.hpp"

#include <cstdio>
#include <cstdlib>

using Ends = std::array<int64_t, 2>;
using Cuts = std::array<std::vector<int64_t>, 2>;

static void verify(Ends lengths, Cuts cuts, int64_t cap) {
    auto plan = strata::program::paired_chunk_plan(lengths, cuts, cap);
    if (plan.empty() || plan.back() != lengths) std::abort();
    Ends p{};
    for (const auto& e : plan) {
        if (e[0] <= p[0] || e[1] <= p[1] || e[0] - p[0] + e[1] - p[1] > cap) std::abort();
        p = e;
    }
    for (int i = 0; i < 2; ++i) for (auto cut : cuts[i])
        if (std::none_of(plan.begin(), plan.end(), [&](const Ends& e) { return e[i] == cut; })) std::abort();
}

static void test_concurrent_slot() {
    using strata::prefill::run_with_peer;
    std::string error;
    for (bool peer_success : {true, false}) {
        std::promise<void> window_started;
        auto started = window_started.get_future();
        std::promise<void> prompt_computing;
        auto computing = prompt_computing.get_future();
        std::atomic<bool> in_window{false}, callback_ran{false};
        int emitted = 0;
        auto prompt = [&](const auto& quiesce, bool background, std::string&) {
            if (!background) std::abort();
            started.wait();
            if (!in_window.load()) std::abort();
            prompt_computing.set_value();
            quiesce();
            if (in_window.load()) std::abort();
            callback_ran.store(true);
            return true;
        };
        auto slot = [&](std::string& err) {
            in_window.store(true);
            window_started.set_value();
            computing.wait();
            if (callback_ran.load()) std::abort();
            in_window.store(false);
            ++emitted;
            if (!peer_success) err = "slot failure";
            return peer_success;
        };
        if (run_with_peer(prompt, [&] { return !emitted; }, slot, error) != peer_success ||
            emitted != 1 || !callback_ran.load() || (!peer_success && error != "slot failure")) std::abort();
    }
    if (run_with_peer([](const auto&, bool, std::string& e) { e = "early prompt failure"; return false; },
                      [] { return false; }, [](std::string&) { std::abort(); return false; }, error) ||
        error != "early prompt failure") std::abort();
    std::promise<void> stopped;
    auto cancelled = stopped.get_future();
    auto prompt_error = [&](const auto&, bool, std::string& e) {
        cancelled.wait();
        e = "expert upload failed";
        return false;
    };
    auto stop_slot = [&](std::string& e) {
        stopped.set_value();
        e = "cancelled";
        return false;
    };
    if (run_with_peer(prompt_error, [] { return true; }, stop_slot, error) ||
        error != "cancelled; concurrent prompt: expert upload failed") std::abort();
}

int main() {
    test_concurrent_slot();
    Ends a{16874,28536}, b{28536,16874}, near{28026,28394}, huge{16384,90000};
    if (strata::program::paired_short_first(a, 1024, 65536) != 1 || a != Ends{16874,1024} ||
        strata::program::paired_short_first(b, 1024, 65536) != 0 || b != Ends{1024,16874} ||
        strata::program::paired_short_first(near, 1024, 65536) >= 0 || near != Ends{28026,28394} ||
        strata::program::paired_short_first(huge, 1024, 65536) >= 0) std::abort();
    const int64_t ids[] = {9, 4, 6, 2, 1, 7, 5, 3};
    strata::prefill::PromptSuffix suffix(ids, 2, 8, 1);
    std::promise<void> second, resume;
    auto resume_fut = resume.get_future();
    int tile = 0;
    suffix.start(2, [&](const int32_t* in, int64_t n, std::array<int32_t, 2> prev, uint8_t* out) {
        if (++tile == 2) { second.set_value(); resume_fut.wait(); }
        if (tile == 3) return false;  // these undelivered rows must fall back
        for (int64_t i = 0; i < n; ++i) {
            out[i] = (uint8_t) (prev[0]*5 + prev[1]*3 + in[i]);
            prev = {prev[1], in[i]};
        }
        return true;
    });
    second.get_future().wait();
    uint8_t out[6]{};
    const int32_t p[]{9,4}, p2[]{4,6}, wrong[]{2,3};
    if (!suffix.pending(4, 2) || suffix.pending(2, 2) || suffix.covers(1, 2) ||
        !suffix.matches(ids+2, 2, 2, p) || suffix.matches(ids+3, 2, 2, p) ||
        suffix.matches(ids+2, 2, 2, wrong) || suffix.matches(ids+2, 2, 4, p) ||
        !suffix.copy(ids+2, 2, 2, p, out) || out[0] != 63 || out[1] != 40 ||
        suffix.copy(ids+3, 2, 2, p, out) || suffix.copy(ids+2, 2, 2, wrong, out)) std::abort();
    resume.set_value();
    suffix.wait(2, 6);
    if (!suffix.copy(ids+3, 3, 3, p2, out) || out[0] != 40 || out[1] != 37 || out[2] != 20 ||
        suffix.pending(6, 2) || suffix.copy(ids+6, 6, 2, p, out)) std::abort();
    for (int64_t cap : {1024, 4096, 8192, 16384, 32768}) {
        verify({28541, 16920}, {}, cap);
        verify({28541, 16920}, Cuts{{{2048,15000}, {3021,14539}}}, cap);
        verify({65135, 9351}, Cuts{{{8192, 16384, 26000, 31248}, {8192}}}, cap);
        verify({16923, 18017}, Cuts{{{6144, 16400}, {6144, 16998}}}, cap);
    }
    if (!strata::program::paired_chunk_plan({100,50}, Cuts{{{101},{}}}, 128).empty()) std::abort();
    if (!strata::program::paired_chunk_plan({2,1024}, {}, 128).empty()) std::abort();
    std::puts("paired_chunk_plan_test: different lengths, exact cuts, capacity and invalid layouts passed");
}
