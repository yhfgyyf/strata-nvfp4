#pragma once

#include <atomic>
#include <chrono>
#include <future>
#include <string>
#include <system_error>

namespace strata::prefill {

// The caller owns the decoder, its slot mutations and output. The prompt worker
// calls quiesce before it touches a shared checkpoint/callback. A failed worker
// may return early. In every case both tasks are joined before the cache is reclaimed.
template<class RunPrompt, class Active, class Step>
bool run_with_peer(RunPrompt run, Active active, Step step, std::string& err) {
    std::atomic<bool> finishing{false};
    std::promise<void> release;
    auto permit = release.get_future();
    auto quiesce = [&] {
        finishing.store(true, std::memory_order_release);
        permit.wait();
    };
    std::string prompt_err;
    std::future<bool> job;
    try {
        job = std::async(std::launch::async, [&] { return run(quiesce, true, prompt_err); });
    } catch (const std::system_error&) {
        return run([] {}, false, err);
    }
    bool peer_ok = true;
    try {
        while (!finishing.load(std::memory_order_acquire) && active() &&
               job.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            if (!step(err)) { peer_ok = false; break; }
        }
    } catch (const std::exception& e) {
        err = e.what();
        peer_ok = false;
    } catch (...) {
        err = "concurrent slot processing failed";
        peer_ok = false;
    }
    release.set_value();
    auto prompt_failed = [&](const std::string& why) {
        if (peer_ok || err.empty()) err = why;
        else if (!why.empty()) err += "; concurrent prompt: " + why;
    };
    try {
        const bool prompt_ok = job.get();
        if (!prompt_ok) prompt_failed(prompt_err);
        return peer_ok && prompt_ok;
    } catch (const std::exception& e) {
        prompt_failed(e.what());
    } catch (...) {
        prompt_failed("concurrent prompt processing failed");
    }
    return false;
}

} // namespace strata::prefill
