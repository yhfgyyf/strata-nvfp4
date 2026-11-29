#pragma once

#include "strata/core/session.hpp"
#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace strata::core {

// Keep the scalar verifier's scratch, PLE reader and weights. Only the mutable sequence state
// changes address, and its host n-gram history is committed back to its owner on unbind.
inline void slot_tail_session_view(SessionState& view, const SessionState& main, const SessionState& slot) {
    view = main;
    view.qsa_states = slot.qsa_states;
    view.owned_qsa_states = slot.owned_qsa_states;
    view.gdn_state = slot.gdn_state;
    view.ple_hist = view.ple.hist = slot.ple_hist;
    std::copy_n(slot.ple_prev, 2, view.ple_prev);
    view.ple.prev = view.ple_prev;
    view.ple.token = &view.ple_token;
}

inline bool paired_slot_tail_matches(int admitted, int source, std::span<const int64_t> prompt,
                                     std::span<const int32_t> primed, std::span<const int32_t> suffix) {
    return admitted >= 0 && admitted == source && !primed.empty() && !suffix.empty() && suffix.size() <= 6 &&
        primed.size() <= prompt.size() && prompt.size() - primed.size() == suffix.size() &&
        std::equal(primed.begin(), primed.end(), prompt.begin()) &&
        std::equal(suffix.begin(), suffix.end(), prompt.begin() + primed.size());
}

// The measured chat template either has no remaining turn fence or has its only fence one row
// after the primed prefix. No root/message cut can then fall strictly inside the remaining tail.
inline unsigned paired_slot_tail_windows(std::span<const int32_t> suffix, int64_t turn_token, int width) {
    if (suffix.empty() || suffix.size() > 6 || width < 1 || width > 8) return 0;
    const int n = (int) suffix.size();
    for (int i = 2; i < n; ++i) if (suffix[i] == turn_token) return 0;
    const int fence = n > 1 && suffix[1] == turn_token ? 1 : 0;
    int remaining = n - 1 - fence;
    unsigned rows = 1u << 1; // last prompt token always uses the scalar head
    while (remaining > 0) {
        const int count = std::min(remaining, width);
        rows |= 1u << count;
        remaining -= count;
    }
    return rows;
}

// The main session holds the recurrent state, all mutable K/V bytes, and its original checkpoints.
// Completed pages/pooled rows are immutable while this slot appends. A rewind or reuse must resolve
// this reference first. A cold or different full restore can simply replace the entire main session.
struct DeferredSlotPrefix {
    int slot = -1;
    std::vector<int32_t> ids;

    void discard() { slot = -1; ids.clear(); }
    void publish(int source, std::span<const int32_t> tokens) {
        ids.assign(tokens.begin(), tokens.end());
        slot = source;
    }
    template<class Copy> bool resolve(Copy copy) {
        if (slot < 0) return true;
        if (!copy(slot, ids)) return false;
        discard();
        return true;
    }
};

} // namespace strata::core
