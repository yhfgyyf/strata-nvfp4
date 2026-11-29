#include "strata/prefill/pair_wave.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::prefill;
using Lanes = std::array<int64_t, 2>;
using Rows = std::vector<uint64_t>;
constexpr int layers = 12;

static void require(bool valid) { if (!valid) std::abort(); }

// A different state for every layer and slot. The position, previous output and prior
// state all influence the next result; a permutation, dropped row or state bleed changes it.
struct Forward {
    Lanes start, lengths, first_tap;
    std::array<std::array<uint64_t, layers>, 2> state{};
    Rows taps;
    std::vector<bool> wrote;
    Forward(Lanes start, Lanes lens, Lanes first) : start(start), lengths(lens), first_tap(first),
        taps((size_t) (lens[0] + lens[1]) * layers), wrote(taps.size()) {}

    void run(Rows& r, Lanes pos, Lanes count, int begin, int end) {
        for (int l = begin; l < end; ++l) {
            int64_t tap_base = 0, row = 0;
            for (int s = 0; s < 2; ++s) {
                auto& h = state[s][l];
                const auto dest = pair_tap_range(pos[s], count[s], start[s], lengths[s], first_tap[s], tap_base, true);
                for (int64_t t = 0; t < count[s]; ++t, ++row) {
                    h = h * UINT64_C(11400714819323198485) + r[row] * 17 + pos[s] + t + l + 1;
                    r[row] = h ^ (r[row] >> 7);
                    if (t >= dest.skip) {
                        const size_t i = (size_t) (dest.base + t - dest.skip) * layers + l;
                        require(i < wrote.size() && !wrote[i]);
                        wrote[i] = true;
                        taps[i] = r[row];
                    }
                }
                tap_base += dest.lane_rows;
            }
        }
    }
};

static void trial(Lanes len, int64_t nfront, Lanes first, int depth) {
    PairWaveLayout w;
    require(pair_wave_layout(len[0], len[1], nfront, w));
    const Lanes pos{137, 29}, backpos{pos[0] + w.front[0], pos[1] + w.front[1]};
    Forward full(pos, len, first), split(pos, len, first);
    Rows tokens((size_t) (len[0] + len[1]));
    for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = i * 23 + 41;
    Rows reference = tokens;
    full.run(reference, pos, len, 0, layers);

    Rows arena(tokens.size()), sorted(tokens.size());
    std::copy_n(tokens.begin(), w.front[0], arena.begin());
    std::copy_n(tokens.begin() + len[0], w.front[1], arena.begin() + w.front[0]);
    split.run(arena, pos, w.front, 0, depth);
    std::copy_n(arena.begin(), nfront, arena.end() - nfront);
    std::copy_n(tokens.begin() + w.front[0], w.back[0], arena.begin());
    std::copy_n(tokens.begin() + len[0] + w.front[1], w.back[1], arena.begin() + w.back[0]);
    split.run(arena, backpos, w.back, 0, depth);
    for (const auto& s : w.join) std::copy_n(arena.begin() + s.from, s.rows, sorted.begin() + s.to);
    split.run(sorted, pos, len, depth, layers);
    require(sorted == reference && split.state == full.state && split.taps == full.taps && split.wrote == full.wrote);
}

int main() {
    for (Lanes counts : {Lanes{2, 2}, {2, 111}, {111, 2}, {31, 95}, {100, 100}, {113, 25}})
        for (int64_t f = 2; f <= (counts[0] + counts[1]) / 2; ++f)
            for (int d : {2, 5, 8, 11})
                for (Lanes t : {Lanes{0, INT64_MAX}, {INT64_MAX, 0}, {143, 42}, {0, 0}, {INT64_MAX, INT64_MAX}})
                    trial(counts, f, t, d);
    PairWaveLayout w;
    for (Lanes counts : {Lanes{16874,28536}, {28026,28394}, {32769,32767}})
        require(pair_wave_layout(counts[0], counts[1], 8192, w));
    require(!pair_wave_layout(1, 2, 2, w) && !pair_wave_layout(10, 11, 1, w) && !pair_wave_layout(10, 11, 11, w));
    require(pair_tap_range(5, 8, 0, 20, 1, 7, false).count == 0);
    std::puts("pair_wave_test: residual order, immutable prefixes, both causal states and absolute tap rows passed");
}
