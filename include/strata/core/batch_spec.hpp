#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::core {

// One anchor per live slot; each contiguous group may use an equal share of the
// remaining verify rows. Output and context bounds include the final target pick.
inline int batch_draft_budget(int capacity, int active, int ordinal, int cap,
                              int64_t remaining, int64_t position, int64_t context) {
    if (active <= 0 || active > capacity || ordinal < 0 || ordinal >= active) return 0;
    const int spare = capacity - active;
    int64_t n = spare / active + (ordinal < spare % active ? 1 : 0);
    n = std::min<int64_t>(n, cap);
    n = std::min(n, remaining - 1);
    n = std::min(n, context - position - 2);
    return (int) std::max<int64_t>(0, n);
}

template<class IsEos>
inline int batch_accepted_rows(const int32_t* tokens, const int32_t* picked, int rows,
                               int64_t remaining, int64_t position, int64_t context,
                               bool cancelled, IsEos is_eos) {
    if (rows <= 0 || remaining <= 0) return 0;
    int keep = 1;
    while (keep < rows && picked[keep - 1] == tokens[keep] && !cancelled &&
           !is_eos(picked[keep - 1]) && keep + 1 <= remaining && position + keep + 2 <= context)
        ++keep;
    return keep;
}

} // namespace strata::core
