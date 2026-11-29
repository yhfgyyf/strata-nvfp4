#pragma once

#include <cstdint>

namespace strata::prefill::mmq {

// GU writes through the global route ids with row stride gu_width. Move its base
// so the first result of this group lands at its first future DOWN row. All GU
// reads finish on the compute stream before DOWN overwrites this group's rows.
inline bool down_scratch_offset(int64_t first, int64_t rows, int64_t total,
                                int64_t gu_width, int64_t down_width, int64_t& offset) {
    if (first < 0 || rows <= 0 || first > total || rows > total - first ||
        gu_width <= 0 || gu_width > down_width || total > INT64_MAX / down_width) return false;
    offset = first * (down_width - gu_width);
    return true;
}

}  // namespace strata::prefill::mmq
