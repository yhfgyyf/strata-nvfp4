#pragma once

namespace strata::kernels {

// Per row, permute the 32 FP32 shared-memory columns of the QK partials and softmax probabilities.
// Keep bits 0,1 of the head row and duplicate bits 1,2 into bits 3,4. This separates the banks for
// all three warp layouts: (head, two adjacent cells), (head, four cells), and (head, groups of four).
template <bool Swizzled>
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
inline constexpr int qsa_i8v3_shared_col(int row, int cell) {
    if constexpr (Swizzled) return cell ^ ((row & 3) | ((row & 6) << 2));
    return cell;
}

}  // namespace strata::kernels
