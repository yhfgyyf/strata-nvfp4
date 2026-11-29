#pragma once

namespace strata::core {

// The fused-output graph and every slot or speculative pipeline window leave
// GDN recurrence and convolution history for their explicit commit.
constexpr bool verify_inline_commit(int rows, bool batch, bool pipeline, bool fused_output,
                                    bool one_token_commit) {
    return rows == 1 && !batch && !pipeline && !fused_output && one_token_commit;
}

}  // namespace strata::core
