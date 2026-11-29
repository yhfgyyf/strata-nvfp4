// Unlocked SM89 FP8 E4M3 -> FP32 QMMA.16832 NVFP4 MMQ gate/up with token row table.
#include "common.cuh"
#include <cuda_fp8.h>

#undef BLACKWELL_MMA_AVAILABLE
#define blackwell_mma_available(cc) false
#define STRATA_MMQ_XPTR 1
#define STRATA_MMQ_YPIPE 1
#define STRATA_MMQ_YROWS 1
#define STRATA_MMQ_NVFP4_FP8 1
#define mul_mat_q_switch_J strata_w4a8_rows_fp8_switch_J
#define mul_mat_q_case strata_w4a8_rows_fp8_case
#include "mmq_vendor/mmq.cuh"

namespace strata::prefill::mmq {
void run_w4a8_rows_fp8(ggml_backend_cuda_context& ctx, const mmq_args& args, cudaStream_t stream,
                       const void* const* weights, int experts, const int32_t* token_rows) {
    strata_mmq_xptr pointers{};
    for (int e = 0; weights && e < experts; ++e) pointers.p[e] = static_cast<const char*>(weights[e]);
    pointers.yrows = token_rows;
    strata_mmq_xp_host = pointers;
    strata_w4a8_rows_fp8_switch_J<GGML_TYPE_NVFP4, false>(ctx, args, stream);
    strata_mmq_xp_host = {};
}
}  // namespace strata::prefill::mmq
