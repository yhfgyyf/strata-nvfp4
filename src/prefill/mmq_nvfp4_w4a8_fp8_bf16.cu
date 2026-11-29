// Unlocked SM89 FP8 E4M3 -> FP32 QMMA.16832 NVFP4 MMQ with BF16 output (DOWN -> Dm_bf16).
#include "common.cuh"
#include <cuda_fp8.h>
#include <cuda_bf16.h>

#undef BLACKWELL_MMA_AVAILABLE
#define blackwell_mma_available(cc) false
#define STRATA_MMQ_XPTR 1
#define STRATA_MMQ_YPIPE 1
#define STRATA_MMQ_NVFP4_FP8 1
#define STRATA_MMQ_DST_BF16 1
#define mul_mat_q_switch_J strata_w4a8_fp8_bf16_mul_mat_q_switch_J
#define mul_mat_q_case strata_w4a8_fp8_bf16_mul_mat_q_case
#include "mmq_vendor/mmq.cuh"

DECL_MMQ_CASE(GGML_TYPE_NVFP4);

namespace strata::prefill::mmq {
void run_nvfp4_w4a8_fp8_bf16(ggml_backend_cuda_context& ctx, const mmq_args& a, cudaStream_t s, const void* const* w, int n) {
    strata_mmq_xptr xp{};
    for (int i = 0; w != nullptr && i < n; ++i) xp.p[i] = (const char*) w[i];
    strata_mmq_xp_host = xp;
    strata_w4a8_fp8_bf16_mul_mat_q_case<GGML_TYPE_NVFP4>(ctx, a, s);
    strata_mmq_xp_host = strata_mmq_xptr{};
}
}  // namespace strata::prefill::mmq
