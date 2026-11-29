// SM89 W4A8 gate/up with one Q8_1 row per original token. Strata's MMQ row-table
// loader resolves each routed tile row before the usual cp.async and integer dot.
#include "common.cuh"

#undef BLACKWELL_MMA_AVAILABLE
#define blackwell_mma_available(cc) false
#define STRATA_MMQ_XPTR 1
#define STRATA_MMQ_YPIPE 1
#define STRATA_MMQ_YROWS 1
#define mul_mat_q_switch_J strata_w4a8_rows_switch_J
#define mul_mat_q_case strata_w4a8_rows_case
#include "mmq_vendor/mmq.cuh"

namespace strata::prefill::mmq {

bool w4a8_rows_supported() {
    const auto& info = ggml_cuda_info();
    if (info.device_count != 1 || info.devices[0].cc != GGML_CUDA_CC_ADA_LOVELACE) return false;
    const auto& device = info.devices[0];
    for (int j = 8; j <= 128; j += 8) {
        const auto config = ggml_cuda_mmq_get_config(GGML_TYPE_NVFP4, j, false, device.cc);
        if (config.type != GGML_TYPE_COUNT && mmq_get_nbytes_shared(config, device.cc) <= device.smpbo) return true;
    }
    return false;
}

void run_w4a8_rows(ggml_backend_cuda_context& ctx, const mmq_args& args, cudaStream_t stream,
                   const void* const* weights, int experts, const int32_t* token_rows) {
    strata_mmq_xptr pointers{};
    for (int e = 0; weights && e < experts; ++e) pointers.p[e] = static_cast<const char*>(weights[e]);
    pointers.yrows = token_rows;
    strata_mmq_xp_host = pointers;
    // Only gate/up (1280 output features) enters here, so no partial weight-row tile.
    strata_w4a8_rows_switch_J<GGML_TYPE_NVFP4, false>(ctx, args, stream);
    strata_mmq_xp_host = {};
}

}  // namespace strata::prefill::mmq
