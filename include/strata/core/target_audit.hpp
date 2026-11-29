#pragma once

#include "strata/core/token_delivery.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::core {

// Four explicit integer fields: two target-vocabulary IDs and the inclusive position range.
// Only short, single-device windows enter this diagnostic. Emit hashes and scores, never prompt data.
class TargetAudit {
public:
    explicit TargetAudit(const char* config, int64_t vocab, size_t residual_floats) {
        int read = 0;
        enabled = config && std::sscanf(config, "%d,%d,%d,%d%n", &id_[0], &id_[1], &lo_, &hi_, &read) == 4 &&
            config[read] == 0 && id_[0] >= 0 && id_[0] < vocab && id_[1] >= 0 && id_[1] < vocab &&
            id_[0] != id_[1] && lo_ >= 0 && hi_ >= lo_ && hi_ < 512;
        if (enabled) residual_.resize(residual_floats);
    }
    bool enabled = false;
    bool at(int64_t pos) const { return enabled && pos >= lo_ && pos <= hi_; }

    bool row(Verifier& verify, const char* path, int slot, int64_t pos, int width, int row, int group, int index,
             int32_t picked, const std::vector<int32_t>& history, const int32_t* fed) {
        if (!at(pos)) return true;
        uint64_t prefix = TokenDelivery::initial;
        for (auto id : history) prefix = TokenDelivery::add_id(prefix, id);
        for (int i = 0; i <= index; ++i) prefix = TokenDelivery::add_id(prefix, fed[i]);
        float a = 0, b = 0;
        if (!verify.copy_logit(row,id_[0],a) || !verify.copy_logit(row,id_[1],b) ||
            cudaMemcpy(residual_.data(), verify.final_R_all() + (size_t) row * residual_.size(),
                       residual_.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        uint64_t residual = TokenDelivery::initial;
        for (auto v : residual_) { uint32_t word; std::memcpy(&word, &v, 4); residual = (residual ^ word) * 1099511628211ull; }
        std::fprintf(stderr,"strata target_audit path=%s slot=%d pos=%lld width=%d row=%d group=%d index=%d "
            "prefix=%016llx residual=%016llx a=%.9g b=%.9g winner=%c\n",
            path,slot,(long long)pos,width,row,group,index,(unsigned long long)prefix,(unsigned long long)residual,
            (double)a,(double)b,picked==id_[0]?'a':picked==id_[1]?'b':'x');
        return true;
    }
    // A completed handoff, before either side can append. Compare every state byte affecting the next
    // target row, including authoritative and resident K/V. Memory use is bounded independently of GDN size.
    bool transfer(const char* direction, int slot, const SessionState& from, const SessionState& to,
                  const ModelGeometry& g, int64_t pos, std::string& err) {
        if (!check_state_ || !at(pos)) return true;
        ConversationStateSizes sizes{};
        if (!conversation_session_sizes(g,from,sizes,err)) return false;
        constexpr size_t chunk = 1U << 20;
        std::vector<uint8_t> a(chunk), b(chunk);
        bool gdn = true, ple = true, idx = true, src_kv = true, dst_kv = true;
        bool src_live = true, dst_live = true;
        auto compare = [&](const void* src, const void* dst, size_t bytes, bool& same) {
            for (size_t i = 0; i < bytes; i += chunk) {
                const size_t n = std::min(chunk,bytes-i);
                if (cudaMemcpy(a.data(),(const uint8_t*)src+i,n,cudaMemcpyDefault) != cudaSuccess ||
                    cudaMemcpy(b.data(),(const uint8_t*)dst+i,n,cudaMemcpyDefault) != cudaSuccess) {
                    err = "target audit could not read slot state"; return false;
                }
                same = same && std::memcmp(a.data(),b.data(),n) == 0;
            }
            return true;
        };
        if (!compare(from.gdn_state,to.gdn_state,sizes.gdn,gdn) ||
            (from.ple_hist && !compare(from.ple_hist,to.ple_hist,sizes.ple,ple))) return false;
        ple = ple && from.ple_prev[0] == to.ple_prev[0] && from.ple_prev[1] == to.ple_prev[1];
        for (int j = 0; j < from.qsa_alloc; ++j) {
            const auto& src = from.qsa_states[from.qsa_ord0 + j];
            const auto& dst = to.qsa_states[to.qsa_ord0 + j];
            if (!compare(src.idx_tail,dst.idx_tail,sizes.tail,idx) || !compare(src.idx_dead,dst.idx_dead,sizes.dead,idx) ||
                !compare(src.idx_block_pos,dst.idx_block_pos,sizes.block_pos,idx)) return false;
            ConversationKv kv;
            uint64_t hash = 0;
            if (!conversation_kv_save(kv,src,g,pos,true,err)) return false;
            auto check_kv = [&](const QsaState& state, bool& pages_equal, bool& committed_equal) {
                std::string why;
                if (conversation_kv_verify(kv,state,g,pos,true,hash,why)) return;
                pages_equal = false;
                if (!conversation_kv_verify(kv,state,g,pos,true,hash,why,ResidentKvExtent::committed_tokens))
                    committed_equal = false;
            };
            check_kv(src,src_kv,src_live);
            check_kv(dst,dst_kv,dst_live);
        }
        std::fprintf(stderr,"strata target_state direction=%s slot=%d pos=%lld gdn=%d ple=%d index=%d source_kv=%d destination_kv=%d "
                            "source_kv_committed=%d destination_kv_committed=%d\n",
                     direction,slot,(long long)pos,(int)gdn,(int)ple,(int)idx,(int)src_kv,(int)dst_kv,
                     (int)src_live,(int)dst_live);
        return true;
    }
private:
    int id_[2]{}, lo_ = 0, hi_ = -1;
    bool check_state_ = [] { const char* v = std::getenv("STRATA_TARGET_AUDIT_STATE"); return v && std::strcmp(v,"1")==0; }();
    std::vector<float> residual_;
};

} // namespace strata::core
