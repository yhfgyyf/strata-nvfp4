#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/lazy_host_kv.hpp"
#include "strata/core/paired_slot_tail.hpp"
#include "strata/kernels/kv_q4.hpp"
#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <cstdlib>
#include <limits>
#include <vector>

using namespace strata::core;
using namespace strata::kernels;

#ifdef STRATA_TEST_CUDA_MOCK
extern "C" void strata_test_fail_register_after(int count);
#endif

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
void cuda_check(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); std::exit(1); }
}
struct Fixture {
    ModelGeometry g;
    QsaState state;
    std::vector<void*> device, host;
    std::array<void*,5> sources{};
    std::array<size_t,5> sizes{};

    template<class T> void alloc(T*& p, size_t n, bool pinned = false) {
        if (!n) return;
        void* raw = nullptr;
        if (pinned) {
            cuda_check(cudaHostAlloc(&raw, n, cudaHostAllocMapped));
            host.push_back(raw);
            void* mapped = nullptr;
            cuda_check(cudaHostGetDevicePointer(&mapped, raw, 0));
            p = static_cast<T*>(mapped);
        } else {
            cuda_check(cudaMalloc(&raw, n)); device.push_back(raw); p = static_cast<T*>(raw);
        }
    }
    Fixture(int fmt, int mode, int64_t pages = 24, bool lazy = false) {
        auto& st = state;
        st.kv_mode = mode; st.kv_int8 = fmt==kKvInt8; st.kv_q4 = fmt==kKvQ4; st.kv_hybrid = fmt==3;
        st.n_pages = pages; st.n_slots = mode ? 4 : st.n_pages;
        st.max_cells = st.n_pages * 4; st.idx_pooled_rows = mode==2 ? 2 : st.max_cells/4+2;
        const size_t per = fmt==kKvQ4 ? kv_q4_bytes_per_head((int)g.head_dim) : g.head_dim*((st.kv_int8 || st.kv_hybrid) ? 1:2);
        const size_t rows = st.max_cells*g.n_head_kv, slot_rows = st.n_slots*4*g.n_head_kv;
        sizes = {rows*per, rows*per, fmt==kKvInt8 ? rows*(g.head_dim/64)*2:0,
                 fmt==kKvInt8 ? rows*(g.head_dim/64)*2:0, (size_t)st.idx_pooled_rows*g.idx_key_dim*4};
        if (fmt==3) {
            sizes = {rows*per, rows*kv_q4_bytes_per_head((int)g.head_dim), rows*(g.head_dim/64)*2, 0,
                     (size_t)st.idx_pooled_rows*g.idx_key_dim*4};
            alloc(st.k_q,sizes[0]); alloc(st.v_q4,sizes[1]); alloc(st.k_scale,sizes[2]);
            sources[0]=st.k_q; sources[1]=st.v_q4; sources[2]=st.k_scale;
        } else if (fmt==kKvQ4) {
            alloc(st.k_q4,slot_rows*per); alloc(st.v_q4,slot_rows*per);
            if (mode) {alloc(st.host.k_q4,sizes[0],true); alloc(st.host.v_q4,sizes[1],true);}
            sources[0]=mode?st.host.k_q4:st.k_q4; sources[1]=mode?st.host.v_q4:st.v_q4;
        } else if (fmt==kKvInt8) {
            alloc(st.k_q,slot_rows*per); alloc(st.v_q,slot_rows*per);
            alloc(st.k_scale,slot_rows*(g.head_dim/64)*2); alloc(st.v_scale,slot_rows*(g.head_dim/64)*2);
            if (lazy) {
                std::string error;
                st.lazy_host = std::make_shared<LazyHostKv>();
                check(st.lazy_host->open(st.max_cells, g.n_head_kv, g.head_dim, st.host, error),
                      "open lazy fixture host pools");
            } else if (mode) {
                alloc(st.host.k_q,sizes[0],true); alloc(st.host.v_q,sizes[1],true);
                alloc(st.host.k_scale,sizes[2],true); alloc(st.host.v_scale,sizes[3],true);
            }
            sources[0]=mode?st.host.k_q:st.k_q; sources[1]=mode?st.host.v_q:st.v_q;
            sources[2]=mode?st.host.k_scale:st.k_scale; sources[3]=mode?st.host.v_scale:st.v_scale;
        } else {
            alloc(st.k_pool,slot_rows*per); alloc(st.v_pool,slot_rows*per);
            if (mode) {alloc(st.host.k_pool,sizes[0],true); alloc(st.host.v_pool,sizes[1],true);}
            sources[0]=mode?st.host.k_pool:st.k_pool; sources[1]=mode?st.host.v_pool:st.v_pool;
        }
        alloc(st.idx_pooled,sizes[4]); sources[4]=st.idx_pooled;
        alloc(st.page_table,st.n_pages*4);
        if (mode==1) {
            auto& m=st.map;
            m.page_table=st.page_table; m.n_blocks=st.n_pages; m.n_slots=st.n_slots;
            alloc(m.slot_block,st.n_slots*4); alloc(m.slot_stamp,st.n_slots*4); alloc(m.slot_ref,st.n_slots*4);
            alloc(m.miss_block,st.n_slots*4); alloc(m.miss_slot,st.n_slots*4); alloc(m.ctl,kKvCtlInts*4);
        } else if (mode==2) {
            kv_ring_table(st.page_table,st.n_pages,st.n_slots,nullptr);
        }
    }
    void fill(uint8_t salt) {
        for (size_t i=0;i<sources.size();++i) {
            std::vector<uint8_t> data(sizes[i]);
            for (size_t j=0;j<data.size();++j) data[j]=(uint8_t)(salt+i*31+j*7+j/257);
            if (!data.empty()) cuda_check(cudaMemcpy(sources[i],data.data(),data.size(),cudaMemcpyDefault));
        }
    }
    void fill_after(uint8_t salt, int64_t first_dirty) {
        for (size_t i=0;i<sources.size();++i) {
            const size_t offset = i == 4 ? size_t(first_dirty/4)*g.idx_key_dim*4
                                         : (sizes[i]/size_t(state.max_cells))*size_t((first_dirty/4)*4);
            if (sizes[i] > offset)
                cuda_check(cudaMemset(static_cast<uint8_t*>(sources[i])+offset, salt, sizes[i]-offset));
        }
    }
    ~Fixture() { for (void* p:device) cudaFree(p); for (void* p:host) cudaFreeHost(p); }
};
bool equal(const ConversationKv& a,const ConversationKv& b) {
    return a.k==b.k && a.v==b.v && a.k_scale==b.k_scale && a.v_scale==b.v_scale && a.pooled==b.pooled;
}

void lazy_snapshot_cases() {
    constexpr int64_t tokens = 9001;
    constexpr int64_t short_tokens = 13;
    constexpr int64_t cells = (tokens + 3) / 4 * 4;
    Fixture src(kKvInt8, 1, 3072, true), dst(kKvInt8, 1, 3072, true);
    std::string error;
#ifdef STRATA_TEST_CUDA_MOCK
    {
        std::array<QsaState, 2> layers;
        layers[0].lazy_host = src.state.lazy_host;
        layers[1].lazy_host = dst.state.lazy_host;
        SessionState session;
        session.max_cells = src.state.max_cells;
        session.qsa_alloc = 2;
        session.qsa_states = layers.data();
        const auto before = qsa_kv_host_bytes();
        strata_test_fail_register_after(11);  // first layer finished growth; second layer is partly pinned
        check(!session_ensure_host_kv(session, 0, tokens, error), "late-layer OOM fails request admission");
        check(qsa_kv_host_bytes() == before && layers[0].lazy_host->covered() == LazyHostKv::band_cells &&
              layers[1].lazy_host->covered() == LazyHostKv::band_cells, "OOM rolls back all layers of the session");
        check(session_ensure_host_kv(session, 0, tokens, error), "retry session admission after OOM");
    }
#endif
    check(qsa_host_ensure(src.state, tokens, error), "commit three source bands");
    const size_t codes = src.g.n_head_kv * src.g.head_dim;
    const std::array<size_t, 4> stride{codes, codes, codes / 32, codes / 32};
    for (size_t part = 0; part < stride.size(); ++part) {
        auto* bytes = static_cast<uint8_t*>(src.sources[part]);
        for (size_t j = 0; j < size_t(cells) * stride[part]; ++j)
            bytes[j] = static_cast<uint8_t>(31 * part + j * 7 + j / 257);
    }
    cuda_check(cudaMemset(src.state.idx_pooled, 81, src.sizes[4]));
    ConversationKv image, small;
    check(conversation_kv_save(image, src.state, src.g, tokens, true, error), "capture long lazy source");
    check(conversation_kv_save(small, src.state, src.g, short_tokens, true, error), "capture short lazy source");
    check(conversation_kv_copy(src.state, dst.state, src.g, tokens, true, error), "copy long lazy slot");
    check(conversation_kv_copy(src.state,dst.state,src.g,tokens,true,error,SlotCopyPart::mutable_tail) &&
          conversation_kv_copy(src.state,dst.state,src.g,tokens,true,error,SlotCopyPart::immutable_prefix),
          "split lazy copy spans registered codes and scales bands at their own byte offsets");
    uint64_t fingerprint = 0;
    check(conversation_kv_verify(image, dst.state, dst.g, tokens, true, fingerprint, error),
          "verify all copied codes, scales and index bytes");
    SessionKvSource reader;
    check(conversation_kv_source(reader, dst.state, dst.g, tokens, true, error), "build live lazy disk reader");
    const std::array<const ConversationBuffer*, 4> buffers{&image.k, &image.v, &image.k_scale, &image.v_scale};
    for (size_t part = 0; part < stride.size(); ++part) {
        const size_t offset = size_t(LazyHostKv::band_cells) * stride[part] - 13;
        std::array<uint8_t, 41> actual{}, expected{};
        check(reader.read(part, offset, actual.data(), actual.size()) &&
              buffers[part]->read(expected.data(), offset, expected.size()) && actual == expected,
              "unaligned disk read crosses a CUDA band");
    }
    check(conversation_kv_restore(small, dst.state, dst.g, short_tokens, true, error) &&
          dst.state.lazy_host->covered() == LazyHostKv::band_cells, "rewind releases copied tail");
    check(conversation_kv_verify(small, dst.state, dst.g, short_tokens, true, fingerprint, error),
          "verify rewound codes, scales, index, and resident prefix");
    uint8_t byte = 0;
    check(!reader.read(0, size_t(tokens-1) * codes, &byte, 1), "old disk reader detects released extent");
    check(!conversation_kv_copy(dst.state, src.state, src.g, tokens, true, error),
          "slot copy refuses a source beyond its registered extent");
    check(conversation_kv_restore(image, dst.state, dst.g, tokens, true, error), "regrow from long snapshot");
    check(conversation_kv_verify(image, dst.state, dst.g, tokens, true, fingerprint, error),
          "restored long snapshot is byte-exact after regrowth");
    SessionState session;
    session.max_cells = dst.state.max_cells;
    session.qsa_states = &dst.state;
    session.qsa_alloc = 1;
    ConversationStateSizes sizes;
    check(conversation_session_sizes(dst.g, session, sizes, error), "running checkpoint dimensions");
    dst.alloc(dst.state.idx_tail, sizes.tail);
    dst.alloc(dst.state.idx_dead, sizes.dead);
    dst.alloc(dst.state.idx_block_pos, sizes.block_pos);
    ConversationCheckpoint checkpoint;
    checkpoint.ids.assign(short_tokens, 13);
    check(conversation_checkpoint_save(checkpoint, session, dst.g, error), "save short running checkpoint");
    check(conversation_checkpoint_restore(checkpoint, session, dst.g, error) &&
          dst.state.lazy_host->covered() == LazyHostKv::band_cells, "running-only restore releases discarded bands");
}

void full_session(int fmt, int mode, int experts) {
    Fixture main(fmt,mode), draft(fmt==3?kKvInt8:fmt,2);
    auto& g=main.g;
    g.n_layers=4; g.n_expert=experts;
    g.ssm_state_size=2; g.ssm_v_heads=2; g.ssm_conv_channels=8;
    SessionState ss;
    ss.max_cells=96; ss.qsa_states=&main.state;
    ss.layer_hi=g.n_layers; ss.gdn_alloc=g.n_gdn_layers(); ss.qsa_alloc=g.n_qsa_layers();   // the whole-model carve
    std::string err;
    ConversationStateSizes sizes;
    check(conversation_state_sizes(g,sizes,err),"whole-session geometry sizes");
    main.alloc(ss.gdn_state,sizes.gdn); main.alloc(ss.ple_hist,sizes.ple);
    main.alloc(main.state.idx_tail,sizes.tail); main.alloc(main.state.idx_dead,sizes.dead);
    main.alloc(main.state.idx_block_pos,sizes.block_pos);
    std::vector<int32_t> ids(65);
    for (size_t i=0;i<ids.size();++i) ids[i]=(int32_t)i+1;
    std::vector<ConversationImageKey> images;
    std::vector<ConversationCheckpoint> checkpoints;
    auto fill=[&](uint8_t salt) {
        main.fill(salt); draft.fill(salt);
        for (const auto& [p,n] : std::vector<std::pair<void*,size_t>>{
                 {ss.gdn_state,sizes.gdn},{ss.ple_hist,sizes.ple},{main.state.idx_tail,sizes.tail},
                 {main.state.idx_dead,sizes.dead},{main.state.idx_block_pos,sizes.block_pos}})
            cuda_check(cudaMemset(p,salt,n));
        // A real indexer maintains its spare pooled row as a copy of idx_dead.
        cuda_check(cudaMemcpy(main.state.idx_pooled+(ids.size()/4)*g.idx_key_dim,
                              main.state.idx_dead,sizes.dead,cudaMemcpyDeviceToDevice));
        cuda_check(cudaDeviceSynchronize());
    };
    fill(13);
    ConversationCheckpoint checkpoint;
    checkpoint.ids.assign(ids.begin(),ids.begin()+3);
    check(conversation_checkpoint_save(checkpoint,ss,g,err),"save complete running checkpoint");
    checkpoint.used = 17;
    checkpoints.push_back(std::move(checkpoint));
    const ConversationView view{ids,images,checkpoints,true};
    SavedConversation a,b,restored;
    check(conversation_snapshot_save(a,view,ss,g,draft.state,err),"capture complete A");
    {
        Fixture other(fmt,mode);
        other.fill(93);
        SessionState slot = ss;
        slot.qsa_states = &other.state;
        other.alloc(slot.gdn_state,sizes.gdn);
        other.alloc(slot.ple_hist,sizes.ple);
        other.alloc(other.state.idx_tail,sizes.tail);
        other.alloc(other.state.idx_dead,sizes.dead);
        other.alloc(other.state.idx_block_pos,sizes.block_pos);
        {
            SessionState scalar;
            slot.ple_prev[0]=93; slot.ple_prev[1]=99;
            slot_tail_session_view(scalar,ss,slot);
            check(scalar.gdn_state==slot.gdn_state && scalar.gdn_state!=ss.gdn_state &&
                  scalar.qsa_states==slot.qsa_states && scalar.qsa_states!=ss.qsa_states &&
                  scalar.ple.hist==slot.ple_hist && scalar.ple.hist!=ss.ple_hist &&
                  scalar.ple.prev==scalar.ple_prev && scalar.ple.prev!=ss.ple_prev &&
                  scalar.ple.token==&scalar.ple_token && scalar.ple_prev[0]==93 && scalar.ple_prev[1]==99 &&
                  scalar.ple.table==ss.ple.table && scalar.ple.scratch==ss.ple.scratch,
                  "solo slot view keeps main reader and scratch, isolates all mutable addresses");
        }
        check(conversation_slot_copy(ss,slot,g,ids,nullptr,err),"live slot handoff");
        check(slot.ple_prev[0]==ids[ids.size()-2] && slot.ple_prev[1]==ids.back(),"slot n-gram history");
        SavedConversation captured;
        check(conversation_snapshot_save(captured,view,slot,g,nullptr,err),"capture copied slot");
        check(equal(captured.kv[0],a.kv[0]) && captured.live.gdn==a.live.gdn && captured.live.ple==a.live.ple &&
              captured.live.tails==a.live.tails && captured.live.dead==a.live.dead &&
              captured.live.block_pos==a.live.block_pos,"live slot matches host reference");
        // The batch keeps decoding in its original slot after publishing the prompt-only main state.
        // Corrupt every byte that later windows may overwrite, including the whole physical last page.
        other.fill(41);
        check(conversation_slot_copy(ss,slot,g,ids,nullptr,err,SlotCopyPart::mutable_tail),"hold mutable main tail");
        ConversationKv partial;
        check(conversation_kv_save(partial,other.state,g,(int64_t)ids.size(),true,err) && !equal(partial,a.kv[0]),
              "mutable update does not copy complete K/V pages");
        main.fill_after(78,(int64_t)ids.size());
        cuda_check(cudaMemset(ss.gdn_state,79,sizes.gdn));
        cuda_check(cudaMemset(ss.ple_hist,80,sizes.ple));
        cuda_check(cudaMemset(main.state.idx_dead,81,sizes.dead));
        cuda_check(cudaDeviceSynchronize());
        check(conversation_slot_copy(ss,slot,g,ids,nullptr,err,SlotCopyPart::immutable_prefix),
              "resolve main state after slot appended");
        SavedConversation restored_tail;
        check(conversation_snapshot_save(restored_tail,view,slot,g,nullptr,err) &&
              equal(restored_tail.kv[0],a.kv[0]) && restored_tail.live.gdn==a.live.gdn &&
              restored_tail.live.ple==a.live.ple && restored_tail.live.tails==a.live.tails &&
              restored_tail.live.dead==a.live.dead && restored_tail.live.block_pos==a.live.block_pos &&
              restored_tail.checkpoints[0].used==17,"deferred SAVE preserves prompt bytes and checkpoint chain");
        check(!conversation_slot_copy(ss,slot,g,checkpoints.front().ids,&checkpoints.front(),err,
                  SlotCopyPart::immutable_prefix),"reject a checkpoint rewind as a deferred append");
        check(conversation_slot_copy(slot,ss,g,ids,nullptr,err),"restore source fixture");
        const auto& ck=checkpoints.front();
        check(conversation_slot_copy(ss,slot,g,ck.ids,&ck,err),"rewind slot to shorter checkpoint");
        std::vector<uint8_t> spare(sizes.dead);
        cuda_check(cudaMemcpy(spare.data(),other.state.idx_pooled+(ck.ids.size()/4)*g.idx_key_dim,
                              spare.size(),cudaMemcpyDeviceToHost));
        check(spare==ck.dead && slot.ple_prev[0]==ck.ids[1] && slot.ple_prev[1]==ck.ids[2],
              "rewound slot uses the checkpoint spare row and n-gram history");
    }
    check(a.checkpoints[0].used == 17,"upstream checkpoint LRU stamp survives capture");
    fill(177);
    check(conversation_snapshot_save(b,view,ss,g,draft.state,err),"capture complete B");
    {
        // disk save path: metadata + streamed K/V give the same file as the captured image
        SavedConversation meta;
        std::vector<SessionKvSource> sources;
        check(conversation_snapshot_sources(meta,sources,view,ss,g,draft.state,err),"disk-save sources");
        check(meta.kv.empty() && sources.size()==b.kv.size(),"one source per K/V layer, none captured");
        const SessionFileIdentity id{1,2};
        namespace fs=std::filesystem;
        const fs::path dir=fs::temp_directory_path()/("strata-snap-test-"+std::to_string(experts)+"-"+
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(dir);
        const std::string p1=(dir/"streamed.bin").string(), p2=(dir/"captured.bin").string();
        auto slurp=[](const std::string& p){ std::ifstream f(p,std::ios::binary);
            return std::vector<char>((std::istreambuf_iterator<char>(f)),std::istreambuf_iterator<char>()); };
        size_t n1=0,n2=0;
        check(session_file_write(p1,meta,sources,id,n1,err),"streamed session write");
        check(session_file_write(p2,b,id,n2,err),"captured session write");
        SavedConversation x,y;
        check(session_file_read(p1,id,x,n1,err) && session_file_read(p2,id,y,n2,err) && n1==n2,"both files read");
        check(x.live.gdn==y.live.gdn && x.live.dead==y.live.dead && x.live.ids==y.live.ids &&
              x.checkpoints.size()==y.checkpoints.size() && equal(x.kv[0],y.kv[0]) && equal(x.kv.back(),y.kv.back()),
              "streamed file equals captured file");
        check(slurp(p1)==slurp(p2),"streamed file is byte-identical to the captured file");
        std::error_code ec;
        fs::remove_all(dir,ec);
        auto empty_ids=std::vector<int32_t>{};
        const ConversationView none{empty_ids,images,checkpoints,true};
        check(!conversation_snapshot_sources(meta,sources,none,ss,g,draft.state,err),"empty session refused");
    }
    check(a.live.dead!=b.live.dead,"different opening-state spare keys in regression fixture");
    auto bad=a; bad.kv.back().k.pop_back();
    check(conversation_snapshot_restore(bad,ss,g,draft.state,err)==ConversationRestore::invalid,
          "reject invalid late draft before any main-layer write");
    check(conversation_snapshot_save(restored,view,ss,g,draft.state,err),"capture B after refused restore");
    check(restored.live.gdn==b.live.gdn && restored.live.dead==b.live.dead &&
          equal(restored.kv[0],b.kv[0]) && equal(restored.kv[1],b.kv[1]),"refusal preserves all tested state");
    check(conversation_snapshot_restore(a,ss,g,draft.state,err)==ConversationRestore::restored,"restore complete A");
    check(conversation_snapshot_save(restored,view,ss,g,draft.state,err),"capture restored A");
    check(restored.live.gdn==a.live.gdn && restored.live.ple==a.live.ple && restored.live.tails==a.live.tails &&
          restored.live.dead==a.live.dead && restored.live.block_pos==a.live.block_pos &&
          equal(restored.kv[0],a.kv[0]) && equal(restored.kv[1],a.kv[1]),"whole-session A/B/A exactness including spare key");
    check(ss.ple_prev[0]==64 && ss.ple_prev[1]==65,"PLE token window reconstructed");
    for (int64_t dirty : {65, 3, 0}) {
        check(conversation_snapshot_restore(a,ss,g,draft.state,err)==ConversationRestore::restored,"restore growth fixture base");
        ConversationKvReuse reuse{a.kv,65,dirty};
        const uint8_t* original = nullptr;
        reuse.kv[0].k.visit(0,1,[&](const uint8_t* p,size_t,size_t){original=p;return true;});
        main.fill_after(91,dirty); draft.fill_after(91,std::max<int64_t>(0,dirty-1));
        cuda_check(cudaMemset(ss.gdn_state,91,sizes.gdn));
        ids.resize(70);
        for (size_t i=65;i<ids.size();++i) ids[i]=int32_t(i+1);
        cuda_check(cudaMemcpy(main.state.idx_pooled+(ids.size()/4)*g.idx_key_dim,
                              main.state.idx_dead,sizes.dead,cudaMemcpyDeviceToDevice));
        SavedConversation fresh,incremental;
        check(conversation_snapshot_save(fresh,view,ss,g,draft.state,err),"full capture reference after growth or rewind");
        size_t peak=0,reused=0;
        check(conversation_snapshot_capture_bytes(reuse,view,ss,g,draft.state,peak,err),"admit incremental capture peak");
        check(conversation_snapshot_save(incremental,view,ss,g,draft.state,err,std::move(reuse),&reused),"capture with retained pages");
        check(incremental.bytes() <= peak,"incremental allocation stays within admitted bound");
        check(incremental.live.gdn==fresh.live.gdn && incremental.live.ple==fresh.live.ple &&
              incremental.live.dead==fresh.live.dead && equal(incremental.kv[0],fresh.kv[0]) &&
              equal(incremental.kv[1],fresh.kv[1]),"incremental capture equals full capture after growth or rewind");
        check((dirty>=4)==(reused>0),"only complete unchanged pages or rows are retained");
        incremental.kv[0].k.visit(0,1,[&](const uint8_t* p,size_t,size_t){
            check(p==original,"growth never reallocates the retained payload");return true;
        });
        check(conversation_snapshot_restore(incremental,ss,g,draft.state,err)==ConversationRestore::restored,"restore segmented incremental snapshot");
        uint64_t fingerprint=0;
        check(conversation_kv_verify(incremental.kv.back(),draft.state,g,70,false,fingerprint,err),"incremental draft authoritative and ring read-back");
        ids.resize(65);
    }
    {
        // a layer split's later stage: the same image WITHOUT the draft layer's K/V (draft == nullptr)
        check(conversation_snapshot_restore(a,ss,g,draft.state,err)==ConversationRestore::restored,"restore A before stage images");
        size_t with_draft=0,without=0;
        check(conversation_snapshot_bytes(view,ss,g,draft.state,with_draft,err) &&
              conversation_snapshot_bytes(view,ss,g,nullptr,without,err) && without<with_draft,
              "a stage image's estimate leaves the draft out");
        SavedConversation stage,stage_b,stage_back;
        check(conversation_snapshot_save(stage,view,ss,g,nullptr,err),"capture a stage image");
        check(stage.kv.size()==a.kv.size()-1 && equal(stage.kv[0],a.kv[0]) && stage.live.gdn==a.live.gdn,
              "a stage image holds the session's own layers, no draft");
        check(stage.bytes()<a.bytes(),"a stage image is smaller by the draft ring");
        check(conversation_snapshot_validate(stage,ss,g,nullptr,err),"validate a stage image without a draft");
        check(!conversation_snapshot_validate(stage,ss,g,draft.state,err),"a stage image is refused where a draft is expected");
        check(!conversation_snapshot_validate(a,ss,g,nullptr,err),"an image with a draft is refused where none is expected");
        fill(201);
        check(conversation_snapshot_save(stage_b,view,ss,g,nullptr,err),"capture another stage state");
        check(conversation_snapshot_restore(a,ss,g,nullptr,err)==ConversationRestore::invalid,
              "restoring a draft image as a stage image is refused before any write");
        check(conversation_snapshot_save(stage_back,view,ss,g,nullptr,err) && stage_back.live.gdn==stage_b.live.gdn &&
              equal(stage_back.kv[0],stage_b.kv[0]),"the refusal left the stage untouched");
        check(conversation_snapshot_restore(stage,ss,g,nullptr,err)==ConversationRestore::restored,"restore a stage image");
        check(conversation_snapshot_save(stage_back,view,ss,g,nullptr,err) && stage_back.live.gdn==stage.live.gdn &&
              stage_back.live.dead==stage.live.dead && equal(stage_back.kv[0],stage.kv[0]),"stage A/B/A exactness");
        // its retained K/V: the next park copies only what changed, and equals a full capture
        ConversationKvReuse reuse{stage.kv,65,65,{}};
        SavedConversation fresh,incremental;
        size_t peak=0,reused=0;
        check(conversation_snapshot_save(fresh,view,ss,g,nullptr,err),"full stage capture reference");
        check(conversation_snapshot_capture_bytes(reuse,view,ss,g,nullptr,peak,err),"admit an incremental stage capture");
        check(conversation_snapshot_save(incremental,view,ss,g,nullptr,err,std::move(reuse),&reused),"incremental stage capture");
        check(reused>0 && incremental.bytes()<=peak && equal(incremental.kv[0],fresh.kv[0]) &&
              incremental.live.gdn==fresh.live.gdn,"an incremental stage capture reuses pages and equals a full one");
        SavedConversation split_image=stage;
        split_image.stage_images.push_back(stage);
        check(!conversation_snapshot_validate(split_image,ss,g,draft.state,err),
              "a layer split's image is refused by the whole-session form");
        ConversationKvReuse wrong{a.kv,65,65,{}};
        check(!conversation_snapshot_capture_bytes(wrong,view,ss,g,nullptr,peak,err),"a draft image's K/V is not a stage's reuse");
    }
    check(conversation_snapshot_restore(a,ss,g,draft.state,err)==ConversationRestore::restored,"restore A after stage images");
    check(conversation_checkpoint_restore(a.checkpoints[0],ss,g,err),"restore early running checkpoint");
    std::vector<uint8_t> spare(sizes.dead);
    cuda_check(cudaMemcpy(spare.data(),main.state.idx_pooled,sizes.dead,cudaMemcpyDeviceToHost));
    check(spare==a.checkpoints[0].dead,"checkpoint rebuilds spare row over a later completed block");
    check(ss.ple_prev[0]==2 && ss.ple_prev[1]==3,"checkpoint PLE token window");
}
}

int main() {
    {
        const std::vector<int32_t> prefix{4,5,6}, tail{7,8}, stale{7,9}, too_long(7,3);
        const std::vector<int64_t> request{4,5,6,7,8}, other{3,5,6,7,8};
        check(paired_slot_tail_matches(1,1,request,prefix,tail),"claim exact local receipt");
        const std::vector<int32_t> measured{3,11,8,14,9,7}, unusual{3,8,11,14,9,7};
        check(paired_slot_tail_windows(measured,11,4)==((1u<<1)|(1u<<4)) &&
              paired_slot_tail_windows(unusual,11,4)==0 && paired_slot_tail_windows(tail,11,4)==(1u<<1),
              "capture only actual scalar graph widths and reject an unplanned turn fence");
        check(!paired_slot_tail_matches(0,1,request,prefix,tail) &&
              !paired_slot_tail_matches(1,1,other,prefix,tail) &&
              !paired_slot_tail_matches(1,1,request,prefix,stale) &&
              !paired_slot_tail_matches(1,1,request,prefix,{}) &&
              !paired_slot_tail_matches(1,1,request,prefix,too_long),"reject stale, wrong-slot and oversized tails");
        DeferredSlotPrefix pending;
        pending.publish(0,prefix);
        check(!pending.resolve([](int,const auto&){return false;}) && pending.slot==0,
              "failed materialization keeps its source");
        pending.publish(1,tail);
        check(pending.resolve([&](int s,const auto& ids){return s==1 && ids==tail;}) && pending.slot<0,
              "superseded prefix resolves the latest owner");
        pending.publish(0,prefix);
        pending.discard();
        check(pending.resolve([](int,const auto&){return false;}),"discarded or cancelled source is never read");
    }
    int devices=0;
    if (cudaGetDeviceCount(&devices)!=cudaSuccess || !devices) return 77;
    if (const char* lazy = std::getenv("STRATA_TEST_LAZY_HOST"); lazy && std::string(lazy) == "1")
        lazy_snapshot_cases();
    for (int fmt : std::array<int,4>{kKvF16,kKvInt8,kKvQ4,3}) for (int mode : {0,1,2}) {
        if (fmt==3 && mode!=0) continue;
        Fixture f(fmt,mode);
        if (fmt==3) {
            std::string err;
            ConversationKv invalid;
            for (int unsupported : {1,2}) {
                f.state.kv_mode=unsupported;
                check(conversation_kv_bytes(f.state,f.g,9,true)==0,"hybrid streaming/ring rejected without block-mover abort");
                check(!conversation_kv_save(invalid,f.state,f.g,9,true,err),"hybrid streaming/ring capture fails closed");
            }
            f.state.kv_mode=0;
        }
        {
            std::string err;
            ConversationKv invalid;
            for (const int64_t bad : {-1LL, 97LL, (long long) std::numeric_limits<int64_t>::max()}) {
                check(!conversation_kv_save(invalid,f.state,f.g,bad,mode!=2,err),"reject invalid save extent before allocation");
                check(!conversation_kv_restore(invalid,f.state,f.g,bad,mode!=2,err),"reject invalid restore extent before copying");
                check(conversation_kv_bytes(f.state,f.g,bad,mode!=2)==0,"invalid extent cannot overflow byte estimate");
            }
        }
        for (int64_t upto : {0,1,3,4,5,15,16,17,63,64,65,96}) {
            const bool index=mode!=2;
            std::string err;
            f.fill(13);
            ConversationKv a,b,restored;
            cuda_check(cudaDeviceSynchronize());
            check(conversation_kv_save(a,f.state,f.g,upto,index,err),"save A");
            check(a.bytes()==conversation_kv_bytes(f.state,f.g,upto,index),"size estimate equals snapshot payload");
            f.fill(177);
            check(conversation_kv_save(b,f.state,f.g,upto,index,err),"save B");
            check(upto==0 || !equal(a,b),"fixture changes state");
            check(conversation_kv_restore(a,f.state,f.g,upto,index,err),"restore A over B");
            cuda_check(cudaDeviceSynchronize());
            check(conversation_kv_save(restored,f.state,f.g,upto,index,err),"read back restored A");
            check(equal(a,restored),"A/B/A byte-exact K/V and indexer state");
            uint64_t fingerprint = 0;
            check(conversation_kv_verify(a,f.state,f.g,upto,index,fingerprint,err),"verify restored authoritative and resident bytes without rewriting them");
            if (fmt==kKvInt8 && mode==2 && upto==5) {
                const int64_t page = a.page_size;
                const size_t head_dim = f.g.head_dim;
                auto changed_cell = [&](int64_t head, int64_t token, bool live_equal) {
                    const size_t row = ((token / page % f.state.n_slots) * f.g.n_head_kv + head) * page + token % page;
                    auto* byte = f.state.k_q + row * head_dim;
                    int8_t saved = 0;
                    cuda_check(cudaMemcpy(&saved,byte,1,cudaMemcpyDeviceToHost));
                    const int8_t changed = saved ^ 0x3f;
                    cuda_check(cudaMemcpy(byte,&changed,1,cudaMemcpyHostToDevice));
                    check(!conversation_kv_verify(a,f.state,f.g,upto,index,fingerprint,err),"full ring verification detects changed bytes");
                    check(conversation_kv_verify(a,f.state,f.g,upto,index,fingerprint,err,
                                                 ResidentKvExtent::committed_tokens)==live_equal,
                          "live ring verification checks the committed part of every head");
                    cuda_check(cudaMemcpy(byte,&saved,1,cudaMemcpyHostToDevice));
                };
                changed_cell(0,upto,true);
                changed_cell(f.g.n_head_kv-1,upto-1,false);
            }
            {
                // disk save streams the same bytes as a captured image, without the host copy
                SessionKvSource src;
                check(conversation_kv_source(src,f.state,f.g,upto,index,err),"K/V source for a disk save");
                check(src.format==a.format && src.cells==a.cells && src.heads==a.heads && src.head_dim==a.head_dim &&
                      src.page_size==a.page_size && src.pooled_rows==a.pooled_rows && src.idx_dim==a.idx_dim,
                      "K/V source metadata equals the captured image");
                const std::array<const ConversationBuffer*,5> parts={&a.k,&a.v,&a.k_scale,&a.v_scale,&a.pooled};
                for (size_t i=0;i<5;++i) {
                    check(src.sizes[i]==parts[i]->size(),"K/V source part size");
                    std::vector<uint8_t> got(src.sizes[i]), want(src.sizes[i]);
                    const size_t half=src.sizes[i]/2;   // two reads: offsets are honoured
                    check(src.read(i,0,got.data(),half) && src.read(i,half,got.data()+half,src.sizes[i]-half),
                          "K/V source reads");
                    check(parts[i]->read(want.data(),0,want.size()) && got==want,"K/V source bytes equal the image");
                }
                SessionKvSource none;
                check(!conversation_kv_source(none,f.state,f.g,-1,index,err),"K/V source rejects an invalid extent");
            }
            if (mode==1) {
                std::vector<int32_t> table((size_t)f.state.n_pages);
                cuda_check(cudaMemcpy(table.data(),f.state.page_table,table.size()*4,cudaMemcpyDeviceToHost));
                const bool prefix = qsa_kv_resident_prefix(f.state) && upto <= f.state.n_slots * a.page_size;
                for (int64_t block = 0; block < f.state.n_pages; ++block)
                    check(table[(size_t)block] == (prefix && block < f.state.n_slots ? block : -1),
                          "restored stream map names only freshly restored pages");
            }
            if (mode==2 && upto>0) {
                const auto s=qsa_real_shapes();
                const int64_t b1=(upto+s.page_size-1)/s.page_size,b0=std::max<int64_t>(0,b1-f.state.n_slots);
                const size_t block=kv_block_bytes(s,fmt)/2;
                // Codes and scales are separate in INT8; check code bytes here.
                const size_t code_block=fmt==kKvInt8 ? s.page_size*s.n_head_kv*s.head_dim : block;
                const void* slots=fmt==kKvQ4?(void*)f.state.k_q4:fmt==kKvInt8?(void*)f.state.k_q:(void*)f.state.k_pool;
                std::vector<uint8_t> got(code_block);
                for (int64_t page=b0;page<b1;++page) {
                    cuda_check(cudaMemcpy(got.data(),(const uint8_t*)slots+(page%f.state.n_slots)*code_block,code_block,cudaMemcpyDeviceToHost));
                    std::vector<uint8_t> expected(code_block);
                    check(a.k.read(expected.data(), page*code_block, code_block),"read segmented expected draft page");
                    check(got == expected,"draft ring contains restored pages");
                }
            }
            auto bad=a; bad.head_dim++;
            check(!conversation_kv_restore(bad,f.state,f.g,upto,index,err),"reject incompatible geometry");
            if (fmt==kKvInt8) {
                // #293: INT8 K/V saved through the Hadamard rotation (STRATA_KV_ROT=1) never restores into a state
                // without it, nor the reverse
                f.state.kv_rot=true;
                ConversationKv rotated;
                check(conversation_kv_save(rotated,f.state,f.g,upto,index,err),"save rotated INT8");
                check(!conversation_kv_restore(a,f.state,f.g,upto,index,err),"unrotated image into a rotated state rejected");
                f.state.kv_rot=false;
                check(!conversation_kv_restore(rotated,f.state,f.g,upto,index,err),"rotated image into an unrotated state rejected");
                check(conversation_kv_restore(a,f.state,f.g,upto,index,err),"unrotated image still restores");
            }
            if (!a.k.empty()) {
                bad=a; bad.k.pop_back();
                check(!conversation_kv_restore(bad,f.state,f.g,upto,index,err),"reject malformed payload");
            }
        }
    }
    for (int fmt : {kKvF16,kKvInt8,kKvQ4}) for (int mode : {0,1}) for (int experts : {256,512})
        full_session(fmt,mode,experts);
    for (int experts : {256,512}) full_session(3,0,experts);
    std::printf("conversation_snapshot_test: %d checks passed\n",checks);
}
