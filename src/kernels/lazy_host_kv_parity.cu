#include "strata/core/lazy_host_kv.hpp"
#include "strata/kernels/kv_q8.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace k = strata::kernels;
void ck(cudaError_t e) {
    if (e!=cudaSuccess) { std::fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(e)); std::exit(2); }
}
template<typename T> T* alloc(size_t n) {
    T* ptr=nullptr; ck(cudaMalloc(&ptr,n*sizeof(T))); ck(cudaMemset(ptr,0,n*sizeof(T))); return ptr;
}
int run(k::KvFormat fmt) {
    using strata::core::LazyHostKv;
    constexpr int R=8192,L=R+4096,heads=2,D=256,ps=4;
    auto s=k::qsa_real_shapes();
    LazyHostKv storage;
    k::KvHostPools host;
    std::string err;
    if (!storage.open(L,heads,D,host,err,fmt)) { std::fprintf(stderr,"%s\n",err.c_str()); return 1; }
    k::KvHostPools mem;
    mem.k_q=alloc<int8_t>(L*heads*D);
    mem.k_scale=alloc<uint16_t>(L*heads*(D/64));
    const bool hybrid = fmt == k::kKvHybrid;
    if (hybrid) mem.v_q4=alloc<uint8_t>(L*heads*k::kv_q4_bytes_per_head(D));
    else {
        mem.v_q=alloc<int8_t>(L*heads*D);
        mem.v_scale=alloc<uint16_t>(L*heads*(D/64));
    }
    k::QsaAttnPools ref;
    ref.k_q=mem.k_q; ref.v_q=mem.v_q; ref.k_scale=mem.k_scale; ref.v_scale=mem.v_scale; ref.v_q4=mem.v_q4;
    auto* table=alloc<int32_t>(L/ps); auto* step=alloc<int32_t>(k::kStepCount);
    std::vector<int32_t> ident(L/ps);
    for (int i=0;i<L/ps;++i) ident[i]=i;
    ck(cudaMemcpy(table,ident.data(),ident.size()*4,cudaMemcpyHostToDevice));
    auto* K=alloc<float>(heads*D); auto* V=alloc<float>(heads*D);
    std::vector<float> values(heads*D),vvalues(heads*D);
    cudaStream_t stream; ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    cudaGraph_t graph; cudaGraphExec_t exec;
    ck(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    if (hybrid) {
        const auto kh=k::kv_hybrid_k_half(host), vh=k::kv_hybrid_v_half(host);
        k::kv_append_q8_step(mem.k_q,mem.k_q,mem.k_scale,mem.k_scale,table,step,K,K,s,stream,&kh);
        k::kv_append_q4_step(mem.v_q4,mem.v_q4,table,step,V,V,s,stream,&vh);
    } else k::kv_append_q8_step(mem.k_q,mem.v_q,mem.k_scale,mem.v_scale,table,step,K,V,s,stream,&host);
    ck(cudaStreamEndCapture(stream,&graph)); ck(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    const std::array<void*,4> fixed{host.k_q,hybrid?(void*)host.v_q4:(void*)host.v_q,host.k_scale,host.v_scale};
    const std::array<void*,4> device{mem.k_q,hybrid?(void*)mem.v_q4:(void*)mem.v_q,mem.k_scale,mem.v_scale};
    const std::array<size_t,4> widths{D,hybrid?k::kv_q4_bytes_per_head(D):D,D/64*2,D/64*2};
    const int arrays=hybrid?3:4;
    for (int pos : {0,4095,4096,R-1,R,L-1,4097,0,4096,L-1}) {
        if (pos==4097 || pos==0) { ck(cudaStreamSynchronize(stream)); storage.trim(pos); }
        if (!storage.ensure(pos+1,err)) { std::fprintf(stderr,"%s\n",err.c_str()); return 1; }
        const int32_t st[k::kStepCount]={pos,pos+1,(pos+1)/ps,std::min(pos+1,2051)};
        ck(cudaMemcpyAsync(step,st,sizeof(st),cudaMemcpyHostToDevice,stream));
        for(int i=0;i<heads*D;++i) values[i]=float((i*47+pos*13)%257-128)/17.f;
        ck(cudaMemcpyAsync(K,values.data(),values.size()*4,cudaMemcpyHostToDevice,stream));
        std::transform(values.begin(),values.end(),vvalues.begin(),[](float x){return -x*0.625f;});
        ck(cudaMemcpyAsync(V,vvalues.data(),values.size()*4,cudaMemcpyHostToDevice,stream));
        ck(cudaGraphLaunch(exec,stream)); ck(cudaStreamSynchronize(stream));
        for(int h=0;h<heads;++h) {
            const size_t row=(pos/ps*heads+h)*ps+pos%ps;
            for(int a=0;a<arrays;++a) {
                const size_t bytes=widths[a];
                std::array<uint8_t,D> expected{};
                ck(cudaMemcpy(expected.data(),(uint8_t*)device[a]+row*bytes,bytes,cudaMemcpyDeviceToHost));
                if (std::memcmp(expected.data(),(uint8_t*)fixed[a]+row*bytes,bytes)) {
                    std::fprintf(stderr,"captured graph differs at cell %d head %d array %d\n",pos,h,a); return 1;
                }
            }
        }
    }
    // Multi-registration host-to-VRAM and VRAM-to-host copies with nonaligned first/last bands.
    k::kv_stage_from_host(ref,host,fmt,L/ps,s,stream,LazyHostKv::band_cells);
    ck(cudaStreamSynchronize(stream));
    std::array<uint8_t,4> last{};
    for (int a=0;a<arrays;++a) {
        auto& byte=static_cast<uint8_t*>(fixed[a])[(L*heads-1)*widths[a]];
        last[a]=byte;
        byte=uint8_t(~byte);
    }
    k::kv_unstage_to_host(ref,host,fmt,3,L/ps,s,stream,LazyHostKv::band_cells);
    ck(cudaStreamSynchronize(stream));
    for (int a=0;a<arrays;++a)
        if (static_cast<uint8_t*>(fixed[a])[(L*heads-1)*widths[a]]!=last[a]) return 1;
    ck(cudaGraphExecDestroy(exec)); ck(cudaGraphDestroy(graph)); ck(cudaStreamDestroy(stream));
    for (void* p : device) if (p) ck(cudaFree(p));
    for (void* p : std::array<void*,4>{K,V,table,step}) ck(cudaFree(p));
    std::printf("PASS %s captured graph and bidirectional DMA across registration boundaries; pinned=%llu\n",
                hybrid?"K8V4":"INT8",(unsigned long long)LazyHostKv::total_pinned.load());
    return 0;
}
int main() {
    int devices = 0, device = 0, identity = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    ck(cudaGetDevice(&device));
    ck(cudaDeviceGetAttribute(&identity, cudaDevAttrCanUseHostPointerForRegisteredMem, device));
    if (!identity) return 77;
    return run(k::kKvInt8) || run(k::kKvHybrid);
}
