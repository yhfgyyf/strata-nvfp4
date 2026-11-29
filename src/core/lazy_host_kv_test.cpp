// CPU registration-failure fixture. Link this executable without cudart.
#include "strata/core/lazy_host_kv.hpp"
#include <cstdlib>
#include <map>
#include <thread>

namespace {
std::map<void*,size_t> registered;
int fail_after=-1;
bool wrong_alias=false;
bool fail_unregister_once=false;
void check(bool ok,const char* what) {
    if(!ok) { std::fprintf(stderr,"FAIL: %s\n",what); std::exit(1); }
}
}
extern "C" {
cudaError_t cudaGetDevice(int* n) { *n=0; return cudaSuccess; }
cudaError_t cudaDeviceGetAttribute(int* value,cudaDeviceAttr,int) { *value=1; return cudaSuccess; }
cudaError_t cudaHostRegister(void* p,size_t n,unsigned flags) {
    check((flags&cudaHostRegisterMapped) && ((uintptr_t)p%4096)==0 && n%4096==0,"aligned mapped registration");
    if(fail_after==0) { fail_after=-1; return cudaErrorMemoryAllocation; }
    if(fail_after>0) --fail_after;
    check(registered.emplace(p,n).second,"unregistered band");
    return cudaSuccess;
}
cudaError_t cudaHostGetDevicePointer(void** d,void* h,unsigned) {
    *d=(uint8_t*)h+(wrong_alias?4096:0); return cudaSuccess;
}
cudaError_t cudaHostUnregister(void* h) {
    if (fail_unregister_once) { fail_unregister_once=false; return cudaErrorUnknown; }
    check(registered.erase(h)==1,"unregister exactly once"); return cudaSuccess;
}
const char* cudaGetErrorString(cudaError_t) { return "injected failure"; }
cudaError_t cudaGetLastError() { return cudaSuccess; }
}

int main() {
    using strata::core::LazyHostKv;
    constexpr int64_t band=LazyHostKv::band_cells,L=262144,bytes=1056;
    std::string err;
    strata::kernels::KvHostPools a,b;
    for(int failure=0;failure<4;++failure) {
        LazyHostKv test; fail_after=failure;
        check(!test.open(L,2,256,a,err) && !a.present(),"failed boot leaves no published pointers");
        check(registered.empty() && LazyHostKv::total_pinned==0,"failed boot rolled back");
    }
    {
        LazyHostKv bad; wrong_alias=true;
        check(!bad.open(L,2,256,a,err) && registered.empty(),"nonidentity UVA rejected");
        wrong_alias=false;
    }
    {
        LazyHostKv left,right;
        check(left.open(L,2,256,a,err) && right.open(L,2,256,b,err),"two sessions");
        check(!left.open(L,2,256,a,err), "opening a live owner again preserves its reservation");
        a.k_q[0] = 42;
        wrong_alias = true;
        check(!left.ensure(2*band,err) && left.covered()==band && a.k_q[0]==42,
              "reject changed device alias during growth while keeping live data");
        wrong_alias = false;
        for(int failure=0;failure<8;++failure) {
            a.k_q[0]=42; fail_after=failure;
            check(!left.ensure(3*band,err),"injected grow failure");
            check(left.covered()==band && a.k_q[0]==42 && LazyHostKv::total_pinned==2*band*bytes,"rollback exact");
        }
        check(!left.ensure(L+1,err) && !left.ensure(-1,err),"logical bounds");
        auto* pointer=a.k_q;
        std::thread x([&]{std::string e; check(left.ensure(42000,e),"concurrent grow one");});
        std::thread y([&]{std::string e; check(left.ensure(65000,e),"concurrent grow two");});
        x.join();y.join();
        check(a.k_q==pointer && left.covered()==65536 && right.covered()==band,"independent active extents");
        check(left.ensure(L,err) && left.covered()==L,"full logical context");
        a.k_q[(L-1)*512]=61; a.v_scale[(L-1)*8]=101;
        b.k_q[0]=20; left.trim(4097);
        check(left.covered()==2*band && a.k_q[0]==42 && b.k_q[0]==20,"trim retains live prefix");
        check(left.transfer_limit(0,band*512-100)==100 && left.transfer_limit(3,band*16-7)==7,"separate DMA band boundaries");
        left.trim(0);
        check(left.covered()==band && LazyHostKv::total_pinned==2*band*bytes,"idle retains capture band");
        check(left.ensure(2*band,err), "prepare a recoverable unregister failure");
        fail_unregister_once = true;
        check(!left.trim(0) && left.covered()==band && LazyHostKv::total_pinned==2*band*bytes+512*band,
              "driver-retained band stays accounted and inaccessible to new work");
        check(left.ensure(2*band,err) && left.trim(0) && LazyHostKv::total_pinned==2*band*bytes,
              "regrowth reuses and revalidates driver-retained registration");
        check(left.ensure(L,err) && a.k_q==pointer && a.k_q[(L-1)*512]==0,"reused virtual address with fresh tail pages");
    }
    check(registered.empty() && LazyHostKv::total_pinned==0,"all registrations released");
    {
        LazyHostKv storage;
        const auto fmt = strata::kernels::kKvHybrid;
        for (int failure=0; failure<3; ++failure) {
            LazyHostKv partial; fail_after=failure;
            strata::kernels::KvHostPools empty;
            check(!partial.open(L,2,256,empty,err,fmt) && !empty.present() &&
                  registered.empty(), "hybrid initial registration rolls back every completed array");
        }
        check(storage.open(L,2,256,a,err,fmt) && a.k_q && a.v_q4 && a.k_scale &&
              !a.v_q && !a.v_scale && !a.k_q4, "hybrid publishes only the three trained-format arrays");
        check(LazyHostKv::total_pinned==816*band && storage.transfer_limit(0,512*band-11)==11 &&
              storage.transfer_limit(1,288*band-17)==17 && storage.transfer_limit(2,16*band-5)==5,
              "hybrid snapshot K, V and K-scale registration boundaries");
        auto* old=a.v_q4;
        a.v_q4[0]=91;
        check(storage.ensure(L,err), "full hybrid logical context");
        a.v_q4[(L-1)*288]=7;
        check(storage.trim(1) && storage.covered()==band && storage.ensure(L,err) &&
              a.v_q4==old && a.v_q4[0]==91 && a.v_q4[(L-1)*288]==0, "hybrid trim and regrowth");
    }
    check(registered.empty() && LazyHostKv::total_pinned==0,"all hybrid registrations released");
    std::puts("PASS 262144 cells, INT8/K8V4, two sessions, growth/trim/regrowth, partial failures, alias rejection");
}
