#include "cuda/qsa_prompt_i8v3_banks.cuh"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>

namespace {
constexpr int heads = 12, cells = 32;
enum Access { qk_store, softmax, pv_load };

template<bool Swizzled>
int max_bank_access(Access op) {
    int worst = 0;
    for (int warp = 0; warp < 4; ++warp) for (int tile = 0; tile < 4; ++tile)
        for (int high = 0; high < 2; ++high) for (int e = 0; e < 4; ++e) {
            if ((op == qk_store && e >= 2) || (op == pv_load && tile >= 2)) continue;
            std::array<int,32> banks{};
            for (int lane = 0; lane < 32; ++lane) {
                const int row = op == softmax ? warp * 4 + lane / 8 : lane / 4 + high * 8;
                if (row >= heads) continue;
                const int c = op == softmax ? (lane % 8) * 4 + e : op == qk_store ?
                              tile * 8 + (lane % 4) * 2 + e : tile * 16 + (lane % 4) * 4 + e;
                const int col = strata::kernels::qsa_i8v3_shared_col<Swizzled>(row,c);
                ++banks[(row * (cells + !Swizzled) + col) % 32];
            }
            worst = std::max(worst,*std::max_element(banks.begin(),banks.end()));
        }
    return worst;
}

template<bool Swizzled>
auto exchange(int width) {
    // The same three warp layouts as the kernel. Unique head/cell/partial payloads catch an aliased address.
    constexpr int pitch = cells + !Swizzled;
    std::array<std::array<unsigned,heads*pitch>,4> partial{};
    std::array<unsigned,heads*pitch> probability{};
    std::array<unsigned,heads*cells> result{};
    auto at = [](int r,int c) { return r * pitch + strata::kernels::qsa_i8v3_shared_col<Swizzled>(r,c); };
    for (int group=0; group<4; ++group) for (int lane=0;lane<32;++lane) for (int h:{0,8}) {
        const int row = lane/4+h;
        if(row>=heads) continue;
        for(int tile=0;tile<4;++tile) for(int e=0;e<2;++e) {
            const int c=tile*8+2*(lane%4)+e;
            partial[group][at(row,c)] = 1u + c + row*32u + group*384u;
        }
    }
    for (int warp=0;warp<3;++warp) for(int lane=0;lane<32;++lane) for(int e=0;e<4;++e) {
        const int row=warp*4 + lane/8, c=(lane%8)*4+e, addr=at(row,c);
        if(c < width) for(int group=0;group<4;++group) probability[addr] += partial[group][addr] << group;
    }
    for(int lane=0;lane<32;++lane) for(int h:{0,8}) for(int slice:{0,16}) for(int e=0;e<4;++e) {
        const int row=lane/4+h, c=slice+(lane%4)*4+e;
        if(row<heads) result[row*32+c] = probability[at(row,c)];
    }
    return result;
}
}

int main() {
    for(int r=0;r<heads;++r) {
        std::array<int,cells> seen{};
        for(int c=0;c<cells;++c) {
            const int col=strata::kernels::qsa_i8v3_shared_col<true>(r,c);
            if(col<0 || col>=cells || ++seen[col]!=1) return 1;
        }
    }
    for (Access a : {qk_store,softmax,pv_load}) {
        const int before=max_bank_access<false>(a), after=max_bank_access<true>(a);
        std::printf("maximum distinct addresses per bank %s %d -> %d\n",
                    a==qk_store?"QK store":a==softmax?"softmax":"PV load",before,after);
        if(after!=1) return 1;
    }
    for(int width=0;width<=32;++width)
        if(exchange<false>(width)!=exchange<true>(width)) return 1;
    std::puts("PASS 12 heads per KV head, four dimension groups, all 33 causal tile widths");
}
