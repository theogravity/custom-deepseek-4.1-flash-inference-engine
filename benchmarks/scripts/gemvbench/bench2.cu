// Cold-weight GEMV benchmark at production shapes: N weight copies rotate so
// each launch reads from HBM. Variants: production kernel vs splits override vs
// a prefetching kernel (loads of tile i+1..i+P issued before computing tile i).
#include "mxfp8.cuh"
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#include <cstdio>
#include <vector>
#include <random>
#include <algorithm>
#define CK(x) do{auto e=(x); if(e!=cudaSuccess){printf("CUDA %s at %d\n",cudaGetErrorString(e),__LINE__);return 1;}}while(0)
static int mx_splits(int rows, int cols) { return std::max(1, std::min(cols / 32, (512 * 64 + rows - 1) / rows)); }

// Prefetching variant of mx_project (TokenTiles tokens per CTA, no per-row scale).
template<int TokenTiles, int P>
__global__ void mx_project_pf(const uint2 *weights,const unsigned char *scales,
        const __nv_bfloat16 *input,float *partial,int rows,int cols,int batch,int groups,int splits) {
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    int row=blockIdx.x*64+warp*16;
    int group=row/(rows/groups);
    const int first_token = blockIdx.y * (8 * TokenTiles);
    int kt=cols/16;
    int kbeg=(blockIdx.z*kt/splits),kend=((blockIdx.z+1)*kt/splits);
    float c[TokenTiles][4] = {};
    uint2 wq[P]; unsigned char sq[P];
    #pragma unroll
    for (int p = 0; p < P; ++p) {
        int tile = kbeg + p;
        if (tile < kend) { wq[p]=weights[(size_t(blockIdx.x)*kt+tile)*128+threadIdx.x]; sq[p]=scales[(row/32)*(cols/32)+tile/2]; }
    }
    for (int tile = kbeg; tile < kend; tile += P) {
        uint2 wcur[P]; unsigned char scur[P];
        #pragma unroll
        for (int p = 0; p < P; ++p) { wcur[p] = wq[p]; scur[p] = sq[p]; }
        #pragma unroll
        for (int p = 0; p < P; ++p) {
            int nt = tile + P + p;
            if (nt < kend) { wq[p]=weights[(size_t(blockIdx.x)*kt+nt)*128+threadIdx.x]; sq[p]=scales[(row/32)*(cols/32)+nt/2]; }
        }
        #pragma unroll
        for (int p = 0; p < P; ++p) {
            int t_ = tile + p;
            if (t_ >= kend) break;
            unsigned exp = scur[p];
            __nv_bfloat16 scale=__ushort_as_bfloat16(exp==0 ? 0x40u : exp<<7);
            __nv_bfloat162 s=__halves2bfloat162(scale,scale);
            unsigned a0=mx_bf_pair(wcur[p].x,s),a1=mx_bf_pair(wcur[p].x>>16,s);
            unsigned a2=mx_bf_pair(wcur[p].y,s),a3=mx_bf_pair(wcur[p].y>>16,s);
            #pragma unroll
            for (int t = 0; t < TokenTiles; ++t) {
                int token = first_token + 8 * t + lane / 4;
                unsigned b0 = 0, b1 = 0;
                if (token < batch) {
                    const auto *v = input + (size_t(token) * groups + group) * cols + t_ * 16 + 2 * (lane % 4);
                    b0 = *reinterpret_cast<const unsigned *>(v);
                    b1 = *reinterpret_cast<const unsigned *>(v + 8);
                }
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                             "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                             : "+f"(c[t][0]), "+f"(c[t][1]), "+f"(c[t][2]), "+f"(c[t][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
    }
    row += lane / 4;
    #pragma unroll
    for (int t = 0; t < TokenTiles; ++t) {
        const int token = first_token + 8 * t + 2 * (lane % 4);
        if (token < batch) {
            float *out = partial + (size_t(blockIdx.z) * batch + token) * rows + row;
            out[0] = c[t][0]; out[8] = c[t][2];
            if (token + 1 < batch) { out[rows] = c[t][1]; out[rows + 8] = c[t][3]; }
        }
    }
}


// Cooperative fused variant: partials, grid-wide sync, then a parallel ordered sum.
template<int TokenTiles>
__global__ void mx_project_coop(const uint2 *weights,const unsigned char *scales,
        const __nv_bfloat16 *input,float *partial,float *result,int rows,int cols,int batch,int groups,int splits,int round) {
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    int row=blockIdx.x*64+warp*16;
    int group=row/(rows/groups);
    const int first_token = blockIdx.y * (8 * TokenTiles);
    int kt=cols/16;
    int kbeg=(blockIdx.z*kt/splits),kend=((blockIdx.z+1)*kt/splits);
    float c[TokenTiles][4] = {};
    for(int tile=kbeg;tile<kend;++tile) {
        uint2 w=weights[(size_t(blockIdx.x)*kt+tile)*128+threadIdx.x];
        unsigned exp=scales[(row/32)*(cols/32)+tile/2];
        __nv_bfloat16 scale=__ushort_as_bfloat16(exp==0 ? 0x40u : exp<<7);
        __nv_bfloat162 s=__halves2bfloat162(scale,scale);
        unsigned a0=mx_bf_pair(w.x,s),a1=mx_bf_pair(w.x>>16,s),a2=mx_bf_pair(w.y,s),a3=mx_bf_pair(w.y>>16,s);
        #pragma unroll
        for (int t = 0; t < TokenTiles; ++t) {
            int token = first_token + 8 * t + lane / 4;
            unsigned b0 = 0, b1 = 0;
            if (token < batch) {
                const auto *v = input + (size_t(token) * groups + group) * cols + tile * 16 + 2 * (lane % 4);
                b0 = *reinterpret_cast<const unsigned *>(v); b1 = *reinterpret_cast<const unsigned *>(v + 8);
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                         : "+f"(c[t][0]), "+f"(c[t][1]), "+f"(c[t][2]), "+f"(c[t][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    int orow = row + lane / 4;
    #pragma unroll
    for (int t = 0; t < TokenTiles; ++t) {
        const int token = first_token + 8 * t + 2 * (lane % 4);
        if (token < batch) {
            float *out = partial + (size_t(blockIdx.z) * batch + token) * rows + orow;
            out[0] = c[t][0]; out[8] = c[t][2];
            if (token + 1 < batch) { out[rows] = c[t][1]; out[rows + 8] = c[t][3]; }
        }
    }
    cg::this_grid().sync();
    const size_t count = size_t(rows) * batch;
    const size_t nthreads = size_t(gridDim.x) * gridDim.y * gridDim.z * blockDim.x;
    size_t gtid = (size_t(blockIdx.z) * gridDim.y * gridDim.x + size_t(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    for (size_t i = gtid; i < count; i += nthreads) {
        float v = 0;
        for (int k = 0; k < splits; ++k) v += partial[size_t(k) * count + i];
        result[i] = round ? __bfloat162float(__float2bfloat16_rn(v)) : v;
    }
}

struct Case { const char *name; int rows, cols; };
int run(Case cs, int batch, int splits_override, int variant, int copies, int reps) {
    int rows = cs.rows, cols = cs.cols;
    size_t wbytes = size_t(rows) * cols, sbytes = size_t(rows) * (cols / 32);
    std::vector<unsigned char> hw(wbytes + sbytes); std::mt19937 rng(1);
    for (size_t i = 0; i < wbytes; ++i) hw[i] = rng() & 0x7f;
    for (size_t i = wbytes; i < hw.size(); ++i) hw[i] = 120 + (rng() % 8);
    std::vector<__nv_bfloat16> hx(size_t(batch) * cols); for (auto &v : hx) v = __float2bfloat16((rng() % 1000) / 500.f - 1.f);
    std::vector<unsigned char *> w(copies);
    for (auto &p : w) { CK(cudaMalloc(&p, hw.size())); CK(cudaMemcpy(p, hw.data(), hw.size(), cudaMemcpyHostToDevice)); }
    __nv_bfloat16 *x; float *parts, *y;
    int splits = splits_override ? splits_override : mx_splits(rows, cols);
    CK(cudaMalloc(&x, hx.size() * 2)); CK(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&parts, size_t(splits) * batch * rows * 4)); CK(cudaMalloc(&y, size_t(batch) * rows * 4));
    const int tiles = batch >= 32 ? 4 : 1;
    dim3 grid(rows / 64, (batch + tiles * 8 - 1) / (tiles * 8), splits);
    size_t ny = size_t(rows) * batch;
    int i = 0;
    auto launch = [&] {
        auto weights = reinterpret_cast<const uint2 *>(w[i % copies]); auto scales = w[i % copies] + wbytes; ++i;
        if (variant == 0) {
            if (tiles == 4) mx_project<false,4><<<grid,128>>>(weights,scales,x,parts,rows,cols,batch,1,splits);
            else mx_project<false><<<grid,128>>>(weights,scales,x,parts,rows,cols,batch,1,splits);
        } else if (variant == 2) {
            if (tiles == 4) mx_project_pf<4,2><<<grid,128>>>(weights,scales,x,parts,rows,cols,batch,1,splits);
            else mx_project_pf<1,2><<<grid,128>>>(weights,scales,x,parts,rows,cols,batch,1,splits);
        } else if (variant == 5) {
            int round = 1, groups_ = 1;
            void *args[] = {(void*)&weights,(void*)&scales,(void*)&x,(void*)&parts,(void*)&y,(void*)&rows,(void*)&cols,(void*)&batch,(void*)&groups_,(void*)&splits,(void*)&round};
            if (tiles == 4) cudaLaunchCooperativeKernel((void*)mx_project_coop<4>, grid, dim3(128), args, 0, nullptr);
            else cudaLaunchCooperativeKernel((void*)mx_project_coop<1>, grid, dim3(128), args, 0, nullptr);
            return;
        } else {
            if (tiles == 4) mx_project_pf<4,4><<<grid,128>>>(weights,scales,x,parts,rows,cols,batch,1,splits);
            else mx_project_pf<1,4><<<grid,128>>>(weights,scales,x,parts,rows,cols,batch,1,splits);
        }
        mx_sum<<<(ny+255)/256,256>>>(parts,y,ny,splits,true);
    };
    for (int k = 0; k < 10; ++k) launch();
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a)); for (int k = 0; k < reps; ++k) launch(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float ms; CK(cudaEventElapsedTime(&ms, a, b)); double us = ms * 1000 / reps;
    printf("%-8s rows %5d cols %5d batch %3d var %d splits %2d grid (%d,%d,%d): %7.1f us  %.1f MB -> %5.0f GB/s\n",
           cs.name, rows, cols, batch, variant, splits, grid.x, grid.y, grid.z, us, wbytes / 1e6, wbytes / us / 1e3);
    CK(cudaGetLastError());
    for (auto p : w) cudaFree(p); cudaFree(x); cudaFree(parts); cudaFree(y);
    return 0;
}
int main(int argc, char **argv) {
    int dev = argc > 1 ? atoi(argv[1]) : 0; CK(cudaSetDevice(dev));
    Case cases[] = {{"wq_a",1280,5120},{"wkv",512,5120},{"wq_b/2",16384,1280},{"wo_a/2",4096,4096},{"wo_b/2",2560,8192}};
    for (auto cs : cases) for (int batch : {8, 32}) {
        run(cs, batch, 0, 0, 40, 200);
        run(cs, batch, 0, 5, 40, 200);
        if (mx_splits(cs.rows, cs.cols) < 8) { run(cs, batch, 8, 0, 40, 200); run(cs, batch, 8, 5, 40, 200); }
    }
    return 0;
}
