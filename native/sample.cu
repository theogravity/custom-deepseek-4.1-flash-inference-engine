#include <cuda_runtime.h>
#include "stream.cuh"
#include <cuda_bf16.h>
#include <cmath>
#include <curand_kernel.h>

// Negative IDs propagate nonfinite logits. Equal scores prefer the smaller token.
struct Winner { float value; int id; };
__device__ Winner best(Winner a, Winner b) {
    if (a.id < 0 || b.id < 0) return {0.f,-1};
    return b.value > a.value || (b.value == a.value && b.id < a.id) ? b : a;
}
__device__ Winner warp_best(Winner v) {
    for(int d=16; d; d/=2) {
        Winner n{__shfl_down_sync(0xffffffff,v.value,d),__shfl_down_sync(0xffffffff,v.id,d)};
        v=best(v,n);
    }
    return v;
}
__device__ void block_best(Winner v, Winner *out, float *id_out) {
    __shared__ Winner warps[8];
    v=warp_best(v);
    if ((threadIdx.x&31)==0) warps[threadIdx.x/32]=v;
    __syncthreads();
    if (threadIdx.x<32) {
        v=threadIdx.x<8 ? warps[threadIdx.x] : Winner{-INFINITY,INT_MAX};
        v=warp_best(v);
        if (threadIdx.x==0) {
            if (out) *out=v;
            if (id_out) *id_out=float(v.id);
        }
    }
}
template<bool Sample>
__global__ void score_parts(const float *scores, Winner *parts, int vocab, float temperature, unsigned long long seed) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    Winner v{-INFINITY,INT_MAX};
    if (i<vocab) {
        float s=scores[size_t(blockIdx.y)*vocab+i];
        if constexpr(Sample) {
            uint4 bits=curand_Philox4x32_10(make_uint4(i,blockIdx.y,0,0),make_uint2(unsigned(seed),unsigned(seed>>32)));
            // Midpoints of 2^23 bins, strictly inside (0,1) in binary32.
            float u=(float(bits.x>>9)+0.5f)*0x1p-23f;
            float noise=logf(-logf(u));
            s=temperature>=1.f ? s/temperature-noise : s-temperature*noise;
        }
        v={s,isfinite(s)?i:-1};
    }
    block_best(v,&parts[size_t(blockIdx.y)*gridDim.x+blockIdx.x],nullptr);
}
__global__ void finish_parts(const Winner *parts,int count,float *ids) {
    Winner w{-INFINITY,INT_MAX};
    for (int i=threadIdx.x;i<count;i+=blockDim.x)
        w=best(w,parts[size_t(blockIdx.x)*count+i]);
    block_best(w,nullptr,ids+blockIdx.x);
}
extern "C" int ds4_argmax(int device,const float *logits,float *scratch,float *ids,int rows,int cols) {
    auto e=cudaSetDevice(device); if (e!=cudaSuccess) return e;
    int parts=(cols+255)/256;
    score_parts<false><<<dim3(parts,rows), 256, 0, ds_stream()>>>(logits,(Winner*)scratch,cols,0,0);
    e=cudaGetLastError(); if (e!=cudaSuccess) return e;
    finish_parts<<<rows, 256, 0, ds_stream()>>>((Winner*)scratch,parts,ids);
    return cudaGetLastError();
}

extern "C" int ds4_sample(int device,const float *logits,float *scratch,float *ids,int rows,int cols,float temperature,unsigned long long seed) {
    auto e=cudaSetDevice(device); if (e!=cudaSuccess) return e;
    int parts=(cols+255)/256;
    score_parts<true><<<dim3(parts,rows), 256, 0, ds_stream()>>>(logits,(Winner*)scratch,cols,temperature,seed);
    e=cudaGetLastError(); if(e!=cudaSuccess)return e;
    finish_parts<<<rows, 256, 0, ds_stream()>>>((Winner*)scratch,parts,ids); return cudaGetLastError();
}
// Each warp computes a rank-256 Markov bias for eight vocabulary entries.
// Previous predictions and both BF16 Markov tables stay on the device across K.
__global__ void markov_parts(const __nv_bfloat16 *emb,const __nv_bfloat16 *head,
        const float *base,int vocab,int seed,const float *prior,Winner *out) {
    int source=prior ? int(*prior) : seed;
    if (source<0 || source>=vocab) {
        if (threadIdx.x==0) out[blockIdx.x]={0.f,-1};
        return;
    }
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    float x[8];
    #pragma unroll
    for(int j=0;j<8;++j) x[j]=__bfloat162float(emb[size_t(source)*256+lane+j*32]);
    Winner w{-INFINITY,INT_MAX};
    for(int t=0;t<8;++t) {
        int id=blockIdx.x*64+t*8+warp;
        if (id>=vocab) continue;
        float sum=0;
        #pragma unroll
        for(int j=0;j<8;++j)
            sum=fmaf(x[j],__bfloat162float(head[size_t(id)*256+lane+j*32]),sum);
        for(int d=16;d;d/=2) sum+=__shfl_down_sync(0xffffffff,sum,d);
        if (!lane) {
            float v=sum+base[id];
            w=best(w,{v,isfinite(v)?id:-1});
        }
    }
    block_best(w,out+blockIdx.x,nullptr);
}
// Best and second-best of the partial winners (the runner-up starts a draft
// branch). `parts` holds one winner per block; a second pass over the block
// that produced the best cannot recover its runner-up, so markov_parts2 keeps
// two winners per block.
struct Winner2 { Winner a, b; };
__device__ Winner2 best2(Winner2 x, Winner y) {
    if (y.id < 0) return x;
    if (x.a.id < 0 || y.value > x.a.value || (y.value == x.a.value && y.id < x.a.id)) return {y, x.a};
    if (x.b.id < 0 || y.value > x.b.value || (y.value == x.b.value && y.id < x.b.id)) return {x.a, y};
    return x;
}
__device__ Winner2 merge2(Winner2 x, Winner2 y) { x = best2(x, y.a); return best2(x, y.b); }
__global__ void markov_parts2(const __nv_bfloat16 *emb,const __nv_bfloat16 *head,
        const float *base,int vocab,int source,Winner2 *out) {
    __shared__ Winner2 warps[8];
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    Winner2 w{{-INFINITY,-1},{-INFINITY,-1}};
    if (source>=0 && source<vocab) {
        float x[8];
        #pragma unroll
        for(int j=0;j<8;++j) x[j]=__bfloat162float(emb[size_t(source)*256+lane+j*32]);
        for(int t=0;t<8;++t) {
            int id=blockIdx.x*64+t*8+warp;
            if (id>=vocab) continue;
            float sum=0;
            #pragma unroll
            for(int j=0;j<8;++j)
                sum=fmaf(x[j],__bfloat162float(head[size_t(id)*256+lane+j*32]),sum);
            for(int d=16;d;d/=2) sum+=__shfl_down_sync(0xffffffff,sum,d);
            if (!lane) {
                float v=sum+base[id];
                if (isfinite(v)) w=best2(w,{v,id});
            }
        }
    }
    if (!lane) warps[warp]=w;
    __syncthreads();
    if (threadIdx.x==0) {
        Winner2 m=warps[0];
        for (int i=1;i<8;++i) m=merge2(m,warps[i]);
        out[blockIdx.x]=m;
    }
}
__global__ void finish_parts2(const Winner2 *parts,int count,float *best_id,float *second_id) {
    __shared__ Winner2 warps[8];
    Winner2 w{{-INFINITY,-1},{-INFINITY,-1}};
    for (int i=threadIdx.x;i<count;i+=blockDim.x) w=merge2(w,parts[i]);
    for(int d=16;d;d/=2) {
        Winner2 n{{__shfl_down_sync(0xffffffff,w.a.value,d),__shfl_down_sync(0xffffffff,w.a.id,d)},
                  {__shfl_down_sync(0xffffffff,w.b.value,d),__shfl_down_sync(0xffffffff,w.b.id,d)}};
        w=merge2(w,n);
    }
    if ((threadIdx.x&31)==0) warps[threadIdx.x/32]=w;
    __syncthreads();
    if (threadIdx.x==0) {
        Winner2 m=warps[0];
        for (int i=1;i<blockDim.x/32;++i) m=merge2(m,warps[i]);
        *best_id=float(m.a.id); *second_id=float(m.b.id);
    }
}
// Draft tree: chain A (`rows` tokens, the greedy Markov chain as ds4_markov)
// plus chain B (`branch_rows` tokens) started from the runner-up at step
// `branch_at` and continued greedily with the same per-position logits.
// ids: [A0..A(rows-1), B0..B(branch_rows-1)]; B is empty when no runner-up exists.
extern "C" int ds4_markov_tree(int device,const void *emb,const void *head,const float *base,
        float *scratch,float *ids,int seed,int rows,int vocab,int branch_at,int branch_rows) {
    if (branch_at<0 || branch_at>=rows || branch_rows<0 || branch_at+branch_rows>rows) return int(cudaErrorInvalidValue);
    auto e=cudaSetDevice(device); if (e!=cudaSuccess) return e;
    int parts=(vocab+63)/64;
    auto *w2=(Winner2*)scratch;
    float *runner=ids+rows+branch_rows;   // scratch slot after the ids
    for(int i=0;i<rows;++i) {
        if (i==branch_at && branch_rows>0) {
            // Two winners for the branch step: A continues with the best, B starts with the runner-up.
            // The source token is the previous A token (or the seed).
            float *prev = i ? ids+i-1 : nullptr;
            float src_host = 0.f;
            if (prev) { e=cudaMemcpy(&src_host,prev,sizeof(float),cudaMemcpyDeviceToHost); if (e!=cudaSuccess) return e; }
            int source = prev ? int(src_host) : seed;
            markov_parts2<<<parts, 256, 0, ds_stream()>>>((const __nv_bfloat16*)emb,(const __nv_bfloat16*)head,
                base+size_t(i)*vocab,vocab,source,w2);
            e=cudaGetLastError(); if (e!=cudaSuccess) return e;
            finish_parts2<<<1, 256, 0, ds_stream()>>>(w2,parts,ids+i,ids+rows);
            e=cudaGetLastError(); if (e!=cudaSuccess) return e;
        } else {
            markov_parts<<<parts, 256, 0, ds_stream()>>>((const __nv_bfloat16*)emb,(const __nv_bfloat16*)head,
                base+size_t(i)*vocab,vocab,seed,i ? ids+i-1 : nullptr,(Winner*)scratch);
            e=cudaGetLastError(); if (e!=cudaSuccess) return e;
            finish_parts<<<1, 256, 0, ds_stream()>>>((Winner*)scratch,parts,ids+i);
            e=cudaGetLastError(); if (e!=cudaSuccess) return e;
        }
    }
    // Chain B: greedy continuation from the runner-up with the logits of positions branch_at+1 ...
    for(int j=1;j<branch_rows;++j) {
        int i=branch_at+j;
        markov_parts<<<parts, 256, 0, ds_stream()>>>((const __nv_bfloat16*)emb,(const __nv_bfloat16*)head,
            base+size_t(i)*vocab,vocab,seed,ids+rows+j-1,(Winner*)scratch);
        e=cudaGetLastError(); if (e!=cudaSuccess) return e;
        finish_parts<<<1, 256, 0, ds_stream()>>>((Winner*)scratch,parts,ids+rows+j);
        e=cudaGetLastError(); if (e!=cudaSuccess) return e;
    }
    (void)runner;
    return 0;
}

extern "C" int ds4_markov(int device,const void *emb,const void *head,const float *base,
        float *scratch,float *ids,int seed,int rows,int vocab) {
    auto e=cudaSetDevice(device); if (e!=cudaSuccess) return e;
    int parts=(vocab+63)/64;
    for(int i=0;i<rows;++i) {
        markov_parts<<<parts, 256, 0, ds_stream()>>>((const __nv_bfloat16*)emb,(const __nv_bfloat16*)head,
            base+size_t(i)*vocab,vocab,seed,i ? ids+i-1 : nullptr,(Winner*)scratch);
        e=cudaGetLastError(); if (e!=cudaSuccess) return e;
        finish_parts<<<1, 256, 0, ds_stream()>>>((Winner*)scratch,parts,ids+i);
        e=cudaGetLastError(); if (e!=cudaSuccess) return e;
    }
    return 0;
}
