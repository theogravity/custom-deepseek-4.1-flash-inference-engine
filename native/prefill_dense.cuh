// Block-scaled MXFP8 GEMM for prompt batches. Decode keeps the retiled W8A16 weight.
#pragma once
#include <cublasLt.h>
#include "stream.cuh"
#include <map>
#include <tuple>

namespace prefill_dense {

static size_t align256(size_t bytes) { return (bytes + 255) / 256 * 256; }

struct Workspace {
    size_t w, sw, x, sx, y, blas, bytes;
    static constexpr size_t algorithm_bytes = 16u << 20;
    Workspace(int outputs, int cols, int tokens) {
        size_t ktiles = (cols + 127) / 128, padded = (tokens + 15) / 16 * 16;
        // The quantized input leads, so its offsets depend only on the input
        // shape: consecutive projections of one input can reuse it.
        x = 0;
        sx = align256(padded * cols);
        w = sx + align256(((padded + 127) / 128) * ktiles * 512);
        sw = w + align256(size_t(outputs) * cols);
        y = sw + align256(((outputs + 127) / 128) * ktiles * 512);
        blas = y + align256(padded * outputs * sizeof(float));
        bytes = blas + algorithm_bytes;
    }
};

// NVIDIA 128-row by four-scale tiles. K is the contiguous contraction dimension.
__device__ size_t scale_offset(int row, int slab, int cols) {
    size_t tile = size_t(row / 128) * ((cols + 127) / 128) + slab / 4;
    return tile * 512 + (row % 32) * 16 + ((row % 128) / 32) * 4 + slab % 4;
}

__global__ void unpack_weight(const uint2 *packed, const uint8_t *scales,
                               uint8_t *plain, uint8_t *swizzled, int cols) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int row = blockIdx.x * 64 + warp * 16 + lane / 4;
    int col = blockIdx.y * 16 + (lane % 4) * 2;
    uint2 q = packed[(size_t(blockIdx.x) * (cols / 16) + blockIdx.y) * 128 + threadIdx.x];
    auto *at = plain + size_t(row) * cols + col;
    *reinterpret_cast<uint16_t *>(at) = uint16_t(q.x);
    *reinterpret_cast<uint16_t *>(at + 8 * cols) = uint16_t(q.x >> 16);
    *reinterpret_cast<uint16_t *>(at + 8) = uint16_t(q.y);
    *reinterpret_cast<uint16_t *>(at + 8 * cols + 8) = uint16_t(q.y >> 16);
    if ((lane % 4) == 0 && (blockIdx.y % 2) == 0) {
        int slab = col / 32;
        uint8_t sf = scales[(row / 32) * (cols / 32) + slab];
        swizzled[scale_offset(row, slab, cols)] = sf;
        swizzled[scale_offset(row + 8, slab, cols)] = sf;
    }
}

__device__ __forceinline__ float qin(const float *p) { return __bfloat162float(__float2bfloat16_rn(*p)); }
__device__ __forceinline__ float qin(const __nv_bfloat16 *p) { return __bfloat162float(*p); }
template <typename X = float>
__global__ void quantize_input(const X *x, uint8_t *quant, uint8_t *scales,
                               int cols, int tokens, int groups) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    float a = col < cols && row < tokens
        ? qin(&x[size_t(row) * groups * cols + col]) : 0.f;
    float peak = fabsf(a);
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff,peak,d));
    if (col >= cols) return;
    int exponent = int(ceilf(log2f(fmaxf(peak, 0.0001f) / 448.f)));
    quant[size_t(row)*cols+col] = __nv_fp8_e4m3(ldexpf(a,-exponent)).__x;
    if (col % 32 == 0) scales[scale_offset(row,col/32,cols)] = uint8_t(exponent + 127);
}

// BF16 output (the consumer stores BF16): the same rounding as round_output.
__global__ void scatter_result_b16(const float *parts, __nv_bfloat16 *output, size_t count,
                                   int rows, int group_rows) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) output[(i / group_rows) * rows + i % group_rows] = __float2bfloat16_rn(parts[i]);
}
__global__ void scatter_result(const float *parts, float *output, size_t count,
                               int rows, int group_rows, bool round_output) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        float v = parts[i];
        output[(i / group_rows) * rows + i % group_rows] =
            round_output ? __bfloat162float(__float2bfloat16_rn(v)) : v;
    }
}

struct Plan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulAlgo_t algorithm{};
    bool initialized = false;
    ~Plan() {
        if (op) cublasLtMatmulDescDestroy(op);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (c) cublasLtMatrixLayoutDestroy(c);
    }
};

struct Executor {
    Buffer scratch;
    cublasLtHandle_t lt = nullptr;
    std::map<std::tuple<int,int,int>,Plan> plans;
    // One-shot (`ds_dense_reuse_input_once`): the caller asserts that this
    // call's input is the unchanged input of the previous call on this
    // executor. The quantized copy is reused when the shape and the scratch
    // allocation still match; otherwise it is quantized as usual.
    bool reuse_next = false;
    const void *last_input = nullptr;
    const void *last_scratch = nullptr;
    int last_cols = 0, last_tokens = 0;
    bool last_b16 = false, last_valid = false;
    ~Executor() { plans.clear(); if (lt) cublasLtDestroy(lt); }
    int multiply(const void *weight, const float *input, float *out, int rows, int cols,
                 int tokens, int groups, bool round_output, bool out_b16 = false) {
        return multiply_groups(weight,input,out,rows,cols,tokens,groups,0,groups,round_output,out_b16);
    }
    // Groups [first, first+count) of a grouped matrix: the input holds `count`
    // consecutive groups per token and the output their rows. Each group's
    // weights, scales, plan and arithmetic are those of the full call.
    int multiply_groups(const void *weight, const float *input, float *out, int rows, int cols,
                        int tokens, int groups, int first, int count, bool round_output,
                        bool out_b16 = false, bool in_b16 = false) {
        const int group_rows = rows / groups, padded = (tokens+15)/16*16;
        Workspace work(group_rows,cols,tokens);
        const bool want_reuse = reuse_next;
        reuse_next = false;
        const void *old_ptr = scratch.ptr;
        const size_t old_cap = scratch.cap;
        if (scratch.resize(work.bytes)) { last_valid = false; return -1; }
        // A regrown scratch holds no quantized input, even at the same address.
        if (scratch.ptr != old_ptr || scratch.cap != old_cap) last_valid = false;
        const bool reuse = want_reuse && last_valid && count == 1 && last_input == input &&
                           last_scratch == scratch.ptr && last_cols == cols && last_tokens == tokens &&
                           last_b16 == in_b16;
        auto *buf = static_cast<uint8_t *>(scratch.ptr);
        void *sa = buf + work.sw, *sb = buf + work.sx;
        auto *result = reinterpret_cast<float *>(buf+work.y);
        if (!lt) BLAS(cublasLtCreate(&lt));
        auto key = std::make_tuple(group_rows,cols,padded);
        auto [it, inserted] = plans.try_emplace(key);
        Plan &p = it->second;
        if (!p.initialized) {
            // A transient initialization failure leaves no partially constructed plan on retry.
            struct Rollback {
                decltype(plans) &cache; decltype(key) id; bool active = true;
                ~Rollback() { if (active) cache.erase(id); }
            } rollback{plans,key};
            BLAS(cublasLtMatmulDescCreate(&p.op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
            cublasOperation_t transpose = CUBLAS_OP_T;
            BLAS(cublasLtMatmulDescSetAttribute(p.op,CUBLASLT_MATMUL_DESC_TRANSA,&transpose,sizeof(transpose)));
            auto scale = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
            for (auto attr : {CUBLASLT_MATMUL_DESC_A_SCALE_MODE,CUBLASLT_MATMUL_DESC_B_SCALE_MODE})
                BLAS(cublasLtMatmulDescSetAttribute(p.op,attr,&scale,sizeof(scale)));
            BLAS(cublasLtMatmulDescSetAttribute(p.op,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&sa,sizeof(sa)));
            BLAS(cublasLtMatmulDescSetAttribute(p.op,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&sb,sizeof(sb)));
            BLAS(cublasLtMatrixLayoutCreate(&p.a,CUDA_R_8F_E4M3,cols,group_rows,cols));
            BLAS(cublasLtMatrixLayoutCreate(&p.b,CUDA_R_8F_E4M3,cols,padded,cols));
            BLAS(cublasLtMatrixLayoutCreate(&p.c,CUDA_R_32F,group_rows,padded,group_rows));
            struct Preference {
                cublasLtMatmulPreference_t handle = nullptr;
                ~Preference() { if (handle) cublasLtMatmulPreferenceDestroy(handle); }
            } pref;
            BLAS(cublasLtMatmulPreferenceCreate(&pref.handle));
            size_t bytes = work.algorithm_bytes;
            BLAS(cublasLtMatmulPreferenceSetAttribute(pref.handle,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes)));
            cublasLtMatmulHeuristicResult_t chosen{};
            int count = 0;
            BLAS(cublasLtMatmulAlgoGetHeuristic(lt,p.op,p.a,p.b,p.c,p.c,pref.handle,1,&chosen,&count));
            if (!count) {
                snprintf(error_message,sizeof(error_message),"no MXFP8 GEMM for N=%d K=%d M=%d",group_rows,cols,padded);
                return -1;
            }
            p.algorithm = chosen.algo;
            p.initialized = true;
            rollback.active = false;
        }
        BLAS(cublasLtMatmulDescSetAttribute(p.op,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&sa,sizeof(sa)));
        BLAS(cublasLtMatmulDescSetAttribute(p.op,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&sb,sizeof(sb)));
        float alpha=1.f,beta=0.f;
        size_t block_elements=size_t(group_rows)*cols;
        const int out_rows = group_rows * count;
        for (int g=first;g<first+count;++g) {
            const int local = g - first;
            auto *q=static_cast<const uint8_t *>(weight)+g*block_elements;
            auto *sf=static_cast<const uint8_t *>(weight)+size_t(rows)*cols+size_t(g)*block_elements/1024;
            unpack_weight<<<dim3(group_rows/64,cols/16), 128, 0, ds_stream()>>>(reinterpret_cast<const uint2 *>(q),sf,buf+work.w,buf+work.sw,cols);
            CUDA(cudaGetLastError());
            if (reuse) {
                // The previous call's quantized input is still at buf+work.x.
            } else if (in_b16)
                quantize_input<<<dim3((cols+255)/256,padded), 256, 0, ds_stream()>>>(reinterpret_cast<const __nv_bfloat16 *>(input)+local*cols,buf+work.x,buf+work.sx,cols,tokens,count);
            else
                quantize_input<<<dim3((cols+255)/256,padded), 256, 0, ds_stream()>>>(input+local*cols,buf+work.x,buf+work.sx,cols,tokens,count);
            CUDA(cudaGetLastError());
            BLAS(cublasLtMatmul(lt,p.op,&alpha,buf+work.w,p.a,buf+work.x,p.b,&beta,result,p.c,result,p.c,
                               &p.algorithm,buf+work.blas,work.algorithm_bytes,nullptr));
            size_t elements=size_t(tokens)*group_rows;
            if (out_b16)
                scatter_result_b16<<<(elements+255)/256, 256, 0, ds_stream()>>>(result,reinterpret_cast<__nv_bfloat16 *>(out)+local*group_rows,elements,out_rows,group_rows);
            else
                scatter_result<<<(elements+255)/256, 256, 0, ds_stream()>>>(result,out+local*group_rows,elements,out_rows,group_rows,round_output);
            CUDA(cudaGetLastError());
        }
        last_valid = count == 1;
        last_input = input; last_scratch = scratch.ptr; last_cols = cols; last_tokens = tokens; last_b16 = in_b16;
        return 0;
    }
};
} // namespace prefill_dense
