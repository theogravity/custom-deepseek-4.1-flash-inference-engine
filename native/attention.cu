#include <cuda_runtime.h>
#include "stream.cuh"
#include <cub/block/block_radix_sort.cuh>
#include <cub/device/device_segmented_radix_sort.cuh>
#include <cub/device/device_radix_sort.cuh>
#if __has_include(<cub/device/device_topk.cuh>)
#include <cub/device/device_topk.cuh>
#endif
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <new>
#include <type_traits>

namespace {
constexpr int dim = 512, heads = 64, win = 128, top = 512;
constexpr int ih = 32, idim = 128;
// Retains up to 129 tentative rows alongside the 127 committed rows needed by attention.
constexpr int ring_rows = 2 * win;
constexpr int block = 256;
constexpr int align = 256;

inline int attention_error(cudaError_t status, const char *call, int line) {
    if (status == cudaErrorMemoryAllocation)
        std::fprintf(stderr, "attention OOM at line %d: %s\n", line, call);
    return int(status);
}
#define TRY(call) do { cudaError_t rc_ = (call); if (rc_ != cudaSuccess) return attention_error(rc_, #call, __LINE__); } while (0)

struct Buffer {
    void *ptr = nullptr;
    size_t capacity = 0;
    cudaEvent_t flash_copied = nullptr, flash_dst_ready = nullptr;
    ~Buffer() {
        if (ptr) cudaFree(ptr);
        if (flash_copied) cudaEventDestroy(flash_copied);
        if (flash_dst_ready) cudaEventDestroy(flash_dst_ready);
    }

    cudaError_t grow(size_t bytes, size_t preserve = 0, bool exact = false, int *malloc_oom = nullptr) {
        if (bytes <= capacity) return cudaSuccess;
        size_t n = exact ? bytes : std::max(bytes, capacity + capacity / 2);
        void *next = nullptr;
        cudaError_t rc = cudaMalloc(&next, n);
        if (rc != cudaSuccess) {
            // An allocation failure is recoverable for another live session.
            // Consume only the matching last error to keep later launches clean.
            if (malloc_oom) *malloc_oom = rc == cudaErrorMemoryAllocation;
            if (rc == cudaErrorMemoryAllocation && cudaPeekAtLastError() == rc) cudaGetLastError();
            return rc;
        }
        if (preserve) {
            rc = cudaMemcpy(next, ptr, preserve, cudaMemcpyDeviceToDevice);
            if (rc != cudaSuccess) { cudaFree(next); return rc; }
        }
        if (ptr) cudaFree(ptr);
        ptr = next;
        capacity = n;
        return cudaSuccess;
    }
};

// A single scratch allocation per session/device, with 256-byte aligned slices.
struct Layout {
    size_t used = 0;
    template<typename T> size_t slice(size_t count) {
        const size_t offset = used;
        used += (sizeof(T) * count + align - 1) / align * align;
        return offset;
    }
};

template<typename T> T *at(Buffer *b, size_t offset) {
    return reinterpret_cast<T *>(static_cast<char *>(b->ptr) + offset);
}

__device__ float fp8_value(uint8_t code) {
    __nv_fp8_e4m3 v; v.__x = code; return float(v);
}

__device__ float bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// The CPU reference accumulates squares in feature order without contraction.
// Compute the products in parallel, then preserve that order for the single sum.
template<bool RoundInput>
__global__ void normalize_rows(float *x, const float *gamma, int width) {
    extern __shared__ float squares[];
    __shared__ float inv;
    float *row = x + size_t(blockIdx.x) * width;
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        const float v = RoundInput ? bf16(row[j]) : row[j];
        squares[j] = __fmul_rn(v, v);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0;
        for (int j = 0; j < width; ++j) sum = __fadd_rn(sum, squares[j]);
        inv = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum, float(width)), 1e-20f)));
    }
    __syncthreads();
    for (int j = threadIdx.x; j < width; j += blockDim.x)
        row[j] = bf16(__fmul_rn(__fmul_rn(RoundInput ? bf16(row[j]) : row[j], inv), gamma[j]));
}

// One block per head. The sine/cosine pairs come from the same host sin_cos
// implementation as the compressed source. Quantization groups span whole warps.
__global__ void transform_heads(float *data, __nv_bfloat16 *window, const float2 *freqs,
                                int nheads, int cols, int group, bool inverse) {
    __shared__ float row[dim];
    const size_t off = size_t(blockIdx.x) * cols;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) row[j] = bf16(data[off + j]);
    __syncthreads();
    if (threadIdx.x < 32) {
        const int k = cols - 64 + threadIdx.x * 2;
        const float2 f = freqs[size_t(blockIdx.x / nheads) * 32 + threadIdx.x];
        const float s = inverse ? -f.x : f.x;
        const float a = row[k], b = row[k + 1];
        row[k] = bf16(__fsub_rn(__fmul_rn(a, f.y), __fmul_rn(b, s)));
        row[k + 1] = bf16(__fadd_rn(__fmul_rn(a, s), __fmul_rn(b, f.y)));
    }
    __syncthreads();
    const int quant_cols = window ? cols - 64 : cols;
    if (group) {
        const int lane = threadIdx.x % 32;
        for (int start = (threadIdx.x / 32) * group; start < quant_cols;
             start += (blockDim.x / 32) * group) {
            float peak = 1e-4f;
            for (int j = lane; j < group; j += 32) peak = fmaxf(peak, fabsf(row[start+j]));
            for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
            const unsigned bits = __float_as_uint(__fmul_rn(peak, 1.f / 448.f));
            const float scale = __uint_as_float((bits + 0x7fffffu) & 0x7f800000u);
            for (int j = lane; j < group; j += 32) {
                const float v = __fdiv_rn(row[start+j], scale);
                row[start+j] = float(__nv_fp8_e4m3(v)) * scale;
            }
        }
        __syncthreads();
    }
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        if (window) window[off+j] = __float2bfloat16_rn(row[j]);
        else data[off+j] = row[j];
    }
}

// Fused prompt-attention query/output passes (`DS4_FLASH_ROT`): the same
// per-row arithmetic as transform_heads (q: rotate, no quantization; output:
// inverse rotate + 32-column FP8 QDQ), fused with the BF16 casts around the
// flash kernel so the 32-head fp32 tensors are read and written once.
__device__ void rope_row(float *row, const float2 *freqs, int nheads, bool inverse) {
    if (threadIdx.x < 32) {
        const int k = dim - 64 + threadIdx.x * 2;
        const float2 f = freqs[size_t(blockIdx.x / nheads) * 32 + threadIdx.x];
        const float s = inverse ? -f.x : f.x;
        const float a = row[k], b = row[k + 1];
        row[k] = bf16(__fsub_rn(__fmul_rn(a, f.y), __fmul_rn(b, s)));
        row[k + 1] = bf16(__fadd_rn(__fmul_rn(a, s), __fmul_rn(b, f.y)));
    }
}
__device__ __forceinline__ float qload(const float *p) { return bf16(*p); }
__device__ __forceinline__ float qload(const __nv_bfloat16 *p) { return __bfloat162float(*p); }
template <typename Q>
__global__ void rot_cast_q(const Q *data, const float2 *freqs, int nheads, __nv_bfloat16 *dst) {
    __shared__ float row[dim];
    const size_t off = size_t(blockIdx.x) * dim;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) row[j] = qload(&data[off + j]);
    __syncthreads();
    rope_row(row, freqs, nheads, false);
    __syncthreads();
    for (int j = threadIdx.x; j < dim; j += blockDim.x) dst[off + j] = __float2bfloat16_rn(row[j]);
}
__device__ __forceinline__ void ostore(float *p, float v) { *p = v; }
__device__ __forceinline__ void ostore(__nv_bfloat16 *p, float v) { *p = __float2bfloat16_rn(v); }
template <typename O>
__global__ void cast_rot_out(const __nv_bfloat16 *src, const float2 *freqs, int nheads, O *out) {
    __shared__ float row[dim];
    constexpr int group = 32;
    const size_t off = size_t(blockIdx.x) * dim;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) row[j] = bf16(__bfloat162float(src[off + j]));
    __syncthreads();
    rope_row(row, freqs, nheads, true);
    __syncthreads();
    const int lane = threadIdx.x % 32;
    for (int start = (threadIdx.x / 32) * group; start < dim; start += (blockDim.x / 32) * group) {
        float peak = 1e-4f;
        for (int j = lane; j < group; j += 32) peak = fmaxf(peak, fabsf(row[start+j]));
        for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
        const unsigned bits = __float_as_uint(__fmul_rn(peak, 1.f / 448.f));
        const float scale = __uint_as_float((bits + 0x7fffffu) & 0x7f800000u);
        for (int j = lane; j < group; j += 32) {
            const float v = __fdiv_rn(row[start+j], scale);
            row[start+j] = float(__nv_fp8_e4m3(v)) * scale;
        }
    }
    __syncthreads();
    for (int j = threadIdx.x; j < dim; j += blockDim.x) ostore(&out[off + j], row[j]);
}

// Two-token compressor softmax, independent for every feature. Carry holds
// [KV, gate] of the preceding unpaired row, when present. The elementary
// FP32 operations follow pool_pairs exactly; round exp from FP64 to avoid
// extra approximation in CUDA's single-precision expf implementation.
// carry_gate: the carried row's gates (null = carry + dim, one [kv; gates] row).
__global__ void pool_pair_rows(const float *kv, const float *gate, const float *carry, float *out,
                               const float *carry_gate = nullptr) {
    int pair = blockIdx.x;
    int second = 2 * pair + (carry ? 0 : 1);
    const float *right = kv + size_t(second)*dim, *gr = gate + size_t(second)*dim;
    const float *left = second ? right-dim : carry;
    const float *gl = second ? gr-dim : (carry_gate ? carry_gate : carry+dim);
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float m = fmaxf(gl[j], gr[j]);
        float da = __fsub_rn(gl[j],m), db = __fsub_rn(gr[j],m);
        float a = da == 0.f ? 1.f : __double2float_rn(exp(double(da)));
        float b = db == 0.f ? 1.f : __double2float_rn(exp(double(db)));
        float num = __fadd_rn(__fmul_rn(left[j],a),__fmul_rn(right[j],b));
        out[size_t(pair)*dim+j] = __fdiv_rn(num,__fadd_rn(a,b));
    }
}

// Match the checkpoint's record layout. One warp quantizes a 128-column
// index key or a 64-column non-rotary key/value group.
__global__ void pack_compressor(const float *values,const float *keys,uint8_t *value_bytes,uint8_t *key_bytes) {
    int row=blockIdx.x, warp=threadIdx.x/32, lane=threadIdx.x%32;
    auto *value=value_bytes+size_t(row)*584;
    auto *index=key_bytes+size_t(row)*132;
    const float *src=warp==7 ? keys+size_t(row)*128 : values+size_t(row)*512+warp*64;
    int width=warp==7 ? 128 : 64;
    float peak=1e-4f;
    for(int j=lane;j<width;j+=32) peak=fmaxf(peak,fabsf(src[j]));
    for(int d=16;d;d/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,d));
    unsigned bits=(__float_as_uint(__fmul_rn(peak,1.f/448.f))+0x7fffffu)&0x7f800000u;
    float scale=__uint_as_float(bits);
    uint8_t *dst=warp==7 ? index : value+warp*64;
    for(int j=lane;j<width;j+=32) dst[j]=__nv_fp8_e4m3(__fdiv_rn(src[j],scale)).__x;
    if (!lane) {
        if (warp==7) { *reinterpret_cast<float *>(index+128)=scale; value[583]=0; }
        else value[576+warp]=bits>>23;
    }
    if(threadIdx.x<64) reinterpret_cast<__nv_bfloat16 *>(value+448)[threadIdx.x]=
        __float2bfloat16_rn(values[size_t(row)*512+448+threadIdx.x]);
}

__device__ float unpack_value(const uint8_t *row, int col) {
    if (col < 448) {
        const float scale = __uint_as_float(unsigned(row[576+col/64]) << 23);
        return fp8_value(row[col])*scale;
    }
    const auto *rope = reinterpret_cast<const __nv_bfloat16 *>(row + 448);
    return __bfloat162float(rope[col-448]);
}

__global__ void gather(const uint8_t *compressed, const int *picks, int width,
                       __nv_bfloat16 *selected, int count) {
    int row = blockIdx.x;
    if (row >= count) return;
    int id = picks[row];
    if (id < 0) return;
    const uint8_t *src = compressed + size_t(id) * 584;
    for (int j = threadIdx.x; j < dim; j += blockDim.x)
        selected[size_t(row) * dim + j] = __float2bfloat16(unpack_value(src, j));
}

__device__ float warp_sum(float v) {
    for (int d = 16; d; d /= 2) v += __shfl_down_sync(0xffffffffu, v, d);
    return v;
}

__device__ const __nv_bfloat16 *window_row(const __nv_bfloat16 *prior, const __nv_bfloat16 *current,
                                        int pos, int token) {
    return token < pos ? prior + (token % ring_rows) * dim : current + size_t(token - pos) * dim;
}

__global__ void attend(const float *queries, const __nv_bfloat16 *prior,
                       const __nv_bfloat16 *current, int pos, int tile, int span, bool decode,
                       const __nv_bfloat16 *selected, const int *picks, int width,
                       const float *sink, float *out) {
    const int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const int lane = tid % 32, warp = tid / 32;
    const int end = pos + tile + t + 1;
    const int nwindow = min(win, end);
    // The reference reserves window columns before compressed columns, even
    // while the ring is filling. Prefill pads on the right. Decode traverses
    // the ring oldest-first, putting unfilled slots on the left.
    const int first = decode ? span - nwindow : 0;
    const int n = span + width;
    const __nv_bfloat16 *c = width ? selected + size_t(t) * width * dim : nullptr;
    const size_t qoff = (size_t(t) * heads + h) * dim;
    __shared__ float q[dim], scores[win + top], probs[win + top], divisor;
    q[tid] = queries[qoff + tid]; q[tid + block] = queries[qoff + tid + block];
    __syncthreads();
    for (int p = warp; p < n; p += block / 32) {
        float dot = 0.f;
        bool valid = (p >= first && p < first + nwindow) || (p >= span && picks[t * width + p - span] >= 0);
        if (valid) {
            const __nv_bfloat16 *k = p < span ? window_row(prior, current, pos, end - nwindow + p - first) : c + (p-span) * dim;
            for (int j = lane; j < dim; j += 32) dot = fmaf(q[j], __bfloat162float(k[j]), dot);
        }
        dot = warp_sum(dot);
        if (lane == 0) scores[p] = valid ? dot * rsqrtf(float(dim)) : -INFINITY;
    }
    __syncthreads();
    // Match the reference's blockwise BF16 probability casts and FP32 denominator.
    // The extra sink is a logit with a zero value vector.
    __shared__ float maxima[(win + top + 63) / 64], final_max;
    if (tid < (n + 63) / 64) {
        float m = -INFINITY;
        for (int p = tid * 64; p < min(n, (tid + 1) * 64); ++p) m = fmaxf(m, scores[p]);
        maxima[tid] = m;
    }
    __syncthreads();
    if (!tid) {
        float m = -1e30f;
        for (int i = 0; i < (n + 63) / 64; ++i) { m = fmaxf(m, maxima[i]); maxima[i] = m; }
        final_max = fmaxf(m, sink[h]);
    }
    __syncthreads();
    float sum = 0;
    for (int p = tid; p < n; p += block) {
        const float max_tile = maxima[p / 64];
        const float e = expf(scores[p] - max_tile);
        probs[p] = __bfloat162float(__float2bfloat16(e)) * expf(max_tile - final_max);
        sum += expf(scores[p] - final_max);
    }
    __shared__ float partial[block / 32];
    sum = warp_sum(sum);
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    if (!tid) {
        sum = expf(sink[h] - final_max);
        for (int i = 0; i < block / 32; ++i) sum += partial[i];
        divisor = sum;
    }
    __syncthreads();
    float a = 0, b = 0;
    for (int p = 0; p < n; ++p) {
        if (probs[p] == 0) continue;
        const __nv_bfloat16 *v = p < span ? window_row(prior, current, pos, end - nwindow + p - first) : c + (p-span) * dim;
        a = fmaf(probs[p], __bfloat162float(v[tid]), a);
        b = fmaf(probs[p], __bfloat162float(v[tid + block]), b);
    }
    out[qoff + tid] = __bfloat162float(__float2bfloat16(a / divisor));
    out[qoff + tid + block] = __bfloat162float(__float2bfloat16(b / divisor));
}

#include "attention_fast.cuh"

// One warp scores one compressed index position against all 32 query heads.
__global__ void score_keys(const uint8_t *keys, const float *queries, const float *weights,
                           const int *ids, int width, float *scores) {
    const int t = blockIdx.y, lane = threadIdx.x % 32;
    const int slot = blockIdx.x * (block / 32) + threadIdx.x / 32;
    if (slot >= width) return;
    const int k = ids ? ids[t * width + slot] : slot;
    if (k < 0) { if (!lane) scores[t * width + slot] = -INFINITY; return; }
    const uint8_t *row = keys + size_t(k) * 132;
    float key[4];
    for (int j = 0; j < 4; ++j) key[j] = fp8_value(row[lane + 32*j]) * *reinterpret_cast<const float *>(row + 128);
    float score = 0;
    for (int h = 0; h < ih; ++h) {
        const float *q = queries + (size_t(t) * ih + h) * idim;
        float dot = 0;
        for (int j = 0; j < 4; ++j) dot = fmaf(key[j], q[lane + j*32], dot);
        dot = warp_sum(dot);
        if (!lane) {
            score = fmaf(fmaxf(0, dot), bf16(bf16(weights[t * ih + h]) / 64.f), score);
        }
    }
    if (!lane) scores[t * width + slot] = score;
}
#include "attention_score.cuh"
#include "attention_index.cuh"
#ifdef DS4_FLASHINFER_PREFILL
#include "attention_flash.cuh"
#endif
} // namespace

extern "C" void *ds4_attn_buffer_new() { return new(std::nothrow) Buffer; }
extern "C" void ds4_attn_buffer_free(int dev, void *buffer) {
    int prior;
    if (cudaGetDevice(&prior) != cudaSuccess) return;
    if (cudaSetDevice(dev) != cudaSuccess) return;
    delete static_cast<Buffer *>(buffer);
    if (prior != dev) cudaSetDevice(prior);
}
extern "C" int ds_pinned_h2d(int device, void *dst, const void *src, size_t bytes);
extern "C" int ds4_attn_upload(int dev, void *buffer, const uint8_t *bytes,
                                size_t old, size_t n) {
    TRY(cudaSetDevice(dev));
    auto *b = static_cast<Buffer *>(buffer);
    TRY(b->grow(old + n, old));
    if (n && ds_pinned_h2d(dev, at<uint8_t>(b, old), bytes, n) != 0)
        TRY(cudaMemcpy(at<uint8_t>(b, old), bytes, n, cudaMemcpyHostToDevice));
    return 0;
}

extern "C" void *ds4_attn_data(void *handle) {
    return static_cast<Buffer *>(handle)->ptr;
}

extern "C" int ds4_attn_read(int dev, const void *src, void *dst, size_t bytes) {
    TRY(cudaSetDevice(dev));
    TRY(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
    return 0;
}

// The persistent BF16 window is indexed by absolute token position modulo ring_rows.
// Only its live suffix is serialized. Prefill chunks may exceed ring capacity.
extern "C" int ds4_attn_window(int dev, void *handle, int start, int rows,
                               void *data, cudaMemcpyKind kind) {
    TRY(cudaSetDevice(dev));
    auto *b = static_cast<Buffer *>(handle);
    constexpr size_t row_bytes = dim * sizeof(__nv_bfloat16);
    TRY(b->grow(ring_rows * row_bytes));
    auto *ring = at<uint8_t>(b, 0);
    auto *chunk = static_cast<uint8_t *>(data);
    const int slot = start % ring_rows;
    const int first = std::min(rows, ring_rows - slot);
    auto copy = [&](int offset, int slot, int n) {
        if (!n) return cudaSuccess;
        void *r = ring + slot * row_bytes, *c = chunk + offset * row_bytes;
        if (kind == cudaMemcpyDeviceToHost) return cudaMemcpy(c, r, n * row_bytes, kind);
        if (kind == cudaMemcpyDeviceToDevice) return cudaMemcpyAsync(r, c, n * row_bytes, kind, ds_stream());
        return cudaMemcpy(r, c, n * row_bytes, kind);
    };
    TRY(copy(0, slot, first));
    TRY(copy(first, 0, rows - first));
    return 0;
}

// Grouped window-ring writes: one block per row, (dst, src) pairs of BF16 rows.
__global__ void window_rows(const unsigned long long *pairs) {
    auto *dst = reinterpret_cast<uint4 *>(pairs[2 * blockIdx.x]);
    const auto *src = reinterpret_cast<const uint4 *>(pairs[2 * blockIdx.x + 1]);
    constexpr int words = dim * sizeof(__nv_bfloat16) / sizeof(uint4);
    for (int i = threadIdx.x; i < words; i += blockDim.x) dst[i] = src[i];
}
extern "C" int ds4_attn_window_rows(int dev, const void *pairs, int rows) {
    TRY(cudaSetDevice(dev));
    if (rows) window_rows<<<rows, 64, 0, ds_stream()>>>(static_cast<const unsigned long long *>(pairs));
    return (int)cudaGetLastError();
}

extern "C" int ds4_attn_normalize(int dev, float *x, const float *gamma, int width, int batch) {
    TRY(cudaSetDevice(dev));
    if (width < 1 || width > 5120) return (int)cudaErrorInvalidValue;
    normalize_rows<true><<<batch, 256, width * sizeof(float), ds_stream()>>>(x, gamma, width);
    return (int)cudaGetLastError();
}

extern "C" int ds4_attn_transform(int dev, float *x, uint16_t *window, const float *freqs,
                                   int nheads, int cols, int group, int inverse, int batch) {
    TRY(cudaSetDevice(dev));
    transform_heads<<<batch * nheads, 128, 0, ds_stream()>>>(x, reinterpret_cast<__nv_bfloat16 *>(window),
        reinterpret_cast<const float2 *>(freqs), nheads, cols, group, inverse != 0);
    return (int)cudaGetLastError();
}

extern "C" int ds4_attn_sparse(int dev, void *scratch, const float *queries, const uint16_t *prior,
        const uint16_t *current, int pos, int tile, int span, int decode, const void *cache,
        const int *ids, int width, const float *sinks, int batch, float *out) {
    TRY(cudaSetDevice(dev));
    auto *b = static_cast<Buffer *>(scratch);
    const size_t np = size_t(batch) * width;
    __nv_bfloat16 *selected = nullptr;
    if (np) {
        TRY(b->grow(np * dim * sizeof(__nv_bfloat16)));
        selected = at<__nv_bfloat16>(b, 0);
        const auto *kv = static_cast<const uint8_t *>(static_cast<const Buffer *>(cache)->ptr);
        gather<<<unsigned(np), block, 0, ds_stream()>>>(kv, ids, width, selected, int(np));
        TRY(cudaGetLastError());
    }
    attend<<<dim3(heads,batch), block, 0, ds_stream()>>>(queries, reinterpret_cast<const __nv_bfloat16 *>(prior),
        reinterpret_cast<const __nv_bfloat16 *>(current), pos, tile, span, decode != 0,
        selected, ids, width, sinks, out);
    return (int)cudaGetLastError();
}

struct FastWorkspace {
    Layout layout;
    int tiles, cols;
    size_t ko, so, po, mo, no;
    FastWorkspace(int span, int width, int batch) {
        tiles = (span + width + 63) / 64;
        cols = tiles * 64;
        const size_t nh = size_t(batch)*heads;
        ko = layout.slice<__nv_bfloat16>(size_t(batch)*cols*dim);
        so = layout.slice<float>(nh*cols);
        po = layout.slice<__nv_bfloat16>(nh*cols);
        mo = layout.slice<float>(nh*tiles);
        no = layout.slice<float>(nh);
    }
};
extern "C" size_t ds4_attn_sparse_bytes(int fast, int span, int width, int batch) {
    return fast ? FastWorkspace(span,width,batch).layout.used : size_t(batch)*width*dim*sizeof(__nv_bfloat16);
}
extern "C" int ds4_attn_sparse_fast(int dev, void *scratch, const float *queries, const uint16_t *prior,
        const uint16_t *current, int pos, int tile, int span, int decode, const void *cache,
        const int *ids, int width, const float *sinks, int batch, float *out) {
    TRY(cudaSetDevice(dev));
    auto *buf = static_cast<Buffer *>(scratch);
    FastWorkspace work(span,width,batch);
    int cols=work.cols, tiles=work.tiles;
    TRY(buf->grow(work.layout.used));
    auto *keys = at<__nv_bfloat16>(buf,work.ko), *probs = at<__nv_bfloat16>(buf,work.po);
    auto *scores = at<float>(buf,work.so), *scales = at<float>(buf,work.mo), *norm = at<float>(buf,work.no);
    const auto *kv = width ? static_cast<const uint8_t *>(static_cast<const Buffer *>(cache)->ptr) : nullptr;
    fast_keys<<<dim3(cols,batch), block, 0, ds_stream()>>>(reinterpret_cast<const __nv_bfloat16 *>(prior),
        reinterpret_cast<const __nv_bfloat16 *>(current),kv,ids,width,pos,tile,span,decode,keys);
    TRY(cudaGetLastError());
    fast_qk<<<dim3(tiles,heads/16,batch), block, 0, ds_stream()>>>(queries,keys,cols,scores);
    TRY(cudaGetLastError());
    fast_softmax<<<dim3(heads,batch), block, 0, ds_stream()>>>(scores,ids,width,pos,tile,span,decode,cols,sinks,probs,scales,norm,nullptr);
    TRY(cudaGetLastError());
    fast_pv<<<dim3(dim/64,heads/16,batch), block, 0, ds_stream()>>>(keys,probs,scales,norm,cols,out);
    return (int)cudaGetLastError();
}

extern "C" size_t ds4_attn_sparse_group_bytes(int cols, int total) {
    return FastWorkspace(cols, 0, total).layout.used;
}
// Grouped decode attention over the step's sessions (see FastTok); `cols` is
// the common padded column count (the maximum over the tokens).
extern "C" int ds4_attn_sparse_fast_group(int dev, void *scratch, const void *tok, int total, int cols) {
    TRY(cudaSetDevice(dev));
    auto *buf = static_cast<Buffer *>(scratch);
    FastWorkspace work(cols, 0, total);
    int tiles = work.tiles;
    TRY(buf->grow(work.layout.used));
    auto *keys = at<__nv_bfloat16>(buf,work.ko), *probs = at<__nv_bfloat16>(buf,work.po);
    auto *scores = at<float>(buf,work.so), *scales = at<float>(buf,work.mo), *norm = at<float>(buf,work.no);
    auto *d = static_cast<const FastTok *>(tok);
    fast_keys_g<<<dim3(cols,total), block, 0, ds_stream()>>>(d, keys);
    TRY(cudaGetLastError());
    fast_qk_g<<<dim3(tiles,heads/16,total), block, 0, ds_stream()>>>(d, keys, cols, scores);
    TRY(cudaGetLastError());
    fast_softmax_g<<<dim3(heads,total), block, 0, ds_stream()>>>(d, scores, cols, probs, scales, norm);
    TRY(cudaGetLastError());
    fast_pv_g<<<dim3(dim/64,heads/16,total), block, 0, ds_stream()>>>(d, keys, probs, scales, norm, cols);
    return (int)cudaGetLastError();
}

// Tensor-parallel decode: the same grouped launch over `nheads` heads (each
// descriptor's q/out/sink already point at this device's half).
extern "C" int ds4_attn_sparse_fast_group_heads(int dev, void *scratch, const void *tok, int total, int cols,
                                                int nheads) {
    if (nheads <= 0 || nheads > heads || nheads % 16) return (int)cudaErrorInvalidValue;
    TRY(cudaSetDevice(dev));
    auto *buf = static_cast<Buffer *>(scratch);
    FastWorkspace work(cols, 0, total);
    int tiles = work.tiles;
    TRY(buf->grow(work.layout.used));
    auto *keys = at<__nv_bfloat16>(buf,work.ko), *probs = at<__nv_bfloat16>(buf,work.po);
    auto *scores = at<float>(buf,work.so), *scales = at<float>(buf,work.mo), *norm = at<float>(buf,work.no);
    auto *d = static_cast<const FastTok *>(tok);
    fast_keys_g<<<dim3(cols,total), block, 0, ds_stream()>>>(d, keys);
    TRY(cudaGetLastError());
    fast_qk_g<<<dim3(tiles,nheads/16,total), block, 0, ds_stream()>>>(d, keys, cols, scores);
    TRY(cudaGetLastError());
    fast_softmax_g<<<dim3(nheads,total), block, 0, ds_stream()>>>(d, scores, cols, probs, scales, norm);
    TRY(cudaGetLastError());
    fast_pv_g<<<dim3(dim/64,nheads/16,total), block, 0, ds_stream()>>>(d, keys, probs, scales, norm, cols);
    return (int)cudaGetLastError();
}

// Tree verification: `n_tent` tentative node rows in `current` (by node
// index), `depth[t]` and ancestor bitmasks `anc[t]` (bit j = node j visible,
// including the node itself). The window has `span - n_tent` committed columns.
extern "C" int ds4_attn_sparse_fast_tree(int dev, void *scratch, const float *queries, const uint16_t *prior,
        const uint16_t *current, int pos, int span, int n_tent, const int *depth, const unsigned *anc,
        const void *cache, const int *ids, int width, const float *sinks, int batch, float *out) {
    if (n_tent <= 0 || n_tent > 32 || span < n_tent || batch != n_tent) return (int)cudaErrorInvalidValue;
    TRY(cudaSetDevice(dev));
    auto *buf = static_cast<Buffer *>(scratch);
    FastWorkspace work(span,width,batch);
    int cols=work.cols, tiles=work.tiles;
    TRY(buf->grow(work.layout.used));
    auto *keys = at<__nv_bfloat16>(buf,work.ko), *probs = at<__nv_bfloat16>(buf,work.po);
    auto *scores = at<float>(buf,work.so), *scales = at<float>(buf,work.mo), *norm = at<float>(buf,work.no);
    const auto *kv = width ? static_cast<const uint8_t *>(static_cast<const Buffer *>(cache)->ptr) : nullptr;
    fast_keys_tree<<<dim3(cols,batch), block, 0, ds_stream()>>>(reinterpret_cast<const __nv_bfloat16 *>(prior),
        reinterpret_cast<const __nv_bfloat16 *>(current),kv,ids,width,pos,span,n_tent,depth,anc,keys);
    TRY(cudaGetLastError());
    fast_qk<<<dim3(tiles,heads/16,batch), block, 0, ds_stream()>>>(queries,keys,cols,scores);
    TRY(cudaGetLastError());
    fast_softmax_tree<<<dim3(heads,batch), block, 0, ds_stream()>>>(scores,ids,width,pos,span,n_tent,depth,anc,cols,sinks,probs,scales,norm);
    TRY(cudaGetLastError());
    fast_pv<<<dim3(dim/64,heads/16,batch), block, 0, ds_stream()>>>(keys,probs,scales,norm,cols,out);
    return (int)cudaGetLastError();
}

// Partial pass over a key subset (context-parallel attention): the same
// pipeline, but it exports per (row, head) the maximum and divisor and leaves
// the output unnormalized (fp32). A pass that must not see the sink passes
// sinks of -inf. `ds4_attn_merge` combines two passes.
extern "C" int ds4_attn_sparse_fast_partial(int dev, void *scratch, const float *queries, const uint16_t *prior,
        const uint16_t *current, int pos, int tile, int span, int decode, const void *cache,
        const int *ids, int width, const float *sinks, int batch, float *maxes, float *divisors, float *out) {
    TRY(cudaSetDevice(dev));
    auto *buf = static_cast<Buffer *>(scratch);
    FastWorkspace work(span,width,batch);
    int cols=work.cols, tiles=work.tiles;
    TRY(buf->grow(work.layout.used));
    auto *keys = at<__nv_bfloat16>(buf,work.ko), *probs = at<__nv_bfloat16>(buf,work.po);
    auto *scores = at<float>(buf,work.so), *scales = at<float>(buf,work.mo);
    const auto *kv = width ? static_cast<const uint8_t *>(static_cast<const Buffer *>(cache)->ptr) : nullptr;
    fast_keys<<<dim3(cols,batch), block, 0, ds_stream()>>>(reinterpret_cast<const __nv_bfloat16 *>(prior),
        reinterpret_cast<const __nv_bfloat16 *>(current),kv,ids,width,pos,tile,span,decode,keys);
    TRY(cudaGetLastError());
    fast_qk<<<dim3(tiles,heads/16,batch), block, 0, ds_stream()>>>(queries,keys,cols,scores);
    TRY(cudaGetLastError());
    fast_softmax<<<dim3(heads,batch), block, 0, ds_stream()>>>(scores,ids,width,pos,tile,span,decode,cols,sinks,probs,scales,divisors,maxes);
    TRY(cudaGetLastError());
    fast_pv<<<dim3(dim/64,heads/16,batch), block, 0, ds_stream()>>>(keys,probs,scales,nullptr,cols,out);
    return (int)cudaGetLastError();
}

extern "C" int ds4_attn_merge(int dev, const float *m0, const float *l0, const float *o0,
        const float *m1, const float *l1, const float *o1, int entries, float *out) {
    TRY(cudaSetDevice(dev));
    const size_t n = size_t(entries) * dim;
    fast_merge<<<unsigned((n + 255) / 256), 256, 0, ds_stream()>>>(m0, l0, o0, m1, l1, o1, entries, out);
    return (int)cudaGetLastError();
}

#ifdef DS4_FLASHINFER_PREFILL
extern "C" cudaError_t ds4_flash_launch(const __nv_bfloat16 *, const uint8_t *,
        const int *, const int *, const uint8_t *, const int *, const int *, int, int,
        const float *, __nv_bfloat16 *, float *, int);
extern "C" size_t ds4_flash_lse_floats(int rows, int heads);

// The launch's LSE writes for a tile of `rows` must stay inside the LSE
// slice; the window-index slice follows it and is read by the same launch.
static bool flash_lse_fits(const FlashWorkspace &w, int rows, int nheads) {
    return rows <= w.queries && w.lse + ds4_flash_lse_floats(rows, nheads) * sizeof(float) <= w.swa_ids;
}
// Host-only layout probe for tests: slice offsets in bytes and the largest
// LSE write end over every query tile of the call.
extern "C" void ds4_attn_flash_lse_layout(int pos, int batch, int compressed_rows, int width, int nheads,
        size_t *lse, size_t *swa_ids, size_t *lse_end) {
    FlashWorkspace w(pos,batch,compressed_rows,width,nheads);
    *lse = w.lse;
    *swa_ids = w.swa_ids;
    *lse_end = w.lse;
    for (int t = 0; t < batch; t += flash_tile)
        *lse_end = std::max(*lse_end, w.lse + ds4_flash_lse_floats(std::min(flash_tile, batch-t), nheads) * sizeof(float));
}

extern "C" size_t ds4_attn_flash_bytes(int pos, int batch, int compressed_rows, int width) {
    return FlashWorkspace(pos,batch,compressed_rows,width).layout.used;
}
// Head-parallel prefill builds the window and compressed pages once, mirrors
// them to the peer GPU, and runs each half of the query heads where its
// queries were projected. Page offsets precede every head-sized slice, so a
// 32-head workspace shares the page layout of the 64-head one.
extern "C" size_t ds4_attn_flash_bytes_heads(int pos, int batch, int compressed_rows, int width, int nheads) {
    return FlashWorkspace(pos,batch,compressed_rows,width,nheads).layout.used;
}
extern "C" int ds4_attn_flash_pages(int dev, void *scratch, const uint16_t *prior, const uint16_t *current,
        int pos, int batch, const void *cache, int compressed_rows, int width, int nheads) {
    TRY(cudaSetDevice(dev));
    auto *buf = static_cast<Buffer *>(scratch);
    FlashWorkspace w(pos,batch,compressed_rows,width,nheads);
    TRY(buf->grow(w.layout.used));
    auto swa = at<uint8_t>(buf,w.swa), compressed = at<uint8_t>(buf,w.compressed);
    flash_window_pages<<<w.history + batch + 1, 256, 0, ds_stream()>>>(reinterpret_cast<const __nv_bfloat16 *>(prior),
        reinterpret_cast<const __nv_bfloat16 *>(current),pos,w.history,swa);
    TRY(cudaGetLastError());
    if (width) {
        auto records = static_cast<const uint8_t *>(static_cast<const Buffer *>(cache)->ptr);
        flash_compressed_pages<<<compressed_rows+1, 128, 0, ds_stream()>>>(records,compressed);
        TRY(cudaGetLastError());
    }
    return 0;
}
extern "C" int ds4_attn_flash_heads_rot(int dev, void *scratch, const float *queries, int pos, int batch,
        int compressed_rows, const int *picks, int width, const float *sink, float *out, int nheads,
        const float *freqs, bool q_b16, bool o_b16, uint8_t *store);
extern "C" int ds4_attn_flash_heads(int dev, void *scratch, const float *queries, int pos, int batch,
        int compressed_rows, const int *picks, int width, const float *sink, float *out, int nheads) {
    return ds4_attn_flash_heads_rot(dev, scratch, queries, pos, batch, compressed_rows, picks, width, sink,
                                    out, nheads, nullptr, false, false, nullptr);
}
// `freqs` non-null: queries arrive unrotated and outputs leave rotated and
// quantized (the transform_heads passes are fused into the casts).
extern "C" int ds4_attn_flash_heads_rot(int dev, void *scratch, const float *queries, int pos, int batch,
        int compressed_rows, const int *picks, int width, const float *sink, float *out, int nheads,
        const float *freqs, bool q_b16, bool o_b16, uint8_t *store) {
    TRY(cudaSetDevice(dev));
    if ((q_b16 || o_b16) && !freqs) return (int)cudaErrorInvalidValue;
    auto *buf = static_cast<Buffer *>(scratch);
    FlashWorkspace w(pos,batch,compressed_rows,width,nheads);
    TRY(buf->grow(w.layout.used));
    auto swa = at<uint8_t>(buf,w.swa), compressed = at<uint8_t>(buf,w.compressed);
    if (store) compressed = store;
    auto q = at<__nv_bfloat16>(buf,w.q), result = at<__nv_bfloat16>(buf,w.result);
    auto si = at<int>(buf,w.swa_ids), ei = at<int>(buf,w.extra_ids);
    auto sl = at<int>(buf,w.swa_len), el = at<int>(buf,w.extra_len);
    for (int t = 0; t < batch; t += flash_tile) {
        int rows = std::min(flash_tile, batch-t), count = rows * nheads * dim;
        size_t off = size_t(t) * nheads * dim;
        const auto *f2 = reinterpret_cast<const float2 *>(freqs) + size_t(t) * 32;
        if (freqs && q_b16)
            rot_cast_q<<<rows * nheads, 128, 0, ds_stream()>>>(reinterpret_cast<const __nv_bfloat16 *>(queries) + off, f2, nheads, q);
        else if (freqs) rot_cast_q<<<rows * nheads, 128, 0, ds_stream()>>>(queries+off, f2, nheads, q);
        else flash_cast<<<(count+255)/256, 256, 0, ds_stream()>>>(queries+off,q,count);
        TRY(cudaGetLastError());
        flash_indices<<<rows, 32, 0, ds_stream()>>>(w.history,t,width,w.extra_width,compressed_rows,picks,si,ei,sl,el);
        TRY(cudaGetLastError());
        if (!flash_lse_fits(w, rows, nheads)) {
            std::fprintf(stderr, "FlashInfer LSE writes for %d rows x %d heads overlap the window indices\n", rows, nheads);
            return (int)cudaErrorInvalidValue;
        }
        TRY(ds4_flash_launch(q,swa,si,sl,compressed,ei,el,w.extra_width,rows,sink,result,at<float>(buf,w.lse),nheads));
        if (freqs && o_b16)
            cast_rot_out<<<rows * nheads, 128, 0, ds_stream()>>>(result, f2, nheads, reinterpret_cast<__nv_bfloat16 *>(out) + off);
        else if (freqs) cast_rot_out<<<rows * nheads, 128, 0, ds_stream()>>>(result, f2, nheads, out+off);
        else flash_cast<<<(count+255)/256, 256, 0, ds_stream()>>>(result,out+off,count);
        TRY(cudaGetLastError());
    }
    return 0;
}
extern "C" size_t ds4_attn_flash_page_bytes(int rows) {
    return size_t((rows + 1 + 63) / 64) * flash_page * flash_record;
}
extern "C" int ds4_attn_flash_mirror(int dst_dev, void *dst_scratch, int src_dev, const void *src_scratch,
        int pos, int batch, int compressed_rows, int width, int nheads, cudaEvent_t peer_done,
        int *dst_picks, const int *src_picks, uint8_t *store, int mirrored) {
    FlashWorkspace w(pos,batch,compressed_rows,width,nheads);
    if (!width) store = nullptr;
    TRY(cudaSetDevice(dst_dev));
    auto *dst = static_cast<Buffer *>(dst_scratch);
    TRY(dst->grow(w.layout.used));
    // Picks and new page stores come from the peer's shared scratch pool.
    // Their previous use can be later than the last attention launch.
    if (!dst->flash_dst_ready)
        TRY(cudaEventCreateWithFlags(&dst->flash_dst_ready, cudaEventDisableTiming));
    TRY(cudaEventRecord(dst->flash_dst_ready, ds_stream()));
    TRY(cudaSetDevice(src_dev));
    TRY(cudaStreamWaitEvent(ds_stream(), dst->flash_dst_ready, 0));
    if (peer_done) TRY(cudaStreamWaitEvent(ds_stream(), peer_done, 0));
    auto *src = static_cast<Buffer *>(const_cast<void *>(src_scratch));
    if (store) {
        // Window pages as before; compressed pages from the first page with a
        // row the store does not hold yet (finalized rows never change).
        TRY(cudaMemcpyPeerAsync(at<uint8_t>(dst,w.swa), dst_dev, at<uint8_t>(src,w.swa), src_dev, w.compressed - w.swa, ds_stream()));
        const size_t page_bytes = size_t(flash_page) * flash_record;
        const size_t from = size_t(std::min(mirrored, compressed_rows) + 1) / flash_page * page_bytes;
        const size_t end = ds4_attn_flash_page_bytes(compressed_rows);
        if (end > from)
            TRY(cudaMemcpyPeerAsync(store + from, dst_dev, at<uint8_t>(src,w.compressed) + from, src_dev, end - from, ds_stream()));
    } else {
        size_t pages = w.q - w.swa; // swa and compressed pages are the leading slices
        TRY(cudaMemcpyPeerAsync(at<uint8_t>(dst,w.swa), dst_dev, at<uint8_t>(src,w.swa), src_dev, pages, ds_stream()));
    }
    if (width && dst_picks && src_picks)
        TRY(cudaMemcpyPeerAsync(dst_picks, dst_dev, src_picks, src_dev, size_t(batch) * width * sizeof(int), ds_stream()));
    return 0;
}
// A partial mirror or heads launch can leave writes on the owner and reads
// on the peer even when recording the completion event failed.
extern "C" void ds4_attn_drain_pair(int owner, int peer) {
    for (int dev : {owner, peer}) {
        auto rc = cudaSetDevice(dev);
        if (rc == cudaSuccess) rc = cudaDeviceSynchronize();
        if (rc != cudaSuccess) {
            std::fprintf(stderr, "Unable to retire attention on device %d (status=%d)\n", dev, int(rc));
            ds_release_trace_exit(__FILE__, __LINE__);
        }
    }
    if (cudaSetDevice(owner) != cudaSuccess) ds_release_trace_exit(__FILE__, __LINE__);
}
extern "C" int ds4_attn_flash_peer_rot(int dev, void *scratch, int peer, void *peer_scratch,
        int pos, int batch, int compressed_rows, const int *picks, int *peer_picks, int width,
        const float *queries, const float *sink, float *out, int nheads, const float *freqs, bool q_b16, bool o_b16, uint8_t *store, int mirrored);
extern "C" int ds4_attn_flash_peer(int dev, void *scratch, int peer, void *peer_scratch,
        int pos, int batch, int compressed_rows, const int *picks, int *peer_picks, int width,
        const float *queries, const float *sink, float *out, int nheads) {
    int status = ds4_attn_flash_peer_rot(dev, scratch, peer, peer_scratch, pos, batch, compressed_rows, picks,
                                   peer_picks, width, queries, sink, out, nheads, nullptr, false, false, nullptr, 0);
    if (status) ds4_attn_drain_pair(dev, peer);
    return status;
}
extern "C" int ds4_attn_flash_peer_rot(int dev, void *scratch, int peer, void *peer_scratch,
        int pos, int batch, int compressed_rows, const int *picks, int *peer_picks, int width,
        const float *queries, const float *sink, float *out, int nheads, const float *freqs, bool q_b16, bool o_b16, uint8_t *store, int mirrored) {
    auto &copied = static_cast<Buffer *>(scratch)->flash_copied;
    if (dev < 0 || dev >= 16 || peer < 0 || peer >= 16) return int(cudaErrorInvalidDevice);
    TRY(cudaSetDevice(dev));
    if (!copied) TRY(cudaEventCreateWithFlags(&copied, cudaEventDisableTiming));
    if (int e = ds4_attn_flash_mirror(peer, peer_scratch, dev, scratch, pos, batch, compressed_rows, width,
                                      nheads, nullptr, peer_picks, picks, store, mirrored)) return e;
    TRY(cudaSetDevice(dev));
    TRY(cudaEventRecord(copied, ds_stream()));
    TRY(cudaSetDevice(peer));
    TRY(cudaStreamWaitEvent(ds_stream(), copied, 0));
    if (int e = ds4_attn_flash_heads_rot(peer, peer_scratch, queries, pos, batch, compressed_rows,
                                         width ? peer_picks : nullptr, width, sink, out, nheads, freqs, q_b16, o_b16, store)) return e;
    TRY(cudaSetDevice(dev));
    return 0;
}
extern "C" int ds4_attn_flash(int dev, void *scratch, const float *queries, const uint16_t *prior,
        const uint16_t *current, int pos, int batch, const void *cache, int compressed_rows,
        const int *picks, int width, const float *sink, float *out) {
    if (int e = ds4_attn_flash_pages(dev,scratch,prior,current,pos,batch,cache,compressed_rows,width,heads)) return e;
    return ds4_attn_flash_heads(dev,scratch,queries,pos,batch,compressed_rows,picks,width,sink,out,heads);
}
extern "C" int ds4_attn_flash_rot(int dev, void *scratch, const float *queries, const uint16_t *prior,
        const uint16_t *current, int pos, int batch, const void *cache, int compressed_rows,
        const int *picks, int width, const float *sink, float *out, const float *freqs) {
    if (int e = ds4_attn_flash_pages(dev,scratch,prior,current,pos,batch,cache,compressed_rows,width,heads)) return e;
    return ds4_attn_flash_heads_rot(dev,scratch,queries,pos,batch,compressed_rows,picks,width,sink,out,heads,freqs,false,false,nullptr);
}
#endif
extern "C" size_t ds4_attn_fp8_query_bytes(int rows) {
    Layout l;
    l.slice<IndexFp8Query>(rows);
    return l.used;
}

extern "C" int ds4_attn_scores(int dev, void *scratch, const void *cache, const float *queries,
        const float *weights, const int *ids, int width, int batch, float *out, int score_mode) {
    TRY(cudaSetDevice(dev));
    auto *b = static_cast<Buffer *>(scratch);
    Layout l;
    const size_t ns = size_t(batch) * width;
    auto io=l.slice<int>(ids ? ns : 0), so=l.slice<float>(ns);
    auto qo=l.slice<IndexFp8Query>(score_mode >= 3 ? batch : 0);
    TRY(b->grow(l.used));
    if (ids) TRY(cudaMemcpy(at<int>(b,io),ids,ns*4,cudaMemcpyHostToDevice));
    auto *keys = static_cast<const uint8_t *>(static_cast<const Buffer *>(cache)->ptr);
    TRY(launch_index_scores(score_mode,keys,queries,weights,ids ? at<int>(b,io) : nullptr,
                        width,batch,at<float>(b,so),score_mode >= 3 ? at<IndexFp8Query>(b,qo) : nullptr, ids == nullptr));
    TRY(cudaMemcpy(out,at<float>(b,so),ns*4,cudaMemcpyDeviceToHost));
    return 0;
}

// The Rust caller reserves the full next allocation before growth. Both copies
// coexist until the preserved prefix has moved to the larger allocation.
extern "C" size_t ds4_attn_capacity(void *handle) {
    return static_cast<const Buffer *>(handle)->capacity;
}
extern "C" size_t ds4_attn_growth(void *handle, size_t request) {
    auto capacity=static_cast<const Buffer *>(handle)->capacity;
    return request <= capacity ? 0 : std::max(request,capacity+capacity/2);
}

extern "C" int ds4_attn_index_bytes(int width, int rows, size_t *bytes) {
    // Fixtures can execute any scorer or request candidate blocks. Reserve the
    // maximum without requiring each fixture to know the dispatch policy.
    IndexWorkspace full, sampled;
    TRY(full.plan(width,rows,0,true));
    TRY(sampled.plan(width,rows,3,true));
    *bytes=std::max(full.bytes,sampled.bytes);
    return 0;
}

extern "C" int ds4_attn_scan_bytes(int width,int rows,int score_mode,int out_blocks,size_t *bytes) {
    IndexWorkspace plan;
    TRY(plan.plan(width,rows,score_mode,out_blocks!=0));
    *bytes=plan.bytes;
    return 0;
}

extern "C" int ds4_attn_index_ids(int dev, int *out, int width, int pos, int ratio, int rows) {
    TRY(cudaSetDevice(dev));
    index_ids<<<dim3((width+block-1)/block,rows), block, 0, ds_stream()>>>(nullptr,out,width,pos,ratio);
    return cudaGetLastError();
}

static int select_index_data(int dev, uint8_t *work, const uint8_t *packed, const float *queries,
        const float *weights, const int *candidates, int width, int pos, int ratio, int rows,
        int *picks, int *out_blocks, int score_mode) {
    TRY(cudaSetDevice(dev));
    IndexWorkspace s;
    TRY(s.plan(width,rows,score_mode,out_blocks!=nullptr));
    auto *ids=reinterpret_cast<int *>(work+s.ids);
    auto *scores=reinterpret_cast<float *>(work+s.scores);
    auto *rank=reinterpret_cast<unsigned long long *>(work+s.ranks);
    auto *sorted=reinterpret_cast<unsigned long long *>(work+s.sorted);
    auto *offsets=reinterpret_cast<int *>(work+s.offsets);
    dim3 grid((width+block-1)/block,rows);
    index_ids<<<grid, block, 0, ds_stream()>>>(candidates,ids,width,pos,ratio);
    TRY(cudaGetLastError());
    // The adjacent rank/sorted buffers are idle until scoring has completed.
    // Tiny fixtures without enough storage use the BF16 path.
    auto *q8 = size_t(width)*2*sizeof(*rank) >= sizeof(IndexFp8Query)
        ? reinterpret_cast<IndexFp8Query *>(rank) : nullptr;
    TRY(launch_index_scores(score_mode,packed,queries,weights,ids,width,rows,scores,q8,candidates == nullptr));
    auto select=[&](int stride, int keep)->cudaError_t {
        if (use_tiled_selection(stride,rows,keep)) {
            // rank_positions has consumed ids; its storage now holds tile winners.
            return tiled_selection(rank,sorted,reinterpret_cast<unsigned long long *>(ids),stride,rows,keep);
        }
        if (!wide_index_sort(stride,rows)) {
            index_bounds<<<(rows+block)/block, block, 0, ds_stream()>>>(offsets,stride,rows);
            auto e=cudaGetLastError();
            if (e!=cudaSuccess) return e;
        }
        size_t available=s.temp_bytes;
        return sort_index_rows(work+s.temp,available,rank,sorted,stride,rows,offsets,keep);
    };
    if (prompt_sampled_topk(score_mode,width,rows)) {
        // Only rescue rows need to write the full 64-bit rank matrix. After
        // materialization the original IDs can serve as temporary storage.
        TRY(sampled_selection(PositionRanks{scores,ids},rank,sorted,
                              reinterpret_cast<unsigned long long *>(ids),width,rows,
                              reinterpret_cast<unsigned long long *>(work+s.temp),offsets));
    } else {
        rank_positions<<<grid, block, 0, ds_stream()>>>(scores,ids,rank,width);
        TRY(cudaGetLastError());
        TRY(select(width,top));
    }
    chronological_ids<top><<<rows, block, 0, ds_stream()>>>(sorted,width,picks);
    TRY(cudaGetLastError());
    if(out_blocks) {
        int count=(width+index_block-1)/index_block;
        rank_blocks<<<dim3((count+block-1)/block,rows), block, 0, ds_stream()>>>(scores,rank,width,pos,ratio);
        TRY(cudaGetLastError());
        TRY(select(count,candidate_limit));
        chronological_ids<candidate_limit><<<rows, block, 0, ds_stream()>>>(sorted,count,out_blocks);
        TRY(cudaGetLastError());
    }
    return 0;
}

extern "C" int ds4_attn_pool_pairs(int dev, const float *kv, const float *gates,
                                   const float *carry, int pairs, float *out) {
    TRY(cudaSetDevice(dev));
    pool_pair_rows<<<pairs, 256, 0, ds_stream()>>>(kv,gates,carry,out);
    return cudaGetLastError();
}
extern "C" int ds4_attn_pool_pairs_split(int dev, const float *kv, const float *gates,
                                         const float *carry_kv, const float *carry_gate, int pairs, float *out) {
    TRY(cudaSetDevice(dev));
    pool_pair_rows<<<pairs, 256, 0, ds_stream()>>>(kv,gates,carry_kv,out,carry_gate);
    return cudaGetLastError();
}
extern "C" int ds4_attn_index_select(int dev, uint8_t *work, const void *cache, const float *queries,
        const float *weights, const int *candidates, int width, int pos, int ratio, int rows,
        int *picks, int *out_blocks, int score_mode) {
    auto *packed=static_cast<const uint8_t *>(static_cast<const Buffer *>(cache)->ptr);
    return select_index_data(dev,work,packed,queries,weights,candidates,width,pos,ratio,rows,picks,out_blocks,score_mode);
}

#ifndef DS4_SELECTION_FIXTURE
#include "attention_peer_index.cuh"
#endif

extern "C" int ds4_attn_normalize_raw(int dev, float *x, const float *g, int n) {
    TRY(cudaSetDevice(dev));
    normalize_rows<false><<<n, block, dim*sizeof(float), ds_stream()>>>(x,g,dim);
    return cudaGetLastError();
}
extern "C" int ds4_attn_prepare_buffer(int dev, void *cache, size_t capacity, size_t preserve, int *malloc_oom) {
    *malloc_oom = 0;
    TRY(cudaSetDevice(dev));
    return static_cast<Buffer *>(cache)->grow(capacity, preserve, true, malloc_oom);
}
extern "C" int ds4_attn_prepare_tail(int dev,void *cache,size_t old,size_t bytes) {
    TRY(cudaSetDevice(dev));
    return static_cast<Buffer *>(cache)->grow(old+bytes,old,true);
}
extern "C" int ds4_attn_pack_compressed(int dev,const float *values,const float *keys,
        uint8_t *value_bytes,uint8_t *key_bytes,int n) {
    TRY(cudaSetDevice(dev));
    pack_compressor<<<n, block, 0, ds_stream()>>>(values,keys,value_bytes,key_bytes);
    return cudaGetLastError();
}

extern "C" int ds4_attn_zero(int dev,float *dst,size_t len) {
    TRY(cudaSetDevice(dev));
    return cudaMemsetAsync(dst, 0, len*sizeof(float), ds_stream());
}

// Tensor-parallel decode helpers. Copies run on the source device's stream
// (after the writes that produced the data); `fork` makes the destination
// stream wait for everything queued on the source so far.
extern "C" int ds4_peer_copy(int src_dev, void *dst, int dst_dev, const void *src, size_t bytes) {
    if (!bytes) return 0;
    TRY(cudaSetDevice(src_dev));
    return (int)cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, ds_stream());
}
extern "C" int ds4_peer_fork(int src_dev, int dst_dev) {
    cudaEvent_t e;
    TRY(cudaSetDevice(src_dev));
    TRY(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    TRY(cudaEventRecord(e, ds_stream()));
    TRY(cudaSetDevice(dst_dev));
    TRY(cudaStreamWaitEvent(ds_stream(), e, 0));
    TRY(cudaEventDestroy(e));
    return 0;
}
