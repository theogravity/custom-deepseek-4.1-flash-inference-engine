// Four-stream manifold hyper-connections. Each token keeps its previous
// pre-weights until its branch input has been collapsed.
#include <cstring>
#include "stream.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

// Deferred MoE finish slices (native/moe.cu, `DS4_DEFER_FINISH`).
extern "C" int ds_moe_deferred_take(int dev, const float *out, int *ns, int *per);
extern "C" int ds_moe_deferred_slice(int dev, int k);
extern "C" int ds_moe_deferred_flush(int dev);

namespace {
constexpr int width = 5120;
constexpr int threads = 256;
constexpr int channels = 4;
constexpr int controls = 24;
constexpr float eps = 1e-6f;

__device__ float bf(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ float inverse_rms(float energy, int count) {
  return 1.f / sqrtf(energy / count + 1e-20f);
}

// Input magnitudes and their squares are FP32. Rust accumulates in channel
// and feature order; a warp-tree sum can change BF16 rounding downstream.
__device__ float add_squares(float sum, const float *squares) {
#pragma unroll 16
  for (int d = 0; d < width; ++d)
    sum = __fadd_rn(sum, squares[d]);
  return sum;
}

__device__ float logit(const float *projection, float inverse,
                       const float *scale, const float *base, int i, int group) {
  return __fadd_rn(__fmul_rn(__fmul_rn(projection[i], inverse), scale[group]),
                   base[i]);
}

// Lanes 0..15 hold one 4x4 matrix, row major. Use the same four-term
// addition order as the scalar implementation for each row and column.
template <bool Column>
__device__ float sum4(float x, int i) {
  float sum = 0.f;
#pragma unroll
  for (int j = 0; j < channels; ++j) {
    int source = Column ? j * channels + i % channels : (i / channels) * channels + j;
    sum += __shfl_sync(0xffff, x, source);
  }
  return sum;
}

__device__ void update_mix(const float *projection, float inverse,
                           const float *scale, const float *base, float *mix) {
  const int tid = threadIdx.x;
  if (tid < 8) {
    const float v = logit(projection, inverse, scale, base, tid, tid / 4);
    const float denom = 1.f + float(exp(-double(v)));
    mix[tid] = tid < 4 ? 1.f / denom + eps : 2.f / denom;
  }
  if (tid >= 32 && tid < 48) {
    const int i = tid - 32;
    const float v = logit(projection, inverse, scale, base, 8 + i, 2);
    float mx = -CUDART_INF_F;
#pragma unroll
    for (int j = 0; j < channels; ++j)
      mx = fmaxf(mx, __shfl_sync(0xffff, v, i / channels * channels + j));
    float a = float(exp(double(v - mx)));
    a = a / sum4<false>(a, i) + eps;
    for (int round = 0; round < 20; ++round) {
      if (round)
        a /= sum4<false>(a, i) + eps;
      a /= sum4<true>(a, i) + eps;
    }
    mix[8 + i] = a;
  }
}

__device__ float warp_sum(float x) {
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2)
    x += __shfl_down_sync(0xffffffff, x, offset);
  return x;
}

// Residual-stream storage: fp32 or BF16 (the values are BF16-exact either way).
__device__ __forceinline__ float ldh(const float *p) { return *p; }
__device__ __forceinline__ float ldh(const __nv_bfloat16 *p) { return __bfloat162float(*p); }
__device__ __forceinline__ void sth(float *p, float v) { *p = v; }
__device__ __forceinline__ void sth(__nv_bfloat16 *p, float v) { *p = __float2bfloat16_rn(v); }

template <bool UpdateMix, bool ParallelRms, typename H = float>
__global__ void prepare(const H *h, float *mix, const float *projection,
                        const float *scale, const float *base,
                        const float *norm, float *out) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  h += t * channels * width;
  mix += t * controls;
  out += t * width;
  __shared__ float squares[ParallelRms ? 1 : width];
  __shared__ float warp_h[threads / 32], warp_collapsed[threads / 32];
  __shared__ float h_inv, collapsed_inv;
  float values[width / threads] = {};
  float energy = 0.f;
#pragma unroll
  for (int c = 0; c < channels; ++c) {
    const float p = mix[c];
#pragma unroll
    for (int j = 0; j < width / threads; ++j) {
      int d = tid + j * threads;
      float v = ldh(&h[c * width + d]);
      values[j] = __fadd_rn(values[j], __fmul_rn(p, v));
      if constexpr (UpdateMix) {
        const float square = __fmul_rn(v, v);
        if constexpr (ParallelRms)
          energy += square;
        else
          squares[d] = square;
      }
    }
    if constexpr (UpdateMix && !ParallelRms) {
      __syncthreads();
      if (tid == 0)
        energy = add_squares(energy, squares);
      __syncthreads();
    }
  }
  float collapsed_energy = 0.f;
#pragma unroll
  for (int j = 0; j < width / threads; ++j) {
    float v = bf(values[j]);
    values[j] = v;
    const float square = __fmul_rn(v, v);
    if constexpr (ParallelRms)
      collapsed_energy += square;
    else
      squares[tid + j * threads] = square;
  }
  if constexpr (ParallelRms) {
    if constexpr (UpdateMix)
      energy = warp_sum(energy);
    collapsed_energy = warp_sum(collapsed_energy);
    if (tid % 32 == 0) {
      if constexpr (UpdateMix)
        warp_h[tid / 32] = energy;
      warp_collapsed[tid / 32] = collapsed_energy;
    }
    __syncthreads();
    if (tid == 0) {
      energy = collapsed_energy = 0.f;
#pragma unroll
      for (int w = 0; w < threads / 32; ++w) {
        if constexpr (UpdateMix)
          energy += warp_h[w];
        collapsed_energy += warp_collapsed[w];
      }
      if constexpr (UpdateMix)
        h_inv = inverse_rms(energy, channels * width);
      collapsed_inv = inverse_rms(collapsed_energy, width);
    }
  } else {
    __syncthreads();
    if (tid == 0) {
      if constexpr (UpdateMix)
        h_inv = inverse_rms(energy, channels * width);
      collapsed_inv = inverse_rms(add_squares(0.f, squares), width);
    }
  }
  __syncthreads();
  if constexpr (UpdateMix)
    update_mix(projection + t * controls, h_inv, scale, base, mix);
#pragma unroll
  for (int j = 0; j < width / threads; ++j) {
    int d = tid + j * threads;
    out[d] = bf(__fmul_rn(__fmul_rn(values[j], collapsed_inv), norm[d]));
  }
}

// Fused residual expand of one branch and the prepare of the next. The new
// streams are computed in registers and written once; the collapsed input,
// the energies and the normalized output follow in prepare's exact order.
// The next branch's mix update needs the hyper-connection projection of the
// new streams (a GEMM between the two kernels), so it runs in mix_update.
template <bool ParallelRms, typename H = float, typename Y = float>
__global__ void expand_prepare(H *h, const Y *x, const float *mix, const float *norm,
                               float *out, float *h_inv_out) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  h += t * channels * width;
  x += t * width;
  mix += t * controls;
  out += t * width;
  __shared__ float m[controls];
  __shared__ float squares[ParallelRms ? 1 : width];
  __shared__ float warp_h[threads / 32], warp_collapsed[threads / 32];
  __shared__ float h_inv, collapsed_inv;
  if (tid < controls)
    m[tid] = mix[tid];
  __syncthreads();
  float fresh[channels][width / threads];
#pragma unroll
  for (int j = 0; j < width / threads; ++j) {
    const int d = tid + j * threads;
    const float y = ldh(&x[d]);
    float old[channels];
#pragma unroll
    for (int c = 0; c < channels; ++c)
      old[c] = ldh(&h[c * width + d]);
#pragma unroll
    for (int c = 0; c < channels; ++c) {
      float sum = 0.f;
#pragma unroll
      for (int k = 0; k < channels; ++k)
        sum = __fadd_rn(sum, __fmul_rn(old[k], m[8 + channels * k + c]));
      const float v = bf(__fadd_rn(__fmul_rn(y, m[4 + c]), sum));
      fresh[c][j] = v;
      sth(&h[c * width + d], v);
    }
  }
  float values[width / threads] = {};
  float energy = 0.f;
#pragma unroll
  for (int c = 0; c < channels; ++c) {
    const float p = m[c];
#pragma unroll
    for (int j = 0; j < width / threads; ++j) {
      const float v = fresh[c][j];
      values[j] = __fadd_rn(values[j], __fmul_rn(p, v));
      const float square = __fmul_rn(v, v);
      if constexpr (ParallelRms)
        energy += square;
      else
        squares[tid + j * threads] = square;
    }
    if constexpr (!ParallelRms) {
      __syncthreads();
      if (tid == 0)
        energy = add_squares(energy, squares);
      __syncthreads();
    }
  }
  float collapsed_energy = 0.f;
#pragma unroll
  for (int j = 0; j < width / threads; ++j) {
    float v = bf(values[j]);
    values[j] = v;
    const float square = __fmul_rn(v, v);
    if constexpr (ParallelRms)
      collapsed_energy += square;
    else
      squares[tid + j * threads] = square;
  }
  if constexpr (ParallelRms) {
    energy = warp_sum(energy);
    collapsed_energy = warp_sum(collapsed_energy);
    if (tid % 32 == 0) {
      warp_h[tid / 32] = energy;
      warp_collapsed[tid / 32] = collapsed_energy;
    }
    __syncthreads();
    if (tid == 0) {
      energy = collapsed_energy = 0.f;
#pragma unroll
      for (int w = 0; w < threads / 32; ++w) {
        energy += warp_h[w];
        collapsed_energy += warp_collapsed[w];
      }
      h_inv = inverse_rms(energy, channels * width);
      collapsed_inv = inverse_rms(collapsed_energy, width);
    }
  } else {
    __syncthreads();
    if (tid == 0) {
      h_inv = inverse_rms(energy, channels * width);
      collapsed_inv = inverse_rms(add_squares(0.f, squares), width);
    }
  }
  __syncthreads();
  if (tid == 0)
    h_inv_out[t] = h_inv;
#pragma unroll
  for (int j = 0; j < width / threads; ++j) {
    const int d = tid + j * threads;
    out[d] = bf(__fmul_rn(__fmul_rn(values[j], collapsed_inv), norm[d]));
  }
}

// The deferred mix update of expand_prepare, once the projection exists.
__global__ void mix_update(float *mix, const float *projection, const float *h_inv,
                           const float *scale, const float *base) {
  const int t = blockIdx.x;
  update_mix(projection + t * controls, h_inv[t], scale, base, mix + t * controls);
}

template <typename H = float>
__global__ void expand(H *h, const float *x, const float *mix) {
  const int t = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= width)
    return;
  h += t * channels * width + d;
  const float y = x[t * width + d];
  mix += t * controls;
  float old[channels];
#pragma unroll
  for (int j = 0; j < channels; ++j)
    old[j] = ldh(&h[j * width]);
#pragma unroll
  for (int c = 0; c < channels; ++c) {
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < channels; ++j)
      sum = __fadd_rn(sum, __fmul_rn(old[j], mix[8 + channels * j + c]));
    sth(&h[c * width], bf(__fadd_rn(__fmul_rn(y, mix[4 + c]), sum)));
  }
}

// Each feature is the BF16 mean of the four input streams at one of the
// last three target layers, concatenated in layer order for each token.
template <typename H = float>
__global__ void capture_features(const H *h, float *features, int slot) {
  const int t = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= width)
    return;
  h += t * channels * width + d;
  float sum = 0.f;
#pragma unroll
  for (int c = 0; c < channels; ++c)
    sum += ldh(&h[c * width]);
  features[(t * 3 + slot) * width + d] = bf(sum / channels);
}

// Token embeddings gathered straight from the pinned BF16 table (host memory
// read over PCIe): no host-side conversion or staging copy per chunk.
template <typename H = float>
__global__ void gather_embed(const unsigned short *table, const unsigned int *ids, H *h) {
  const int t = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= width)
    return;
  const unsigned short bits = table[size_t(ids[t]) * width + d];
  const float x = __uint_as_float(static_cast<unsigned int>(bits) << 16);
  h += t * channels * width + d;
#pragma unroll
  for (int c = 0; c < channels; ++c)
    sth(&h[c * width], x);
}

template <typename H = float>
__global__ void broadcast(const float *embedding, H *h) {
  const int t = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= width)
    return;
  h += t * channels * width + d;
  const float x = embedding[t * width + d];
#pragma unroll
  for (int c = 0; c < channels; ++c)
    sth(&h[c * width], x);
}
} // namespace

extern "C" int ds_hc_prepare(int device, const float *h, float *mix, const float *projection,
                             const float *scale, const float *base,
                             const float *norm, float *out, int batch, int parallel_rms) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess)
    return status;
  if (parallel_rms)
    prepare<true, true><<<batch, threads, 0, ds_stream()>>>(h, mix, projection, scale, base, norm, out);
  else
    prepare<true, false><<<batch, threads, 0, ds_stream()>>>(h, mix, projection, scale, base, norm, out);
  return cudaGetLastError();
}

extern "C" int ds_hc_expand(int device, float *h, const float *x, const float *mix, int batch) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess)
    return status;
  expand<<<dim3((width + threads - 1) / threads, batch), threads, 0, ds_stream()>>>(h, x, mix);
  return cudaGetLastError();
}

extern "C" int ds_hc_final(int device, const float *h, float *mix, const float *norm,
                           float *out, int start, int rows, int parallel_rms) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess)
    return status;
  h += start * channels * width;
  mix += start * controls;
  if (parallel_rms)
    prepare<false, true><<<rows, threads, 0, ds_stream()>>>(h, mix, nullptr, nullptr, nullptr, norm, out);
  else
    prepare<false, false><<<rows, threads, 0, ds_stream()>>>(h, mix, nullptr, nullptr, nullptr, norm, out);
  return cudaGetLastError();
}

extern "C" int ds_hc_capture(int device, const float *h, float *features,
                             int slot, int batch) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess)
    return status;
  capture_features<<<dim3((width + threads - 1) / threads, batch), threads, 0, ds_stream()>>>(h, features, slot);
  return cudaGetLastError();
}

extern "C" int ds_hc_broadcast(int device, const float *embedding, float *h, int batch) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess)
    return status;
  broadcast<<<dim3((width + threads - 1) / threads, batch), threads, 0, ds_stream()>>>(embedding, h);
  return cudaGetLastError();
}

// Pinned, portable, mapped copy of the token embedding table. Returns the
// pointer kernels on either GPU use (identical to the host pointer under UVA).
extern "C" int ds_embed_table(const void *src, size_t bytes, void **out) {
  void *host = nullptr;
  if (auto status = cudaHostAlloc(&host, bytes, cudaHostAllocPortable | cudaHostAllocMapped);
      status != cudaSuccess)
    return status;
  memcpy(host, src, bytes);
  void *dev = nullptr;
  if (auto status = cudaHostGetDevicePointer(&dev, host, 0); status != cudaSuccess)
    return status;
  *out = dev;
  return cudaSuccess;
}

extern "C" int ds_hc_gather_embed(int device, const void *table, const unsigned int *ids,
                                  float *h, int batch) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess)
    return status;
  gather_embed<<<dim3((width + threads - 1) / threads, batch), threads, 0, ds_stream()>>>(
      static_cast<const unsigned short *>(table), ids, h);
  return cudaGetLastError();
}

extern "C" int ds_hc_expand_prepare(int device, float *h, const float *x, const float *mix,
                                    const float *norm, float *out, float *h_inv, int batch,
                                    int parallel_rms) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess)
    return status;
  if (parallel_rms)
    expand_prepare<true><<<batch, threads, 0, ds_stream()>>>(h, x, mix, norm, out, h_inv);
  else
    expand_prepare<false><<<batch, threads, 0, ds_stream()>>>(h, x, mix, norm, out, h_inv);
  return cudaGetLastError();
}

extern "C" int ds_hc_mix_update(int device, float *mix, const float *projection,
                                const float *h_inv, const float *scale, const float *base,
                                int batch) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess)
    return status;
  mix_update<<<batch, 64, 0, ds_stream()>>>(mix, projection, h_inv, scale, base);
  return cudaGetLastError();
}

// ---- BF16 residual-stream entry points (`DS4_H_BF16`, prompt path) ----
namespace {
// Hyper-connection projection of BF16 streams: out[t][n] = sum_k h[t][k] W[n][k]
// with K = 4 * width. 32 tokens per block (lane = token), warp w owns outputs
// 3w..3w+2; K split in hc_splits ordered parts summed by hc_proj_sum.
constexpr int hc_k = channels * width, hc_tt = 64, hc_kc = 128, hc_splits = 4;
// 64 tokens per block: lane owns tokens lane and lane+32, warp w owns outputs
// 3w..3w+2; each W pair is loaded once (float2) for both tokens.
__global__ void hc_proj_parts(const __nv_bfloat16 *h, const float *w, float *parts, int batch) {
  __shared__ unsigned hs[hc_tt][hc_kc / 2 + 1];
  __shared__ __align__(16) float ws[controls][hc_kc];
  const int t0 = blockIdx.x * hc_tt, split = blockIdx.y;
  const int kbeg = split * (hc_k / hc_splits), kend = kbeg + hc_k / hc_splits;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  float acc[2][3] = {};
  for (int k0 = kbeg; k0 < kend; k0 += hc_kc) {
    for (int i = threadIdx.x; i < hc_tt * hc_kc / 8; i += blockDim.x) {
      const int r = i / (hc_kc / 8), c = (i % (hc_kc / 8)) * 8, t = t0 + r;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (t < batch) v = *reinterpret_cast<const uint4 *>(h + size_t(t) * hc_k + k0 + c);
      hs[r][c / 2] = v.x; hs[r][c / 2 + 1] = v.y; hs[r][c / 2 + 2] = v.z; hs[r][c / 2 + 3] = v.w;
    }
    for (int i = threadIdx.x; i < controls * hc_kc / 4; i += blockDim.x) {
      const int r = i / (hc_kc / 4), c = (i % (hc_kc / 4)) * 4;
      *reinterpret_cast<float4 *>(&ws[r][c]) = *reinterpret_cast<const float4 *>(w + size_t(r) * hc_k + k0 + c);
    }
    __syncthreads();
#pragma unroll 8
    for (int k = 0; k < hc_kc; k += 2) {
      const unsigned p0 = hs[lane][k / 2], p1 = hs[lane + 32][k / 2];
      const float a0 = __uint_as_float(p0 << 16), a1 = __uint_as_float(p0 & 0xffff0000u);
      const float b0 = __uint_as_float(p1 << 16), b1 = __uint_as_float(p1 & 0xffff0000u);
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        const float2 wv = *reinterpret_cast<const float2 *>(&ws[warp * 3 + i][k]);
        acc[0][i] = fmaf(a0, wv.x, acc[0][i]);
        acc[0][i] = fmaf(a1, wv.y, acc[0][i]);
        acc[1][i] = fmaf(b0, wv.x, acc[1][i]);
        acc[1][i] = fmaf(b1, wv.y, acc[1][i]);
      }
    }
    __syncthreads();
  }
  for (int u = 0; u < 2; ++u) {
    const int t = t0 + lane + 32 * u;
    if (t < batch)
      for (int i = 0; i < 3; ++i) parts[(size_t(split) * batch + t) * controls + warp * 3 + i] = acc[u][i];
  }
}
__global__ void hc_proj_sum(const float *parts, float *out, int batch) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t n = size_t(batch) * controls;
  if (i >= n) return;
  float v = 0.f;
  for (int s = 0; s < hc_splits; ++s) v += parts[size_t(s) * n + i];
  out[i] = v;
}
} // namespace

extern "C" size_t ds_hc_proj_parts_floats(int batch) { return size_t(hc_splits) * batch * controls; }
extern "C" int ds_hc_proj_b(int device, const void *h, const float *w, float *parts, float *out, int batch) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess) return status;
  hc_proj_parts<<<dim3((batch + hc_tt - 1) / hc_tt, hc_splits), 256, 0, ds_stream()>>>(
      static_cast<const __nv_bfloat16 *>(h), w, parts, batch);
  if (auto status = cudaGetLastError(); status != cudaSuccess) return status;
  hc_proj_sum<<<unsigned((size_t(batch) * controls + 255) / 256), 256, 0, ds_stream()>>>(parts, out, batch);
  return cudaGetLastError();
}
extern "C" int ds_hc_prepare_b(int device, const void *h, float *mix, const float *projection,
                               const float *scale, const float *base, const float *norm, float *out,
                               int batch, int parallel_rms) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess) return status;
  auto *hb = static_cast<const __nv_bfloat16 *>(h);
  if (parallel_rms) prepare<true, true><<<batch, threads, 0, ds_stream()>>>(hb, mix, projection, scale, base, norm, out);
  else prepare<true, false><<<batch, threads, 0, ds_stream()>>>(hb, mix, projection, scale, base, norm, out);
  return cudaGetLastError();
}
extern "C" int ds_hc_expand_b(int device, void *h, const float *x, const float *mix, int batch) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess) return status;
  if (int rc = ds_moe_deferred_flush(device)) return rc;
  expand<<<dim3((width + threads - 1) / threads, batch), threads, 0, ds_stream()>>>(static_cast<__nv_bfloat16 *>(h), x, mix);
  return cudaGetLastError();
}
// One-shot per device (`DS4_Y_BF16`): the next expand_prepare_b reads a BF16 branch output.
static bool y_b16_next[16];
extern "C" void ds_hc_y_bf16_once(int dev) { if (dev >= 0 && dev < 16) y_b16_next[dev] = true; }
extern "C" int ds_hc_expand_prepare_b(int device, void *h, const float *x, const float *mix,
                                      const float *norm, float *out, float *h_inv, int batch,
                                      int parallel_rms) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess) return status;
  auto *hb = static_cast<__nv_bfloat16 *>(h);
  const bool y16 = device >= 0 && device < 16 && y_b16_next[device];
  if (device >= 0 && device < 16) y_b16_next[device] = false;
  if (y16) {
    if (int rc = ds_moe_deferred_flush(device)) return rc;
    auto *xb = reinterpret_cast<const __nv_bfloat16 *>(x);
    if (parallel_rms) expand_prepare<true, __nv_bfloat16, __nv_bfloat16><<<batch, threads, 0, ds_stream()>>>(hb, xb, mix, norm, out, h_inv);
    else expand_prepare<false, __nv_bfloat16, __nv_bfloat16><<<batch, threads, 0, ds_stream()>>>(hb, xb, mix, norm, out, h_inv);
    return cudaGetLastError();
  }
  int ns = 0, per = 0;
  if (ds_moe_deferred_take(device, x, &ns, &per)) {
    // The MoE finish of `x` is pending in token slices: finish slice k, then
    // expand/prepare slice k, as each slice of the peer sums lands.
    for (int k = 0; k < ns; ++k) {
      if (int rc = ds_moe_deferred_slice(device, k)) return rc;
      const int a = k * per < batch ? k * per : batch, b = a + per < batch ? a + per : batch;
      if (b <= a) continue;
      auto *hs = hb + size_t(a) * channels * width;
      const float *xs = x + size_t(a) * width, *ms = mix + size_t(a) * controls;
      float *os = out + size_t(a) * width, *is = h_inv + a;
      if (parallel_rms) expand_prepare<true><<<b - a, threads, 0, ds_stream()>>>(hs, xs, ms, norm, os, is);
      else expand_prepare<false><<<b - a, threads, 0, ds_stream()>>>(hs, xs, ms, norm, os, is);
      if (auto status = cudaGetLastError(); status != cudaSuccess) return status;
    }
    return cudaGetLastError();
  }
  if (parallel_rms) expand_prepare<true><<<batch, threads, 0, ds_stream()>>>(hb, x, mix, norm, out, h_inv);
  else expand_prepare<false><<<batch, threads, 0, ds_stream()>>>(hb, x, mix, norm, out, h_inv);
  return cudaGetLastError();
}
extern "C" int ds_hc_final_b(int device, const void *h, float *mix, const float *norm,
                             float *out, int start, int rows, int parallel_rms) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess) return status;
  auto *hb = static_cast<const __nv_bfloat16 *>(h) + size_t(start) * channels * width;
  mix += start * controls;
  if (parallel_rms) prepare<false, true><<<rows, threads, 0, ds_stream()>>>(hb, mix, nullptr, nullptr, nullptr, norm, out);
  else prepare<false, false><<<rows, threads, 0, ds_stream()>>>(hb, mix, nullptr, nullptr, nullptr, norm, out);
  return cudaGetLastError();
}
extern "C" int ds_hc_capture_b(int device, const void *h, float *features, int slot, int batch) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess) return status;
  capture_features<<<dim3((width + threads - 1) / threads, batch), threads, 0, ds_stream()>>>(
      static_cast<const __nv_bfloat16 *>(h), features, slot);
  return cudaGetLastError();
}
extern "C" int ds_hc_gather_embed_b(int device, const void *table, const unsigned int *ids, void *h, int batch) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess) return status;
  gather_embed<<<dim3((width + threads - 1) / threads, batch), threads, 0, ds_stream()>>>(
      static_cast<const unsigned short *>(table), ids, static_cast<__nv_bfloat16 *>(h));
  return cudaGetLastError();
}
extern "C" int ds_hc_broadcast_b(int device, const float *embedding, void *h, int batch) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess) return status;
  broadcast<<<dim3((width + threads - 1) / threads, batch), threads, 0, ds_stream()>>>(embedding, static_cast<__nv_bfloat16 *>(h));
  return cudaGetLastError();
}
