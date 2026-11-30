// Four-stream manifold hyper-connections. Each token keeps its previous
// pre-weights until its branch input has been collapsed.
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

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

template <bool UpdateMix, bool ParallelRms>
__global__ void prepare(const float *h, float *mix, const float *projection,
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
      float v = h[c * width + d];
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
template <bool ParallelRms>
__global__ void expand_prepare(float *h, const float *x, const float *mix, const float *norm,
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
    const float y = x[d];
    float old[channels];
#pragma unroll
    for (int c = 0; c < channels; ++c)
      old[c] = h[c * width + d];
#pragma unroll
    for (int c = 0; c < channels; ++c) {
      float sum = 0.f;
#pragma unroll
      for (int k = 0; k < channels; ++k)
        sum = __fadd_rn(sum, __fmul_rn(old[k], m[8 + channels * k + c]));
      const float v = bf(__fadd_rn(__fmul_rn(y, m[4 + c]), sum));
      fresh[c][j] = v;
      h[c * width + d] = v;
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

__global__ void expand(float *h, const float *x, const float *mix) {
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
    old[j] = h[j * width];
#pragma unroll
  for (int c = 0; c < channels; ++c) {
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < channels; ++j)
      sum = __fadd_rn(sum, __fmul_rn(old[j], mix[8 + channels * j + c]));
    h[c * width] = bf(__fadd_rn(__fmul_rn(y, mix[4 + c]), sum));
  }
}

// Each feature is the BF16 mean of the four input streams at one of the
// last three target layers, concatenated in layer order for each token.
__global__ void capture_features(const float *h, float *features, int slot) {
  const int t = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= width)
    return;
  h += t * channels * width + d;
  float sum = 0.f;
#pragma unroll
  for (int c = 0; c < channels; ++c)
    sum += h[c * width];
  features[(t * 3 + slot) * width + d] = bf(sum / channels);
}

// Token embeddings gathered straight from the pinned BF16 table (host memory
// read over PCIe): no host-side conversion or staging copy per chunk.
__global__ void gather_embed(const unsigned short *table, const unsigned int *ids, float *h) {
  const int t = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= width)
    return;
  const unsigned short bits = table[size_t(ids[t]) * width + d];
  const float x = __uint_as_float(static_cast<unsigned int>(bits) << 16);
  h += t * channels * width + d;
#pragma unroll
  for (int c = 0; c < channels; ++c)
    h[c * width] = x;
}

__global__ void broadcast(const float *embedding, float *h) {
  const int t = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= width)
    return;
  h += t * channels * width + d;
  const float x = embedding[t * width + d];
#pragma unroll
  for (int c = 0; c < channels; ++c)
    h[c * width] = x;
}
} // namespace

extern "C" int ds_hc_prepare(int device, const float *h, float *mix, const float *projection,
                             const float *scale, const float *base,
                             const float *norm, float *out, int batch, int parallel_rms) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess)
    return status;
  if (parallel_rms)
    prepare<true, true><<<batch, threads>>>(h, mix, projection, scale, base, norm, out);
  else
    prepare<true, false><<<batch, threads>>>(h, mix, projection, scale, base, norm, out);
  return cudaGetLastError();
}

extern "C" int ds_hc_expand(int device, float *h, const float *x, const float *mix, int batch) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess)
    return status;
  expand<<<dim3((width + threads - 1) / threads, batch), threads>>>(h, x, mix);
  return cudaGetLastError();
}

extern "C" int ds_hc_final(int device, const float *h, float *mix, const float *norm,
                           float *out, int start, int rows, int parallel_rms) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess)
    return status;
  h += start * channels * width;
  mix += start * controls;
  if (parallel_rms)
    prepare<false, true><<<rows, threads>>>(h, mix, nullptr, nullptr, nullptr, norm, out);
  else
    prepare<false, false><<<rows, threads>>>(h, mix, nullptr, nullptr, nullptr, norm, out);
  return cudaGetLastError();
}

extern "C" int ds_hc_capture(int device, const float *h, float *features,
                             int slot, int batch) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess)
    return status;
  capture_features<<<dim3((width + threads - 1) / threads, batch), threads>>>(h, features, slot);
  return cudaGetLastError();
}

extern "C" int ds_hc_broadcast(int device, const float *embedding, float *h, int batch) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess)
    return status;
  broadcast<<<dim3((width + threads - 1) / threads, batch), threads>>>(embedding, h);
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
  gather_embed<<<dim3((width + threads - 1) / threads, batch), threads>>>(
      static_cast<const unsigned short *>(table), ids, h);
  return cudaGetLastError();
}

extern "C" int ds_hc_expand_prepare(int device, float *h, const float *x, const float *mix,
                                    const float *norm, float *out, float *h_inv, int batch,
                                    int parallel_rms) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess)
    return status;
  if (parallel_rms)
    expand_prepare<true><<<batch, threads>>>(h, x, mix, norm, out, h_inv);
  else
    expand_prepare<false><<<batch, threads>>>(h, x, mix, norm, out, h_inv);
  return cudaGetLastError();
}

extern "C" int ds_hc_mix_update(int device, float *mix, const float *projection,
                                const float *h_inv, const float *scale, const float *base,
                                int batch) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess)
    return status;
  mix_update<<<batch, 64>>>(mix, projection, h_inv, scale, base);
  return cudaGetLastError();
}
