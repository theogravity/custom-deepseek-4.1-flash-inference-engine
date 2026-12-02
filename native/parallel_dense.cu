// Coordinate two output-row shards without synchronizing the inference thread.
// Dense kernels run on each device's legacy default stream. A nonblocking copy
// stream on the destination of each transfer keeps the other shard runnable.
#include <cuda_runtime.h>
#include "stream.cuh"
#include <cuda_bf16.h>
#include <new>
#include <cstdlib>

struct Context;
extern "C" int ds_project(Context *ctx, const void *w, const float *x, float *y,
                          int rows, int cols, int batch, int groups, int mode,
                          int round_output, int prefill, int mx_tiles, int full_rows);
namespace {
struct Fence {
  int device = -1;
  cudaEvent_t done = nullptr;
  cudaStream_t transfer = nullptr;
  ~Fence() {
    if (device < 0) return;
    cudaSetDevice(device);
    if (transfer) cudaStreamDestroy(transfer);
    if (done) cudaEventDestroy(done);
  }
  cudaError_t init(int d) {
    device = d;
    auto e = cudaSetDevice(d);
    if (e == cudaSuccess)
      e = cudaEventCreateWithFlags(&done, cudaEventDisableTiming);
    if (e == cudaSuccess)
      e = cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking);
    return e;
  }
};
struct Link {
  Fence owner, peer;
  cudaEvent_t input_ready = nullptr, output_ready = nullptr;
  // Concurrent halves exchange: per-direction packed/sent events, created on
  // the device whose streams record them (home: h_*, peer: p_*).
  cudaEvent_t h_packed = nullptr, h_sent = nullptr, p_packed = nullptr, p_sent = nullptr;
  // `DS4_WOB_SLICES`: per token slice, input halves sent (h/p), peer result
  // packed (pd) and landed on the owner (od).
  cudaEvent_t hs[8] = {}, ps[8] = {}, pd[8] = {}, od[8] = {};
  ~Link() {
    if (input_ready) { cudaSetDevice(peer.device); cudaEventDestroy(input_ready); }
    if (output_ready) { cudaSetDevice(owner.device); cudaEventDestroy(output_ready); }
  }
};
cudaError_t enable(int dev, int peer) {
  int available = 0;
  auto e = cudaDeviceCanAccessPeer(&available, dev, peer);
  if (e != cudaSuccess) return e;
  if (!available) return cudaErrorPeerAccessUnsupported;
  if ((e = cudaSetDevice(dev)) != cudaSuccess) return e;
  e = cudaDeviceEnablePeerAccess(peer, 0);
  if (e == cudaErrorPeerAccessAlreadyEnabled) {
    cudaGetLastError();
    return cudaSuccess;
  }
  return e;
}

__global__ void pack_bf16(const float *src, __nv_bfloat16 *dst, size_t count) {
  size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
  if (i<count) dst[i]=__float2bfloat16_rn(src[i]);
}
// Widen a contiguous [batch, half] bf16 block into columns [offset,
// offset+half) of a [batch, cols] fp32 matrix.
__global__ void unpack_cols(const __nv_bfloat16 *src, float *dst, int half, int cols, int offset, size_t count) {
  size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
  if (i<count) dst[(i/half)*cols + offset + i%half]=__bfloat162float(src[i]);
}
__global__ void unpack_bf16(const __nv_bfloat16 *src, float *dst, size_t count) {
  size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
  if (i<count) dst[i]=__bfloat162float(src[i]);
}
__global__ void interleave(const float *parts, float *out, int half, int elements, bool packed) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= elements) return;
  int token = i / half;
  size_t at = size_t(token) * 2 * half + i % half;
  out[at] = parts[i];
  out[at + half] = packed ? __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(parts+elements)[i]) : parts[elements + i];
}
} // namespace

extern "C" int ds_tp_new(int owner, int peer, void **output) {
  auto *l = new (std::nothrow) Link;
  if (!l) return cudaErrorMemoryAllocation;
  auto e = enable(owner, peer);
  if (e == cudaSuccess) e = enable(peer, owner);
  if (e == cudaSuccess) e = l->peer.init(peer);
  if (e == cudaSuccess) e = cudaEventCreateWithFlags(&l->input_ready, cudaEventDisableTiming);
  if (e == cudaSuccess) e = l->owner.init(owner);
  if (e == cudaSuccess) e = cudaEventCreateWithFlags(&l->output_ready, cudaEventDisableTiming);
  if (e != cudaSuccess) { delete l; cudaSetDevice(owner); return e; }
  *output = l;
  return cudaSetDevice(owner);
}
extern "C" void ds_tp_destroy(Link *l) {
  int current;
  if (cudaGetDevice(&current) != cudaSuccess) return;
  delete l;
  cudaSetDevice(current);
}

#define TRY(call) do { cudaError_t e = (call); if (e != cudaSuccess) return int(e); } while (0)
// Head-parallel prefill: like ds_tp_project, but each device keeps its half
// of the output rows (out_home on the owner, out_peer on the peer) instead of
// gathering the peer half. The owner's stream still waits for the peer's
// projection, so reuse of the shared peer staging stays ordered as before.
extern "C" int ds_tp_project_split(Link *l, Context *home_ctx, Context *peer_ctx,
                                   const void *w_home, const void *w_peer, const float *x,
                                   float *out_home, float *x_peer, float *out_peer,
                                   __nv_bfloat16 *home_wire, __nv_bfloat16 *peer_wire,
                                   int rows, int cols, int batch, int mode, int round_output,
                                   int prefill, int mx_tiles) {
  const int home = l->owner.device, peer = l->peer.device, half = rows / 2;
  const size_t x_bytes = size_t(batch) * cols * sizeof(float);
  auto enqueue = [&]() -> int {
    TRY(cudaSetDevice(home));
    const bool packed = home_wire != nullptr;
    if (packed) {
      pack_bf16<<<(x_bytes/4+255)/256, 256, 0, ds_stream()>>>(x,home_wire,x_bytes/4);
      TRY(cudaGetLastError());
    }
    TRY(cudaEventRecord(l->owner.done, ds_stream()));
    TRY(cudaSetDevice(peer));
    TRY(cudaStreamWaitEvent(l->peer.transfer, l->owner.done));
    if (packed)
      TRY(cudaMemcpyPeerAsync(peer_wire,peer,home_wire,home,x_bytes/2,l->peer.transfer));
    else
      TRY(cudaMemcpyPeerAsync(x_peer,peer,x,home,x_bytes,l->peer.transfer));
    TRY(cudaEventRecord(l->input_ready, l->peer.transfer));
    TRY(cudaStreamWaitEvent(ds_stream(), l->input_ready));
    if (packed) {
      unpack_bf16<<<(x_bytes/4+255)/256, 256, 0, ds_stream()>>>(peer_wire,x_peer,x_bytes/4);
      TRY(cudaGetLastError());
    }
    if (ds_project(peer_ctx, w_peer, x_peer, out_peer, half, cols, batch, 1,
                   mode, round_output, prefill, mx_tiles, rows)) return -1;
    TRY(cudaEventRecord(l->peer.done, ds_stream()));
    TRY(cudaSetDevice(home));
    if (ds_project(home_ctx, w_home, x, out_home, half, cols, batch, 1,
                   mode, round_output, prefill, mx_tiles, rows)) return -1;
    TRY(cudaStreamWaitEvent(ds_stream(), l->peer.done));
    return cudaGetLastError();
  };
  int result = enqueue();
  if (result != 0) {
    cudaSetDevice(peer); cudaDeviceSynchronize();
    cudaSetDevice(home); cudaDeviceSynchronize();
  }
  return result;
}

// Head-parallel prefill: the input arrives as two column halves, x_home on
// the owner and x_peer_half on the peer (each [batch, cols/2]). Assemble the
// full input on both devices with exact fp32 copies, then compute and gather
// exactly as ds_tp_project does.
extern "C" int ds_tp_project_halves(Link *l, Context *home_ctx, Context *peer_ctx,
                                    const void *w_home, const void *w_peer,
                                    const float *x_home, const float *x_peer_half,
                                    float *x_full, float *out, float *parts_home,
                                    float *x_peer, float *out_peer,
                                    __nv_bfloat16 *home_send, __nv_bfloat16 *home_receive,
                                    __nv_bfloat16 *peer_send, __nv_bfloat16 *peer_receive,
                                    __nv_bfloat16 *peer_result,
                                    int rows, int cols, int batch, int mode, int round_output,
                                    int prefill, int mx_tiles) {
  const int home = l->owner.device, peer = l->peer.device, half = rows / 2, hc = cols / 2;
  const int n = batch * half;
  const size_t m = size_t(batch) * hc;
  const size_t row = size_t(cols) * sizeof(float), part = size_t(hc) * sizeof(float);
  // Rounded outputs are bf16 values, so a bf16 wire is exact (as ds_tp_project).
  const bool packed = round_output && home_send && peer_send;
  // `DS4_HALVES_CONCURRENT` (default 0): the two packed input halves cross the
  // link at the same time on each side's transfer stream. On the null streams
  // the second push started only after the first finished (legacy-stream
  // ordering of peer copies), costing one 67 MB transfer per layer.
  static const bool concurrent_env = [] {
    const char *v = std::getenv("DS4_HALVES_CONCURRENT");
    return v && v[0] == '1';
  }();
  if (packed && concurrent_env) {
    auto make = [](int dev, cudaEvent_t &e) -> cudaError_t {
      if (e) return cudaSuccess;
      auto r = cudaSetDevice(dev);
      return r == cudaSuccess ? cudaEventCreateWithFlags(&e, cudaEventDisableTiming) : r;
    };
    TRY(make(home, l->h_packed)); TRY(make(home, l->h_sent));
    TRY(make(peer, l->p_packed)); TRY(make(peer, l->p_sent));
    static const int slices_env = [] {
      const char *v = std::getenv("DS4_WOB_SLICES");
      int n = v ? std::atoi(v) : 1;
      return n < 1 ? 1 : (n > 8 ? 8 : n);
    }();
    const int ns = batch >= 2048 ? slices_env : 1;
    if (ns > 1) {
      for (int k = 0; k < ns; ++k) {
        TRY(make(home, l->hs[k])); TRY(make(home, l->od[k]));
        TRY(make(peer, l->ps[k])); TRY(make(peer, l->pd[k]));
      }
      const int per = (batch + ns - 1) / ns;
      auto sl = [&](int k, int &a, int &b) { a = std::min(batch, k * per); b = std::min(batch, a + per); };
      auto enqueue3 = [&]() -> int {
        // Inputs: each side's half crosses slice by slice on its transfer stream.
        TRY(cudaSetDevice(home));
        TRY(cudaMemcpy2DAsync(x_full, row, x_home, part, part, batch, cudaMemcpyDeviceToDevice, nullptr));
        pack_bf16<<<(m+255)/256, 256, 0, ds_stream()>>>(x_home,home_send,m);
        TRY(cudaGetLastError());
        TRY(cudaEventRecord(l->h_packed, ds_stream()));
        TRY(cudaStreamWaitEvent(l->owner.transfer, l->h_packed));
        for (int k = 0; k < ns; ++k) {
          int a, b; sl(k, a, b);
          if (b > a)
            TRY(cudaMemcpyPeerAsync(peer_receive + size_t(a) * hc, peer, home_send + size_t(a) * hc, home,
                                    size_t(b - a) * hc * 2, l->owner.transfer));
          TRY(cudaEventRecord(l->hs[k], l->owner.transfer));
        }
        TRY(cudaSetDevice(peer));
        TRY(cudaMemcpy2DAsync(reinterpret_cast<char *>(x_peer) + part, row, x_peer_half, part, part, batch,
                              cudaMemcpyDeviceToDevice, nullptr));
        pack_bf16<<<(m+255)/256, 256, 0, ds_stream()>>>(x_peer_half,peer_send,m);
        TRY(cudaGetLastError());
        TRY(cudaEventRecord(l->p_packed, ds_stream()));
        TRY(cudaStreamWaitEvent(l->peer.transfer, l->p_packed));
        for (int k = 0; k < ns; ++k) {
          int a, b; sl(k, a, b);
          if (b > a)
            TRY(cudaMemcpyPeerAsync(home_receive + size_t(a) * hc, home, peer_send + size_t(a) * hc, peer,
                                    size_t(b - a) * hc * 2, l->peer.transfer));
          TRY(cudaEventRecord(l->ps[k], l->peer.transfer));
        }
        // Peer: per slice unpack, project, pack; the owner pulls each result.
        for (int k = 0; k < ns; ++k) {
          int a, b; sl(k, a, b);
          TRY(cudaStreamWaitEvent(ds_stream(), l->hs[k]));
          if (b > a) {
            const size_t ms = size_t(b - a) * hc, nsl = size_t(b - a) * half;
            unpack_cols<<<(ms+255)/256, 256, 0, ds_stream()>>>(peer_receive + size_t(a) * hc, x_peer + size_t(a) * cols, hc, cols, 0, ms);
            TRY(cudaGetLastError());
            if (ds_project(peer_ctx, w_peer, x_peer + size_t(a) * cols, out_peer + size_t(a) * half, half, cols, b - a, 1,
                           mode, round_output, prefill, mx_tiles, rows)) return -1;
            pack_bf16<<<(nsl+255)/256, 256, 0, ds_stream()>>>(out_peer + size_t(a) * half, peer_result + size_t(a) * half, nsl);
            TRY(cudaGetLastError());
          }
          TRY(cudaEventRecord(l->pd[k], ds_stream()));
        }
        // peer_send is rewritten by the next call: the peer's pushes must be done.
        TRY(cudaStreamWaitEvent(ds_stream(), l->ps[ns - 1]));
        TRY(cudaEventRecord(l->peer.done, ds_stream()));
        TRY(cudaSetDevice(home));
        auto *landing = reinterpret_cast<__nv_bfloat16 *>(parts_home + n);
        for (int k = 0; k < ns; ++k) {
          int a, b; sl(k, a, b);
          TRY(cudaStreamWaitEvent(l->owner.transfer, l->pd[k]));
          if (b > a)
            TRY(cudaMemcpyPeerAsync(landing + size_t(a) * half, home, peer_result + size_t(a) * half, peer,
                                    size_t(b - a) * half * 2, l->owner.transfer));
          TRY(cudaEventRecord(l->od[k], l->owner.transfer));
        }
        for (int k = 0; k < ns; ++k) {
          int a, b; sl(k, a, b);
          TRY(cudaStreamWaitEvent(ds_stream(), l->ps[k]));
          if (b > a) {
            const size_t ms = size_t(b - a) * hc;
            unpack_cols<<<(ms+255)/256, 256, 0, ds_stream()>>>(home_receive + size_t(a) * hc, x_full + size_t(a) * cols, hc, cols, hc, ms);
            TRY(cudaGetLastError());
            if (ds_project(home_ctx, w_home, x_full + size_t(a) * cols, parts_home + size_t(a) * half, half, cols, b - a, 1,
                           mode, round_output, prefill, mx_tiles, rows)) return -1;
          }
        }
        TRY(cudaStreamWaitEvent(ds_stream(), l->hs[ns - 1]));
        TRY(cudaStreamWaitEvent(ds_stream(), l->od[ns - 1]));
        interleave<<<(n+255)/256, 256, 0, ds_stream()>>>(parts_home,out,half,n,packed);
        return cudaGetLastError();
      };
      int result = enqueue3();
      if (result != 0) {
        cudaSetDevice(peer); cudaDeviceSynchronize();
        cudaSetDevice(home); cudaDeviceSynchronize();
      }
      return result;
    }
    auto enqueue2 = [&]() -> int {
      // Home: local half, pack, push on its transfer stream.
      TRY(cudaSetDevice(home));
      TRY(cudaMemcpy2DAsync(x_full, row, x_home, part, part, batch, cudaMemcpyDeviceToDevice, nullptr));
      pack_bf16<<<(m+255)/256, 256, 0, ds_stream()>>>(x_home,home_send,m);
      TRY(cudaGetLastError());
      TRY(cudaEventRecord(l->h_packed, ds_stream()));
      TRY(cudaStreamWaitEvent(l->owner.transfer, l->h_packed));
      TRY(cudaMemcpyPeerAsync(peer_receive,peer,home_send,home,m*2,l->owner.transfer));
      TRY(cudaEventRecord(l->h_sent, l->owner.transfer));
      // Peer: the same in the other direction.
      TRY(cudaSetDevice(peer));
      TRY(cudaMemcpy2DAsync(reinterpret_cast<char *>(x_peer) + part, row, x_peer_half, part, part, batch,
                            cudaMemcpyDeviceToDevice, nullptr));
      pack_bf16<<<(m+255)/256, 256, 0, ds_stream()>>>(x_peer_half,peer_send,m);
      TRY(cudaGetLastError());
      TRY(cudaEventRecord(l->p_packed, ds_stream()));
      TRY(cudaStreamWaitEvent(l->peer.transfer, l->p_packed));
      TRY(cudaMemcpyPeerAsync(home_receive,home,peer_send,peer,m*2,l->peer.transfer));
      TRY(cudaEventRecord(l->p_sent, l->peer.transfer));
      // Peer computes once the home half has arrived (and its own push is
      // done, so peer_send can be rewritten by the next call).
      TRY(cudaStreamWaitEvent(ds_stream(), l->h_sent));
      TRY(cudaStreamWaitEvent(ds_stream(), l->p_sent));
      unpack_cols<<<(m+255)/256, 256, 0, ds_stream()>>>(peer_receive,x_peer,hc,cols,0,m);
      TRY(cudaGetLastError());
      if (ds_project(peer_ctx, w_peer, x_peer, out_peer, half, cols, batch, 1,
                     mode, round_output, prefill, mx_tiles, rows)) return -1;
      pack_bf16<<<(n+255)/256, 256, 0, ds_stream()>>>(out_peer,peer_result,n);
      TRY(cudaGetLastError());
      TRY(cudaEventRecord(l->peer.done, ds_stream()));
      // Home likewise.
      TRY(cudaSetDevice(home));
      TRY(cudaStreamWaitEvent(ds_stream(), l->p_sent));
      TRY(cudaStreamWaitEvent(ds_stream(), l->h_sent));
      unpack_cols<<<(m+255)/256, 256, 0, ds_stream()>>>(home_receive,x_full,hc,cols,hc,m);
      TRY(cudaGetLastError());
      if (ds_project(home_ctx, w_home, x_full, parts_home, half, cols, batch, 1,
                     mode, round_output, prefill, mx_tiles, rows)) return -1;
      TRY(cudaStreamWaitEvent(l->owner.transfer, l->peer.done));
      TRY(cudaMemcpyPeerAsync(parts_home+n,home,peer_result,peer,size_t(n)*2,l->owner.transfer));
      TRY(cudaEventRecord(l->output_ready, l->owner.transfer));
      TRY(cudaStreamWaitEvent(ds_stream(), l->output_ready));
      interleave<<<(n+255)/256, 256, 0, ds_stream()>>>(parts_home,out,half,n,packed);
      return cudaGetLastError();
    };
    int result = enqueue2();
    if (result != 0) {
      cudaSetDevice(peer); cudaDeviceSynchronize();
      cudaSetDevice(home); cudaDeviceSynchronize();
    }
    return result;
  }
  auto enqueue = [&]() -> int {
    // Every cross-device copy is pushed by the stream that owns its source,
    // so frees of either half stay ordered behind the copy on its own device.
    TRY(cudaSetDevice(home));
    TRY(cudaMemcpy2DAsync(x_full, row, x_home, part, part, batch, cudaMemcpyDeviceToDevice, nullptr));
    if (packed) {
      pack_bf16<<<(m+255)/256, 256, 0, ds_stream()>>>(x_home,home_send,m);
      TRY(cudaGetLastError());
      TRY(cudaMemcpyPeerAsync(peer_receive, peer, home_send, home, m*2, ds_stream()));
    } else {
      TRY(cudaMemcpy2DAsync(x_peer, row, x_home, part, part, batch, cudaMemcpyDefault, nullptr));
    }
    TRY(cudaEventRecord(l->owner.done, ds_stream()));
    TRY(cudaSetDevice(peer));
    TRY(cudaMemcpy2DAsync(reinterpret_cast<char *>(x_peer) + part, row, x_peer_half, part, part, batch,
                          cudaMemcpyDeviceToDevice, nullptr));
    if (packed) {
      pack_bf16<<<(m+255)/256, 256, 0, ds_stream()>>>(x_peer_half,peer_send,m);
      TRY(cudaGetLastError());
      TRY(cudaMemcpyPeerAsync(home_receive, home, peer_send, peer, m*2, ds_stream()));
    } else {
      TRY(cudaMemcpy2DAsync(reinterpret_cast<char *>(x_full) + part, row, x_peer_half, part, part, batch,
                            cudaMemcpyDefault, nullptr));
    }
    TRY(cudaEventRecord(l->input_ready, ds_stream()));
    TRY(cudaStreamWaitEvent(ds_stream(), l->owner.done));
    if (packed) {
      unpack_cols<<<(m+255)/256, 256, 0, ds_stream()>>>(peer_receive,x_peer,hc,cols,0,m);
      TRY(cudaGetLastError());
    }
    if (ds_project(peer_ctx, w_peer, x_peer, out_peer, half, cols, batch, 1,
                   mode, round_output, prefill, mx_tiles, rows)) return -1;
    if (packed) {
      pack_bf16<<<(n+255)/256, 256, 0, ds_stream()>>>(out_peer,peer_result,n);
      TRY(cudaGetLastError());
    }
    TRY(cudaEventRecord(l->peer.done, ds_stream()));
    TRY(cudaSetDevice(home));
    TRY(cudaStreamWaitEvent(ds_stream(), l->input_ready));
    if (packed) {
      unpack_cols<<<(m+255)/256, 256, 0, ds_stream()>>>(home_receive,x_full,hc,cols,hc,m);
      TRY(cudaGetLastError());
    }
    if (ds_project(home_ctx, w_home, x_full, parts_home, half, cols, batch, 1,
                   mode, round_output, prefill, mx_tiles, rows)) return -1;
    TRY(cudaStreamWaitEvent(l->owner.transfer, l->peer.done));
    if (packed)
      TRY(cudaMemcpyPeerAsync(parts_home+n,home,peer_result,peer,size_t(n)*2,l->owner.transfer));
    else
      TRY(cudaMemcpyPeerAsync(parts_home+n,home,out_peer,peer,size_t(n)*4,l->owner.transfer));
    TRY(cudaEventRecord(l->output_ready, l->owner.transfer));
    TRY(cudaStreamWaitEvent(ds_stream(), l->output_ready));
    interleave<<<(n+255)/256, 256, 0, ds_stream()>>>(parts_home,out,half,n,packed);
    return cudaGetLastError();
  };
  int result = enqueue();
  if (result != 0) {
    cudaSetDevice(peer); cudaDeviceSynchronize();
    cudaSetDevice(home); cudaDeviceSynchronize();
  }
  return result;
}

extern "C" int ds_tp_project(Link *l, Context *home_ctx, Context *peer_ctx,
                            const void *w_home, const void *w_peer,
                            const float *x, float *out, float *parts_home,
                            float *x_peer, float *out_peer,
                            __nv_bfloat16 *home_wire, __nv_bfloat16 *peer_wire, int rows, int cols, int batch, int mode,
                            int round_output, int prefill, int mx_tiles) {
  const int home = l->owner.device, peer = l->peer.device, half = rows / 2;
  const size_t x_bytes = size_t(batch) * cols * sizeof(float);
  const int n = batch * half;
  auto enqueue = [&]() -> int {
    TRY(cudaSetDevice(home));
    const bool packed = home_wire != nullptr;
    const bool packed_output = packed && round_output;
    if (packed) {
      pack_bf16<<<(x_bytes/4+255)/256, 256, 0, ds_stream()>>>(x,home_wire,x_bytes/4);
      TRY(cudaGetLastError());
    }
    TRY(cudaEventRecord(l->owner.done, ds_stream()));
    TRY(cudaSetDevice(peer));
    TRY(cudaStreamWaitEvent(l->peer.transfer, l->owner.done));
    if (packed)
      TRY(cudaMemcpyPeerAsync(peer_wire,peer,home_wire,home,x_bytes/2,l->peer.transfer));
    else
      TRY(cudaMemcpyPeerAsync(x_peer,peer,x,home,x_bytes,l->peer.transfer));
    TRY(cudaEventRecord(l->input_ready, l->peer.transfer));
    TRY(cudaStreamWaitEvent(ds_stream(), l->input_ready));
    if (packed) {
      unpack_bf16<<<(x_bytes/4+255)/256, 256, 0, ds_stream()>>>(peer_wire,x_peer,x_bytes/4);
      TRY(cudaGetLastError());
    }
    if (ds_project(peer_ctx, w_peer, x_peer, out_peer, half, cols, batch, 1,
                   mode, round_output, prefill, mx_tiles, rows)) return -1;
    if (packed_output) {
      pack_bf16<<<(n+255)/256, 256, 0, ds_stream()>>>(out_peer,peer_wire,n);
      TRY(cudaGetLastError());
    }
    TRY(cudaEventRecord(l->peer.done, ds_stream()));

    TRY(cudaSetDevice(home));
    TRY(cudaStreamWaitEvent(l->owner.transfer, l->peer.done));
    if (packed_output)
      TRY(cudaMemcpyPeerAsync(parts_home+n,home,peer_wire,peer,size_t(n)*2,l->owner.transfer));
    else
      TRY(cudaMemcpyPeerAsync(parts_home+n,home,out_peer,peer,size_t(n)*4,l->owner.transfer));
    TRY(cudaEventRecord(l->output_ready, l->owner.transfer));
    if (ds_project(home_ctx, w_home, x, parts_home, half, cols, batch, 1,
                   mode, round_output, prefill, mx_tiles, rows)) return -1;
    TRY(cudaStreamWaitEvent(ds_stream(), l->output_ready));
    interleave<<<(n+255)/256, 256, 0, ds_stream()>>>(parts_home,out,half,n,packed_output);
    return cudaGetLastError();
  };
  int result = enqueue();
  if (result != 0) {
    // No queued access may survive an error when Rust returns activations to
    // the shared buffer pool. Normal dispatch only installs stream dependencies.
    cudaSetDevice(peer); cudaDeviceSynchronize();
    cudaSetDevice(home); cudaDeviceSynchronize();
  }
  return result;
}

// BF16-exact activations (the residual streams) cross the link as BF16:
// pack on the source, one peer copy, widen on the destination. Synchronous
// with respect to the destination's null stream, like ds_copy_peer_f32.
extern "C" int ds_copy_peer_bf16(int dst_dev, float *dst, int src_dev, const float *src,
                                 void *src_wire, void *dst_wire, size_t n) {
  TRY(cudaSetDevice(src_dev));
  pack_bf16<<<unsigned((n + 255) / 256), 256, 0, ds_stream()>>>(src, static_cast<__nv_bfloat16 *>(src_wire), n);
  TRY(cudaGetLastError());
  TRY(cudaStreamSynchronize(nullptr));
  TRY(cudaSetDevice(dst_dev));
  TRY(cudaMemcpyPeerAsync(dst_wire, dst_dev, src_wire, src_dev, n * sizeof(__nv_bfloat16), ds_stream()));
  unpack_bf16<<<unsigned((n + 255) / 256), 256, 0, ds_stream()>>>(static_cast<const __nv_bfloat16 *>(dst_wire), dst, n);
  TRY(cudaGetLastError());
  TRY(cudaStreamSynchronize(nullptr));
  return 0;
}
