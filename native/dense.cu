#include <cstring>
#include "stream.cuh"
thread_local cudaStream_t ds_capture_streams[16] = {};
#include <unordered_set>
#include <mutex>
#include <cstdlib>
// Rust owns descriptors and model ordering. This unit implements dense
// projections with cuBLAS.
#include "head.cuh"
#include "mxfp8.cuh"
#include <algorithm>
#include <cstdio>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <type_traits>
#include <new>

static thread_local char error_message[256];
extern "C" const char *ds_dense_error() { return error_message; }
#define CUDA(call)                                                             \
  do {                                                                         \
    auto e = (call);                                                           \
    if (e != cudaSuccess) {                                                    \
      snprintf(error_message, sizeof(error_message), "%s: %s", #call,          \
               cudaGetErrorString(e));                                         \
      return -1;                                                               \
    }                                                                          \
  } while (0)
#define BLAS(call)                                                             \
  do {                                                                         \
    auto e = (call);                                                           \
    if (e != CUBLAS_STATUS_SUCCESS) {                                          \
      snprintf(error_message, sizeof(error_message), "%s: %s", #call,          \
               cublasGetStatusString(e));                                      \
      return -1;                                                               \
    }                                                                          \
  } while (0)
struct Buffer {
  void *ptr = nullptr;
  size_t cap = 0;
  ~Buffer() {
    if (ptr)
      cudaFree(ptr);
  }
  int resize(size_t bytes) {
    if (cap >= bytes)
      return 0;
    if (ptr) {
      CUDA(cudaFree(ptr));
      ptr = nullptr;
      cap = 0;
    }
    auto allocated = cudaMalloc(&ptr, bytes);
    if (allocated == cudaErrorMemoryAllocation && cudaPeekAtLastError() == allocated)
      cudaGetLastError();
    CUDA(allocated);
    cap = bytes;
    return 0;
  }
};
#include "prefill_dense.cuh"
struct Context {
  prefill_dense::Executor lt;
  bool wide_mx = false;
  bool wide_blas = false;
  // One-shot: the next ds_project writes BF16 (`y` points to BF16 storage).
  bool y_bf16 = false;
  // One-shot: the next ds_project_groups reads BF16 input (`x` points to BF16).
  bool x_bf16 = false;
  // One-shot: the next ds_project's input is the previous call's (unchanged).
  bool reuse_input = false;
  int device;
  cublasHandle_t blas = nullptr;
  Buffer input, short_input, output, partial, counters;
  ~Context() {
    if (blas)
      cublasDestroy(blas);
  }
};
extern "C" void ds_dense_reuse_input_once(void *ctx) { if (ctx) static_cast<Context *>(ctx)->reuse_input = true; }
extern "C" void ds_dense_reuse_input_clear(void *ctx) { if (ctx) static_cast<Context *>(ctx)->reuse_input = false; }
extern "C" int ds_dense_create(int device, void **out) {
  CUDA(cudaSetDevice(device));
  cudaDeviceProp gpu{};
  CUDA(cudaGetDeviceProperties(&gpu, device));
  if (!std::strstr(gpu.name, "RTX PRO 6000") || gpu.major != 12 ||
      gpu.minor != 0) {
    snprintf(error_message, sizeof(error_message),
             "CUDA device %d (%s) is not an RTX PRO 6000 Blackwell", device,
             gpu.name);
    return -1;
  }
  auto c = new (std::nothrow) Context{};
  if (!c)
    return -1;
  c->device = device;
  const char *wide = std::getenv("DS4_PREFILL_LT");
  c->wide_mx = wide && std::strcmp(wide, "1") == 0;
  const char *wide_blas = std::getenv("DS4_PREFILL_BLAS");
  c->wide_blas = wide_blas && std::strcmp(wide_blas, "1") == 0;
  auto e = cublasCreate(&c->blas);
  if (e != CUBLAS_STATUS_SUCCESS) {
    delete c;
    snprintf(error_message, sizeof(error_message), "cublasCreate status %d",
             (int)e);
    return -1;
  }
  *out = c;
  return 0;
}
extern "C" void ds_dense_destroy(Context *c) {
  cudaSetDevice(c->device);
  delete c;
}
// Deferred, stream-ordered frees. A plain cudaFree only waits for the legacy
// null stream's issued work on this device; a peer device's copy engine that
// was ordered before this stream's event waits can still be touching the
// buffer (Xid 31 CE faults on long prompts after decode). cudaFreeAsync of
// cudaMalloc memory returns it to the device's never-trimmed mempool instead
// of the driver (cudaMalloc then runs out of memory). So: record an event on
// the null stream at drop time and cudaFree the buffer once that event has
// completed, which is checked on every later free and allocation.
#include <chrono>
#include <mutex>
#include <vector>
namespace {
// `peer` (DS4_FREE_ALL_DEVICES=1): an event on the other GPU's null stream,
// so a buffer the peer still reads over P2P (peer kernels, peer-side pulls)
// is not freed under it. Without it a freed pool buffer could still be read by
// the other GPU (Xid 31 GPC FAULT_PDE when transient pools were trimmed).
// `more` (DS4_FREE_BATCH=1, `ds_free_batch`): further buffers retired behind
// the same all-stream fence; freed together with `ptr`.
struct DeferredFree { void *ptr; cudaEvent_t done; cudaEvent_t peer = nullptr; std::vector<void *> more{}; };
bool free_all_devices() {
  static const bool on = [] { const char *v = std::getenv("DS4_FREE_ALL_DEVICES"); return v && v[0] == '1'; }();
  return on;
}
// A destructor cannot report an unknown device or an undrained reader.
void require_retirement(cudaError_t status, const char *where) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "Could not retire plain CUDA memory (%s, error %d); terminating worker\n",
                 where, int(status));
    ds_release_trace_exit(__FILE__, __LINE__);
  }
}
int device_count() {
  static const int n = [] {
    int count = 0;
    require_retirement(cudaGetDeviceCount(&count), "visible devices");
    return count;
  }();
  return n;
}
cudaError_t record_retirement(int device, cudaEvent_t *event) {
  cudaEvent_t created;
  auto rc = cudaEventCreateWithFlags(&created, cudaEventDisableTiming);
  if (rc != cudaSuccess) return rc;
  *event = created;
  return cudaEventRecord(created, ds_capture_streams[device]);
}
std::mutex deferred_mutex;
std::vector<DeferredFree> deferred[16];
// Drops cannot return errors. Preserve a failed retirement for the next
// checked pressure drain, including failures found opportunistically.
cudaError_t deferred_error[16] = {};
void remember_deferred(int device, cudaError_t rc) {
  if (deferred_error[device] == cudaSuccess && rc != cudaSuccess)
    deferred_error[device] = rc;
}
// Caller holds the lock and has set the device. force: wait for every event.
void collect_deferred(int device, bool force) {
  auto &q = deferred[device];
  size_t kept = 0;
  for (size_t i = 0; i < q.size(); ++i) {
    auto status = force ? cudaEventSynchronize(q[i].done) : cudaEventQuery(q[i].done);
    if (status == cudaSuccess && q[i].peer)
      status = force ? cudaEventSynchronize(q[i].peer) : cudaEventQuery(q[i].peer);
    if (status == cudaSuccess) {
      // Once a free was issued, ownership is ambiguous on error. Never issue
      // it twice, even if a later allocation on this worker is retried.
      remember_deferred(device, cudaFree(q[i].ptr));
      for (void *p : q[i].more) remember_deferred(device, cudaFree(p));
      remember_deferred(device, cudaEventDestroy(q[i].done));
      if (q[i].peer) remember_deferred(device, cudaEventDestroy(q[i].peer));
    } else {
      if (status != cudaErrorNotReady) remember_deferred(device, status);
      if (kept != i) q[kept] = std::move(q[i]);
      ++kept;
    }
  }
  q.resize(kept);
}
cudaError_t collect_plain(int device, bool force) {
  if (device < 0 || device >= 16) return cudaErrorInvalidDevice;
  std::lock_guard<std::mutex> lock(deferred_mutex);
  collect_deferred(device, force);
  return deferred_error[device];
}
} // namespace

// Pressure-only drain. The caller has synchronized every participating device.
// New entries can still arrive, so wait on their recorded fences as well.
extern "C" int ds_collect_plain_pressure(int device) {
  return int(collect_plain(device, true));
}

extern "C" void ds_free_collect(int device, int force) {
  if (device < 0 || device >= 16) return;
  int current;
  require_retirement(cudaGetDevice(&current), "collector caller");
  if (current != device) require_retirement(cudaSetDevice(device), "collector owner");
  collect_plain(device, force != 0);
  if (current != device) require_retirement(cudaSetDevice(current), "restore collector caller");
}

// Opt-in scratch uses the device default memory pool. First publication waits
// for allocation on a private stream. Rust caches returned buffers in cohorts
// and only reissues them after the registered local and peer readers finish.
// Pointers leaving the Rust cache retire on a separate nonblocking stream.
extern "C" int ds_slot_pool_configure(int device);
#include "pool_lifetime.cuh"
static std::mutex async_mutex;
static std::unordered_set<void *> async_ptrs;
// All entries come from ds_alloc_f32 on the owner device. A batch leaving
// the Rust cache shares a single last-use snapshot, including peer readers.
extern "C" int ds_free_scratch_batch(int device, void **ptrs, size_t count) {
  {
    std::lock_guard<std::mutex> lock(async_mutex);
    for (size_t i = 0; i < count; ++i) {
      if (!async_ptrs.erase(ptrs[i])) {
        CUDA(remember_failure(cudaErrorInvalidDevicePointer, "unknown scratch pointer"));
      }
    }
  }
  int old;
  auto rc = cudaGetDevice(&old);
  CUDA(remember_failure(rc, "batch device"));
  std::lock_guard<std::mutex> guard(ds_lifetime_mutex());
  cudaStream_t retire = nullptr;
  rc = join_readers(device, &retire);
  for (size_t i = 0; rc == cudaSuccess && i < count; ++i)
    rc = cudaFreeAsync(ptrs[i], retire);
  auto restore = cudaSetDevice(old);
  if (rc == cudaSuccess) rc = restore;
  CUDA(remember_failure(rc, "retire scratch batch and restore device"));
  return 0;
}

extern "C" void ds_free(int device, void *ptr) {
  if (!ptr) return;
  int current;
  require_retirement(cudaGetDevice(&current), "caller device");
  if (current != device) require_retirement(cudaSetDevice(device), "owner device");
  if (ds_async_transients()) {
    bool mine;
    {
      std::lock_guard<std::mutex> lock(async_mutex);
      mine = async_ptrs.erase(ptr) > 0;
    }
    if (mine) {
      ds_pool_free(device, ptr);
      if (current != device) cudaSetDevice(current);
      return;
    }
    // Plain allocations must return to the driver. Delay cudaFree until the
    // same all-stream retirement fence has completed on the owning device.
    cudaEvent_t done = nullptr;
    {
      std::lock_guard<std::mutex> lock(ds_lifetime_mutex());
      cudaStream_t retire = nullptr;
      auto rc = join_readers(device, &retire);
      if (rc == cudaSuccess) rc = cudaEventCreateWithFlags(&done, cudaEventDisableTiming);
      if (rc == cudaSuccess) rc = cudaEventRecord(done, retire);
      if (rc != cudaSuccess) {
        remember_failure(rc, "retire plain allocation");
        if (done) cudaEventDestroy(done);
        cudaSetDevice(current);
        return;
      }
    }
    {
      std::lock_guard<std::mutex> lock(deferred_mutex);
      deferred[device].push_back({ptr, done});
      collect_deferred(device, false);
    }
    cudaSetDevice(current);
    return;
  }
  require_retirement(valid_device(device), "owner index");
  const int readers = free_all_devices() ? device_count() : 0;
  if (free_all_devices() && device >= readers)
    require_retirement(cudaErrorInvalidDevice, "visible owner");
  // In cross-device mode, fence every registered compute/copy stream before
  // deferring the plain cudaFree. Recording only on the two default streams
  // misses DS4_STAGE_STREAM, peer-transfer, prompt-staging and upload readers.
  if (free_all_devices() && readers <= 2) {
    cudaEvent_t done = nullptr;
    {
      std::lock_guard<std::mutex> lifetime_guard(ds_lifetime_mutex());
      cudaStream_t retire = nullptr;
      auto status = join_readers(device, &retire);
      if (status == cudaSuccess) status = cudaEventCreateWithFlags(&done, cudaEventDisableTiming);
      if (status == cudaSuccess) status = cudaEventRecord(done, retire);
      if (status != cudaSuccess) {
        if (cudaPeekAtLastError() == status) cudaGetLastError();
        if (done) cudaEventDestroy(done);
        for (int d = 0; d < readers; ++d) {
          require_retirement(cudaSetDevice(d), "select device after stream-fence failure");
          require_retirement(cudaDeviceSynchronize(), "drain device after stream-fence failure");
        }
        require_retirement(cudaSetDevice(device), "restore owner after stream-fence failure");
        require_retirement(cudaFree(ptr), "free after stream-fence failure");
        if (current != device) require_retirement(cudaSetDevice(current), "restore caller after stream-fence failure");
        return;
      }
    }
    {
      std::lock_guard<std::mutex> deferred_guard(deferred_mutex);
      deferred[device].push_back({ptr, done});
      collect_deferred(device, false);
    }
    if (current != device) require_retirement(cudaSetDevice(current), "restore caller after stream-fence free");
    return;
  }
  cudaEvent_t done = nullptr, peer = nullptr;
  // With more than two visible devices the two-event queue cannot describe
  // all readers. Use the same checked drain as an incomplete snapshot.
  auto status = readers > 2 ? cudaSuccess : record_retirement(device, &done);
  if (status == cudaSuccess && readers == 2) {
    status = cudaSetDevice(1 - device);
    if (status == cudaSuccess) status = record_retirement(1 - device, &peer);
  }
  if (status != cudaSuccess && cudaPeekAtLastError() == status) cudaGetLastError();
  if (readers == 2) require_retirement(cudaSetDevice(device), "restore owner");
  if (status == cudaSuccess && done) {
    std::lock_guard<std::mutex> lock(deferred_mutex);
    deferred[device].push_back({ptr, done, peer});
    collect_deferred(device, false);
  } else {
    require_retirement(cudaDeviceSynchronize(), "drain owner");
    for (int d = 0; d < readers; ++d) {
      if (d == device) continue;
      require_retirement(cudaSetDevice(d), "select reader");
      require_retirement(cudaDeviceSynchronize(), "drain reader");
    }
    if (readers > 1) require_retirement(cudaSetDevice(device), "restore owner after drain");
    std::lock_guard<std::mutex> lock(deferred_mutex);
    if (peer) remember_deferred(device, cudaEventDestroy(peer));
    if (done) remember_deferred(device, cudaEventDestroy(done));
    remember_deferred(device, cudaFree(ptr));
  }
  if (current != device)
    require_retirement(cudaSetDevice(current), "restore caller");
}
// `DS4_FREE_BATCH=1`: retire several plain allocations of one device (an
// idle transient pool's reclaim) behind ONE all-stream fence instead of one
// per pointer. Per pointer, ds_free joins every registered stream of both
// GPUs (14 event records + 14 stream waits + an event create/record/destroy
// and ~30 cudaSetDevice), ~15 API calls per freed buffer before the cudaFree.
// The buffers left the Rust pool under its mutex before this call, so no
// later work can use them: one snapshot taken now covers every earlier use,
// exactly as the per-pointer snapshots (taken microseconds apart) did.
// The cudaFree calls themselves are unchanged (one per buffer, issued once
// the fence completes).
//
// `wait`: how many of these buffers the caller re-measures free memory for
// right after this call (the capacity reclaim; 0 for trims and for pressure
// passes, which drain the devices themselves). Per pointer, fence i was
// usually checked while buffer i+1 was retired, so most buffers were freed
// before the re-measure. To keep that, the batch polls its fence (every
// ~4 us, so at most ~80 cudaEventQuery calls for a 21-buffer reclaim at the
// default) for up to DS4_FREE_BATCH_SPIN_US (default 15) us per waited
// buffer before leaving it to the deferred collector. If the fenced streams
// stay busy past that window the re-measure sees fewer frees than the
// per-pointer path would have, and capacity() may evict more: a residency
// difference, never an output difference.
static int free_batch_spin_us() {
  static const int us = [] {
    const char *v = std::getenv("DS4_FREE_BATCH_SPIN_US");
    int n = v ? std::atoi(v) : 15;
    return n < 0 ? 0 : n;
  }();
  return us;
}
// Pointers still waiting in the deferred-free queue of `device` (tests).
extern "C" size_t ds_free_deferred_pending(int device) {
  if (device < 0 || device >= 16) return 0;
  std::lock_guard<std::mutex> lock(deferred_mutex);
  size_t n = 0;
  for (auto &entry : deferred[device]) n += 1 + entry.more.size();
  return n;
}
// Fatal host/device divergence detected outside the CUDA allocator (Rust):
// same exit as a failed retirement, with the release trace dumped.
extern "C" void ds_fatal_exit(const char *what) {
  std::fprintf(stderr, "%s; terminating worker\n", what);
  ds_release_trace_exit(__FILE__, __LINE__);
}
extern "C" void ds_free_batch(int device, void *const *ptrs, size_t count, size_t wait) {
  if (!ptrs || count == 0) return;
  const bool batched = count > 1 && !ds_async_transients() && free_all_devices() &&
                       device >= 0 && device < 16 && device_count() <= 2 && device < device_count();
  if (!batched) {
    for (size_t i = 0; i < count; ++i) ds_free(device, ptrs[i]);
    return;
  }
  int current;
  require_retirement(cudaGetDevice(&current), "batch caller device");
  if (current != device) require_retirement(cudaSetDevice(device), "batch owner device");
  cudaEvent_t done = nullptr;
  {
    std::lock_guard<std::mutex> lifetime_guard(ds_lifetime_mutex());
    cudaStream_t retire = nullptr;
    auto status = join_readers(device, &retire);
    if (status == cudaSuccess) status = cudaEventCreateWithFlags(&done, cudaEventDisableTiming);
    if (status == cudaSuccess) status = cudaEventRecord(done, retire);
    if (status != cudaSuccess) {
      // Same recovery as ds_free: drain every device, then free directly.
      if (cudaPeekAtLastError() == status) cudaGetLastError();
      if (done) cudaEventDestroy(done);
      for (int d = 0; d < device_count(); ++d) {
        require_retirement(cudaSetDevice(d), "select device after batch fence failure");
        require_retirement(cudaDeviceSynchronize(), "drain device after batch fence failure");
      }
      require_retirement(cudaSetDevice(device), "restore owner after batch fence failure");
      for (size_t i = 0; i < count; ++i)
        if (ptrs[i]) require_retirement(cudaFree(ptrs[i]), "free after batch fence failure");
      if (current != device) require_retirement(cudaSetDevice(current), "restore caller after batch fence failure");
      return;
    }
  }
  DeferredFree entry{nullptr, done};
  for (size_t i = 0; i < count; ++i) {
    if (!ptrs[i]) continue;
    if (!entry.ptr) entry.ptr = ptrs[i];
    else entry.more.push_back(ptrs[i]);
  }
  if (const int spin = free_batch_spin_us(); spin > 0 && wait > 0 && entry.ptr) {
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::microseconds(int64_t(spin) * int64_t(wait < count ? wait : count));
    for (;;) {
      auto status = cudaEventQuery(done);
      if (status != cudaErrorNotReady) {
        // Errors are left for the collector, which records them.
        break;
      }
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) break;
      const auto pause = std::min(deadline, now + std::chrono::microseconds(4));
      while (std::chrono::steady_clock::now() < pause) {}
    }
  }
  {
    std::lock_guard<std::mutex> deferred_guard(deferred_mutex);
    if (entry.ptr) deferred[device].push_back(std::move(entry));
    else remember_deferred(device, cudaEventDestroy(done));
    collect_deferred(device, false);
  }
  if (current != device) require_retirement(cudaSetDevice(current), "restore caller after batch free");
}
extern "C" int ds_set_device(int device) {
  CUDA(cudaSetDevice(device));
  return 0;
}

__global__ void unpack(const __nv_fp8_e4m3 *w, const unsigned char *s,
                       __nv_bfloat16 *out, size_t n, int k) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    size_t scale = (i / k / 32) * ((k + 31) / 32) + (i % k) / 32;
    out[i] = __float2bfloat16_rn(ldexpf(float(w[i]), int(s[scale]) - 127));
  }
}
// mode 0: raw FP32, 1: raw BF16, 2: checkpoint MXFP8 expanded once into BF16.
extern "C" int ds_upload(int device, void **out, const void *src,
                         const void *sc, int rows, int cols, int mode) {
  CUDA(cudaSetDevice(device));
  size_t n = size_t(rows) * cols;
  Buffer result;
  if (mode == 4) {
    Buffer raw;
    size_t scale_n=size_t(rows/32)*(cols/32);
    if (result.resize(n+scale_n) || raw.resize(n)) return -1;
    CUDA(cudaMemcpy(raw.ptr,src,n,cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(static_cast<unsigned char*>(result.ptr)+n,sc,scale_n,cudaMemcpyHostToDevice));
    mx_retile<<<dim3(rows/64,cols/16), 128, 0, ds_stream()>>>(static_cast<const unsigned char*>(raw.ptr),
        static_cast<uint2*>(result.ptr),rows,cols);
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());
    *out=result.ptr;result.ptr=nullptr;return 0;
  }
  if (mode == 3 || mode == 7) {
    Buffer bf16, packed;
    if (result.resize(n + n / 32) || bf16.resize(n * 2))
      return -1;
    CUDA(cudaMemcpy(bf16.ptr, src, n * 2, cudaMemcpyHostToDevice));
    if (mode==7 && packed.resize(n)) return -1;
    auto raw = mode==7 ? packed.ptr : result.ptr;
    pack_head<<<(n + 255) / 256, 256, 0, ds_stream()>>>((__nv_bfloat16 *)bf16.ptr,
                                        (__nv_fp8_e4m3 *)raw,
                                        (unsigned char *)result.ptr + n, n);
    CUDA(cudaGetLastError());
    if(mode==7){
      mx_retile<<<dim3(rows/64,cols/16), 128, 0, ds_stream()>>>(static_cast<const unsigned char*>(raw),
          static_cast<uint2*>(result.ptr),rows,cols);
      CUDA(cudaGetLastError());
    }
    CUDA(cudaDeviceSynchronize());
    *out = result.ptr;
    result.ptr = nullptr;
    return 0;
  }
  if (result.resize(n * (mode == 0 || mode == 5 ? 4 : 2)))
    return -1;
  if (mode != 2) {
    CUDA(cudaMemcpy(result.ptr, src, result.cap, cudaMemcpyHostToDevice));
  } else {
    Buffer data, scales;
    size_t scale_n = size_t((rows + 31) / 32) * ((cols + 31) / 32);
    if (data.resize(n) || scales.resize(scale_n))
      return -1;
    CUDA(cudaMemcpy(data.ptr, src, n, cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(scales.ptr, sc, scale_n, cudaMemcpyHostToDevice));
    unpack<<<(n + 255) / 256, 256, 0, ds_stream()>>>((const __nv_fp8_e4m3 *)data.ptr,
                                     (const unsigned char *)scales.ptr,
                                     (__nv_bfloat16 *)result.ptr, n, cols);
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());
  }
  *out = result.ptr;
  result.ptr = nullptr;
  return 0;
}
__global__ void prepare(const float *x, __nv_bfloat16 *y, size_t n,
                        bool quant) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  float a = i < n ? __bfloat162float(__float2bfloat16_rn(x[i])) : 0;
  if (quant) {
    float peak = fabsf(a);
    for (int d = 16; d; d >>= 1)
      peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    float scale = exp2f(ceilf(log2f(fmaxf(peak, 0.0001f) / 448.f)));
    a = float(__nv_fp8_e4m3(a / scale)) * scale;
  }
  if (i < n)
    y[i] = __float2bfloat16_rn(a);
}
// Diagnostic: fill a device buffer with a byte value on the null stream.
extern "C" int ds_fill_bytes(int device, void *ptr, size_t bytes, int value) {
  CUDA(cudaSetDevice(device));
  CUDA(cudaMemsetAsync(ptr, value, bytes, ds_stream()));
  return 0;
}
extern "C" int ds_alloc_f32(int device, float **out, size_t n) {
  CUDA(cudaSetDevice(device));
  if (ds_async_transients()) {
    CUDA(cudaError_t(ds_slot_pool_configure(device)));
    bool malloc_oom = false;
    auto rc = ds_pool_alloc(device, reinterpret_cast<void **>(out), n * sizeof(float), &malloc_oom);
    if (malloc_oom) {
      // A poisoned reader-retirement or allocation-publication stream is
      // terminal for this allocator, even if its CUDA status was also OOM.
      CUDA(lifetime().failure.load());
      if (cudaPeekAtLastError() == rc) cudaGetLastError();
      size_t physical = 0, total = 0;
      cudaMemPool_t pool;
      unsigned long long reserved = 0, used = 0;
      if (cudaMemGetInfo(&physical, &total) == cudaSuccess &&
          cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess &&
          cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved) == cudaSuccess &&
          cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used) == cudaSuccess) {
        snprintf(error_message, sizeof(error_message),
                 "async allocation of %zu bytes on device %d: out of memory (physical_free=%zu pool_reserved=%llu pool_used=%llu)",
                 n * sizeof(float), device, physical, reserved, used);
      } else {
        snprintf(error_message, sizeof(error_message), "async allocation of %zu bytes on device %d: out of memory",
                 n * sizeof(float), device);
      }
      return int(rc);
    }
    CUDA(rc);
    std::lock_guard<std::mutex> lock(async_mutex);
    async_ptrs.insert(*out);
    return 0;
  }
  CUDA(collect_plain(device, false));
  auto rc = cudaMalloc(out, n * sizeof(float));
  if (rc == cudaErrorMemoryAllocation) {
    // Deferred frees may hold the bytes: wait for them and retry once.
    cudaGetLastError();
    CUDA(collect_plain(device, true));
    rc = cudaMalloc(out, n * sizeof(float));
  }
  if (rc != cudaSuccess) {
    // An out-of-memory restore can release its request and keep serving peers.
    if (rc == cudaErrorMemoryAllocation && cudaPeekAtLastError() == rc)
      cudaGetLastError();
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    cudaGetLastError();
    snprintf(error_message, sizeof(error_message), "cudaMalloc(%zu bytes): %s (device %d, %zu MiB free)",
             n * sizeof(float), cudaGetErrorString(rc), device, free_b >> 20);
    return int(rc);
  }
  return 0;
}
// `DS4_PINNED_H2D` (default 1): small host-to-device uploads go through a
// per-device pinned ring and a stream-ordered copy instead of a synchronous
// cudaMemcpy that drains the stream (the C6 profile had ~30 such copies per
// decode step). The host copies into a free ring slot and may drop its source
// at once; a slot is reused only after its copy's event has completed.
namespace {
struct PinnedRing {
  static constexpr int SLOTS = 16;
  static constexpr size_t BYTES = 256 << 10;
  unsigned char *base = nullptr;
  cudaEvent_t ev[SLOTS] = {};
  int next = 0;
};
PinnedRing pinned_rings[16];
bool pinned_h2d_on() {
  static const bool on = [] {
    const char *v = std::getenv("DS4_PINNED_H2D");
    return !v || v[0] != '0';
  }();
  return on;
}
} // namespace
extern "C" int ds_pinned_h2d(int device, void *dst, const void *src, size_t bytes) {
  if (device < 0 || device >= 16 || bytes > PinnedRing::BYTES || !pinned_h2d_on()) return -1;
  auto &r = pinned_rings[device];
  CUDA(cudaSetDevice(device));
  if (!r.base) {
    CUDA(cudaHostAlloc(reinterpret_cast<void **>(&r.base), PinnedRing::SLOTS * PinnedRing::BYTES,
                       cudaHostAllocPortable));
    for (auto &event : r.ev) CUDA(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
  }
  const int s = r.next;
  r.next = (s + 1) % PinnedRing::SLOTS;
  CUDA(cudaEventSynchronize(r.ev[s]));
  memcpy(r.base + size_t(s) * PinnedRing::BYTES, src, bytes);
  CUDA(cudaMemcpyAsync(dst, r.base + size_t(s) * PinnedRing::BYTES, bytes, cudaMemcpyHostToDevice, ds_stream()));
  CUDA(cudaEventRecord(r.ev[s], ds_stream()));
  return 0;
}

extern "C" int ds_copy_f32(int device, float *dst, const float *src, size_t n,
                           int to_host) {
  CUDA(cudaSetDevice(device));
  if (to_host == 0 && ds_pinned_h2d(device, dst, src, n * sizeof(float)) == 0) return 0;
  CUDA(cudaMemcpy(dst, src, n * sizeof(float),
                  to_host == 2 ? cudaMemcpyDeviceToDevice :
                  to_host == 1 ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice));
  return 0;
}
// cudaMemcpyPeer returns before the copy finishes, and a source too large
// for its pool is freed as soon as the caller drops it. Freeing on the source
// device does not wait for a copy engine on the other card, so complete the
// copy before returning (once per prefill chunk).
extern "C" int ds_copy_peer_f32(int dst_dev, float *dst, int src_dev,
                                const float *src, size_t n) {
  CUDA(cudaSetDevice(dst_dev));
  CUDA(cudaMemcpyPeer(dst, dst_dev, src, src_dev, n * sizeof(float)));
  CUDA(cudaStreamSynchronize(nullptr));
  return 0;
}
// Stream-ordered peer move (decode layer-20 handoff): the destination's
// legacy stream waits for the source's queued work, then copies. No host
// wait; the source's free is ordered after both devices' work by ds_free.
extern "C" int ds_copy_peer_f32_async(int dst_dev, float *dst, int src_dev,
                                      const float *src, size_t n) {
  cudaEvent_t ready;
  CUDA(cudaSetDevice(src_dev));
  CUDA(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
  CUDA(cudaEventRecord(ready, ds_stream()));
  CUDA(cudaSetDevice(dst_dev));
  CUDA(cudaStreamWaitEvent(ds_stream(), ready, 0));
  CUDA(cudaEventDestroy(ready));
  CUDA(cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, n * sizeof(float), ds_stream()));
  return 0;
}
__global__ void round_bf16(float *data, size_t n) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    data[i] = __bfloat162float(__float2bfloat16_rn(data[i]));
}
static int mx_splits(int rows, int cols) {
  return std::max(1, std::min(cols / 32, (512 * 64 + rows - 1) / rows));
}
// `DS4_FUSED_GEMV` (default 0): the stable split dot and the packed MXFP8
// projections sum their split partials in the same launch (ordered, by the
// last CTA of each tile) instead of a separate `mx_sum`. Measured 4–5 % slower
// at C4/C6 (2026-11-30): the last CTA's serial sum over ~26 splits is a longer
// tail than the parallel `mx_sum`, and the FP32 B operand doubles its L2 reads.
static bool fused_gemv_on() {
  static const bool on = [] {
    const char *v = std::getenv("DS4_FUSED_GEMV");
    return v && v[0] == '1';
  }();
  return on;
}
// Stable verification kernels and dense cuBLAS use the same weight storage.
static int projection_mode(Context *c, int mode, int batch, int prefill) {
  if (c->wide_blas && prefill && batch > 128 && (mode == 5 || mode == 6))
    return mode == 5 ? 0 : 1;
  return mode;
}
// Scratch buffers release their old allocation before growing. Reserve the
// net increase on this device while packed expert slots can still be evicted.
extern "C" size_t ds_dense_growth(Context *c, int rows, int cols, int batch,
                                  int groups, int mode, int full_rows, int prefill) {
  mode = projection_mode(c, mode, batch, prefill);
  const bool stable = mode == 5 || mode == 6;
  const bool packed = mode == 4 || mode == 7;
  size_t input = mode != 0 && mode != 3 && !stable
                     ? size_t(batch) * groups * cols * sizeof(__nv_bfloat16)
                     : 0;
  int splits = stable ? (cols + 1023) / 1024
                      : (packed ? mx_splits(full_rows, cols) : 0);
  size_t parts = size_t(batch) * rows * splits * sizeof(float);
  if (c->wide_mx && mode == 4 && prefill && batch > 128) {
    prefill_dense::Workspace work(rows / groups,cols,batch);
    return work.bytes > c->lt.scratch.cap ? work.bytes - c->lt.scratch.cap : 0;
  }
  return (input > c->short_input.cap ? input - c->short_input.cap : 0) +
         (parts > c->partial.cap ? parts - c->partial.cap : 0);
}

extern "C" int ds_project(Context *c, const void *w, const float *x, float *y,
                          int rows, int cols, int batch, int groups, int mode,
                          int round_output, int prefill, int mx_tiles, int full_rows) {
  CUDA(cudaSetDevice(c->device));
  const bool y_bf16 = c->y_bf16;
  c->y_bf16 = false;
  // Only the prefill MXFP8 executor honours the input reuse; any other path
  // drops it, and the executor drops a stale one itself.
  const bool reuse_input = c->reuse_input;
  c->reuse_input = false;
  mode = projection_mode(c, mode, batch, prefill);
  size_t nx = size_t(cols) * groups * batch, ny = size_t(rows) * batch;
  const bool fused_dot = fused_gemv_on();
  if (c->wide_mx && mode==4 && prefill && batch>128) {
    c->lt.reuse_next = reuse_input;
    return c->lt.multiply(w,x,y,rows,cols,batch,groups,round_output,y_bf16);
  }
  if (y_bf16) {
    snprintf(error_message, sizeof(error_message), "BF16 output requested outside the wide prompt GEMM");
    return -1;
  }
  if (mode == 3) {
    auto weights = static_cast<const __nv_fp8_e4m3 *>(w);
    auto scales = static_cast<const unsigned char *>(w) + size_t(rows) * cols;
    if (batch == 1)
      head_gemv<1><<<(rows + 7) / 8, 256, 0, ds_stream()>>>(weights, scales, x, y, rows, cols, batch);
    else
      head_gemv<4><<<dim3((rows + 7) / 8, (batch+3)/4), 256, 0, ds_stream()>>>(weights, scales, x, y, rows, cols, batch);
    CUDA(cudaGetLastError());
    return 0;
  }
  if(mode==5 || mode==6){
    int splits=(cols+1023)/1024;
    if(c->partial.resize(size_t(splits)*ny*sizeof(float)))return -1;
    // `DS4_DOT_TILE=1`: more tokens per block for larger batches (fewer
    // weight re-reads; identical sums).
    static const bool adaptive = [] { const char *v = std::getenv("DS4_DOT_TILE"); return v && v[0] == '1'; }();
    const int tile = !adaptive ? 4 : batch >= 32 ? 16 : batch >= 12 ? 8 : 4;
    dim3 grid(rows,(batch+tile-1)/tile,splits);
    auto parts=static_cast<float*>(c->partial.ptr);
    auto launch = [&](auto fused_tag, auto tile_tag, int *counters) {
      constexpr bool F = decltype(fused_tag)::value;
      constexpr int T = decltype(tile_tag)::value;
      if(mode==5)stable_dot<float,F,T><<<grid, 128, 0, ds_stream()>>>(static_cast<const float*>(w),x,parts,rows,cols,batch,groups,splits,y,counters,round_output);
      else stable_dot<__nv_bfloat16,F,T><<<grid, 128, 0, ds_stream()>>>(static_cast<const __nv_bfloat16*>(w),x,parts,rows,cols,batch,groups,splits,y,counters,round_output);
    };
    auto dispatch = [&](auto fused_tag, int *counters) {
      if (tile == 16) launch(fused_tag, std::integral_constant<int,16>{}, counters);
      else if (tile == 8) launch(fused_tag, std::integral_constant<int,8>{}, counters);
      else launch(fused_tag, std::integral_constant<int,4>{}, counters);
    };
    if (fused_dot) {
      const size_t slots = size_t(grid.x) * grid.y * sizeof(int);
      if (c->counters.cap < slots) {
        if (c->counters.resize(slots)) return -1;
        CUDA(cudaMemsetAsync(c->counters.ptr, 0, c->counters.cap, ds_stream()));
      }
      dispatch(std::true_type{}, static_cast<int *>(c->counters.ptr));
      CUDA(cudaGetLastError());
      return 0;
    }
    dispatch(std::false_type{}, nullptr);
    CUDA(cudaGetLastError());
    mx_sum<<<(ny+255)/256, 256, 0, ds_stream()>>>(static_cast<const float*>(parts),y,ny,splits,round_output);
    CUDA(cudaGetLastError());
    return 0;
  }
  const void *a = x;
  auto kind = CUDA_R_32F;
  // `DS4_FUSED_GEMV` (default 1): packed MXFP8 projections without the
  // prefill-only MX input quantisation run as one fused launch.
  const bool fused_on = fused_gemv_on();
  const bool quant_input = prefill && (mode == 2 || mode == 4) && batch > 128;
  const bool fused = fused_on && (mode == 4 || mode == 7) && !quant_input && cols % 16 == 0;
  if (mode && !fused) {
    if (c->short_input.resize(nx * 2))
      return -1;
    prepare<<<(nx + 255) / 256, 256, 0, ds_stream()>>>((float *)a,
                                       (__nv_bfloat16 *)c->short_input.ptr, nx,
                                       prefill && (mode == 2 || mode == 4) && batch > 128);
    CUDA(cudaGetLastError());
    a = c->short_input.ptr;
    kind = CUDA_R_16BF;
  }
  if (mode == 4 || mode == 7) {
    int splits=mx_splits(full_rows, cols);
    if(c->partial.resize(size_t(splits)*ny*sizeof(float)))return -1;
    auto weights=static_cast<const uint2*>(w);
    auto scales=static_cast<const unsigned char*>(w)+size_t(rows)*cols;
    auto values=static_cast<const __nv_bfloat16*>(a);
    auto parts=static_cast<float*>(c->partial.ptr);
    // Head verification and large backbone batches can each reuse a decoded
    // weight across independent eight-token fragments.
    const int tiles = (mode == 7 || batch >= 32) ? mx_tiles : 1;
    dim3 grid(rows / 64, (batch + tiles * 8 - 1) / (tiles * 8), splits);
    if (fused) {
      // One launch: FP32 input rounded in the kernel, split partials summed
      // by the last CTA of each tile (`prepare` + `mx_project` + `mx_sum`).
      const size_t slots = size_t(grid.x) * grid.y * sizeof(int);
      if (c->counters.cap < slots) {
        if (c->counters.resize(slots)) return -1;
        CUDA(cudaMemsetAsync(c->counters.ptr, 0, c->counters.cap, ds_stream()));
      }
      auto counters = static_cast<int *>(c->counters.ptr);
      const int round = round_output || mode == 7;
      if (mode == 7 && tiles == 4)
        mx_project<true,4,true><<<grid, 128, 0, ds_stream()>>>(weights,scales,nullptr,parts,rows,cols,batch,groups,splits,x,y,counters,round);
      else if (mode == 7 && tiles == 2)
        mx_project<true,2,true><<<grid, 128, 0, ds_stream()>>>(weights,scales,nullptr,parts,rows,cols,batch,groups,splits,x,y,counters,round);
      else if (mode == 7)
        mx_project<true,1,true><<<grid, 128, 0, ds_stream()>>>(weights,scales,nullptr,parts,rows,cols,batch,groups,splits,x,y,counters,round);
      else if (tiles == 4)
        mx_project<false,4,true><<<grid, 128, 0, ds_stream()>>>(weights,scales,nullptr,parts,rows,cols,batch,groups,splits,x,y,counters,round);
      else if (tiles == 2)
        mx_project<false,2,true><<<grid, 128, 0, ds_stream()>>>(weights,scales,nullptr,parts,rows,cols,batch,groups,splits,x,y,counters,round);
      else
        mx_project<false,1,true><<<grid, 128, 0, ds_stream()>>>(weights,scales,nullptr,parts,rows,cols,batch,groups,splits,x,y,counters,round);
      CUDA(cudaGetLastError());
      return 0;
    }
    if (mode == 7 && tiles == 4)
        mx_project<true,4><<<grid, 128, 0, ds_stream()>>>(weights,scales,values,parts,rows,cols,batch,groups,splits);
    else if (mode == 7 && tiles == 2)
        mx_project<true,2><<<grid, 128, 0, ds_stream()>>>(weights,scales,values,parts,rows,cols,batch,groups,splits);
    else if (mode == 7)
        mx_project<true><<<grid, 128, 0, ds_stream()>>>(weights,scales,values,parts,rows,cols,batch,groups,splits);
    else if (tiles == 4)
        mx_project<false,4><<<grid, 128, 0, ds_stream()>>>(weights,scales,values,parts,rows,cols,batch,groups,splits);
    else if (tiles == 2)
        mx_project<false,2><<<grid, 128, 0, ds_stream()>>>(weights,scales,values,parts,rows,cols,batch,groups,splits);
    else
        mx_project<false><<<grid, 128, 0, ds_stream()>>>(weights,scales,values,parts,rows,cols,batch,groups,splits);
    CUDA(cudaGetLastError());
    mx_sum<<<(ny+255)/256, 256, 0, ds_stream()>>>(static_cast<const float*>(c->partial.ptr),y,ny,splits,round_output || mode==7);
    CUDA(cudaGetLastError());
    return 0;
  }
  int block = rows / groups;
  float alpha = 1, beta = 0;
  BLAS(cublasSetStream(c->blas, ds_stream()));
  for (int g = 0; g < groups; ++g) {
    const size_t item = mode ? 2 : 4;
    BLAS(cublasGemmEx(c->blas, CUBLAS_OP_T, CUBLAS_OP_N, block, batch, cols,
                      &alpha, (char *)w + size_t(g) * block * cols * item, kind,
                      cols, (char *)a + size_t(g) * cols * item, kind,
                      groups * cols, &beta, y + g * block, CUDA_R_32F, rows,
                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  }
  if (round_output) {
    round_bf16<<<(ny + 255) / 256, 256, 0, ds_stream()>>>(y, ny);
    CUDA(cudaGetLastError());
  }
  return 0;
}

// Head-parallel prefill: groups [first, first+count) of a wide MXFP8 grouped
// projection. Only the prefill cuBLASLt path has per-group plans; other modes
// report -2 so the caller keeps the full projection.
extern "C" int ds_project_groups(Context *c, const void *w, const float *x, float *y,
                                 int rows, int cols, int batch, int groups, int first, int count,
                                 int mode, int round_output, int prefill) {
  CUDA(cudaSetDevice(c->device));
  const bool x_bf16 = c->x_bf16;
  c->x_bf16 = false;
  mode = projection_mode(c, mode, batch, prefill);
  if (!(c->wide_mx && mode==4 && prefill && batch>128)) return -2;
  return c->lt.multiply_groups(w,x,y,rows,cols,batch,groups,first,count,round_output,false,x_bf16);
}

// Host entry point used by the small standalone numeric test.
extern "C" int ds_gemm(Context *c, const void *w, const float *x, float *y,
                       int rows, int cols, int batch, int groups, int mode) {
  CUDA(cudaSetDevice(c->device));
  size_t nx = size_t(cols) * groups * batch, ny = size_t(rows) * batch;
  if (c->input.resize(nx * 4) || c->output.resize(ny * 4))
    return -1;
  CUDA(cudaMemcpy(c->input.ptr, x, nx * 4, cudaMemcpyHostToDevice));
  if (ds_project(c, w, (const float *)c->input.ptr, (float *)c->output.ptr,
                 rows, cols, batch, groups, mode, 0, mode != 5 && mode != 6, 1, rows))
    return -1;
  CUDA(cudaMemcpy(y, c->output.ptr, ny * 4, cudaMemcpyDeviceToHost));
  return 0;
}

extern "C" void ds_dense_y_bf16_once(Context *c) { if (c) c->y_bf16 = true; }
extern "C" void ds_dense_x_bf16_once(Context *c) { if (c) c->x_bf16 = true; }

// Print the release trace on demand (tests, future signal handlers).
extern "C" void ds_release_trace_dump_now(const char *why) { ds_trace::dump(why ? why : "requested", __FILE__, __LINE__); }
// Rust-side allocations and releases, recorded under the caller's tag.
extern "C" int ds_trace_cuda_malloc(void **ptr, size_t bytes, const char *tag) {
    return int(ds_trace_cudaMalloc(ptr, bytes, tag, 0));
}
extern "C" int ds_trace_cuda_free(void *ptr, const char *tag) { return int(ds_trace_cudaFree(ptr, tag, 0)); }
extern "C" int ds_trace_cuda_host_alloc(void **ptr, size_t bytes, unsigned flags, const char *tag) {
    return int(ds_trace_cudaHostAlloc(ptr, bytes, flags, tag, 0));
}
extern "C" int ds_trace_cuda_free_host(void *ptr, const char *tag) { return int(ds_trace_cudaFreeHost(ptr, tag, 0)); }
