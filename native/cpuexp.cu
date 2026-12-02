// CPU execution of decode routes whose expert has no VRAM slot
// (`DS4_CPU_EXPERTS=1`). The CPU side is the recipe's expert runtime
// (`cpuexp/build/libcpuexp_rt.so`, MIT, built for this host's CPU), loaded with
// dlopen. It computes EXL3 MUL1 experts from the pinned cold-plan copies with
// AVX-512, next to the weights, so only activations and results cross PCIe.
//
// Protocol (the recipe's mailbox, cpuexp_mbox.h): the host writes the job
// header, compact rows and weights; a publish kernel converts the MoE input to
// fp16 into the mailbox and raises ready[slot] with a system-scope release; the
// pool computes and raises done[slot]. The owner stream waits on done with a
// stream memop and a combine kernel writes the per-token result into the
// first cold route row of each token (zeroing the token's other cold rows).
#include <cuda.h>
#include "stream.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int H = 5120, I = 2304;
constexpr int MAX_SLOTS = 128, MAX_JOBS = 512, MAX_ROWS = 768, MAX_T = 128, DONE_STRIDE = 16;
constexpr unsigned long long RING = 4096;

struct CeJobEnt {
    int32_t e, row0, m, pad;
};
struct CeHdr {
    uint32_t slot, n_jobs, R, T;
    float limit;
    uint32_t res_sel, status, t_pub_lo, t_pub_hi, seq;
    uint32_t pad[6];
    CeJobEnt jobs[MAX_JOBS];
};
struct CeCfg {
    int32_t H, I, max_T, max_rows, prec, rank, ks_gu, ks_d, log_s, pfd, mwaitx, mwait_hint;
    int64_t spin_ns, lead_short_ns, lead_long_ns, wd_claim_ns, wd_run_ns, wd_poll_ns;
    int32_t sched, prof_every, pf_lines, hilo_max_m, g1, g3, kch_kb, barrier;
    int64_t reserved[4];
};
struct CeExpertDesc {
    const void *g_tr, *u_tr, *d_tr, *g_suh, *g_svh, *u_suh, *u_svh, *d_suh, *d_svh;
};

using CreateFn = void *(*)(void *, size_t, const CeCfg *, const int *, int);
using RegisterFn = int (*)(void *, int, int, const CeExpertDesc *, int);
using SizeFn = int (*)();
using OffsetFn = size_t (*)(int, int, int);
using StatsFn = void (*)(void *, uint64_t *, int);
using DegradedFn = int (*)(void *);
typedef CUresult (*ValueFn)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);

struct State {
    void *lib = nullptr, *rt = nullptr;
    uint8_t *mbox = nullptr;
    size_t off[9] = {};
    int max_T = 0;
    RegisterFn reg = nullptr;
    StatsFn stats = nullptr;
    DegradedFn degraded = nullptr;
    ValueFn wait = nullptr, write = nullptr;
    uint32_t seq[MAX_SLOTS] = {};
} g;

enum { O_READY, O_DONE, O_HDR, O_TOK, O_W, O_X, O_RES0, O_RES1, O_TOTAL };

__device__ __forceinline__ void st_release_sys(uint32_t *p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// x (f32, T x H, device) -> mailbox fp16; the last CTA raises ready[slot].
__global__ void publish(const float *x, __half *dst, int n, uint32_t *ready, unsigned *arrive) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        dst[i] = __float2half(x[i]);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        if (atomicAdd(arrive, 1u) == gridDim.x - 1) {
            *arrive = 0;
            __threadfence_system();
            st_release_sys(ready, 1u);
        }
    }
}

// Cold route rows: bit 31 = the token's first cold row (gets the CPU sum),
// bits 0..30 = destination row (token * K + rank) of `weighted`.
struct CombineRows {
    int n;
    int rows[MAX_ROWS];
};
__global__ void combine(const __grid_constant__ CombineRows list, const uint8_t *mbox, size_t res0,
                        size_t res1, size_t hdr_off, int top_k, float *weighted) {
    const int r = blockIdx.y;
    if (r >= list.n) return;
    const int code = list.rows[r];
    const int row = code & 0x7fffffff;
    float *out = weighted + size_t(row) * H;
    const int i = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= H) return;
    if (code >= 0) {
        *reinterpret_cast<float4 *>(out + i) = make_float4(0.f, 0.f, 0.f, 0.f);
        return;
    }
    const CeHdr *hdr = reinterpret_cast<const CeHdr *>(mbox + hdr_off);
    const uint32_t sel = *reinterpret_cast<const volatile uint32_t *>(&hdr->res_sel);
    const float *res = reinterpret_cast<const float *>(mbox + (sel ? res1 : res0)) + size_t(row / top_k) * H;
    *reinterpret_cast<float4 *>(out + i) = __ldcv(reinterpret_cast<const float4 *>(res + i));
}

// One CPU mailbox is shared by both publish paths. A token remains pending
// until the done-flag acknowledgment has actually been queued.
struct PublishedJob { int slot = -1, device = -1; cudaStream_t reader = nullptr; };
PublishedJob pending_job;

[[noreturn]] void mailbox_fatal(const char *operation, int status) {
    std::fprintf(stderr, "CPU expert mailbox could not %s (status=%d); terminating worker\n", operation, status);
    std::_Exit(EXIT_FAILURE);
}

void acknowledge_job(int slot) {
    const CUdeviceptr done = CUdeviceptr(g.mbox + g.off[O_DONE] + size_t(slot) * DONE_STRIDE * 4);
    auto stream = (CUstream)ds_stream();
    auto rc = g.wait(stream, done, 1u, CU_STREAM_WAIT_VALUE_EQ);
    if (rc != CUDA_SUCCESS) mailbox_fatal("wait for published job", int(rc));
    rc = g.write(stream, done, 0u, CU_STREAM_WRITE_VALUE_DEFAULT);
    if (rc != CUDA_SUCCESS) mailbox_fatal("acknowledge published job", int(rc));
    pending_job = {};
}
unsigned *g_arrive[8] = {};

}  // namespace

// The sole inference worker calls this between execution phases. A completed
// CPU job has a wait and acknowledgment queued on the device stream. The
// subsequent device drain also waits for the CPU to post its done flag.
extern "C" bool ds_cpuexp_unjoined_job() { return pending_job.slot >= 0; }

extern "C" int ds_cpuexp_init(const char *path, const int *cpus, int ncpus, int max_T, int prec) {
    if (g.rt) return 0;
    g.lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!g.lib) {
        fprintf(stderr, "cpuexp: dlopen %s: %s\n", path, dlerror());
        return -1;
    }
    auto sym = [](const char *n) { return dlsym(g.lib, n); };
    auto cfg_size = (SizeFn)sym("cert_cfg_size");
    auto desc_size = (SizeFn)sym("cert_desc_size");
    auto hdr_size = (SizeFn)sym("cert_hdr_size");
    auto version = (SizeFn)sym("cert_version");
    auto offset = (OffsetFn)sym("cert_mbox_offset");
    auto create = (CreateFn)sym("cert_create");
    g.reg = (RegisterFn)sym("cert_register_slot");
    g.stats = (StatsFn)sym("cert_stats");
    g.degraded = (DegradedFn)sym("cert_degraded");
    if (!cfg_size || !desc_size || !hdr_size || !version || !offset || !create || !g.reg || !g.stats || !g.degraded) {
        fprintf(stderr, "cpuexp: missing symbols in %s\n", path);
        return -2;
    }
    if (version() != 2 || cfg_size() != int(sizeof(CeCfg)) || desc_size() != int(sizeof(CeExpertDesc)) ||
        hdr_size() != int(sizeof(CeHdr))) {
        fprintf(stderr, "cpuexp: ABI mismatch (version %d cfg %d desc %d hdr %d)\n", version(), cfg_size(),
                desc_size(), hdr_size());
        return -3;
    }
    if (max_T < 1 || max_T > MAX_T) return -4;
    g.max_T = max_T;
    for (int i = 0; i < 9; ++i) g.off[i] = offset(H, max_T, i);
    void *mbox = nullptr;
    if (cudaHostAlloc(&mbox, g.off[O_TOTAL], cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) return -5;
    memset(mbox, 0, g.off[O_TOTAL]);
    g.mbox = static_cast<uint8_t *>(mbox);
    cudaDriverEntryPointQueryResult q;
    void *fw = nullptr, *fr = nullptr;
    if (cudaGetDriverEntryPointByVersion("cuStreamWaitValue32", &fw, 12000, cudaEnableDefault, &q) != cudaSuccess ||
        !fw ||
        cudaGetDriverEntryPointByVersion("cuStreamWriteValue32", &fr, 12000, cudaEnableDefault, &q) != cudaSuccess ||
        !fr)
        return -6;
    g.wait = (ValueFn)fw;
    g.write = (ValueFn)fr;
    CeCfg c{};
    c.H = H; c.I = I; c.max_T = max_T; c.max_rows = MAX_ROWS; c.prec = prec; c.rank = 0;
    c.pfd = 8; c.mwaitx = 1; c.mwait_hint = 0xF0;
    c.spin_ns = 50'000'000; c.lead_short_ns = 1'000; c.lead_long_ns = 50'000;
    c.wd_claim_ns = 50'000'000; c.wd_run_ns = 250'000'000; c.wd_poll_ns = 1'000'000;
    c.sched = 1; c.prof_every = 0; c.pf_lines = 2048; c.hilo_max_m = 2; c.g1 = 1; c.g3 = 0; c.kch_kb = 24; c.barrier = 2;
    g.rt = create(mbox, g.off[O_TOTAL], &c, cpus, ncpus);
    return g.rt ? 0 : -7;
}

// table: n_exp entries of 9 pointers (NULL trellis = not host-resident).
extern "C" int ds_cpuexp_register(int slot, int n_exp, const void *const *table) {
    if (!g.rt) return -1;
    return g.reg(g.rt, slot, n_exp, reinterpret_cast<const CeExpertDesc *>(table), 0);
}

// Allocate without touching the mailbox or launching the publisher. Hits
// return before any CUDA call; the allocation-only miss can safely retry.
extern "C" int ds_cpuexp_prepare_host(int device) {
    if (device < 0 || device >= 8) return int(cudaErrorInvalidDevice);
    if (g_arrive[device]) return 0;
    int old;
    auto rc = cudaGetDevice(&old);
    if (rc != cudaSuccess) return int(rc);
    rc = cudaSetDevice(device);
    unsigned *next = nullptr;
    if (rc == cudaSuccess) rc = cudaMalloc(&next, sizeof(unsigned));
    if (rc == cudaSuccess) rc = cudaMemset(next, 0, sizeof(unsigned));
    if (rc != cudaSuccess && next) cudaFree(next);
    if (rc == cudaSuccess) g_arrive[device] = next;
    auto restore = cudaSetDevice(old);
    return int(rc == cudaSuccess ? restore : rc);
}

// Host part of a job: header, compact rows (expert-major) and weights. jobs:
// n_jobs x (expert, first row, rows). Must be called only after the previous
// job's done flag was consumed on the GPU (stream order guarantees it here).
extern "C" int ds_cpuexp_submit(int slot, int T, const int *jobs, int n_jobs, const int *tok, const float *w,
                                int R, const float *x, int device) {
    if (!g.rt || slot < 0 || slot >= MAX_SLOTS || T < 1 || T > g.max_T || n_jobs < 1 || n_jobs > MAX_JOBS || R < 1 ||
        R > MAX_ROWS || device < 0 || device >= 8)
        return int(cudaErrorInvalidValue);
    if (pending_job.slot >= 0) return int(cudaErrorInvalidValue);
    if (!g_arrive[device]) return int(cudaErrorInvalidValue);
    CeHdr *hdr = reinterpret_cast<CeHdr *>(g.mbox + g.off[O_HDR]);
    for (int j = 0; j < n_jobs; ++j) hdr->jobs[j] = CeJobEnt{jobs[3 * j], jobs[3 * j + 1], jobs[3 * j + 2], 0};
    memcpy(g.mbox + g.off[O_TOK], tok, sizeof(int) * R);
    memcpy(g.mbox + g.off[O_W], w, sizeof(float) * R);
    hdr->slot = uint32_t(slot);
    hdr->n_jobs = uint32_t(n_jobs);
    hdr->R = uint32_t(R);
    hdr->T = uint32_t(T);
    hdr->limit = 10.f;
    hdr->seq = ++g.seq[slot];
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    const int n = T * H;
    const int blocks = (n + 4095) / 4096 < 16 ? (n + 4095) / 4096 : 16;
    publish<<<blocks, 256, 0, ds_stream()>>>(x, reinterpret_cast<__half *>(g.mbox + g.off[O_X]), n,
                             reinterpret_cast<uint32_t *>(g.mbox + g.off[O_READY]) + slot, g_arrive[device]);
    auto launch = cudaGetLastError();
    if (launch != cudaSuccess) mailbox_fatal("establish host publication", int(launch));
    pending_job = {slot, device, ds_stream()};
    return 0;
}

// Wait for the pool on the current device's legacy stream, reset the flag,
// then write the results into `weighted` (rows as in CombineRows).
extern "C" int ds_cpuexp_combine(int slot, const int *rows, int n, int top_k, float *weighted) {
    if (!g.rt || n < 1 || n > MAX_ROWS) return int(cudaErrorInvalidValue);
    if (pending_job.slot != slot) return int(cudaErrorInvalidValue);
    acknowledge_job(slot);
    CombineRows list;
    list.n = n;
    memcpy(list.rows, rows, sizeof(int) * n);
    combine<<<dim3(H / 4 / 256, n), 256, 0, ds_stream()>>>(list, g.mbox, g.off[O_RES0], g.off[O_RES1], g.off[O_HDR], top_k,
                                           weighted);
    return int(cudaGetLastError());
}

// stats: jobs, rescues, rows, experts, busy_ns, max_ns, errors, degraded (first 8 of the runtime's).
extern "C" int ds_cpuexp_stats(uint64_t *out, int n) {
    if (!g.rt) return -1;
    uint64_t all[32] = {};
    g.stats(g.rt, all, 27);
    for (int i = 0; i < n && i < 27; ++i) out[i] = all[i];
    return 0;
}

// Promotion of a CPU-served cold expert into a VRAM slot off the critical
// path: the copy runs on a side stream after everything already queued on the
// device's legacy stream (the slot may be a just-evicted one that queued
// kernels still read), and `*done` completes when the slot holds the expert.
static int promote_copy(void *dst, const void *src, size_t bytes, void **stream, void **done,
                        cudaEvent_t before) {
    if (!*stream) {
        cudaStream_t s = nullptr;
        auto rc = ds_create_stream(&s, cudaStreamNonBlocking);
        if (rc != cudaSuccess) return int(rc);
        *stream = s;
    }
    auto s = static_cast<cudaStream_t>(*stream);
    cudaEvent_t start = nullptr, after = nullptr;
    auto rc = cudaEventCreateWithFlags(&after, cudaEventDisableTiming);
    if (rc == cudaSuccess && !before) {
        rc = cudaEventCreateWithFlags(&start, cudaEventDisableTiming);
        if (rc == cudaSuccess) rc = cudaEventRecord(start, ds_stream());
        before = start;
    }
    if (rc == cudaSuccess) rc = cudaStreamWaitEvent(s, before, 0);
    if (rc == cudaSuccess) rc = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s);
    if (rc == cudaSuccess) rc = cudaEventRecord(after, s);
    if (start) cudaEventDestroy(start);
    if (rc != cudaSuccess) {
        cudaStreamSynchronize(s);
        if (after) cudaEventDestroy(after);
        return int(rc);
    }
    *done = after;
    return 0;
}
extern "C" int ds_promote_copy(void *dst, const void *src, size_t bytes, void **stream, void **done) {
    return promote_copy(dst, src, bytes, stream, done, nullptr);
}
extern "C" int ds_promote_copy_after(void *dst, const void *src, size_t bytes, void **stream,
                                     void **done, void *before) {
    return promote_copy(dst, src, bytes, stream, done, static_cast<cudaEvent_t>(before));
}

// 1 = finished (caller retains the event), 0 = still running, < 0 = error.
extern "C" int ds_promote_done(void *done) {
    const cudaError_t e = cudaEventQuery(static_cast<cudaEvent_t>(done));
    if (e == cudaErrorNotReady) {
        cudaGetLastError();
        return 0;
    }
    if (e != cudaSuccess) return -int(e);
    return 1;
}

// ---------------------------------------------------------------------------
// Sync-free decode (`DS4_SYNC_FREE=1`): the GPU decides which routes go to the
// CPU (no slot on the device that owns the expert), writes the job into the
// mailbox and keeps the combine list on the device. The host never reads the
// routes.
namespace {
__device__ __forceinline__ bool owner_of(int e, int div) { return div > 0 ? (e % div == 0) : (e % (-div) != 0); }

template <int E, int K>
__global__ void dev_jobs(const float *packed, int batch, const unsigned long long *table_p,
                         const unsigned long long *table_q, int parity, int div, uint8_t *mbox, size_t hdr_off,
                         size_t tok_off, size_t w_off, int slot, int *scratch, unsigned long long *ring,
                         unsigned long long *ring_ctr, int dev_p, int dev_q) {
    __shared__ int cnt[E], roff[E], joff[E];
    __shared__ int ncodes;
    const int e = threadIdx.x;
    const bool on_p = parity < 0 || (owner_of(e, div) == (parity == 0));
    const unsigned long long *tab = on_p ? table_p : table_q;
    int c = 0;
    for (int i = 0; i < batch * K; ++i)
        if (__float_as_int(packed[size_t(i) * 2]) == e) ++c;
    const bool cold = c > 0 && tab && tab[e] == 0ull;
    cnt[e] = cold ? c : 0;
    if (e == 0) ncodes = 0;
    __syncthreads();
    CeHdr *hdr = reinterpret_cast<CeHdr *>(mbox + hdr_off);
    if (e == 0) {
        int r = 0, j = 0;
        for (int i = 0; i < E; ++i) {
            roff[i] = r; joff[i] = j;
            r += cnt[i];
            j += cnt[i] > 0;
        }
        hdr->slot = uint32_t(slot);
        hdr->n_jobs = uint32_t(j);
        hdr->R = uint32_t(r);
        hdr->T = uint32_t(batch);
        hdr->limit = 10.f;
        scratch[0] = r;
    }
    __syncthreads();
    if (cnt[e] > 0) {
        // Miss log for the host's asynchronous promotion (sequence-tagged so
        // a lagging reader can tell overwritten entries).
        if (ring) {
            const unsigned long long seq = atomicAdd(ring_ctr, 1ull) + 1ull;
            const unsigned long long v = (seq << 32) | (unsigned long long)((slot << 16) | ((on_p ? dev_p : dev_q) << 10) | e);
            *reinterpret_cast<volatile unsigned long long *>(&ring[(seq - 1) % RING]) = v;
        }
        hdr->jobs[joff[e]] = CeJobEnt{e, roff[e], cnt[e], 0};
        int32_t *tok = reinterpret_cast<int32_t *>(mbox + tok_off);
        float *w = reinterpret_cast<float *>(mbox + w_off);
        int r = roff[e];
        for (int i = 0; i < batch * K; ++i)
            if (__float_as_int(packed[size_t(i) * 2]) == e) {
                tok[r] = i / K;
                w[r] = __half2float(__float2half(packed[size_t(i) * 2 + 1]));
                ++r;
            }
    }
    // Combine list: one code per cold route, bit 31 on the token's first.
    for (int t = e; t < batch; t += E) {
        bool first = true;
        for (int k = 0; k < K; ++k) {
            const int x = __float_as_int(packed[(size_t(t) * K + k) * 2]);
            if (x < 0 || x >= E || cnt[x] == 0) continue;
            int rank = 0;
            for (int k2 = 0; k2 < K; ++k2)
                if (__float_as_int(packed[(size_t(t) * K + k2) * 2]) < x) ++rank;
            const int i = atomicAdd(&ncodes, 1);
            scratch[1 + i] = (t * K + rank) | (first ? int(0x80000000u) : 0);
            first = false;
        }
    }
    __threadfence_system();
}

// x -> fp16 mailbox; the last CTA raises ready (cold routes) or done (none).
__global__ void dev_publish_x(const float *x, __half *dst, int n, uint32_t *ready, uint32_t *done,
                              const int *scratch, unsigned *arrive) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        dst[i] = __float2half(x[i]);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(arrive, 1u) == gridDim.x - 1) {
        *arrive = 0;
        __threadfence_system();
        st_release_sys(scratch[0] > 0 ? ready : done, 1u);
    }
}

__global__ void combine_dev(const int *scratch, const uint8_t *mbox, size_t res0, size_t res1, size_t hdr_off,
                            int top_k, float *weighted) {
    const int r = blockIdx.y;
    if (r >= scratch[0]) return;
    const int code = scratch[1 + r];
    const int row = code & 0x7fffffff;
    float *out = weighted + size_t(row) * H;
    const int i = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= H) return;
    if (code >= 0) {
        *reinterpret_cast<float4 *>(out + i) = make_float4(0.f, 0.f, 0.f, 0.f);
        return;
    }
    const CeHdr *hdr = reinterpret_cast<const CeHdr *>(mbox + hdr_off);
    const uint32_t sel = *reinterpret_cast<const volatile uint32_t *>(&hdr->res_sel);
    const float *res = reinterpret_cast<const float *>(mbox + (sel ? res1 : res0)) + size_t(row / top_k) * H;
    *reinterpret_cast<float4 *>(out + i) = __ldcv(reinterpret_cast<const float4 *>(res + i));
}

struct DevicePublisher {
    unsigned *arrive = nullptr;
    int *scratch = nullptr;
    unsigned long long *ring = nullptr, *counter = nullptr;
    cudaStream_t side = nullptr;
    cudaEvent_t fork = nullptr, read = nullptr, join = nullptr;
    cudaEvent_t peer_ready = nullptr;
    bool join_recorded = false;
};
DevicePublisher publishers[8];
unsigned long long g_ring_read[8] = {};
}  // namespace

// All resources are private until construction succeeds. No mailbox, miss
// counter or route table is touched by a failed allocation attempt.
extern "C" int ds_cpuexp_prepare_dev(int device, int peer, size_t *bytes) {
    if (device < 0 || device >= 8 || !bytes) return int(cudaErrorInvalidValue);
    auto &pub = publishers[device];
    *bytes = sizeof(unsigned) + (1 + MAX_ROWS) * sizeof(int) + sizeof(unsigned long long);
    if (pub.side && (peer < 0 || pub.peer_ready)) return 0;
    int old;
    auto rc = cudaGetDevice(&old);
    if (rc != cudaSuccess) return int(rc);
    DevicePublisher next;
    if (peer >= 0 && !pub.peer_ready) {
        rc = cudaSetDevice(peer);
        if (rc == cudaSuccess) rc = cudaEventCreateWithFlags(&next.peer_ready, cudaEventDisableTiming);
    }
    if (rc == cudaSuccess) rc = cudaSetDevice(device);
    if (rc == cudaSuccess && !pub.side) {
        rc = cudaMalloc(&next.arrive, sizeof(unsigned));
        if (rc == cudaSuccess) rc = cudaMemset(next.arrive, 0, sizeof(unsigned));
        if (rc == cudaSuccess) rc = cudaMalloc(&next.scratch, sizeof(int) * (1 + MAX_ROWS));
        if (rc == cudaSuccess) rc = cudaHostAlloc(reinterpret_cast<void **>(&next.ring),
            RING * sizeof(unsigned long long), cudaHostAllocMapped | cudaHostAllocPortable);
        if (rc == cudaSuccess) memset(next.ring, 0, RING * sizeof(unsigned long long));
        if (rc == cudaSuccess) rc = cudaMalloc(&next.counter, sizeof(unsigned long long));
        if (rc == cudaSuccess) rc = cudaMemset(next.counter, 0, sizeof(unsigned long long));
        if (rc == cudaSuccess) rc = ds_create_stream(&next.side, cudaStreamNonBlocking);
        if (rc == cudaSuccess) rc = cudaEventCreateWithFlags(&next.fork, cudaEventDisableTiming);
        if (rc == cudaSuccess) rc = cudaEventCreateWithFlags(&next.read, cudaEventDisableTiming);
        if (rc == cudaSuccess) rc = cudaEventCreateWithFlags(&next.join, cudaEventDisableTiming);
    }
    if (rc == cudaSuccess) rc = cudaSetDevice(old);
    if (rc != cudaSuccess) {
        cudaSetDevice(device);
        if (next.join) cudaEventDestroy(next.join);
        if (next.read) cudaEventDestroy(next.read);
        if (next.fork) cudaEventDestroy(next.fork);
        if (next.side) ds_destroy_stream(next.side);
        if (next.counter) cudaFree(next.counter);
        if (next.ring) cudaFreeHost(next.ring);
        if (next.scratch) cudaFree(next.scratch);
        if (next.arrive) cudaFree(next.arrive);
        if (next.peer_ready) { cudaSetDevice(peer); cudaEventDestroy(next.peer_ready); }
        cudaSetDevice(old);
        return int(rc);
    }
    if (pub.side) pub.peer_ready = next.peer_ready;
    else pub = next;
    return 0;
}

// Publish this layer's cold routes from the device routes (`packed`: batch x
// K (expert bits, weight)). table_q: the peer's slot table for this layer
// (P2P-readable) or null; parity: the primary's parity code, -1 = all experts
// on the primary.
extern "C" int ds_cpuexp_publish_dev(int slot, const float *packed, int batch, int experts, int top_k,
                                     const void *table_p, const void *table_q, int parity, int div,
                                     const float *x, int device, int peer_device) {
    if (!g.rt || slot < 0 || slot >= MAX_SLOTS || batch < 1 || batch > g.max_T || experts != 384 || top_k != 6 ||
        device < 0 || device >= 8 || div == 0)
        return int(cudaErrorInvalidValue);
    if (pending_job.slot >= 0) return int(cudaErrorInvalidValue);
    auto &pub = publishers[device];
    if (!pub.side || (table_q && !pub.peer_ready)) return int(cudaErrorInvalidValue);
    auto side = pub.side;
    auto rc = cudaEventRecord(pub.fork, ds_stream());
    if (rc == cudaSuccess) rc = cudaStreamWaitEvent(side, pub.fork, 0);
    if (rc == cudaSuccess && table_q) {
        rc = cudaSetDevice(peer_device);
        if (rc == cudaSuccess) rc = cudaEventRecord(pub.peer_ready, ds_stream());
        auto restore = cudaSetDevice(device);
        if (rc == cudaSuccess) rc = restore;
        if (rc == cudaSuccess) rc = cudaStreamWaitEvent(side, pub.peer_ready, 0);
    }
    if (rc != cudaSuccess) return int(rc);
    dev_jobs<384, 6><<<1, 384, 0, side>>>(packed, batch, static_cast<const unsigned long long *>(table_p),
                                 static_cast<const unsigned long long *>(table_q), parity, div, g.mbox,
                                 g.off[O_HDR], g.off[O_TOK], g.off[O_W], slot, pub.scratch, pub.ring,
                                 pub.counter, device, peer_device);
    rc = cudaGetLastError();
    if (rc == cudaSuccess) rc = cudaEventRecord(pub.read, side);
    // Future table mutations on either GPU follow dev_jobs. Only its short
    // table read is joined here; activation DMA and the CPU job overlap FFN.
    if (rc == cudaSuccess) rc = cudaStreamWaitEvent(ds_stream(), pub.read, 0);
    if (rc == cudaSuccess && table_q) {
        rc = cudaSetDevice(peer_device);
        if (rc == cudaSuccess) rc = cudaStreamWaitEvent(ds_stream(), pub.read, 0);
        auto restore = cudaSetDevice(device);
        if (rc == cudaSuccess) rc = restore;
    }
    if (rc != cudaSuccess) {
        auto drained = cudaStreamSynchronize(side);
        if (drained != cudaSuccess) mailbox_fatal("retire route-table reader", int(drained));
        return int(rc);
    }
    const int n = batch * H;
    const int blocks = (n + 4095) / 4096 < 16 ? (n + 4095) / 4096 : 16;
    dev_publish_x<<<blocks, 256, 0, side>>>(x, reinterpret_cast<__half *>(g.mbox + g.off[O_X]), n,
                                   reinterpret_cast<uint32_t *>(g.mbox + g.off[O_READY]) + slot,
                                   reinterpret_cast<uint32_t *>(g.mbox + g.off[O_DONE]) + size_t(slot) * DONE_STRIDE,
                                   pub.scratch, pub.arrive);
    rc = cudaGetLastError();
    if (rc != cudaSuccess) mailbox_fatal("establish device publication", int(rc));
    rc = cudaEventRecord(pub.join, side);
    pub.join_recorded = rc == cudaSuccess;
    if (!pub.join_recorded) {
        // The mailbox job and its activation reader are already submitted.
        // A host drain substitutes for the event, so combine still consumes
        // this job. An undrainable reader precludes returning x to the pool.
        if (cudaPeekAtLastError() == rc) cudaGetLastError();
        auto drained = cudaStreamSynchronize(side);
        if (drained != cudaSuccess) {
            std::fprintf(stderr, "CPU expert publisher on device %d could not retire its activation reader "
                         "(join=%d, synchronize=%d); terminating worker\n", device, int(rc), int(drained));
            std::_Exit(EXIT_FAILURE);
        }
    }
    pending_job = {slot, device, side};
    return 0;
}

// Wait for the pool (or the publish's own release), reset the flag, write the
// results into `weighted` (max_rows = batch * top_k upper bound).
extern "C" int ds_cpuexp_combine_dev(int slot, int max_rows, int top_k, float *weighted, int device) {
    if (!g.rt || max_rows < 1 || max_rows > MAX_ROWS || !publishers[device].scratch) return int(cudaErrorInvalidValue);
    if (pending_job.slot != slot || pending_job.device != device) return int(cudaErrorInvalidValue);
    if (publishers[device].join_recorded) {
        const auto rc = cudaStreamWaitEvent(ds_stream(), publishers[device].join, 0);
        if (rc != cudaSuccess) return int(rc);
    }
    acknowledge_job(slot);
    combine_dev<<<dim3(H / 4 / 256, max_rows), 256, 0, ds_stream()>>>(publishers[device].scratch, g.mbox, g.off[O_RES0], g.off[O_RES1],
                                                      g.off[O_HDR], top_k, weighted);
    return int(cudaGetLastError());
}

// Error unwind only. Retire the activation reader, discard this job's CPU
// output and complete its acknowledgment before the mailbox may be reused.
extern "C" void ds_cpuexp_discard(int device, int slot) {
    int old;
    auto rc = cudaGetDevice(&old);
    if (rc == cudaSuccess) rc = cudaSetDevice(device);
    if (rc != cudaSuccess) mailbox_fatal("select cancellation device", int(rc));
    if (pending_job.slot >= 0) {
        if (pending_job.slot != slot || pending_job.device != device) mailbox_fatal("identify pending job", slot);
        rc = cudaStreamSynchronize(pending_job.reader);
        if (rc != cudaSuccess) mailbox_fatal("retire activation reader", int(rc));
        acknowledge_job(slot);
    }
    // The combine may have enqueued an acknowledgment before reporting a
    // kernel error. In that case only its completion remains to be checked.
    rc = cudaStreamSynchronize(ds_stream());
    if (rc == cudaSuccess) rc = cudaSetDevice(old);
    if (rc != cudaSuccess) mailbox_fatal("complete cancellation", int(rc));
}

// Drain the miss log written by `device`'s publishes: up to `max` entries of
// (slot << 16) | (device << 10) | expert. Entries overwritten before they were
// read are skipped.
extern "C" int ds_cpuexp_misses(int device, unsigned *out, int max) {
    if (device < 0 || device >= 8 || !publishers[device].ring) return 0;
    int n = 0;
    while (n < max) {
        const unsigned long long want = g_ring_read[device] + 1;
        const unsigned long long v =
            *reinterpret_cast<volatile unsigned long long *>(&publishers[device].ring[(want - 1) % RING]);
        const unsigned long long seq = v >> 32;
        if (seq < want) break;            // not written yet
        if (seq > want) {                 // lapped: jump to the oldest live entry
            g_ring_read[device] = seq - 1 >= RING ? seq - RING : 0;
            continue;
        }
        out[n++] = unsigned(v & 0xffffffffu);
        g_ring_read[device] = want;
    }
    return n;
}

// Expert prefetch during attention (`DS4_PREFETCH`). The predicted routes are
// copied to pinned memory after the lookahead router; `ready` marks that point
// on the device's stream and also orders prefetch copies (a reused evicted
// slot is read only by work queued before it, not by the attention after it).
extern "C" int ds_lookahead_start(const float *packed, size_t n, float *host, void **ready) {
    cudaEvent_t e;
    if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) return int(cudaGetLastError());
    cudaMemcpyAsync(host, packed, n * sizeof(float), cudaMemcpyDeviceToHost, ds_stream());
    cudaEventRecord(e, ds_stream());
    *ready = e;
    return int(cudaGetLastError());
}
extern "C" int ds_event_mark(void **ev) {
    cudaEvent_t e;
    if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) return int(cudaGetLastError());
    cudaEventRecord(e, ds_stream());
    *ev = e;
    return int(cudaGetLastError());
}
extern "C" int ds_event_wait_host(void *ev) { return int(cudaEventSynchronize(static_cast<cudaEvent_t>(ev))); }
extern "C" void ds_event_free(void *ev) { if (ev) cudaEventDestroy(static_cast<cudaEvent_t>(ev)); }
// The current device's stream waits for `ev` (no host wait); caller retains the event.
extern "C" int ds_stream_wait_event(void *ev) {
    return int(cudaStreamWaitEvent(ds_stream(), static_cast<cudaEvent_t>(ev), 0));
}
extern "C" void ds_promote_stream_destroy(int device, void *stream) {
    int old;
    if (cudaGetDevice(&old) != cudaSuccess) return;
    if (cudaSetDevice(device) == cudaSuccess) {
        cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
        ds_destroy_stream(static_cast<cudaStream_t>(stream));
    }
    cudaSetDevice(old);
}
// Like ds_promote_copy, ordered after `before` instead of everything queued now.
extern "C" int ds_host_pinned(size_t bytes, void **out) { return int(cudaHostAlloc(out, bytes, cudaHostAllocPortable)); }
