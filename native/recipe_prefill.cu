#ifdef DS4_RECIPE_PREFILL
#include <cuda_runtime.h>
#include "stream.cuh"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <vector>
#include <atomic>
#include <mutex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <new>
#include "moe_types.cuh"
#include "diffbot_device.cuh"
#define CHECK(call) do { auto rc = (call); if (rc != cudaSuccess) return int(rc); } while(0)
// Host adapter for the model pack's S8B (per-row, per-128-column scale) kernel.
// The engine owns allocation, routing, expert slots and the final reduction.
namespace {
constexpr int H = 5120, intermediate = 2304;
extern "C" void ds_free(int device, void *ptr);
template<int I> constexpr size_t trellis_bytes = size_t(H) * I * 3 / 8;
// Physical projection order follows the checkpoint's contiguous w1, w2, w3.
enum Projection { Gate = 0, Down = 1, Up = 2 };
template<int I> __device__ const half *suh(const char *expert, int projection) {
    return reinterpret_cast<const half *>(expert + 3 * trellis_bytes<I>) + projection * (H + I);
}
template<int I> __device__ const half *svh(const char *expert, int projection) {
    return suh<I>(expert, projection) + (projection == Down ? I : H);
}


struct RecipeLayout {
    size_t bytes = 0;
    template<typename T> size_t take(size_t count) {
        size_t offset = bytes;
        bytes += (sizeof(T) * count + 255) / 256 * 256;
        return offset;
    }
};
struct RecipeRows {
    int64_t *tokens, *outputs;
    int *experts;
    half *weights;
    int64_t *gate_in, *up_in, *gate_out, *up_out, *down_in, *down_out;
};
__device__ __forceinline__ half to_half(float v) { return __float2half_rn(v); }
__device__ __forceinline__ half to_half(half v) { return v; }
// `T` = float (the owner's activation) or half (an activation the owner
// already rounded to half before staging it to the peer: same bits, half the
// bytes across PCIe).
template<int I, typename T> __global__ void recipe_rows(const RoutedRow *routes, const T *x,
                            half *input, RecipeRows meta) {
    int r = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    RoutedRow route = routes[r];
    if (col < H) {
        input[size_t(r) * H + col] = to_half(x[size_t(route.token) * H + col]);
    }
    if (!col) {
        meta.tokens[r] = r;
        meta.outputs[r] = route.output;
        meta.experts[r] = r;
        meta.weights[r] = __float2half_rn(route.weight);
        meta.gate_in[r] = reinterpret_cast<int64_t>(suh<I>(route.expert, Gate));
        meta.up_in[r] = reinterpret_cast<int64_t>(suh<I>(route.expert, Up));
        meta.gate_out[r] = reinterpret_cast<int64_t>(svh<I>(route.expert, Gate));
        meta.up_out[r] = reinterpret_cast<int64_t>(svh<I>(route.expert, Up));
        meta.down_in[r] = reinterpret_cast<int64_t>(suh<I>(route.expert, Down));
        meta.down_out[r] = reinterpret_cast<int64_t>(svh<I>(route.expert, Down));
    }
}
// Every route owns a unique output rank. The recipe uses atomic adds; keep
// those local even when the caller owns the final buffer on the other GPU.
__global__ void recipe_scatter(const float *compact, const int64_t *outputs, float *weighted) {
    int row = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < H) weighted[size_t(outputs[row])*H + col] = compact[size_t(row)*H + col];
}
template<int I> __global__ void recipe_jobs(const Job *jobs, int n, int *starts, int *counts, int64_t *trellis) {
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i >= n) return;
    Job j = jobs[i];
    starts[i] = j.begin;
    counts[i] = j.count;
    for (int projection = 0; projection != 3; ++projection)
        trellis[projection*n+i] = reinterpret_cast<int64_t>(j.expert + projection * trellis_bytes<I>);
}

int recipe_gemm(dof::GemmArgs args, cudaStream_t st = nullptr, int max_ctas = 0) {
    constexpr int smem = 2*dof::stage_bytes<DOF_S8B,3>() + 4*sizeof(dof::ItemSm);
    const auto kernel = dof::dof_gemm_kernel<DOF_S8B,3,2,2,1>;
    int device = 0;
    CHECK(cudaGetDevice(&device));
    static std::atomic<int> sm_count[64]{};
    static std::mutex init;
    if (device < 0 || device >= 64) return int(cudaErrorInvalidDevice);
    int sms = sm_count[device].load(std::memory_order_acquire);
    if (!sms) {
        std::lock_guard<std::mutex> lock(init);
        sms = sm_count[device].load(std::memory_order_relaxed);
        if (!sms) {
            CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
            CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
            sm_count[device].store(sms, std::memory_order_release);
        }
    }
    CHECK(cudaMemsetAsync(args.ctr, 0, sizeof(int), st));
    args.wscale = DOF_WS_MUL1;
    args.never = 0x3fffffff;
    int ctas = std::min(sms, args.G*args.J*(args.N/128));
    if (max_ctas > 0) ctas = std::min(ctas, max_ctas);
    kernel<<<ctas,256,smem,st>>>(args);
    return int(cudaGetLastError());
}
} // namespace

namespace {
// A submission may fail after an earlier copy or kernel has started. Keep
// its buffers borrowed until a completion event is visible to the next user.
struct PendingRecipeWork {
    cudaStream_t stream;
    const char *operation;
    void joined() { operation = nullptr; }
    ~PendingRecipeWork() {
        if (!operation) return;
        auto rc = cudaStreamSynchronize(stream);
        if (rc != cudaSuccess) {
            std::fprintf(stderr, "Could not retire %s (%d); terminating worker\n", operation, int(rc));
            ds_release_trace_exit(__FILE__, __LINE__);
        }
    }
};

// Group descriptors reach the device through two pinned buffers per device,
// so the host keeps queueing groups instead of draining the stream with a
// pageable cudaMemcpy. A buffer is rewritten only after its last copy ended.
struct DescriptorStage {
    char *host[2] = {nullptr, nullptr};
    size_t bytes[2] = {0, 0};
    cudaEvent_t done[2] = {nullptr, nullptr};
    int next = 0;
    std::mutex mutex;
};
DescriptorStage descriptor_stages[16];

int upload_descriptors(Job *dst_jobs, const Job *jobs, size_t job_bytes,
                       RoutedRow *dst_routes, const RoutedRow *routes, size_t route_bytes,
                       cudaStream_t st = nullptr) {
    static const bool async = [] {
        const char *v = std::getenv("DS4_RECIPE_ASYNC_META");
        return !v || v[0] != '0';
    }();
    int device = 0;
    CHECK(cudaGetDevice(&device));
    if (!async || device < 0 || device >= 16) {
        // These descriptors belong to the caller. Drain even on success
        // before it can destroy them, using the stream that runs the kernels.
        PendingRecipeWork copies{st, "pageable recipe descriptor copies"};
        CHECK(cudaMemcpyAsync(dst_jobs, jobs, job_bytes, cudaMemcpyHostToDevice, st));
        CHECK(cudaMemcpyAsync(dst_routes, routes, route_bytes, cudaMemcpyHostToDevice, st));
        return 0;
    }
    DescriptorStage &stage = descriptor_stages[device];
    std::lock_guard<std::mutex> lock(stage.mutex);
    int i = stage.next;
    stage.next ^= 1;
    if (!stage.done[i]) CHECK(cudaEventCreateWithFlags(&stage.done[i], cudaEventDisableTiming));
    else CHECK(cudaEventSynchronize(stage.done[i]));
    size_t need = job_bytes + route_bytes;
    if (stage.bytes[i] < need) {
        if (stage.host[i]) CHECK(cudaFreeHost(stage.host[i]));
        stage.host[i] = nullptr;
        stage.bytes[i] = 0;
        size_t grown = std::max(need, size_t(1) << 20);
        CHECK(cudaHostAlloc(reinterpret_cast<void **>(&stage.host[i]), grown, cudaHostAllocPortable));
        stage.bytes[i] = grown;
    }
    std::memcpy(stage.host[i], jobs, job_bytes);
    std::memcpy(stage.host[i] + job_bytes, routes, route_bytes);
    PendingRecipeWork copies{st, "recipe descriptor copies"};
    CHECK(cudaMemcpyAsync(dst_jobs, stage.host[i], job_bytes, cudaMemcpyHostToDevice, st));
    CHECK(cudaMemcpyAsync(dst_routes, stage.host[i] + job_bytes, route_bytes, cudaMemcpyHostToDevice, st));
    CHECK(cudaEventRecord(stage.done[i], st));
    copies.joined();
    return 0;
}
} // namespace

template<int I> static size_t recipe_bytes(int nj, int rows) {
    size_t r = size_t(rows);
    constexpr int hs = H/128, is = I/128;
    RecipeLayout layout;
    layout.take<Job>(nj); layout.take<RoutedRow>(r); layout.take<float>(r*H);
    layout.take<half>(r*H); layout.take<uint8_t>(2*r*H); layout.take<half>(2*r*I); layout.take<half>(r*H);
    layout.take<float>(r*(2*hs+is)); layout.take<half>(r); layout.take<int>(r); layout.take<int>(1);
    layout.take<int64_t>(8*r); layout.take<int>(2*nj); layout.take<int64_t>(3*nj);
    return layout.bytes;
}

extern "C" size_t ds_recipe_scratch_bytes(int jobs, int rows, bool rank) {
    return rank ? recipe_bytes<intermediate / 2>(jobs, rows) : recipe_bytes<intermediate>(jobs, rows);
}

template<int I> static int recipe_group(void **scratch, size_t *capacity, const Job *jobs, int nj,
                 const RoutedRow *routes, int rows, const void *x, int x_half, float *weighted,
                 cudaStream_t st = nullptr, int max_ctas = 0, bool device_desc = false) {
    size_t r = size_t(rows);
    constexpr int hs = H/128, is = I/128;
    RecipeLayout layout;
    auto jobs_off = layout.take<Job>(nj), routes_off = layout.take<RoutedRow>(r);
    auto compact_off = layout.take<float>(r*H);
    auto input_off = layout.take<half>(r*H), activation_off = layout.take<uint8_t>(2*r*H);
    auto inter_off = layout.take<half>(2*r*I), down_off = layout.take<half>(r*H);
    auto scale_off = layout.take<float>(r*(2*hs+is)), weight_off = layout.take<half>(r);
    auto ids_off = layout.take<int>(r), counter_off = layout.take<int>(1);
    auto rowmeta_off = layout.take<int64_t>(8*r);
    auto jobmeta_off = layout.take<int>(2*nj), tr_off = layout.take<int64_t>(3*nj);
    if (*capacity < layout.bytes) {
        { int dev = 0; CHECK(cudaGetDevice(&dev)); ds_free(dev, *scratch); }
        *scratch = nullptr; *capacity = 0;
        CHECK(cudaMalloc(scratch, layout.bytes));
        *capacity = layout.bytes;
    }
    auto base = static_cast<char *>(*scratch);
    auto j = reinterpret_cast<Job *>(base+jobs_off);
    auto rr = reinterpret_cast<RoutedRow *>(base+routes_off);
    if (device_desc) {
        // Descriptors already live on this device (built by the prompt
        // descriptor kernels); the kernels only read them.
        j = const_cast<Job *>(jobs);
        rr = const_cast<RoutedRow *>(routes);
    } else if (int status = upload_descriptors(j, jobs, size_t(nj)*sizeof(Job), rr, routes, r*sizeof(RoutedRow), st))
        return status;
    auto input = reinterpret_cast<half *>(base+input_off);
    auto quant = reinterpret_cast<uint8_t *>(base+activation_off);
    auto inter = reinterpret_cast<half *>(base+inter_off);
    auto down = reinterpret_cast<half *>(base+down_off);
    auto sc = reinterpret_cast<float *>(base+scale_off);
    auto ptrs = reinterpret_cast<int64_t *>(base+rowmeta_off);
    RecipeRows meta{ptrs, ptrs+r, reinterpret_cast<int *>(base+ids_off),
        reinterpret_cast<half *>(base+weight_off), ptrs+2*r,ptrs+3*r,ptrs+4*r,ptrs+5*r,ptrs+6*r,ptrs+7*r};
    auto starts = reinterpret_cast<int *>(base+jobmeta_off);
    auto tr = reinterpret_cast<int64_t *>(base+tr_off);
    if (x_half)
        recipe_rows<I, half><<<dim3((H+255)/256,rows),256,0,st>>>(rr,static_cast<const half *>(x),input,meta);
    else
        recipe_rows<I, float><<<dim3((H+255)/256,rows),256,0,st>>>(rr,static_cast<const float *>(x),input,meta);
    CHECK(cudaGetLastError());
    recipe_jobs<I><<<(nj+127)/128,128,0,st>>>(j,nj,starts,starts+nj,tr);
    CHECK(cudaGetLastError());
    auto blocks = [&](int slabs) {return (rows*slabs+7)/8;};
    dof::k_gather_blk<<<blocks(hs),256,0,st>>>(input,meta.tokens,meta.experts,meta.gate_in,meta.up_in,
            quant,quant+r*H,sc,sc+r*hs,rows,H,true);
    CHECK(cudaGetLastError());
    dof::GemmArgs a{};
    a.job_row0 = starts; a.job_rows = starts+nj; a.R = rows; a.J = nj;
    a.ctr = reinterpret_cast<int *>(base+counter_off);
    a.K=H; a.N=I; a.G=2;
    a.A[0]=quant; a.A[1]=quant+r*H; a.As[0]=sc; a.As[1]=sc+r*hs;
    a.C[0]=inter; a.C[1]=inter+r*I; a.tr[0]=tr+Gate*nj; a.tr[1]=tr+Up*nj;
    int status=recipe_gemm(a, st, max_ctas); if(status) return status;
    dof::k_guad_blk<<<blocks(is),256,0,st>>>(inter,inter+r*I,quant,sc+2*r*hs,meta.experts,
        meta.gate_out,meta.up_out,meta.down_in,rows,I,10.f,MOE_ACT_SILU);
    CHECK(cudaGetLastError());
    a.K=I; a.N=H; a.G=1; a.A[0]=quant; a.As[0]=sc+2*r*hs; a.C[0]=down; a.tr[0]=tr+Down*nj;
    status=recipe_gemm(a, st, max_ctas); if(status) return status;
    auto compact = reinterpret_cast<float *>(base+compact_off);
    CHECK(cudaMemsetAsync(compact,0,r*H*sizeof(float),st));
    dof::k_d_out<<<blocks(hs),256,8*128*sizeof(float),st>>>(down,compact,meta.tokens,meta.weights,
        meta.experts,meta.down_out,rows,H);
    CHECK(cudaGetLastError());
    recipe_scatter<<<dim3((H+255)/256,rows),256,0,st>>>(compact,meta.outputs,weighted);
    return int(cudaGetLastError());
}

// Device-resident descriptors (no upload); null stream.
extern "C" int ds_recipe_group_dev(void **scratch, size_t *capacity, const Job *jobs_dev, int nj,
        const RoutedRow *rows_dev, int rows, const void *x, int x_half, float *weighted) {
    if (nj <= 0 || rows <= 0) return 0;
    return recipe_group<intermediate>(scratch, capacity, jobs_dev, nj, rows_dev, rows, x, x_half, weighted,
                                      nullptr, 0, true);
}

extern "C" int ds_recipe_group(void **scratch, size_t *capacity, const Job *jobs, int nj,
        const RoutedRow *routes, int rows, const void *x, int x_half, float *weighted) {
    return recipe_group<intermediate>(scratch, capacity, jobs, nj, routes, rows, x, x_half, weighted);
}

// Side stream for the cold (pinned host) experts of a prompt group: their S8B
// kernels read weights over PCIe, so they run next to the hot group with a
// CTA cap instead of serializing behind it. `ready` orders them after the
// null stream's prior work (inputs, buffers); the null stream then waits on
// `done`, so every later consumer and every deferred free is ordered after.
struct ColdStream {
    int device = -1;
    cudaStream_t stream{};
    cudaEvent_t ready{}, done{};
    void *scratch = nullptr;
    size_t capacity = 0;
    // Staging ring: cold experts are DMA'd from pinned host memory into VRAM
    // slots on `copy` (the copy engine streams at PCIe rate, unlike GEMM loads
    // over PCIe), then the S8B kernels run from VRAM on `stream`.
    cudaStream_t copy{};
    cudaEvent_t copied{};
    char *ring = nullptr;
    int ring_slots = 0;
    std::vector<cudaEvent_t> slot_free;   // recorded on `stream` after the slot's kernels
    std::vector<char> slot_used;
    unsigned next = 0;
};
constexpr size_t FULL_SLOT_BYTES = 3 * (trellis_bytes<intermediate> + (H + intermediate) * sizeof(half));

extern "C" int ds_cold_stream_create(int device, ColdStream **out) {
    int old;
    CHECK(cudaGetDevice(&old));
    CHECK(cudaSetDevice(device));
    auto *c = new (std::nothrow) ColdStream;
    if (!c) return int(cudaErrorMemoryAllocation);
    c->device = device;
    auto rc = ds_create_stream(&c->stream, cudaStreamNonBlocking);
    if (rc == cudaSuccess) rc = ds_create_stream(&c->copy, cudaStreamNonBlocking);
    if (rc == cudaSuccess) rc = cudaEventCreateWithFlags(&c->ready, cudaEventDisableTiming);
    if (rc == cudaSuccess) rc = cudaEventCreateWithFlags(&c->done, cudaEventDisableTiming);
    if (rc == cudaSuccess) rc = cudaEventCreateWithFlags(&c->copied, cudaEventDisableTiming);
    cudaSetDevice(old);
    if (rc != cudaSuccess) {
        cudaSetDevice(device);
        if (c->copied) cudaEventDestroy(c->copied);
        if (c->done) cudaEventDestroy(c->done);
        if (c->ready) cudaEventDestroy(c->ready);
        if (c->copy) ds_destroy_stream(c->copy);
        if (c->stream) ds_destroy_stream(c->stream);
        delete c; cudaSetDevice(old); return int(rc);
    }
    *out = c;
    return 0;
}

extern "C" void ds_cold_stream_destroy(ColdStream *c) {
    if (!c) return;
    int old;
    if (cudaGetDevice(&old) != cudaSuccess) return;
    if (cudaSetDevice(c->device) == cudaSuccess) {
        cudaStreamSynchronize(c->stream);
        if (c->copy) { cudaStreamSynchronize(c->copy); ds_destroy_stream(c->copy); }
        for (auto e : c->slot_free) if (e) cudaEventDestroy(e);
        if (c->copied) cudaEventDestroy(c->copied);
        if (c->ring) cudaFree(c->ring);
        if (c->scratch) cudaFree(c->scratch);
        if (c->done) cudaEventDestroy(c->done);
        if (c->ready) cudaEventDestroy(c->ready);
        if (c->stream) ds_destroy_stream(c->stream);
    }
    cudaSetDevice(old);
    delete c;
}

extern "C" int ds_cold_ring_init(ColdStream *c, int slots) {
    if (!c || slots <= 0) return int(cudaErrorInvalidValue);
    if (c->ring) return 0;
    CHECK(cudaMalloc(reinterpret_cast<void **>(&c->ring), size_t(slots) * FULL_SLOT_BYTES));
    c->ring_slots = slots;
    c->slot_free.assign(slots, nullptr);
    c->slot_used.assign(slots, 0);
    for (int i = 0; i < slots; ++i) {
        auto rc = cudaEventCreateWithFlags(&c->slot_free[i], cudaEventDisableTiming);
        if (rc != cudaSuccess) {
            for (int j = 0; j < i; ++j) cudaEventDestroy(c->slot_free[j]);
            c->slot_free.clear();
            cudaFree(c->ring); c->ring = nullptr; c->ring_slots = 0;
            return int(rc);
        }
    }
    return 0;
}

extern "C" int ds_cold_ring_slots(const ColdStream *c) { return c ? c->ring_slots : 0; }

// Stage n cold experts (n <= ring slots) from pinned host memory into ring
// slots on the copy stream; returns the slot pointers. The group's kernels
// (ds_recipe_group_cold) wait on `copied`; the slots are recycled once their
// kernels have finished (slot_free events). Current device must be c->device.
extern "C" int ds_cold_stage(ColdStream *c, const void *const *pinned, int n, void **slots_out) {
    if (!c || !c->ring || n <= 0 || n > c->ring_slots) return int(cudaErrorInvalidValue);
    for (int i = 0; i < n; ++i) {
        int slot = int(c->next++ % unsigned(c->ring_slots));
        if (c->slot_used[slot]) CHECK(cudaStreamWaitEvent(c->copy, c->slot_free[slot], 0));
        char *dst = c->ring + size_t(slot) * FULL_SLOT_BYTES;
        CHECK(cudaMemcpyAsync(dst, pinned[i], FULL_SLOT_BYTES, cudaMemcpyHostToDevice, c->copy));
        slots_out[i] = dst;
        c->slot_used[slot] = 1;
    }
    CHECK(cudaEventRecord(c->copied, c->copy));
    return 0;
}

extern "C" int ds_cold_scratch_prepare(ColdStream *c, size_t bytes) {
    if (c->capacity >= bytes) return 0;
    CHECK(cudaStreamSynchronize(c->stream));
    if (c->scratch) CHECK(cudaFree(c->scratch));
    c->scratch = nullptr; c->capacity = 0;
    CHECK(cudaMalloc(&c->scratch, bytes));
    c->capacity = bytes;
    return 0;
}

// Current device must be c->device. `staged` > 0: the group's experts were
// staged by ds_cold_stage, so wait for the copies and release their slots after.
extern "C" int ds_recipe_group_cold(ColdStream *c, const Job *jobs, int nj, const RoutedRow *routes, int rows,
                                    const void *x, int x_half, float *weighted, int max_ctas, int staged) {
    if (!c || !jobs || !routes || nj <= 0 || rows <= 0) return int(cudaErrorInvalidValue);
    // Growing the cold scratch frees the old one through the null-stream
    // deferred free, which does not order after this non-blocking stream:
    // drain it first (rare: first group or a larger group than before).
    if (c->capacity < recipe_bytes<intermediate>(nj, rows)) CHECK(cudaStreamSynchronize(c->stream));
    CHECK(cudaEventRecord(c->ready, ds_stream()));
    CHECK(cudaStreamWaitEvent(c->stream, c->ready, 0));
    if (staged > 0) CHECK(cudaStreamWaitEvent(c->stream, c->copied, 0));
    PendingRecipeWork group{c->stream, "cold recipe kernels"};
    int status = recipe_group<intermediate>(&c->scratch, &c->capacity, jobs, nj, routes, rows, x, x_half, weighted,
                                            c->stream, max_ctas);
    if (status) return status;
    if (staged > 0) {
        // The last `staged` ring slots handed out belong to this group.
        for (int i = 0; i < staged && i < c->ring_slots; ++i) {
            int slot = int((c->next - 1 - unsigned(i)) % unsigned(c->ring_slots));
            CHECK(cudaEventRecord(c->slot_free[slot], c->stream));
        }
    }
    CHECK(cudaEventRecord(c->done, c->stream));
    CHECK(cudaStreamWaitEvent(ds_stream(), c->done, 0));
    group.joined();
    return 0;
}

extern "C" int ds_recipe_rank_group(void **scratch, size_t *capacity, const Job *jobs, int nj,
        const RoutedRow *routes, int rows, const float *x, float *weighted) {
    if (!scratch || !capacity || !jobs || !routes || !x || !weighted ||
        rows <= 0 || rows > 65535 || nj <= 0 || nj > rows) return int(cudaErrorInvalidValue);
    int covered = 0;
    for (int j = 0; j < nj; ++j) {
        const Job &job = jobs[j];
        if (!job.expert || job.begin != covered || job.count <= 0 ||
            job.count > 128 || job.count > rows - covered) return int(cudaErrorInvalidValue);
        covered += job.count;
    }
    if (covered != rows) return int(cudaErrorInvalidValue);
    return recipe_group<intermediate / 2>(scratch, capacity, jobs, nj, routes, rows, x, 0, weighted);
}

// Each rank holds half of the expert intermediate channels in the checkpoint's
// native trellis format. Input scales on gate/up and output scales on down are replicated.
extern "C" size_t ds_recipe_rank_slot_bytes() {
    return 3 * (trellis_bytes<intermediate / 2> + (H + intermediate / 2) * sizeof(half));
}

extern "C" int ds_recipe_upload_rank(void *storage, size_t capacity, const void *const *parts, int rank) {
    if (!storage || capacity < ds_recipe_rank_slot_bytes() || !parts || rank < 0 || rank > 1)
        return int(cudaErrorInvalidValue);
    for (int j = 0; j < 9; ++j) if (!parts[j]) return int(cudaErrorInvalidValue);
    constexpr int shard = intermediate / 2;
    constexpr size_t packed = trellis_bytes<shard>;
    auto *slot = static_cast<char *>(storage);
    // Checkpoint trellises are [input/16, output/16, 48] uint16 tiles.
    constexpr size_t pitch = (intermediate / 16) * 48 * sizeof(uint16_t);
    for (auto proj : {Gate, Up}) {
        int input_part = proj == Gate ? 0 : 1;
        const auto *src = static_cast<const char *>(parts[input_part]) + rank * (pitch / 2);
        CHECK(cudaMemcpy2D(slot + proj * packed, pitch / 2, src, pitch,
                           pitch / 2, H / 16, cudaMemcpyHostToDevice));
    }
    CHECK(cudaMemcpy(slot + Down * packed, static_cast<const char *>(parts[2]) + rank * packed,
                     packed, cudaMemcpyHostToDevice));
    auto *scales = reinterpret_cast<half *>(slot + 3 * packed);
    for (auto proj : {Gate, Down, Up}) {
        int first = proj == Gate ? 3 : proj == Up ? 5 : 7;
        int in_width = proj == Down ? shard : H, out_width = proj == Down ? H : shard;
        const auto *input = static_cast<const half *>(parts[first]) + (proj == Down ? rank * shard : 0);
        const auto *output = static_cast<const half *>(parts[first+1]) + (proj == Down ? 0 : rank * shard);
        auto *dst = scales + proj * (H + shard);
        CHECK(cudaMemcpy(dst, input, in_width * sizeof(half), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(dst + in_width, output, out_width * sizeof(half), cudaMemcpyHostToDevice));
    }
    return 0;
}

// Cut one rank shard out of a resident full-format expert slot on the GPU.
// The full slot stores the three trellises as w1, w2, w3 followed by the six
// scale vectors in w1 (suh, svh), w2 (suh, svh), w3 (suh, svh) order
// (ds_moe_upload_parts). Same device: device copies on the null stream, so
// they order after the slot allocation and before any later free. Peer: the
// copies run on the source device's builder stream into a temporary shard,
// one peer push lands it in the destination slot, and the destination null
// stream waits for the recorded event. The builder stream is a blocking
// stream, so a later cudaFreeAsync of the source slot on its null stream
// cannot overtake the copies. Callers keep the source slot resident until
// this layer's work is done (the cache protects the layer's full slots).
struct ShardBuilder {
    int device = -1;
    cudaStream_t stream{};
    cudaEvent_t ready{}, done{};
    char *temp = nullptr;
};

extern "C" void ds_shard_builder_destroy(ShardBuilder *b) {
    if (!b) return;
    int old;
    if (cudaGetDevice(&old) != cudaSuccess) return;
    if (cudaSetDevice(b->device) == cudaSuccess) {
        if (b->stream) cudaStreamSynchronize(b->stream);
        if (b->temp) cudaFree(b->temp);
        if (b->ready) cudaEventDestroy(b->ready);
        if (b->done) cudaEventDestroy(b->done);
        if (b->stream) ds_destroy_stream(b->stream);
    }
    cudaSetDevice(old);
    delete b;
}

extern "C" int ds_shard_builder_create(int device, ShardBuilder **out) {
    int old;
    CHECK(cudaGetDevice(&old));
    auto select = cudaSetDevice(device);
    if (select != cudaSuccess) { cudaSetDevice(old); return int(select); }
    auto *b = new (std::nothrow) ShardBuilder;
    if (!b) { cudaSetDevice(old); return int(cudaErrorMemoryAllocation); }
    b->device = device;
    auto rc = ds_create_stream(&b->stream);
    if (rc == cudaSuccess) rc = cudaEventCreateWithFlags(&b->ready, cudaEventDisableTiming);
    if (rc == cudaSuccess) rc = cudaEventCreateWithFlags(&b->done, cudaEventDisableTiming);
    if (rc == cudaSuccess) rc = cudaMalloc(&b->temp, ds_recipe_rank_slot_bytes());
    auto restore = cudaSetDevice(old);
    if (rc == cudaSuccess) rc = restore;
    if (rc != cudaSuccess) { ds_shard_builder_destroy(b); cudaSetDevice(old); return int(rc); }
    *out = b;
    return 0;
}

static cudaError_t cut_shard(char *dst, const char *full, int rank, cudaStream_t stream) {
    constexpr int shard = intermediate / 2;
    constexpr size_t packed = trellis_bytes<shard>;
    constexpr size_t full_trellis = trellis_bytes<intermediate>;
    constexpr size_t pitch = (intermediate / 16) * 48 * sizeof(uint16_t);
    // Full slot: w1 @0, w2 @T, w3 @2T. Rank slot: Gate(w1) @0, Down(w2) @P, Up(w3) @2P.
    const char *w1 = full, *w2 = full + full_trellis, *w3 = full + 2 * full_trellis;
    auto e = cudaMemcpy2DAsync(dst + Gate * packed, pitch / 2, w1 + rank * (pitch / 2), pitch,
                               pitch / 2, H / 16, cudaMemcpyDeviceToDevice, stream);
    if (e != cudaSuccess) return e;
    e = cudaMemcpy2DAsync(dst + Up * packed, pitch / 2, w3 + rank * (pitch / 2), pitch,
                          pitch / 2, H / 16, cudaMemcpyDeviceToDevice, stream);
    if (e != cudaSuccess) return e;
    e = cudaMemcpyAsync(dst + Down * packed, w2 + rank * packed, packed, cudaMemcpyDeviceToDevice, stream);
    if (e != cudaSuccess) return e;
    // Full-slot scale order: w1 suh (H), w1 svh (I), w2 suh (I), w2 svh (H), w3 suh (H), w3 svh (I).
    const auto *fs = reinterpret_cast<const half *>(full + 3 * full_trellis);
    const half *w1_suh = fs, *w1_svh = fs + H, *w2_suh = w1_svh + intermediate,
               *w2_svh = w2_suh + intermediate, *w3_suh = w2_svh + H, *w3_svh = w3_suh + H;
    auto *scales = reinterpret_cast<half *>(dst + 3 * packed);
    struct { Projection proj; const half *in; const half *out; int in_width, out_width; } rows[] = {
        {Gate, w1_suh, w1_svh + rank * shard, H, shard},
        {Down, w2_suh + rank * shard, w2_svh, shard, H},
        {Up, w3_suh, w3_svh + rank * shard, H, shard},
    };
    for (auto &r : rows) {
        auto *d = scales + r.proj * (H + shard);
        e = cudaMemcpyAsync(d, r.in, r.in_width * sizeof(half), cudaMemcpyDeviceToDevice, stream);
        if (e != cudaSuccess) return e;
        e = cudaMemcpyAsync(d + r.in_width, r.out, r.out_width * sizeof(half), cudaMemcpyDeviceToDevice, stream);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

// The current device must be dst_device and the destination slot must be
// allocated on its null stream before this call.
extern "C" int ds_shard_from_full(ShardBuilder *src, ShardBuilder *dst_builder, const char *full, int rank,
                                  char *dst) {
    if (!full || !dst || !dst_builder || rank < 0 || rank > 1) return int(cudaErrorInvalidValue);
    const int dst_device = dst_builder->device;
    if (!src || src->device == dst_device) return int(cut_shard(dst, full, rank, nullptr));
    // The destination slot (and any previous consumer of a reused slot) is
    // ordered on dst's null stream; the builder stream waits for that point.
    // An event records only on its own device's stream, so the destination's
    // builder owns `ready` and the source's owns `done`.
    CHECK(cudaEventRecord(dst_builder->ready, ds_stream()));
    CHECK(cudaSetDevice(src->device));
    auto e = cudaStreamWaitEvent(src->stream, dst_builder->ready, 0);
    if (e == cudaSuccess) e = cut_shard(src->temp, full, rank, src->stream);
    if (e == cudaSuccess)
        e = cudaMemcpyPeerAsync(dst, dst_device, src->temp, src->device, ds_recipe_rank_slot_bytes(), src->stream);
    if (e == cudaSuccess) e = cudaEventRecord(src->done, src->stream);
    auto back = cudaSetDevice(dst_device);
    if (e == cudaSuccess) e = back;
    if (e == cudaSuccess) e = cudaStreamWaitEvent(ds_stream(), src->done, 0);
    if (e != cudaSuccess) {
        // Some copies may already reference dst. Cover that work before the
        // caller's uncommitted slot is released after this error.
        if (cudaSetDevice(src->device) == cudaSuccess) cudaStreamSynchronize(src->stream);
        cudaSetDevice(dst_device);
    }
    return int(e);
}

// Diagnostics: bytes that differ between two device buffers on the current device.
extern "C" int ds_compare_device(const void *a, const void *b, size_t bytes, size_t *mismatch) {
    std::vector<unsigned char> ha(bytes), hb(bytes);
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(ha.data(), a, bytes, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(hb.data(), b, bytes, cudaMemcpyDeviceToHost));
    size_t n = 0;
    for (size_t i = 0; i < bytes; ++i) n += ha[i] != hb[i];
    *mismatch = n;
    return 0;
}

// Two pinned slabs let the CPU gather the next strided checkpoint shard
// while the default stream consumes the preceding upload.
struct RankUploads {
    char *slab[2]{};
    cudaEvent_t ready[2]{};
    unsigned next = 0;
    ~RankUploads() {
        for (int i = 0; i < 2; ++i) {
            if (ready[i]) { cudaEventSynchronize(ready[i]); cudaEventDestroy(ready[i]); }
            if (slab[i]) cudaFreeHost(slab[i]);
        }
    }
};

extern "C" void ds_recipe_free_uploads(int device, RankUploads *uploads) {
    if (uploads) { cudaSetDevice(device); delete uploads; }
}

// Parallel variant of ds_recipe_staged_rank: the host fills one pinned slab
// from several threads (each copies a disjoint subset of rows), then a single
// DMA uploads it. The slab bytes are identical to the serial stager's.
namespace {
constexpr int stage_down_chunks = 32;
constexpr int stage_units = 2 * (H / 16) + stage_down_chunks + 1;

int ensure_rank_uploads(RankUploads **state) {
    if (*state) return 0;
    auto *created = new(std::nothrow) RankUploads{};
    if (!created) return int(cudaErrorMemoryAllocation);
    for (int i=0; i<2; ++i) {
        auto status=cudaMallocHost(&created->slab[i],ds_recipe_rank_slot_bytes());
        if (status==cudaSuccess) status=cudaEventCreateWithFlags(&created->ready[i],cudaEventDisableTiming);
        if (status!=cudaSuccess) { delete created; return int(status); }
    }
    *state=created;
    return 0;
}
} // namespace

extern "C" int ds_recipe_stage_begin(RankUploads **state, char **slab) {
    if (!state || !slab) return int(cudaErrorInvalidValue);
    if (int status = ensure_rank_uploads(state)) return status;
    auto &work=**state;
    const int i=work.next%2;
    CHECK(cudaEventSynchronize(work.ready[i]));
    *slab=work.slab[i];
    return 0;
}

extern "C" void ds_recipe_stage_fill(char *slot, const void *const *parts, int rank, int piece, int pieces) {
    constexpr int shard=intermediate/2;
    constexpr size_t packed=trellis_bytes<shard>;
    constexpr size_t pitch=(intermediate/16)*48*sizeof(uint16_t);
    constexpr size_t down_chunk=(packed+stage_down_chunks-1)/stage_down_chunks;
    for (int u=piece; u<stage_units; u+=pieces) {
        if (u < 2*(H/16)) {
            int proj = u < H/16 ? Gate : Up, r = u % (H/16);
            auto *src=static_cast<const char *>(parts[proj==Gate ? 0 : 1])+rank*(pitch/2);
            std::memcpy(slot+proj*packed+r*(pitch/2),src+r*pitch,pitch/2);
        } else if (u < 2*(H/16)+stage_down_chunks) {
            size_t begin=size_t(u-2*(H/16))*down_chunk, n=std::min(down_chunk,packed-std::min(begin,packed));
            if (n) std::memcpy(slot+Down*packed+begin,static_cast<const char *>(parts[2])+rank*packed+begin,n);
        } else {
            auto *scales=reinterpret_cast<half *>(slot+3*packed);
            for (auto proj : {Gate,Down,Up}) {
                int first=proj==Gate ? 3 : proj==Up ? 5 : 7;
                int inputs=proj==Down ? shard : H, outputs=proj==Down ? H : shard;
                auto *dst=scales+proj*(H+shard);
                std::memcpy(dst,static_cast<const half *>(parts[first])+(proj==Down?rank*shard:0),inputs*sizeof(half));
                std::memcpy(dst+inputs,static_cast<const half *>(parts[first+1])+(proj==Down?0:rank*shard),outputs*sizeof(half));
            }
        }
    }
}

extern "C" int ds_recipe_stage_commit(RankUploads *state, void *storage) {
    if (!state || !storage) return int(cudaErrorInvalidValue);
    auto &work=*state;
    const int i=work.next++%2;
    CHECK(cudaMemcpyAsync(storage, work.slab[i], ds_recipe_rank_slot_bytes(), cudaMemcpyHostToDevice, ds_stream()));
    auto recorded=cudaEventRecord(work.ready[i], ds_stream());
    if (recorded!=cudaSuccess) cudaStreamSynchronize(nullptr);
    return int(recorded);
}

extern "C" int ds_recipe_staged_rank(RankUploads **state, void *storage, size_t capacity,
                                     const void *const *parts, int rank) {
    if (!state || !storage || capacity < ds_recipe_rank_slot_bytes() || !parts || rank < 0 || rank > 1)
        return int(cudaErrorInvalidValue);
    for (int j=0; j<9; ++j) if (!parts[j]) return int(cudaErrorInvalidValue);
    if (!*state) {
        auto *created = new(std::nothrow) RankUploads{};
        if (!created) return int(cudaErrorMemoryAllocation);
        for (int i=0; i<2; ++i) {
            auto status=cudaMallocHost(&created->slab[i],ds_recipe_rank_slot_bytes());
            if (status==cudaSuccess) status=cudaEventCreateWithFlags(&created->ready[i],cudaEventDisableTiming);
            if (status!=cudaSuccess) { delete created; return int(status); }
        }
        *state=created;
    }
    auto &work=**state;
    const int i=work.next++%2;
    CHECK(cudaEventSynchronize(work.ready[i]));
    auto *slot=work.slab[i];
    constexpr int shard=intermediate/2;
    constexpr size_t packed=trellis_bytes<shard>;
    constexpr size_t pitch=(intermediate/16)*48*sizeof(uint16_t);
    for (auto proj : {Gate,Up}) {
        auto *src=static_cast<const char *>(parts[proj==Gate ? 0 : 1])+rank*(pitch/2);
        for (int r=0;r<H/16;++r)
            std::memcpy(slot+proj*packed+r*(pitch/2),src+r*pitch,pitch/2);
    }
    std::memcpy(slot+Down*packed,static_cast<const char *>(parts[2])+rank*packed,packed);
    auto *scales=reinterpret_cast<half *>(slot+3*packed);
    for (auto proj : {Gate,Down,Up}) {
        int first=proj==Gate ? 3 : proj==Up ? 5 : 7;
        int inputs=proj==Down ? shard : H, outputs=proj==Down ? H : shard;
        auto *dst=scales+proj*(H+shard);
        std::memcpy(dst,static_cast<const half *>(parts[first])+(proj==Down?rank*shard:0),inputs*sizeof(half));
        std::memcpy(dst+inputs,static_cast<const half *>(parts[first+1])+(proj==Down?0:rank*shard),outputs*sizeof(half));
    }
    CHECK(cudaMemcpyAsync(storage, slot, ds_recipe_rank_slot_bytes(), cudaMemcpyHostToDevice, ds_stream()));
    auto recorded=cudaEventRecord(work.ready[i], ds_stream());
    if (recorded!=cudaSuccess) cudaStreamSynchronize(nullptr);
    return int(recorded);
}

// Ordered, bounded bridge between two local device buffers. Host synchronization
// completes each DMA before the single pinned tile can be reused on either GPU.
// The final H2D leaves the destination's context current for its consumer.
namespace {
constexpr size_t bridge_bytes = 2u << 20;

int transfer_tile(void *dst, int dst_device, const void *src, int src_device, void *host, size_t bytes) {
    if (!dst || !src || !host || !bytes || bytes > bridge_bytes)
        return int(cudaErrorInvalidValue);
    CHECK(cudaSetDevice(src_device));
    CHECK(cudaMemcpyAsync(host, src, bytes, cudaMemcpyDeviceToHost, ds_stream()));
    CHECK(cudaStreamSynchronize(nullptr));
    CHECK(cudaSetDevice(dst_device));
    CHECK(cudaMemcpyAsync(dst, host, bytes, cudaMemcpyHostToDevice, ds_stream()));
    CHECK(cudaStreamSynchronize(nullptr));
    return 0;
}

// Source production must finish before copying; destination-stream ordering
// protects pending destination uses. Drain all submitted tiles, including on
// an enqueue failure, before either caller-owned allocation can be reused.
int peer_copy(void *dst, int dst_device, const void *src, int src_device, size_t bytes) {
    CHECK(cudaSetDevice(src_device));
    CHECK(cudaStreamSynchronize(nullptr));
    CHECK(cudaSetDevice(dst_device));
    cudaError_t status = cudaSuccess;
    for (size_t offset = 0; offset < bytes; offset += bridge_bytes) {
        status = cudaMemcpyPeerAsync(static_cast<char *>(dst) + offset, dst_device, static_cast<const char *>(src) + offset, src_device, std::min(bridge_bytes, bytes - offset), ds_stream());
        if (status != cudaSuccess) break;
    }
    auto done = cudaStreamSynchronize(nullptr);
    return int(status == cudaSuccess ? done : status);
}

__global__ void pack_input(const float *src, half *dst, size_t count) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = __float2half_rn(src[i]);
}

__global__ void expand_input(const half *src, float *dst, size_t count) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = __half2float(src[i]);
}
} // namespace

// Peer access belongs to the device contexts and can also be in use by dense
// projections or decode. Leave any enabled direction available to them.
extern "C" int ds_recipe_enable_peer_dma(int owner, int peer, int *available) {
    *available = 0;
    for (int device : {owner, peer}) {
        int can_access = 0;
        CHECK(cudaDeviceCanAccessPeer(&can_access, device, device == owner ? peer : owner));
        if (!can_access) return 0;
    }
    for (int device : {owner, peer}) {
        CHECK(cudaSetDevice(device));
        auto rc = cudaDeviceEnablePeerAccess(device == owner ? peer : owner, 0);
        if (rc == cudaErrorPeerAccessAlreadyEnabled || rc == cudaErrorTooManyPeers ||
            rc == cudaErrorPeerAccessUnsupported) {
            if (cudaPeekAtLastError() == rc) cudaGetLastError();
            if (rc != cudaErrorPeerAccessAlreadyEnabled) return 0;
        } else if (rc != cudaSuccess) {
            return int(rc);
        }
    }
    *available = 1;
    return 0;
}

extern "C" int ds_recipe_transfer(float *dst, int dst_device, const float *src, int src_device,
                                  float *host, size_t count) {
    if (count > bridge_bytes / sizeof(float)) return int(cudaErrorInvalidValue);
    return transfer_tile(dst, dst_device, src, src_device, host, count * sizeof(float));
}

// The S8B gather casts each selected input to FP16. Moving that cast to the
// sender cuts the outbound bytes in half; widening on the peer is exact.
// The two tiles borrow the owner's receive buffer and the peer's still-empty
// routed-output buffer. Each new H2D follows the previous expand on stream 0.
extern "C" int ds_recipe_broadcast(const float *src, int owner, float *dst, int peer,
                                   float *host, half *send, half *receive, size_t count, int packed, int direct) {
    if (!count || !src || !dst || (!direct && !host) || (packed && (!send || !receive)))
        return int(cudaErrorInvalidValue);
    if (direct) {
        if (!packed) return peer_copy(dst, peer, src, owner, count * sizeof(float));
        // Each rank lends its full (still empty) routed tensor, six float
        // lanes per input. This permits one conversion launch per direction.
        CHECK(cudaSetDevice(owner));
        pack_input<<<(count+255)/256, 256, 0, ds_stream()>>>(src, send, count);
        CHECK(cudaGetLastError());
        int status = peer_copy(receive, peer, send, owner, count * sizeof(half));
        if (status) return status;
        expand_input<<<(count+255)/256, 256, 0, ds_stream()>>>(receive, dst, count);
        return int(cudaGetLastError());
    }
    const size_t tile = bridge_bytes / (packed ? sizeof(half) : sizeof(float));
    for (size_t start = 0; start < count; start += tile) {
        size_t n = std::min(count - start, tile);
        if (packed) {
            CHECK(cudaSetDevice(owner));
            pack_input<<<(n+255)/256, 256, 0, ds_stream()>>>(src + start, send, n);
            CHECK(cudaGetLastError());
            int status = transfer_tile(receive, peer, send, owner, host, n * sizeof(half));
            if (status) return status;
            expand_input<<<(n+255)/256, 256, 0, ds_stream()>>>(receive, dst + start, n);
            CHECK(cudaGetLastError());
        } else {
            int status = transfer_tile(dst + start, peer, src + start, owner, host, n * sizeof(float));
            if (status) return status;
        }
    }
    return 0;
}

namespace {
__device__ float sum_routes(const float *routed, size_t i) {
    size_t base = (i / H) * 6 * H + i % H;
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < 6; ++k)
        sum = __fadd_rn(sum, routed[base + size_t(k) * H]);
    return sum;
}

__global__ void reduce_rank(const float *routed, float *tokens, size_t count) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) tokens[i] = sum_routes(routed, i);
}

__global__ void finish_ranks(const float *routed, const float *peer, float *shared, size_t start, size_t count) {
    size_t j = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j < count) {
        size_t i = start + j;
        float sum = __fadd_rn(sum_routes(routed, i), peer[j]);
        shared[i] = __bfloat162float(__float2bfloat16_rn(__fadd_rn(sum, shared[i])));
    }
}
// Before returning the peer total into shared[], preserve the two owner
// operands in lanes of the routed row that this same thread just finished.
__global__ void save_owner(float *routed, const float *shared, size_t count) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        size_t base = (i / H) * 6 * H + i % H;
        float sum = sum_routes(routed, i);
        routed[base] = sum;
        routed[base+H] = shared[i];
    }
}

__global__ void finish_dma(const float *owner, float *received, size_t count) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        size_t base = (i / H) * 6 * H + i % H;
        float sum = __fadd_rn(owner[base], received[i]);
        received[i] = __bfloat162float(__float2bfloat16_rn(__fadd_rn(sum, owner[base+H])));
    }
}
} // namespace

extern "C" int ds_recipe_sum_rank(const float *routed, float *tokens, size_t count) {
    reduce_rank<<<(count + 255)/256, 256, 0, ds_stream()>>>(routed, tokens, count);
    return int(cudaGetLastError());
}

extern "C" int ds_recipe_finish_ranks(const float *routed, const float *peer, float *shared,
                                      size_t start, size_t count) {
    finish_ranks<<<(count + 255)/256, 256, 0, ds_stream()>>>(routed, peer, shared, start, count);
    return int(cudaGetLastError());
}

// Event-ordered broadcast and collect for the direct-peer path. Every copy is
// pushed from the stream that owns its source buffer; the consumer's null
// stream waits for the recorded event instead of the host draining both GPUs.
// Each event is created on the device whose stream records it.
//   broadcast: owner pack -> owner pushes send->receive -> [sent] -> peer expand
//   collect:   owner save_owner -> [saved] -> peer waits, pushes reduced->shared
//              -> [reduced] -> owner waits, finish_dma
// `saved` keeps the push out of `shared` until save_owner has read it, which
// the host sync used to guarantee. Buffers are long-lived workspaces; the
// owner's later frees synchronize the owner device after its wait on
// `reduced`, so no copy is in flight across a free.
struct PeerSync {
    int owner = -1, peer = -1;
    // sent: owner pushed the packed input; reduced: the peer's reduction is
    // complete; pulled: the owner has copied it out, so the peer may reuse io.
    cudaEvent_t sent{}, saved{}, reduced{}, pulled{};
};

extern "C" int ds_recipe_peer_sync_create(int owner, int peer, PeerSync **out) {
    int old;
    CHECK(cudaGetDevice(&old));
    auto *p = new (std::nothrow) PeerSync;
    if (!p) return int(cudaErrorMemoryAllocation);
    p->owner = owner; p->peer = peer;
    auto rc = cudaSetDevice(owner);
    if (rc == cudaSuccess) rc = cudaEventCreateWithFlags(&p->sent, cudaEventDisableTiming);
    if (rc == cudaSuccess) rc = cudaEventCreateWithFlags(&p->saved, cudaEventDisableTiming);
    if (rc == cudaSuccess) rc = cudaEventCreateWithFlags(&p->pulled, cudaEventDisableTiming);
    if (rc == cudaSuccess) rc = cudaSetDevice(peer);
    if (rc == cudaSuccess) rc = cudaEventCreateWithFlags(&p->reduced, cudaEventDisableTiming);
    cudaSetDevice(old);
    if (rc != cudaSuccess) { delete p; return int(rc); }
    *out = p;
    return 0;
}

extern "C" void ds_recipe_peer_sync_destroy(PeerSync *p) {
    if (!p) return;
    int old;
    if (cudaGetDevice(&old) != cudaSuccess) return;
    if (cudaSetDevice(p->owner) == cudaSuccess) {
        cudaDeviceSynchronize();
        if (p->sent) cudaEventDestroy(p->sent);
        if (p->saved) cudaEventDestroy(p->saved);
        if (p->pulled) cudaEventDestroy(p->pulled);
    }
    if (cudaSetDevice(p->peer) == cudaSuccess) {
        cudaDeviceSynchronize();
        if (p->reduced) cudaEventDestroy(p->reduced);
    }
    cudaSetDevice(old);
    delete p;
}

// Leaves the current device at the owner.
extern "C" int ds_recipe_broadcast_async(PeerSync *p, const float *src, float *dst, half *send,
                                         half *receive, size_t count) {
    if (!p || !count || !src || !dst || !send || !receive) return int(cudaErrorInvalidValue);
    CHECK(cudaSetDevice(p->owner));
    pack_input<<<(count+255)/256, 256, 0, ds_stream()>>>(src, send, count);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpyPeerAsync(receive, p->peer, send, p->owner, count * sizeof(half), ds_stream()));
    CHECK(cudaEventRecord(p->sent, ds_stream()));
    CHECK(cudaSetDevice(p->peer));
    CHECK(cudaStreamWaitEvent(ds_stream(), p->sent, 0));
    // The owner pulled the previous layer's reduction out of this io region
    // on its own stream; do not overwrite it before that copy has landed.
    CHECK(cudaStreamWaitEvent(ds_stream(), p->pulled, 0));
    expand_input<<<(count+255)/256, 256, 0, ds_stream()>>>(receive, dst, count);
    auto launched = cudaGetLastError();
    CHECK(cudaSetDevice(p->owner));
    return int(launched);
}

// `reduced` is produced on the peer's null stream (sum_rank). The owner pulls
// it on its own stream after the peer's `reduced` event: the destination
// (`shared`, a transient of the owner) is then only ever written by the
// owner's copy engine, so a later host-side free of it cannot overtake a
// peer-side copy (pushing from the peer raced with the owner freeing `shared`
// after decode had filled the transient pool: Xid 31 on the peer's CE). The
// `pulled` event keeps the peer from overwriting its io region (next layer's
// expand_input) before the copy has landed. Leaves the current device at the
// owner.
extern "C" int ds_recipe_collect_async(PeerSync *p, float *routed, float *shared, const float *reduced,
                                       size_t count) {
    if (!p || !count || !routed || !shared || !reduced) return int(cudaErrorInvalidValue);
    CHECK(cudaSetDevice(p->peer));
    CHECK(cudaEventRecord(p->reduced, ds_stream()));
    CHECK(cudaSetDevice(p->owner));
    save_owner<<<(count+255)/256, 256, 0, ds_stream()>>>(routed, shared, count);
    CHECK(cudaGetLastError());
    CHECK(cudaStreamWaitEvent(ds_stream(), p->reduced, 0));
    CHECK(cudaMemcpyPeerAsync(shared, p->owner, reduced, p->peer, count * sizeof(float), ds_stream()));
    CHECK(cudaEventRecord(p->pulled, ds_stream()));
    finish_dma<<<(count+255)/256, 256, 0, ds_stream()>>>(routed, shared, count);
    return int(cudaGetLastError());
}

extern "C" int ds_recipe_collect_dma(float *routed, float *shared, int owner, const float *reduced,
                                     int peer, size_t count) {
    CHECK(cudaSetDevice(owner));
    save_owner<<<(count+255)/256, 256, 0, ds_stream()>>>(routed, shared, count);
    CHECK(cudaGetLastError());
    int status = peer_copy(shared, owner, reduced, peer, count * sizeof(float));
    if (status) return status;
    finish_dma<<<(count+255)/256, 256, 0, ds_stream()>>>(routed, shared, count);
    return int(cudaGetLastError());
}
#endif
