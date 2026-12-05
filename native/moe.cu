// EXL3 MUL1 (backbone) and MCG (drafter). Each 16x16 checkpoint tile is a cyclic stream of 256 three-bit
// transitions. Its eight consecutive states per lane are already arranged as
// the B operands of two m16n8k16 tensor-core instructions.
#include <nvtx3/nvToolsExt.h>
#include "stream.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <new>
#include <mutex>
#include <memory>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "moe_types.cuh"

namespace {
constexpr int H = 5120, I = 2304;
constexpr size_t TRELLIS = size_t(H) * I * 3 / 8;
constexpr size_t EXPERT = 3 * (TRELLIS + (H + I) * sizeof(half));
constexpr float HAD_SCALE = 0.08838834764831845f;
// Physical projection order follows the checkpoint's contiguous w1, w2, w3.
enum Projection { Gate = 0, Down = 1, Up = 2 };

// NVTX ranges for Nsight timelines (no-ops when no tool is attached).
extern "C" void ds_nvtx_push(const char *name) { nvtxRangePushA(name); }
extern "C" void ds_nvtx_pop() { nvtxRangePop(); }
__device__ const half *suh(const char *expert, int projection) {
    return reinterpret_cast<const half *>(expert + 3 * TRELLIS) + projection * (H + I);
}
__device__ const half *svh(const char *expert, int projection) {
    return suh(expert, projection) + (projection == Down ? I : H);
}

template <bool mcg>
__device__ __forceinline__ half decode(unsigned state) {
    if constexpr (mcg) {
        unsigned product = (state & 0xffffu) * 0xcbac1fedu;
        unsigned bits = (product & 0x8fff8fffu) ^ 0x3b603b60u;
        return __hadd(__ushort_as_half(bits), __ushort_as_half(bits >> 16));
    }
    unsigned product = (state & 0xffffu) * 0x83dcd12du;
    unsigned sum = __dp4a(product, 0x01010101u, 0x6400u);
    return __hfma(__ushort_as_half(sum), __ushort_as_half(0x1eee), __ushort_as_half(0xc931));
}

__device__ __forceinline__ unsigned pair_bits(half a, half b) {
    return unsigned(__half_as_ushort(a)) | (unsigned(__half_as_ushort(b)) << 16);
}

// Decode both consecutive trellis states directly into an MMA B register.
// Low and high half lanes reproduce the scalar codebook arithmetic independently.
template <bool mcg>
__device__ __forceinline__ unsigned decode_pair(unsigned a, unsigned b) {
    constexpr unsigned multiplier = mcg ? 0xcbac1fedu : 0x83dcd12du;
    a = (a & 0xffffu) * multiplier;
    b = (b & 0xffffu) * multiplier;
    unsigned pair;
    if constexpr (mcg) {
        a = (a & 0x8fff8fffu) ^ 0x3b603b60u;
        b = (b & 0x8fff8fffu) ^ 0x3b603b60u;
        unsigned low = __byte_perm(a, b, 0x5410);
        unsigned high = __byte_perm(a, b, 0x7632);
        asm("add.rn.f16x2 %0, %1, %2;" : "=r"(pair) : "r"(low), "r"(high));
    } else {
        a = __dp4a(a, 0x01010101u, 0x6400u);
        b = __dp4a(b, 0x01010101u, 0x6400u);
        unsigned sums = __byte_perm(a, b, 0x5410);
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(pair) : "r"(sums), "r"(0x1eee1eeeu), "r"(0xc931c931u));
    }
    return pair;
}

__device__ __forceinline__ void mma(const unsigned (&a)[4], unsigned b0, unsigned b1,
                                    float (&c)[4]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Four warps cover 64 output columns. Each job covers up to 16 inputs routed
// to one expert, sharing the decoded weights. Split K keeps a one-token job
// large enough to distribute across the SMs. Partials are reduced in order.
template <int projection, bool mcg, bool paired = false, bool packed_decode = false>
__global__ void project(const Job *jobs, const half *x, float *partial, int rows, int splits) {
    constexpr int K = projection == Down ? I : H;
    constexpr int N = projection == Down ? H : I;
    constexpr int KT = K / 16;
    int lane = threadIdx.x % 32;
    int nt = blockIdx.x * 4 + threadIdx.x / 32;
    Job job = jobs[blockIdx.y];
    // Device-built job lists are padded to an upper bound; padded jobs have
    // no rows and must not stream the dummy expert's tiles.
    if (job.count == 0)
        return;
    int split = blockIdx.z;
    int which = projection;
    if constexpr (paired) {
        static_assert(projection == Gate);
        if (split >= splits) {
            which = Up;
            split -= splits;
            x += size_t(rows) * K;
            partial += size_t(splits) * rows * N;
        }
    }
    const uint32_t *tiles = reinterpret_cast<const uint32_t *>(job.expert + which * TRELLIS);
    // Lane l owns stream bits [24*l,24*l+24), preceded by 13 history bits.
    // This interval always fits in two 32-bit words. Lane zero wraps to word 23.
    int end = (lane + 1) * 24;
    int last = (end - 1) / 32;
    int first = ((end - 37 + 768) / 32) % 24;
    int shift = (32 - (end & 31)) & 31;
    int ar0 = lane / 4, ar1 = ar0 + 8, ak = 2 * (lane % 4);
    float c[2][4] = {};
    int kb = split * KT / splits;
    int ke = (split + 1) * KT / splits;
    for (int kt = kb; kt < ke; ++kt) {
        const uint32_t *tile = tiles + (kt * (N / 16) + nt) * 24;
        uint64_t windows = ((uint64_t(tile[first]) << 32) | tile[last]) >> shift;
        unsigned b[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned left = unsigned(windows >> (21 - j * 6));
            unsigned right = unsigned(windows >> (18 - j * 6));
            if constexpr (packed_decode)
                b[j] = decode_pair<mcg>(left, right);
            else
                b[j] = pair_bits(decode<mcg>(left), decode<mcg>(right));
        }
        unsigned a[4] = {};
        const half *start = x + size_t(job.begin) * K + kt * 16 + ak;
        if (ar0 < job.count) {
            a[0] = *reinterpret_cast<const unsigned *>(start + ar0 * K);
            a[2] = *reinterpret_cast<const unsigned *>(start + ar0 * K + 8);
        }
        if (ar1 < job.count) {
            a[1] = *reinterpret_cast<const unsigned *>(start + ar1 * K);
            a[3] = *reinterpret_cast<const unsigned *>(start + ar1 * K + 8);
        }
        mma(a, b[0], b[1], c[0]);
        mma(a, b[2], b[3], c[1]);
    }
    float *out = partial + (size_t(split) * rows + job.begin) * N + nt * 16 + ak;
#pragma unroll
    for (int side = 0; side < 2; ++side) {
        if (ar0 < job.count)
            *reinterpret_cast<float2 *>(out + ar0 * N + side * 8) =
                make_float2(c[side][0], c[side][1]);
        if (ar1 < job.count)
            *reinterpret_cast<float2 *>(out + ar1 * N + side * 8) =
                make_float2(c[side][2], c[side][3]);
    }
}

// Each warp rotates 128 consecutive features; each lane owns four features.
__device__ __forceinline__ void had(float (&v)[4]) {
    float a = v[0] + v[1], b = v[0] - v[1];
    float c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c;
    v[1] = b + d;
    v[2] = a - c;
    v[3] = b - d;
    int lane = threadIdx.x % 32;
#pragma unroll
    for (int step = 1; step < 32; step *= 2) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float other = __shfl_xor_sync(0xffffffffu, v[i], step);
            v[i] = other + ((lane & step) ? -v[i] : v[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
        v[i] *= HAD_SCALE;
}

template <int projection, bool paired = false>
__global__ void rotate_input(const RoutedRow *routes, const float *in, half *out) {
    constexpr int K = projection == Down ? I : H;
    int row = blockIdx.y, k = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (k >= K)
        return;
    const int which = paired && blockIdx.z != 0 ? Up : projection;
    if constexpr (paired) out += size_t(blockIdx.z) * gridDim.y * K;
    const half *scale = suh(routes[row].expert, which);
    const int input_row = projection == Down ? row : routes[row].token;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        v[i] = __half2float(__hmul(__float2half(in[size_t(input_row) * K + k + i]), scale[k + i]));
    had(v);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        out[row * K + k + i] = __float2half(v[i]);
}

template <int projection>
__global__ void rotate_output(const RoutedRow *routes, const float *partial, float *out,
                              int rows, int splits) {
    constexpr int N = projection == Down ? H : I;
    int row = blockIdx.y, n = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (n >= N)
        return;
    // Device-built descriptor lists are padded to an upper bound; padded rows
    // carry output -1 and must not write.
    if (projection == Down && routes[row].output < 0)
        return;
    int offset = row * N + n;
    float v[4] = {};
    for (int split = 0; split < splits; ++split) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            v[i] += partial[(size_t(split) * rows) * N + offset + i];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
        v[i] = __half2float(__float2half(v[i]));
    had(v);
    const half *scale = svh(routes[row].expert, projection);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if constexpr (projection == Down) {
            const float value = __fmul_rn(v[i], __half2float(scale[n + i]));
            out[size_t(routes[row].output) * N + n + i] = __fmul_rn(routes[row].weight, value);
        } else
            out[offset + i] = __half2float(__hmul(__float2half(v[i]), scale[n + i]));
    }
}

__device__ __forceinline__ half routed_activation(half g, half u) {
    const half limit = __float2half(10.f);
    const half silu = __hmul(g, hrcp(__hadd(__float2half(1.f), hexp(__hneg(g)))));
    return __hmul(__hmin(silu, limit), __hmin(limit, __hmax(__hneg(limit), u)));
}

__global__ void swiglu(float *gate, const float *up, int length) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < length)
        gate[t] = __half2float(routed_activation(__float2half(gate[t]), __float2half(up[t])));
}

// Finish both output transforms and immediately run the input transform of
// the down projection. Every Hadamard spans the same warp and 128 features.
__global__ void prepare_down(const RoutedRow *routes, const float *partial, half *down,
                             int rows, int splits) {
    int row = blockIdx.y, col = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (col >= I) return;
    size_t off = size_t(row) * I + col;
    size_t stride = size_t(rows) * I;
    const float *gp = partial + off, *up = gp + size_t(splits) * stride;
    float g[4] = {}, u[4] = {};
    for (int split = 0; split < splits; ++split) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            g[j] += gp[size_t(split) * stride + j];
            u[j] += up[size_t(split) * stride + j];
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        g[j] = __half2float(__float2half(g[j]));
        u[j] = __half2float(__float2half(u[j]));
    }
    had(g);
    had(u);
    const char *expert = routes[row].expert;
    const half *gs = svh(expert, Gate), *us = svh(expert, Up), *ds = suh(expert, Down);
    float d[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        half gate = __hmul(__float2half(g[j]), gs[col + j]);
        half up_value = __hmul(__float2half(u[j]), us[col + j]);
        d[j] = __half2float(__hmul(routed_activation(gate, up_value), ds[col + j]));
    }
    had(d);
#pragma unroll
    for (int j = 0; j < 4; ++j) down[off+j] = __float2half(d[j]);
}

// Shared experts use FP32 SiLU on the clipped gate. Widen the exponential
// before rounding to f32 to match host expf on the BF16 gate values.
__global__ void shared_swiglu(float *gate, const float *up, size_t count) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        float g = fminf(gate[i], 10.f);
        float u = up[i];
        u = u > 10.f ? 10.f : (u < -10.f ? -10.f : u);
        float denominator = __fadd_rn(1.f, float(exp(-double(g))));
        gate[i] = __fmul_rn(__fdiv_rn(g, denominator), u);
    }
}

template <int top_k>
__global__ void finish(const float *routed, float *shared_out, size_t count) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        size_t base = (i / H) * top_k * H + i % H;
        float sum = 0.f;
#pragma unroll
        for (int r = 0; r < top_k; ++r)
            sum = __fadd_rn(sum, routed[base + size_t(r) * H]);
        shared_out[i] = __bfloat162float(__float2bfloat16_rn(__fadd_rn(sum, shared_out[i])));
    }
}

#define CHECK(op)                                                                                  \
    do {                                                                                           \
        cudaError_t e = (op);                                                                      \
        if (e != cudaSuccess)                                                                      \
            return int(e);                                                                         \
    } while (0)

template <int projection, bool mcg>
void launch_projection(const Job *jobs, const RoutedRow *routes, int n_jobs, int rows,
                       int splits, const float *src, half *rotated, float *partial, float *dst,
                       cudaStream_t stream = nullptr) {
    constexpr int K = projection == Down ? I : H, N = projection == Down ? H : I;
    rotate_input<projection><<<dim3((K + 511) / 512, rows), 128, 0, stream>>>(routes, src, rotated);
    project<projection, mcg>
        <<<dim3(N / 64, n_jobs, splits), 128, 0, stream>>>(jobs, rotated, partial, rows, splits);
    rotate_output<projection>
        <<<dim3((N + 511) / 512, rows), 128, 0, stream>>>(routes, partial, dst, rows, splits);
}
// Small decode and verification descriptors fit in the kernel parameter block.
// The CUDA launch copies this trivially-copyable argument before returning, so
// the CPU can release its vectors and queue later kernels immediately.
template <int capacity>
struct Descriptors {
    Job jobs[capacity];
    RoutedRow routes[capacity];
};
template <int capacity>
__global__ void write_descriptors(const __grid_constant__ Descriptors<capacity> plan,
                                  int njobs, int rows, Job *jobs, RoutedRow *routes) {
    int i = threadIdx.x;
    if (i < njobs) jobs[i] = plan.jobs[i];
    if (i < rows) routes[i] = plan.routes[i];
}
template <int capacity>
void stage_descriptors(const Job *jobs, int njobs, const RoutedRow *routes, int rows,
                       Job *dst_jobs, RoutedRow *dst_routes, cudaStream_t stream = nullptr) {
    Descriptors<capacity> plan{};
    std::memcpy(plan.jobs, jobs, njobs * sizeof(Job));
    std::memcpy(plan.routes, routes, rows * sizeof(RoutedRow));
    write_descriptors<<<1, capacity, 0, stream>>>(plan, njobs, rows, dst_jobs, dst_routes);
}

template <bool mcg>
void launch_ffn(Job *device_jobs, RoutedRow *device_rows, int n_jobs, int rows, int splits,
                const float *x, half *rotated, float *partial, float *gate, float *up, float *weighted,
                cudaStream_t stream = nullptr) {
    launch_projection<Gate, mcg>(device_jobs, device_rows, n_jobs, rows, splits, x, rotated, partial,
                            gate, stream);
    launch_projection<Up, mcg>(device_jobs, device_rows, n_jobs, rows, splits, x, rotated, partial, up, stream);
    swiglu<<<(rows * I + 255) / 256, 256, 0, stream>>>(gate, up, rows * I);
    launch_projection<Down, mcg>(device_jobs, device_rows, n_jobs, rows, splits, gate, rotated,
                            partial, weighted, stream);
}
template <bool mcg, bool packed_decode>
void launch_fused(const Job *jobs, const RoutedRow *routes, int n_jobs, int rows, int splits,
                  const float *x, half *rotated, float *partial, float *weighted,
                  cudaStream_t stream = nullptr) {
    // The partial allocation is sized for H down columns, sufficient for
    // 2*I gate/up columns. The contiguous gate/up/rotated buffers hold 2*H halves.
    static_assert(2 * I <= H && 2 * I * sizeof(float) >= H * sizeof(half));
    rotate_input<Gate, true><<<dim3((H+511)/512,rows,2),128,0,stream>>>(routes, x, rotated);
    project<Gate, mcg, true, packed_decode><<<dim3(I/64,n_jobs,2*splits),128,0,stream>>>(jobs, rotated, partial, rows, splits);
    prepare_down<<<dim3((I+511)/512,rows),128,0,stream>>>(routes, partial, rotated, rows, splits);
    project<Down, mcg, false, packed_decode><<<dim3(H/64,n_jobs,splits),128,0,stream>>>(jobs, rotated, partial, rows, splits);
    rotate_output<Down><<<dim3((H+511)/512,rows),128,0,stream>>>(routes, partial, weighted, rows, splits);
}

struct GraphShape {
    void *scratch;
    const float *input;
    float *output;
    int jobs, rows, splits, mcg, fused, device;
    bool operator==(const GraphShape &o) const {
        return std::tie(scratch,input,output,jobs,rows,splits,mcg,fused,device) ==
               std::tie(o.scratch,o.input,o.output,o.jobs,o.rows,o.splits,o.mcg,o.fused,o.device);
    }
};
struct GraphShapeHash {
    size_t operator()(const GraphShape &s) const {
        size_t h = std::hash<void *>{}(s.scratch);
        h ^= std::hash<const float *>{}(s.input) + 0x9e3779b9 + (h<<6) + (h>>2);
        h ^= std::hash<float *>{}(s.output) + 0x9e3779b9 + (h<<6) + (h>>2);
        auto mix = [&h](int v) { h ^= std::hash<int>{}(v) + 0x9e3779b9 + (h<<6) + (h>>2); };
        mix(s.jobs); mix(s.rows); mix(s.splits); mix(s.mcg); mix(s.fused); mix(s.device);
        return h;
    }
};
struct GraphEntry {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    Job *host_jobs = nullptr;
    RoutedRow *host_rows = nullptr;
    bool replay_logged = false;
    ~GraphEntry() {
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
        if (host_jobs) cudaFreeHost(host_jobs);
        if (host_rows) cudaFreeHost(host_rows);
    }
};
struct GraphContext {
    int device = -1;
    cudaStream_t stream = nullptr;
    cudaEvent_t before = nullptr, done = nullptr;
    bool launched = false;
    int status = 0;
    std::unordered_map<GraphShape, GraphEntry, GraphShapeHash> graphs;
    ~GraphContext() {
        int old = -1;
        cudaGetDevice(&old);
        if (device >= 0) cudaSetDevice(device);
        if (stream) cudaStreamSynchronize(stream);
        graphs.clear();
        if (before) cudaEventDestroy(before);
        if (done) cudaEventDestroy(done);
        if (stream) ds_destroy_stream(stream);
        if (old >= 0) cudaSetDevice(old);
    }
};
static std::mutex graph_mutex;
static std::unordered_map<void *, std::unique_ptr<GraphContext>> graph_contexts;
static bool graph_trace_enabled() {
    const char *value = std::getenv("DS4_MOE_CUDA_GRAPH_TRACE");
    return value && value[0] == '1' && value[1] == '\0';
}
static int graph_error(const char *stage, cudaError_t error) {
    std::fprintf(stderr, "moe-cuda-graph error stage=%s code=%d message=%s\n",
                 stage, int(error), cudaGetErrorString(error));
    return int(error);
}

static GraphContext *graph_context(void *scratch, int device) {
    auto &entry = graph_contexts[scratch];
    if (!entry) {
        entry = std::make_unique<GraphContext>();
        entry->device = device;
        entry->status = int(ds_create_stream(&entry->stream, cudaStreamNonBlocking));
        if (entry->status == 0)
            entry->status = int(cudaEventCreateWithFlags(&entry->before, cudaEventDisableTiming));
        if (entry->status == 0)
            entry->status = int(cudaEventCreateWithFlags(&entry->done, cudaEventDisableTiming));
    }
    if (entry->device != device && entry->status == 0) entry->status = int(cudaErrorInvalidDevice);
    return entry.get();
}

extern "C" void ds_moe_graph_release(void *scratch) {
    if (!scratch) return;
    std::lock_guard<std::mutex> lock(graph_mutex);
    auto it = graph_contexts.find(scratch);
    if (it != graph_contexts.end()) graph_contexts.erase(it);
}

static int graph_run(void *scratch, int device, const Job *jobs, int n_jobs,
                     const RoutedRow *routes, int rows, const float *x, float *weighted,
                     int mcg, int splits, int fused, char *base,
                     size_t partial_size, size_t inter_size, size_t rotated_size,
                     size_t meta_size) {
    std::lock_guard<std::mutex> lock(graph_mutex);
    GraphContext *ctx = graph_context(scratch, device);
    if (ctx->status) return ctx->status;
    auto ready = ctx->launched ? cudaEventQuery(ctx->done) : cudaSuccess;
    if (ready == cudaErrorNotReady) return -1; // An in-flight graph owns the staging descriptors.
    if (ready != cudaSuccess) return graph_error("event-query", ready);
    GraphShape shape{scratch,x,weighted,n_jobs,rows,splits,mcg,fused,device};
    auto found = ctx->graphs.find(shape);
    if (found == ctx->graphs.end() && ctx->graphs.size() >= 256) return -1;
    auto [it, inserted] = ctx->graphs.try_emplace(shape);
    GraphEntry &entry = it->second;
    char *meta = base + partial_size + 2 * inter_size + rotated_size;
    Job *device_jobs = reinterpret_cast<Job *>(meta);
    RoutedRow *device_rows = reinterpret_cast<RoutedRow *>(meta + size_t(n_jobs) * sizeof(Job));
    size_t jobs_bytes = size_t(n_jobs) * sizeof(Job), routes_bytes = size_t(rows) * sizeof(RoutedRow);
    const float *graph_x = x;
    float *graph_y = weighted;
    if (inserted) {
        auto rc = cudaMallocHost(&entry.host_jobs, jobs_bytes);
        if (rc != cudaSuccess) return graph_error("cuda-graph-operation", rc);
        rc = cudaMallocHost(&entry.host_rows, routes_bytes);
        if (rc != cudaSuccess) return graph_error("cuda-graph-operation", rc);
    }
    std::memcpy(entry.host_jobs, jobs, jobs_bytes);
    std::memcpy(entry.host_rows, routes, routes_bytes);

    auto rc = cudaEventRecord(ctx->before, ds_stream());
    if (rc != cudaSuccess) return graph_error("record-before", rc);
    rc = cudaStreamWaitEvent(ctx->stream, ctx->before, 0);
    if (rc != cudaSuccess) return graph_error("wait-before", rc);

    if (!entry.exec) {
        // Retirement must never record an event into an in-progress capture.
        std::unique_lock<std::mutex> capture_lock(ds_lifetime_mutex(), std::defer_lock);
        if (ds_track_streams()) capture_lock.lock();
        rc = cudaStreamBeginCapture(ctx->stream, cudaStreamCaptureModeThreadLocal);
        if (rc != cudaSuccess) return graph_error("begin-capture", rc);
        auto abort_capture = [&]() {
            cudaGraph_t abandoned = nullptr;
            cudaStreamEndCapture(ctx->stream, &abandoned);
            if (abandoned) cudaGraphDestroy(abandoned);
        };
        rc = cudaMemcpyAsync(device_jobs, entry.host_jobs, jobs_bytes, cudaMemcpyHostToDevice, ctx->stream);
        if (rc != cudaSuccess) graph_error("jobs-copy", rc);
        if (rc == cudaSuccess) rc = cudaMemcpyAsync(device_rows, entry.host_rows, routes_bytes, cudaMemcpyHostToDevice, ctx->stream);
        if (rc != cudaSuccess) graph_error("routes-copy", rc);
        if (rc == cudaSuccess) {
            if (fused) {
                auto launch = mcg ? (fused == 2 ? launch_fused<true,true> : launch_fused<true,false>)
                                 : (fused == 2 ? launch_fused<false,true> : launch_fused<false,false>);
                launch(device_jobs, device_rows, n_jobs, rows, splits, graph_x,
                       reinterpret_cast<half *>(base + partial_size),
                       reinterpret_cast<float *>(base), graph_y, ctx->stream);
            } else if (mcg) {
                launch_ffn<true>(device_jobs, device_rows, n_jobs, rows, splits, graph_x,
                    reinterpret_cast<half *>(base + partial_size + 2 * inter_size),
                    reinterpret_cast<float *>(base), reinterpret_cast<float *>(base + partial_size),
                    reinterpret_cast<float *>(base + partial_size + inter_size), graph_y, ctx->stream);
            } else {
                launch_ffn<false>(device_jobs, device_rows, n_jobs, rows, splits, graph_x,
                    reinterpret_cast<half *>(base + partial_size + 2 * inter_size),
                    reinterpret_cast<float *>(base), reinterpret_cast<float *>(base + partial_size),
                    reinterpret_cast<float *>(base + partial_size + inter_size), graph_y, ctx->stream);
            }
            rc = cudaGetLastError();
        }
        if (rc == cudaSuccess) {
            rc = cudaStreamEndCapture(ctx->stream, &entry.graph);
            if (rc != cudaSuccess) return graph_error("end-capture", rc);
        } else {
            graph_error("captured-op", rc);
            abort_capture();
            return int(cudaErrorNotSupported);
        }
        rc = cudaGraphInstantiate(&entry.exec, entry.graph, 0);
        if (rc != cudaSuccess) return graph_error("instantiate", rc);
        if (graph_trace_enabled())
            std::fprintf(stderr, "moe-cuda-graph capture device=%d rows=%d jobs=%d splits=%d mcg=%d fused=%d\n",
                         device, rows, n_jobs, splits, mcg, fused);
        // The first launch executes the freshly instantiated graph below.
    } else if (!entry.replay_logged && graph_trace_enabled()) {
        std::fprintf(stderr, "moe-cuda-graph replay device=%d rows=%d jobs=%d splits=%d\n",
                     device, rows, n_jobs, splits);
        entry.replay_logged = true;
    }
    rc = cudaGraphLaunch(entry.exec, ctx->stream);
    if (rc == cudaSuccess) rc = cudaEventRecord(ctx->done, ctx->stream);
    if (rc == cudaSuccess) rc = cudaStreamWaitEvent(ds_stream(), ctx->done, 0);
    if (rc == cudaSuccess) ctx->launched = true;
    return rc == cudaSuccess ? 0 : graph_error("launch-graph", rc);
}

} // namespace

extern "C" const char *ds_moe_error(int e) { return cudaGetErrorString(cudaError_t(e)); }
// Free VRAM as the expert cache should see it: the driver's free bytes plus
// the slack the stream-ordered slot pool holds (freed slots stay reserved in
// the mempool, invisible to cudaMemGetInfo, but the next slot allocation
// reuses them). Without the correction a churning LFU makes "free" shrink,
// capacity() then reclaims pooled transients every layer (device syncs) and
// decode slows down after any prompt that touched many experts.
#include "pool_pressure.h"
static bool slot_async();
static int available_bytes(int device, size_t *free_bytes, bool cache_budget, bool transient = false) {
    auto status = cudaSetDevice(device);
    if (status != cudaSuccess) return int(status);
    size_t total;
    status = cudaMemGetInfo(free_bytes, &total);
    if (status != cudaSuccess) return int(status);
    static const PoolSlack count_slack = pool_slack_setting(std::getenv("DS4_POOL_SLACK_FREE"));
    if (count_slot_slack(ds_async_transients(), slot_async(), cache_budget, count_slack, transient)) {
        cudaMemPool_t pool;
        unsigned long long reserved = 0, used = 0;
        if (cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess &&
            cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved) == cudaSuccess &&
            cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used) == cudaSuccess &&
            reserved > used)
            *free_bytes += size_t(reserved - used);
        else
            cudaGetLastError();
    }
    return 0;
}
extern "C" int ds_moe_free_bytes(int device, size_t *free_bytes) {
    return available_bytes(device, free_bytes, false);
}
extern "C" int ds_moe_transient_bytes(int device, size_t *free_bytes) {
    return available_bytes(device, free_bytes, false, true);
}
extern "C" int ds_moe_cache_bytes(int device, size_t *free_bytes) {
    return available_bytes(device, free_bytes, true);
}
extern "C" int ds_moe_alloc(void **allocation) { return int(cudaMalloc(allocation, EXPERT)); }
extern "C" void ds_free(int device, void *ptr);
extern "C" void ds_moe_free(int device, void *allocation) {
    if (!allocation)
        return;
    ds_free(device, allocation);
}

// Expert slots can use the stream-ordered allocator (DS4_SLOT_ASYNC_ALLOC=1).
// When stream tracking is active, retirement joins the registered readers
// across both devices before returning the bytes to the pool. Without tracking,
// the legacy path orders frees after the owning device's default stream.
static bool slot_async() {
    static const bool on = [] {
        const char *v = std::getenv("DS4_SLOT_ASYNC_ALLOC");
        return v && v[0] == '1';
    }();
    return on;
}
// With reader-joined retirement (ds_track_streams), an evicted slot's
// cudaFreeAsync is queued on a retire stream behind events recorded on every
// registered stream of both GPUs, including each device's legacy stream. By
// default the pool may hand that block to the next cudaMallocAsync on the
// compute stream by making the compute stream wait for the free, so every
// expert slot replacement couples this GPU's decode to the peer's queued work
// (six-client 400k decode fell from ~270 to ~116 tok/s). With
// DS4_SLOT_POOL_INTERNAL_DEPS=0 the pool adds no such waits: a retired block
// is reused only once its retirement has completed; until then an allocation
// grows the pool.
static bool slot_pool_internal_deps() {
    static const bool on = [] {
        const char *v = std::getenv("DS4_SLOT_POOL_INTERNAL_DEPS");
        return !v || v[0] != '0';
    }();
    return on;
}
static int configure_slot_pool(int device) {
    static std::once_flag once[16];
    static int status[16] = {};
    if (device < 0 || device >= 16) return int(cudaErrorInvalidDevice);
    std::call_once(once[device], [&] {
        cudaMemPool_t pool;
        auto e = cudaDeviceGetDefaultMemPool(&pool, device);
        uint64_t keep = uint64_t(256) << 20;
        if (e == cudaSuccess) e = cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep);
        if (e == cudaSuccess && !slot_pool_internal_deps()) {
            int allow = 0;
            e = cudaMemPoolSetAttribute(pool, cudaMemPoolReuseAllowInternalDependencies, &allow);
        }
        int count = 0;
        if (e == cudaSuccess) e = cudaGetDeviceCount(&count);
        for (int peer = 0; e == cudaSuccess && peer < count; ++peer) {
            int can = 0;
            if (peer == device) continue;
            e = cudaDeviceCanAccessPeer(&can, peer, device);
            if (e != cudaSuccess) break;
            if (!can) {
                if (ds_async_transients()) e = cudaErrorPeerAccessUnsupported;
                continue;
            }
            cudaMemAccessDesc access{};
            access.location.type = cudaMemLocationTypeDevice;
            access.location.id = peer;
            access.flags = cudaMemAccessFlagsProtReadWrite;
            e = cudaMemPoolSetAccess(pool, &access, 1);
        }
        status[device] = int(e);
    });
    return status[device];
}
// Return the slot pool's freed bytes to the device: wait for every listed
// device (a peer may still read an evicted slot), trim the pool and report
// what plain cudaMalloc can now use. Returns 1 on success or a negative
// CUDA error. Plain allocations use the checked drain even without a pool.
extern "C" int ds_collect_plain_pressure(int device);
extern "C" int ds_slot_pool_release(int device, const int *devices, int n, size_t *free_bytes) {
    int old;
    cudaError_t e = cudaGetDevice(&old);
    if (e != cudaSuccess) return -int(e);
    for (int i = 0; i < n && e == cudaSuccess; ++i) {
        e = cudaSetDevice(devices[i]);
        if (e == cudaSuccess) e = cudaDeviceSynchronize();
    }
    cudaMemPool_t pool;
    size_t total = 0;
    if (e == cudaSuccess) e = cudaSetDevice(device);
    if (e == cudaSuccess) {
        e = cudaError_t(release_pool_pressure(ds_async_transients() || slot_async(),
            [&] { return ds_collect_plain_pressure(device); },
            [&] {
                auto rc = cudaDeviceGetDefaultMemPool(&pool, device);
                return rc == cudaSuccess ? cudaMemPoolTrimTo(pool, 0) : rc;
            },
            [&] { return cudaMemGetInfo(free_bytes, &total); }));
    }
    auto restore = cudaSetDevice(old);
    if (e == cudaSuccess) e = restore;
    return e == cudaSuccess ? 1 : -int(e);
}
extern "C" int ds_slot_pool_configure(int device) { return configure_slot_pool(device); }
extern "C" void ds_slot_free(int device, void *slot);
extern "C" int ds_slot_try_alloc(int device, void **slot, size_t bytes, bool *malloc_oom) {
    *malloc_oom = false;
    if (slot_async()) {
        if (int status = configure_slot_pool(device)) return status;
    }
    int old;
    CHECK(cudaGetDevice(&old));
    CHECK(cudaSetDevice(device));
    void *allocation = nullptr;
    cudaError_t status;
    if (slot_async() && ds_async_transients()) {
        status = ds_pool_alloc(device, &allocation, bytes, malloc_oom);
    } else {
        status = slot_async() ? cudaMallocAsync(&allocation, bytes, ds_stream()) : cudaMalloc(&allocation, bytes);
        *malloc_oom = status == cudaErrorMemoryAllocation;
    }
    // The target and caller may have different current contexts. Consume a
    // matching allocator OOM where it occurred, before restoring the caller.
    if (*malloc_oom && cudaPeekAtLastError() == status) cudaGetLastError();
    auto restore = cudaSetDevice(old);
    if (restore != cudaSuccess) {
        *malloc_oom = false;
        if (allocation && status == cudaSuccess) ds_slot_free(device, allocation);
        return int(restore);
    }
    if (status == cudaSuccess) *slot = allocation;
    return int(status);
}
extern "C" int ds_slot_alloc(int device, void **slot, size_t bytes) {
    bool malloc_oom;
    return ds_slot_try_alloc(device, slot, bytes, &malloc_oom);
}
// `DS4_SLOT_FREE_ALL=1`: an evicted slot may still be read by the other GPU
// (peer copies, shard building) or a side stream joined only to its own
// legacy stream. Free it on a side stream ordered after both devices' queued
// work; under memory pressure the pool returns freed memory to the driver
// and a late reader faulted (Xid 31 FAULT_PDE during 6 x 400k prompts).
static bool slot_free_all() {
    static const bool on = [] {
        const char *v = std::getenv("DS4_SLOT_FREE_ALL");
        return v && v[0] == '1';
    }();
    return on;
}
extern "C" void ds_slot_free(int device, void *slot) {
    if (!slot) return;
    if (!slot_async()) return ds_moe_free(device, slot);
    if (ds_track_streams()) return ds_pool_free(device, slot);
    int old;
    if (cudaGetDevice(&old) != cudaSuccess) return;
    if (cudaSetDevice(device) != cudaSuccess) { cudaSetDevice(old); return; }
    cudaStream_t s = ds_stream();
    int count = 0;
    if (slot_free_all() && cudaGetDeviceCount(&count) == cudaSuccess && count >= 2 && device < 16) {
        static cudaStream_t side[16] = {};
        if (!side[device]) ds_create_stream(&side[device], cudaStreamNonBlocking);
        cudaEvent_t e;
        if (side[device] && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess) {
            cudaEventRecord(e, ds_stream());
            cudaStreamWaitEvent(side[device], e, 0);
            cudaEventDestroy(e);
            for (int other = 0; other < count && other < 16; ++other) {
                if (other == device) continue;
                int can = 0;
                if (cudaDeviceCanAccessPeer(&can, device, other) != cudaSuccess || !can) { cudaGetLastError(); continue; }
                if (cudaSetDevice(other) == cudaSuccess &&
                    cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess) {
                    cudaEventRecord(e, ds_stream());
                    cudaSetDevice(device);
                    cudaStreamWaitEvent(side[device], e, 0);
                    cudaEventDestroy(e);
                }
                cudaSetDevice(device);
            }
            s = side[device];
        }
    }
    cudaFreeAsync(slot, s);
    cudaGetLastError();
    cudaSetDevice(old);
}
extern "C" void ds_slot_free_batch(int device, void *const *slots, size_t count) {
    if (!slots || count == 0) return;
    if (slot_async() && ds_track_streams()) {
        // One reader snapshot fences every allocation in this eviction batch.
        // This is equivalent to ds_slot_free per pointer, but avoids repeating
        // the cross-device stream/event join for each evicted expert.
        ds_pool_free_batch(device, slots, count);
        return;
    }
    for (size_t i = 0; i < count; ++i) ds_slot_free(device, slots[i]);
}


// The public part array is w1/w3/w2, followed by each matching scale pair.
// Safetensors groups the three trellises and all six scales in w1/w2/w3 order.
// Coalesce adjacent extents only; independently allocated inputs work too.
extern "C" int ds_moe_upload_parts(char *slot, const void *const *parts, int coalesce) {
    constexpr int indices[] = {0, 2, 1, 3, 4, 7, 8, 5, 6};
    constexpr size_t sizes[] = {TRELLIS, TRELLIS, TRELLIS, H*2, I*2, I*2, H*2, H*2, I*2};
    size_t offset = 0;
    for (int p = 0; p < 9;) {
        const void *src = parts[indices[p]];
        size_t bytes = sizes[p++];
        while (coalesce && p < 9 &&
               reinterpret_cast<uintptr_t>(src) + bytes == reinterpret_cast<uintptr_t>(parts[indices[p]]))
            bytes += sizes[p++];
        CHECK(cudaMemcpy(slot + offset, src, bytes, cudaMemcpyHostToDevice));
        offset += bytes;
    }
    return 0;
}

// Pinned double buffer for full-slot uploads during prompts: the host fills one
// slab from several threads while the DMA of the previous slab is in flight.
// Slab bytes are identical to ds_moe_upload_parts' layout.
struct FullUploads {
    char *slab[2]{};
    cudaEvent_t ready[2]{};
    unsigned next = 0;
    ~FullUploads() {
        for (int i = 0; i < 2; ++i) {
            if (ready[i]) { cudaEventSynchronize(ready[i]); cudaEventDestroy(ready[i]); }
            if (slab[i]) cudaFreeHost(slab[i]);
        }
    }
};

extern "C" void ds_moe_free_full_uploads(int device, FullUploads *uploads) {
    if (uploads) { cudaSetDevice(device); delete uploads; }
}

extern "C" int ds_moe_stage_full_begin(FullUploads **state, char **slab) {
    if (!state || !slab) return int(cudaErrorInvalidValue);
    if (!*state) {
        auto *created = new (std::nothrow) FullUploads{};
        if (!created) return int(cudaErrorMemoryAllocation);
        for (int i = 0; i < 2; ++i) {
            auto status = cudaMallocHost(&created->slab[i], EXPERT);
            if (status == cudaSuccess) status = cudaEventCreateWithFlags(&created->ready[i], cudaEventDisableTiming);
            if (status != cudaSuccess) { delete created; return int(status); }
        }
        *state = created;
    }
    auto &work = **state;
    const int i = work.next % 2;
    CHECK(cudaEventSynchronize(work.ready[i]));
    *slab = work.slab[i];
    return 0;
}

// Units: each trellis in 16 chunks, then the six scale vectors; piece p copies
// the units congruent to p modulo pieces.
extern "C" void ds_moe_stage_full_fill(char *slab, const void *const *parts, int piece, int pieces) {
    constexpr int indices[] = {0, 2, 1, 3, 4, 7, 8, 5, 6};
    constexpr size_t sizes[] = {TRELLIS, TRELLIS, TRELLIS, H*2, I*2, I*2, H*2, H*2, I*2};
    constexpr int chunks = 16;
    constexpr size_t chunk = (TRELLIS + chunks - 1) / chunks;
    size_t offsets[9];
    offsets[0] = 0;
    for (int p = 1; p < 9; ++p) offsets[p] = offsets[p - 1] + sizes[p - 1];
    const int units = 3 * chunks + 6;
    for (int u = piece; u < units; u += pieces) {
        if (u < 3 * chunks) {
            int p = u / chunks, c = u % chunks;
            size_t b = size_t(c) * chunk, n = std::min(chunk, TRELLIS - std::min(b, TRELLIS));
            if (n) std::memcpy(slab + offsets[p] + b, static_cast<const char *>(parts[indices[p]]) + b, n);
        } else {
            int p = 3 + (u - 3 * chunks);
            std::memcpy(slab + offsets[p], parts[indices[p]], sizes[p]);
        }
    }
}

extern "C" int ds_moe_stage_full_commit(FullUploads *state, void *slot) {
    if (!state || !slot) return int(cudaErrorInvalidValue);
    auto &work = *state;
    const int i = work.next++ % 2;
    CHECK(cudaMemcpyAsync(slot, work.slab[i], EXPERT, cudaMemcpyHostToDevice, ds_stream()));
    auto recorded = cudaEventRecord(work.ready[i], ds_stream());
    if (recorded != cudaSuccess) cudaStreamSynchronize(nullptr);
    return int(recorded);
}

// Pinned, portable, mapped host memory for cold experts: kernels on either
// GPU read it over PCIe through UVA; nothing is uploaded per chunk.
extern "C" int ds_cold_alloc(size_t bytes, void **ptr) {
    // Portable but not mapped: the cold experts are only DMA sources now, and
    // mapping ~60 GB into both GPUs' address spaces is unnecessary.
    return int(cudaHostAlloc(ptr, bytes, cudaHostAllocPortable));
}
extern "C" void ds_cold_free(void *ptr) {
    if (ptr) cudaFreeHost(ptr);
}

// Cold experts already sit in pinned host memory: one async DMA into the slot.
extern "C" int ds_moe_copy_h2d_async(void *dst, const void *src, size_t bytes) {
    return int(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, ds_stream()));
}

extern "C" int ds_moe_upload(char *slot, const void *const *parts) {
    return ds_moe_upload_parts(slot, parts, 1);
}

// Device-resident mirror of the full-slot table (expert key -> slot pointer),
// kept in step with DeviceCache on the null stream so GPU-side dispatch can
// resolve experts without the host. Updates are tiny kernels, not copies, so
// they need no pinned memory and no host synchronization.
__global__ void slot_table_set(unsigned long long *table, int index, unsigned long long value) {
    table[index] = value;
}

extern "C" int ds_slot_table_alloc(int device, int entries, void **table) {
    int old;
    CHECK(cudaGetDevice(&old));
    CHECK(cudaSetDevice(device));
    void *tmp = nullptr;
    auto rc = cudaMalloc(&tmp, size_t(entries) * sizeof(unsigned long long));
    if (rc == cudaSuccess) rc = cudaMemset(tmp, 0, size_t(entries) * sizeof(unsigned long long));
    if (rc == cudaSuccess) *table = tmp;
    else if (tmp) cudaFree(tmp);
    cudaSetDevice(old);
    return int(rc);
}

extern "C" void ds_slot_table_free(int device, void *table) {
    if (!table) return;
    int old;
    if (cudaGetDevice(&old) != cudaSuccess) return;
    if (cudaSetDevice(device) == cudaSuccess) cudaFree(table);
    cudaSetDevice(old);
}

// Current device must be `device` (the cache's own thread sets it).
extern "C" int ds_slot_table_set(void *table, int index, unsigned long long value) {
    slot_table_set<<<1, 1, 0, ds_stream()>>>(static_cast<unsigned long long *>(table), index, value);
    return int(cudaGetLastError());
}

// `DS4_SLOT_TABLE_BATCH=1`: a decode layer's slot-table updates (evictions
// to 0, uploads to the new slot) in one launch instead of one each. Applied
// in order by one thread, so the final table equals the per-update launches.
struct SlotTableUpdates {
    int n;
    int index[30];
    unsigned long long value[30];
};
__global__ void slot_table_set_many(unsigned long long *table, SlotTableUpdates u) {
    for (int i = 0; i < u.n; ++i) table[u.index[i]] = u.value[i];
}
// Current device must own `table` (as for ds_slot_table_set).
extern "C" int ds_slot_table_set_many(void *table, const int *index, const unsigned long long *value, int n) {
    for (int at = 0; at < n; at += 30) {
        SlotTableUpdates u{};
        u.n = n - at < 30 ? n - at : 30;
        for (int i = 0; i < u.n; ++i) {
            u.index[i] = index[at + i];
            u.value[i] = value[at + i];
        }
        slot_table_set_many<<<1, 1, 0, ds_stream()>>>(static_cast<unsigned long long *>(table), u);
        auto rc = cudaGetLastError();
        if (rc != cudaSuccess) return int(rc);
    }
    return 0;
}

extern "C" int ds_slot_table_read(int device, const void *table, int entries, unsigned long long *host) {
    int old;
    CHECK(cudaGetDevice(&old));
    CHECK(cudaSetDevice(device));
    auto rc = cudaMemcpy(host, table, size_t(entries) * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    cudaSetDevice(old);
    return int(rc);
}

// Device-side decode descriptor build: from per-token (expert, weight) pairs
// and the slot table, produce the expert-major RoutedRow list and the Job
// list exactly as the host path does (stable counting sort by expert, rank =
// number of the token's experts with a lower index, jobs of `job_size` rows
// per expert, weights rounded through f16). One block; thread e owns expert e.
// Owner share rule: div > 0: the owner keeps e % div == 0; div < 0: the owner
// keeps e % -div != 0 (an owner-heavier split, `DS4_OWNER_INVERT`).
__device__ __forceinline__ bool owner_expert(int e, int div) {
    return div > 0 ? (e % div == 0) : (e % (-div) != 0);
}
// `parity` -1 takes every expert, 0/1 only experts with that parity (the
// expert-parallel split). `staged` numbers outputs sequentially (peer compact
// buffer) instead of token*K+rank. counts[0] = rows, counts[1] = jobs,
// counts[2] = routes whose expert has no slot.
template <int E, int K>
__global__ void build_decode_descriptors(const float *packed, int batch, const unsigned long long *slots,
                                         int parity, int div, int staged, int job_size, Job *jobs,
                                         RoutedRow *rows, int *counts, int max_jobs, int max_rows,
                                         int skip_missing, int *dest) {
    __shared__ int count[E];
    __shared__ int row_off[E];
    __shared__ int job_off[E];
    __shared__ int missing;
    const int e = threadIdx.x;
    if (e == 0) missing = 0;
    int c = 0;
    // Expert e belongs to the layer owner when e % div == 0 (div 2 = the old
    // even/odd split); parity 0 = the owner's share, 1 = the peer's.
    const bool mine = parity < 0 || (owner_expert(e, div) == (parity == 0));
    if (mine)
        for (int t = 0; t < batch; ++t)
            for (int k = 0; k < K; ++k)
                if (__float_as_int(packed[(size_t(t) * K + k) * 2]) == e) ++c;
    // `skip_missing`: routes to experts without a slot are left out of the
    // lists (the host runs them after a fix-up upload) and counted instead.
    if (skip_missing && c > 0 && slots[e] == 0ull) {
        atomicAdd(&missing, c);
        c = 0;
    }
    count[e] = c;
    __syncthreads();
    // Exclusive prefix sums (serial on thread 0; E is small).
    if (e == 0) {
        int r = 0, j = 0;
        for (int i = 0; i < E; ++i) {
            row_off[i] = r; job_off[i] = j;
            r += count[i];
            j += (count[i] + job_size - 1) / job_size;
        }
        counts[0] = r; counts[1] = j;
    }
    __syncthreads();
    if (mine && c > 0) {
        const char *slot = reinterpret_cast<const char *>(slots[e]);
        if (!slot) atomicOr(&missing, 1);
        int r = row_off[e];
        for (int t = 0; t < batch; ++t) {
            for (int k = 0; k < K; ++k) {
                if (__float_as_int(packed[(size_t(t) * K + k) * 2]) != e) continue;
                // rank: this token's experts with a lower index.
                int rank = 0;
                for (int k2 = 0; k2 < K; ++k2) {
                    int e2 = __float_as_int(packed[(size_t(t) * K + k2) * 2]);
                    if (e2 < e) ++rank;
                }
                RoutedRow row;
                row.expert = slot;
                row.token = t;
                row.output = staged ? r : t * K + rank;
                row.weight = __half2float(__float2half(packed[(size_t(t) * K + k) * 2 + 1]));
                if (dest) dest[r] = t * K + rank;
                rows[r++] = row;
            }
        }
        int j = job_off[e];
        for (int start = row_off[e]; start < row_off[e] + c; start += job_size) {
            Job job;
            job.expert = slot;
            job.begin = start;
            job.count = min(job_size, row_off[e] + c - start);
            jobs[j++] = job;
        }
    }
    __syncthreads();
    if (e == 0) counts[2] = missing;
    // Padding: kernels launched with upper-bound grids read these entries.
    // Jobs with count 0 touch no rows but still load weight tiles, so they
    // need a resident slot pointer; padded rows write nowhere (output -1).
    if (max_jobs > 0 || max_rows > 0) {
        __shared__ const char *dummy;
        if (e == 0) {
            dummy = nullptr;
            for (int i = 0; i < E && !dummy; ++i) dummy = reinterpret_cast<const char *>(slots[i]);
        }
        __syncthreads();
        const int n_rows = counts[0], n_jobs = counts[1];
        for (int i = n_jobs + e; i < max_jobs; i += E) {
            Job job; job.expert = dummy; job.begin = 0; job.count = 0; jobs[i] = job;
        }
        for (int i = n_rows + e; i < max_rows; i += E) {
            RoutedRow row; row.expert = dummy; row.token = 0; row.output = -1; row.weight = 0.f; rows[i] = row;
        }
    }
}

// Same descriptors as build_decode_descriptors, faster: the routes are staged
// in shared memory once (every thread scanned them from global memory, twice)
// and the expert offsets come from a parallel block scan instead of a serial
// loop on thread 0. Profile at 6 x 400k: 20.7 us per call on the critical path.
constexpr int FAST_ROUTES = 4096;
template <int E, int K>
__global__ void __launch_bounds__(E) build_decode_descriptors_fast(const float *packed, int batch,
        const unsigned long long *slots, int parity, int div, int staged, int job_size, Job *jobs,
        RoutedRow *rows, int *counts, int max_jobs, int max_rows, int skip_missing, int *dest) {
    static_assert(E % 32 == 0 && E <= 1024, "block scan layout");
    __shared__ int ex[FAST_ROUTES];
    __shared__ float wt[FAST_ROUTES];
    __shared__ int warp_rows[E / 32], warp_jobs[E / 32];
    __shared__ int missing, total_rows, total_jobs;
    __shared__ const char *dummy;
    const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
    const int n = batch * K;
    for (int i = e; i < n; i += E) {
        ex[i] = __float_as_int(packed[size_t(i) * 2]);
        wt[i] = packed[size_t(i) * 2 + 1];
    }
    if (e == 0) { missing = 0; dummy = nullptr; }
    __syncthreads();
    const bool mine = parity < 0 || (owner_expert(e, div) == (parity == 0));
    int c = 0;
    if (mine)
        for (int i = 0; i < n; ++i) c += ex[i] == e;
    const unsigned long long my_slot = slots[e];
    if (skip_missing && c > 0 && my_slot == 0ull) {
        atomicAdd(&missing, c);
        c = 0;
    }
    const int nj = (c + job_size - 1) / job_size;
    // Inclusive warp scans, then the warp totals.
    int r_inc = c, j_inc = nj;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int r = __shfl_up_sync(0xffffffffu, r_inc, o), j = __shfl_up_sync(0xffffffffu, j_inc, o);
        if (lane >= o) { r_inc += r; j_inc += j; }
    }
    if (lane == 31) { warp_rows[warp] = r_inc; warp_jobs[warp] = j_inc; }
    __syncthreads();
    if (warp == 0) {
        int r = lane < E / 32 ? warp_rows[lane] : 0, j = lane < E / 32 ? warp_jobs[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int r2 = __shfl_up_sync(0xffffffffu, r, o), j2 = __shfl_up_sync(0xffffffffu, j, o);
            if (lane >= o) { r += r2; j += j2; }
        }
        if (lane < E / 32) { warp_rows[lane] = r; warp_jobs[lane] = j; }
        if (lane == E / 32 - 1) { total_rows = r; total_jobs = j; }
    }
    __syncthreads();
    const int row_off = r_inc - c + (warp ? warp_rows[warp - 1] : 0);
    const int job_off = j_inc - nj + (warp ? warp_jobs[warp - 1] : 0);
    if (e == 0) { counts[0] = total_rows; counts[1] = total_jobs; }
    if (mine && c > 0) {
        const char *slot = reinterpret_cast<const char *>(my_slot);
        if (!slot) atomicOr(&missing, 1);
        int r = row_off;
        for (int i = 0; i < n; ++i) {
            if (ex[i] != e) continue;
            const int t = i / K;
            int rank = 0;
#pragma unroll
            for (int k2 = 0; k2 < K; ++k2) rank += ex[t * K + k2] < e;
            RoutedRow row;
            row.expert = slot;
            row.token = t;
            row.output = staged ? r : t * K + rank;
            row.weight = __half2float(__float2half(wt[i]));
            if (dest) dest[r] = t * K + rank;
            rows[r++] = row;
        }
        int j = job_off;
        for (int start = row_off; start < row_off + c; start += job_size) {
            Job job;
            job.expert = slot;
            job.begin = start;
            job.count = min(job_size, row_off + c - start);
            jobs[j++] = job;
        }
    }
    // First resident slot for the padding (lowest expert index, as before).
    if (max_jobs > 0 || max_rows > 0) {
        const unsigned ballot = __ballot_sync(0xffffffffu, my_slot != 0ull);
        __shared__ int first_warp_slot[E / 32];
        if (lane == 0) first_warp_slot[warp] = ballot ? warp * 32 + __ffs(ballot) - 1 : -1;
        __syncthreads();
        if (e == 0) {
            for (int w = 0; w < E / 32; ++w)
                if (first_warp_slot[w] >= 0) { dummy = reinterpret_cast<const char *>(slots[first_warp_slot[w]]); break; }
        }
    }
    __syncthreads();
    if (e == 0) counts[2] = missing;
    if (max_jobs > 0 || max_rows > 0) {
        for (int i = total_jobs + e; i < max_jobs; i += E) {
            Job job; job.expert = dummy; job.begin = 0; job.count = 0; jobs[i] = job;
        }
        for (int i = total_rows + e; i < max_rows; i += E) {
            RoutedRow row; row.expert = dummy; row.token = 0; row.output = -1; row.weight = 0.f; rows[i] = row;
        }
    }
}

static bool fast_build() {
    static const bool on = [] {
        const char *v = std::getenv("DS4_FAST_BUILD");
        return v && v[0] == '1';
    }();
    return on;
}

extern "C" int ds_moe_build_decode(const float *packed, int batch, int experts, int top_k,
                                   const void *slots, int parity, int div, int staged, int job_size,
                                   void *jobs, void *rows, int *counts, int max_jobs, int max_rows,
                                   int skip_missing, int *dest) {
    if (!packed || !slots || !jobs || !rows || !counts || batch <= 0 || div == 0) return int(cudaErrorInvalidValue);
    if (experts == 384 && top_k == 6 && fast_build() && batch * 6 <= FAST_ROUTES)
        build_decode_descriptors_fast<384, 6><<<1, 384, 0, ds_stream()>>>(packed, batch,
            static_cast<const unsigned long long *>(slots), parity, div, staged, job_size,
            static_cast<Job *>(jobs), static_cast<RoutedRow *>(rows), counts, max_jobs, max_rows, skip_missing, dest);
    else if (experts == 384 && top_k == 6)
        build_decode_descriptors<384, 6><<<1, 384, 0, ds_stream()>>>(packed, batch,
            static_cast<const unsigned long long *>(slots), parity, div, staged, job_size,
            static_cast<Job *>(jobs), static_cast<RoutedRow *>(rows), counts, max_jobs, max_rows, skip_missing, dest);
    else
        return int(cudaErrorInvalidValue);
    return int(cudaGetLastError());
}

// Run the fused decode FFN over descriptors that already live on this device
// (built by build_decode_descriptors and padded to max_jobs/max_rows). The
// scratch holds partials/intermediates for max_rows rows; descriptor storage
// is the caller's. Padded jobs do no row work; padded rows do not write.
extern "C" int ds_moe_run_resident(void **scratch, size_t *scratch_bytes, const void *device_jobs,
                                   int max_jobs, const void *device_rows, int max_rows,
                                   const float *x, float *weighted, int mcg, int splits, int fused) {
    if (splits != 2 && splits != 8) return int(cudaErrorInvalidValue);
    if (max_jobs <= 0 || max_rows <= 0 || !device_jobs || !device_rows) return int(cudaErrorInvalidValue);
    if (!fused || fused == 3) return int(cudaErrorNotSupported);
    size_t partial_size = size_t(max_rows) * H * splits * sizeof(float);
    size_t inter_size = size_t(max_rows) * I * sizeof(float);
    size_t rotated_size = size_t(max_rows) * H * sizeof(half);
    size_t size = partial_size + 2 * inter_size + rotated_size;
    if (*scratch_bytes < size) {
        if (*scratch) {
            ds_moe_graph_release(*scratch);
            { int dev = 0; CHECK(cudaGetDevice(&dev)); ds_free(dev, *scratch); }
        }
        *scratch = nullptr;
        *scratch_bytes = 0;
        CHECK(cudaMalloc(scratch, size));
        *scratch_bytes = size;
    }
    char *base = static_cast<char *>(*scratch);
    float *partial = reinterpret_cast<float *>(base);
    // Like ds_moe_run_dev: the fused kernels take the start of the contiguous
    // gate/up/rotated region as their half-precision work buffer (the paired
    // rotate writes 2 * rows * H halves).
    half *rotated = reinterpret_cast<half *>(base + partial_size);
    auto jobs = static_cast<const Job *>(device_jobs);
    auto rows = static_cast<const RoutedRow *>(device_rows);
    auto launch = mcg ? (fused == 2 ? launch_fused<true, true> : launch_fused<true, false>)
                      : (fused == 2 ? launch_fused<false, true> : launch_fused<false, false>);
    launch(jobs, rows, max_jobs, max_rows, splits, x, rotated, partial, weighted, nullptr);
    return int(cudaGetLastError());
}

// GPU router for prompt chunks: per token, the checkpoint's top-k over
// score = sqrt(max(l,0) + log1p(exp(-|l|))) + bias with the CPU path's order
// (strictly greater replaces; equal scores keep the lower expert first) and
// weights 1.5*score/sum(scores)+1e-20 summed in rank order. One warp per
// token. Output: per token K pairs (expert bits as float, weight).
template <int E, int K>
__global__ void route_topk_kernel(const float *logits, const float *bias, int batch, float *out) {
    const int warps = blockDim.x / 32;
    const int token = blockIdx.x * warps + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (token >= batch) return;
    const float *row = logits + size_t(token) * E;
    float tc[K], ts[K];
    int te[K];
#pragma unroll
    for (int k = 0; k < K; ++k) { tc[k] = -INFINITY; ts[k] = 0.f; te[k] = 0x7fffffff; }
    for (int e = lane; e < E; e += 32) {
        float l = row[e];
        float score = sqrtf(fmaxf(l, 0.f) + log1pf(expf(-fabsf(l))));
        float corrected = score + bias[e];
        if (corrected > tc[K - 1]) {
            int i = K - 1;
            while (i != 0 && corrected > tc[i - 1]) { tc[i] = tc[i - 1]; ts[i] = ts[i - 1]; te[i] = te[i - 1]; --i; }
            tc[i] = corrected; ts[i] = score; te[i] = e;
        }
    }
    float ws[K];
    int we[K];
#pragma unroll
    for (int k = 0; k < K; ++k) {
        float c = tc[0], sc = ts[0];
        int e = te[0];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float oc = __shfl_xor_sync(0xffffffffu, c, off);
            float osc = __shfl_xor_sync(0xffffffffu, sc, off);
            int oe = __shfl_xor_sync(0xffffffffu, e, off);
            if (oc > c || (oc == c && oe < e)) { c = oc; sc = osc; e = oe; }
        }
        // The lane holding the winner pops it from its sorted list.
        if (te[0] == e && tc[0] == c) {
#pragma unroll
            for (int i = 0; i < K - 1; ++i) { tc[i] = tc[i + 1]; ts[i] = ts[i + 1]; te[i] = te[i + 1]; }
            tc[K - 1] = -INFINITY; ts[K - 1] = 0.f; te[K - 1] = 0x7fffffff;
        }
        ws[k] = sc; we[k] = e;
    }
    if (lane == 0) {
        float norm = 0.f;
#pragma unroll
        for (int k = 0; k < K; ++k) norm += ws[k];
        norm += 1e-20f;
        float *dst = out + size_t(token) * K * 2;
#pragma unroll
        for (int k = 0; k < K; ++k) {
            dst[2 * k] = __int_as_float(we[k]);
            dst[2 * k + 1] = 1.5f * ws[k] / norm;
        }
    }
}

extern "C" int ds_moe_route_topk(const float *logits, const float *bias, int batch, int experts, int top_k,
                                 float *out) {
    if (!logits || !bias || !out || batch <= 0) return int(cudaErrorInvalidValue);
    constexpr int threads = 256, warps = threads / 32;
    const int blocks = (batch + warps - 1) / warps;
    if (experts == 384 && top_k == 6)
        route_topk_kernel<384, 6><<<blocks, threads, 0, ds_stream()>>>(logits, bias, batch, out);
    else
        return int(cudaErrorInvalidValue);
    return int(cudaGetLastError());
}

// Queue the small router read before launching the shared expert branch. The
// host then waits just for these logits and ranks them during the shared GEMMs.
extern "C" int ds_moe_router_start(float **host, size_t *capacity, cudaEvent_t *ready,
                                   const float *logits, size_t count) {
    if (!*ready) CHECK(cudaEventCreateWithFlags(ready, cudaEventDisableTiming));
    if (*capacity < count) {
        if (*host) {
            CHECK(cudaEventSynchronize(*ready));
            CHECK(cudaFreeHost(*host));
            *host = nullptr;
            *capacity = 0;
        }
        CHECK(cudaMallocHost(host, count * sizeof(float)));
        *capacity = count;
    }
    CHECK(cudaMemcpyAsync(*host, logits, count * sizeof(float), cudaMemcpyDeviceToHost, ds_stream()));
    CHECK(cudaEventRecord(*ready, ds_stream()));
    return 0;
}
extern "C" int ds_moe_router_wait(cudaEvent_t ready) { return int(cudaEventSynchronize(ready)); }
extern "C" void ds_moe_router_free(int device, float *host, cudaEvent_t ready) {
    if (!ready && !host) return;
    int old;
    if (cudaGetDevice(&old) != cudaSuccess || cudaSetDevice(device) != cudaSuccess) return;
    if (ready) cudaEventSynchronize(ready);
    if (host) cudaFreeHost(host);
    if (ready) cudaEventDestroy(ready);
    cudaSetDevice(old);
}

extern "C" int ds_moe_shared_swiglu(float *gate, const float *up, size_t count) {
    shared_swiglu<<<(count + 255) / 256, 256, 0, ds_stream()>>>(gate, up, count);
    return int(cudaGetLastError());
}
extern "C" int ds_moe_finish(const float *routed, float *shared_out, size_t count, int top_k) {
    if (top_k == 3)
        finish<3><<<(count + 255) / 256, 256, 0, ds_stream()>>>(routed, shared_out, count);
    else if (top_k == 6)
        finish<6><<<(count + 255) / 256, 256, 0, ds_stream()>>>(routed, shared_out, count);
    else
        return int(cudaErrorInvalidValue);
    return int(cudaGetLastError());
}

// Only the job and route descriptors cross PCIe. Input, rotated activations,
// split-K partials and weighted outputs stay on the current GPU. The next
// group also uses the default stream, including uploads into reused slots.
// fp32 -> half on the null stream (the activation an S8B prompt group would
// round anyway; staged to the peer at half the bytes).
__global__ void f32_to_half_kernel(const float *src, half *dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}
extern "C" int ds_f32_to_half(const float *src, void *dst, size_t n) {
    if (!src || !dst || !n) return int(cudaErrorInvalidValue);
    f32_to_half_kernel<<<unsigned((n + 255) / 256), 256, 0, ds_stream()>>>(src, static_cast<half *>(dst), n);
    return int(cudaGetLastError());
}
extern "C" int ds_moe_run_dev(void **scratch, size_t *scratch_bytes, const Job *jobs, int n_jobs,
                              const RoutedRow *routes, int rows, const float *x, float *weighted,
                              int mcg, int splits, int inline_metadata, int fused, int use_graph,
                              int x_half) {
    if (x_half && fused != 3) return int(cudaErrorInvalidValue);
    // Verifying several positions must use the same K-reduction boundaries as
    // serial decoding, even if the block touches 32 or more distinct experts.
    if (splits != 2 && splits != 8) return int(cudaErrorInvalidValue);
    if (n_jobs <= 0 || n_jobs > rows) return int(cudaErrorInvalidValue);
    if (fused == 3) {
#ifdef DS4_RECIPE_PREFILL
        if (mcg) return int(cudaErrorInvalidValue);
        return ds_recipe_group(scratch, scratch_bytes, jobs, n_jobs, routes, rows, x, x_half, weighted);
#else
        return int(cudaErrorNotSupported);
#endif
    }
    size_t partial_size = size_t(rows) * H * splits * sizeof(float);
    size_t inter_size = size_t(rows) * I * sizeof(float);
    size_t rotated_size = size_t(rows) * H * sizeof(half);
    size_t jobs_size = size_t(n_jobs) * sizeof(Job);
    size_t meta_size = jobs_size + size_t(rows) * sizeof(RoutedRow);
    size_t size = partial_size + 2 * inter_size + rotated_size + meta_size;
    if (*scratch_bytes < size) {
        if (*scratch) {
            ds_moe_graph_release(*scratch);
            { int dev = 0; CHECK(cudaGetDevice(&dev)); ds_free(dev, *scratch); }
        }
        *scratch = nullptr;
        *scratch_bytes = 0;
        CHECK(cudaMalloc(scratch, size));
        *scratch_bytes = size;
    }
    char *scratch_base = static_cast<char *>(*scratch);
    char *base = scratch_base;
    float *partial = reinterpret_cast<float *>(base);
    base += partial_size;
    float *gate = reinterpret_cast<float *>(base);
    base += inter_size;
    float *up = reinterpret_cast<float *>(base);
    base += inter_size;
    half *rotated = reinterpret_cast<half *>(base);
    base += rotated_size;
    Job *device_jobs = reinterpret_cast<Job *>(base);
    auto device_rows = reinterpret_cast<RoutedRow *>(base + jobs_size);
    if (use_graph && rows <= 64) {
        int device = 0;
        CHECK(cudaGetDevice(&device));
        int graph_status = graph_run(*scratch, device, jobs, n_jobs, routes, rows, x, weighted,
                                     mcg, splits, fused, scratch_base, partial_size, inter_size,
                                     rotated_size, meta_size);
        if (graph_status == 0) return 0;
        if (graph_status != -1) return graph_status;
        // A busy graph keeps its metadata pinned until its completion event.
        // Use the existing eager path rather than waiting for it on the host.
    }
    // Wide groups (concurrent verification) pass up to 256 descriptors as a
    // 10 KiB kernel parameter instead of a synchronous copy that drains the stream.
    static const bool wide_inline = [] {
        const char *v = std::getenv("DS4_MOE_INLINE_WIDE");
        return !v || v[0] != '0';
    }();
    if (inline_metadata && (rows <= 64 || (wide_inline && rows <= 256))) {
        if (rows <= 8)
            stage_descriptors<8>(jobs, n_jobs, routes, rows, device_jobs, device_rows);
        else if (rows <= 64)
            stage_descriptors<64>(jobs, n_jobs, routes, rows, device_jobs, device_rows);
        else
            stage_descriptors<256>(jobs, n_jobs, routes, rows, device_jobs, device_rows);
        CHECK(cudaGetLastError());
    } else {
        CHECK(cudaMemcpy(device_jobs, jobs, jobs_size, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(device_rows, routes, size_t(rows) * sizeof(RoutedRow), cudaMemcpyHostToDevice));
    }
    if (fused) {
        half *work = reinterpret_cast<half *>(gate);
        // Mode 1 is the original fused reference, 2 packs codebook arithmetic by pairs.
        auto launch = mcg ? (fused == 2 ? launch_fused<true,true> : launch_fused<true,false>)
                          : (fused == 2 ? launch_fused<false,true> : launch_fused<false,false>);
        launch(device_jobs, device_rows, n_jobs, rows, splits, x, work, partial, weighted, nullptr);
    } else if (mcg)
        launch_ffn<true>(device_jobs, device_rows, n_jobs, rows, splits, x, rotated, partial, gate, up, weighted);
    else
        launch_ffn<false>(device_jobs, device_rows, n_jobs, rows, splits, x, rotated, partial, gate, up, weighted);
    return int(cudaGetLastError());
}

// Host ABI used by the standalone matrix-reconstruction diagnostic. Identity
// gather/scatter and a unit weight expose a plain expert output for each input.
extern "C" int ds_moe_run(void **scratch, size_t *scratch_bytes, const Job *jobs, int n_jobs,
                          const char *const *experts, const float *x, float *y, int rows) {
    std::vector<RoutedRow> routes(rows);
    for (int i = 0; i < rows; ++i)
        routes[i] = {experts[i], i, i, 1.f};
    struct Allocation {
        float *ptr = nullptr;
        ~Allocation() { if (ptr) cudaFree(ptr); }
    } io;
    size_t count = size_t(rows) * H;
    CHECK(cudaMalloc(&io.ptr, 2 * count * sizeof(float)));
    CHECK(cudaMemcpy(io.ptr, x, count * sizeof(float), cudaMemcpyHostToDevice));
    int code = ds_moe_run_dev(scratch, scratch_bytes, jobs, n_jobs, routes.data(), rows,
                              io.ptr, io.ptr + count, 0, n_jobs < 32 ? 8 : 2, 1, 0, 0, 0);
    if (code)
        return code;
    return int(cudaMemcpy(y, io.ptr + count, count * sizeof(float), cudaMemcpyDeviceToHost));
}

// The primary stream owns the activation pool. Record readiness before the
// shared branch so the second card can begin immediately once routes arrive.
struct PeerEvents {
    int primary, peer;
    cudaEvent_t ready = nullptr, done = nullptr;
    float *staging = nullptr;
    size_t capacity = 0;
    // Packed routes mirrored to the peer for the device-side descriptor build.
    float *routes = nullptr;
    size_t routes_capacity = 0;
    // Per-token reduction metadata: on the peer (row offsets + ids), on the
    // primary (destination slot per token + slots to zero).
    int *peer_meta = nullptr; size_t peer_meta_capacity = 0;
    int *primary_meta = nullptr; size_t primary_meta_capacity = 0;
    // Transfer stream on the primary for the collect copy: when the caller has
    // marked the compact buffer free (`ds_moe_peer_mark_compact`) the peer's
    // results cross while the primary's own expert kernels still run.
    cudaStream_t xfer = nullptr;
    cudaEvent_t compact_ready = nullptr, copied = nullptr;
    bool compact_marked = false;
    // Early x staging (`DS4_EARLY_STAGE`): the half-precision activation goes
    // to the peer right after the link opens, into its own buffer; the next
    // `ds_moe_peer_stage_bytes` of the same bytes only sizes the output.
    void *x_early = nullptr;
    size_t x_early_capacity = 0, x_early_bytes = 0;
    const void *x_early_src = nullptr;
    // `DS4_STAGE_STREAM=1`: the early copy runs on its own non-blocking peer
    // stream, ordered by events. A peer copy on the peer's legacy null stream
    // also held back the primary's null stream until it finished.
    cudaStream_t x_stream = nullptr;
    cudaEvent_t x_src_ready = nullptr, x_free = nullptr, x_staged = nullptr;
    // `DS4_COLLECT_SLICES=n`: the peer reduces its sums in n token slices
    // (event per slice), the transfer stream copies each slice as soon as it
    // is reduced, and the primary finishes each slice as soon as it lands.
    int slices = 0, slice_tokens = 0;
    cudaEvent_t reduced[8] = {}, landed[8] = {};
};

// Called on the primary right after the compact buffer is taken from the
// pool and before this layer's expert kernels are enqueued: the null stream
// at this point covers every earlier use of that memory.
extern "C" int ds_moe_peer_mark_compact(PeerEvents *p) {
    if (!p) return int(cudaErrorInvalidValue);
    static const bool on = [] { const char *v = std::getenv("DS4_XFER_COLLECT"); return !v || v[0] != '0'; }();
    if (!on) return 0;
    CHECK(cudaSetDevice(p->primary));
    if (!p->xfer) CHECK(ds_create_stream(&p->xfer, cudaStreamNonBlocking));
    if (!p->compact_ready) CHECK(cudaEventCreateWithFlags(&p->compact_ready, cudaEventDisableTiming));
    if (!p->copied) CHECK(cudaEventCreateWithFlags(&p->copied, cudaEventDisableTiming));
    CHECK(cudaEventRecord(p->compact_ready, ds_stream()));
    p->compact_marked = true;
    return 0;
}

// A nonblocking transfer can outlive both Rust owners following any failed
// submission (including failure to record its completion). On success the
// consuming stream or the deferred-finish guard assumes that dependency.
struct UnjoinedTransfer {
    cudaStream_t stream;
    ~UnjoinedTransfer() {
        if (!stream) return;
        auto rc = cudaStreamSynchronize(stream);
        if (rc != cudaSuccess) {
            std::fprintf(stderr, "Could not retire peer transfer (%d); terminating worker\n", int(rc));
            ds_release_trace_exit(__FILE__, __LINE__);
        }
    }
    void joined() { stream = nullptr; }
};

// The collect copy: on the transfer stream when marked (ordered after the
// peer's `done` and the compact buffer's last use), else on the null stream.
static int peer_collect_copy(PeerEvents *p, float *dst, const float *src, size_t bytes) {
    if (p->compact_marked && p->xfer) {
        p->compact_marked = false;
        CHECK(cudaStreamWaitEvent(p->xfer, p->done, 0));
        CHECK(cudaStreamWaitEvent(p->xfer, p->compact_ready, 0));
        UnjoinedTransfer transfer{p->xfer};
        CHECK(cudaMemcpyPeerAsync(dst, p->primary, src, p->peer, bytes, p->xfer));
        CHECK(cudaEventRecord(p->copied, p->xfer));
        CHECK(cudaStreamWaitEvent(ds_stream(), p->copied, 0));
        transfer.joined();
        return 0;
    }
    p->compact_marked = false;
    return int(cudaMemcpyPeerAsync(dst, p->primary, src, p->peer, bytes, ds_stream()));
}

namespace {
template<class T>
int grow_peer_buffer(PeerEvents *p, int device, T *&buffer, size_t &capacity, size_t count,
                     size_t element_bytes, size_t *needed) {
    if (capacity >= count) return 0;
    *needed = count * element_bytes;
    int old;
    CHECK(cudaGetDevice(&old));
    struct Restore { int dev; ~Restore() { cudaSetDevice(dev); } } restore{old};
    if (buffer) {
        // Prior layers can still read this storage on either GPU's compute or
        // transfer stream. Growth is the only path that drains them.
        CHECK(cudaSetDevice(p->primary)); CHECK(cudaDeviceSynchronize());
        CHECK(cudaSetDevice(p->peer)); CHECK(cudaDeviceSynchronize());
        CHECK(cudaSetDevice(device)); CHECK(cudaFree(buffer));
        buffer = nullptr; capacity = 0;
    } else { CHECK(cudaSetDevice(device)); }
    T *next = nullptr;
    CHECK(cudaMalloc(reinterpret_cast<void **>(&next), *needed));
    buffer = next; capacity = count;
    return 0;
}

size_t stage_head(const PeerEvents *p, const void *half, size_t count) {
    if (!half) return count;  // f32 elements
    if (half == p->x_early_src && count == p->x_early_bytes) return 0;
    return (count + 255) / 256 * 64;  // opaque half bytes, float-aligned output
}
// sum[t] = sum of the peer's compact rows ids[offsets[t]..offsets[t+1]) in that order.
__global__ void reduce_rows(const float *rows, const int *offsets, const int *ids, float *sum, int tokens) {
    int t = blockIdx.y, h = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tokens || h >= H) return;
    float acc = 0.f;
    for (int i = offsets[t]; i < offsets[t + 1]; ++i) acc += rows[size_t(ids[i]) * H + h];
    sum[size_t(t) * H + h] = acc;
}
// weighted[slot[t]] = sum[t] for tokens with a peer slot (slot >= 0).
// `DS4_HALF_COLLECT=1`: the peer's per-token sums cross the link as FP16
// (saturated to the FP16 range) and widen back on the primary. The primary's
// `finish` rounds the K-slot total to BF16, so the 11-bit sum rounding is far
// below the output rounding; a separate output class (quality-probed).
static int collect_slices() {
    static const int n = [] { const char *v = std::getenv("DS4_COLLECT_SLICES"); int x = v ? std::atoi(v) : 1; return x < 1 ? 1 : (x > 8 ? 8 : x); }();
    return n;
}
static bool half_collect() {
    static const bool on = [] { const char *v = std::getenv("DS4_HALF_COLLECT"); return v && v[0] == '1'; }();
    return on;
}
__global__ void reduce_rows_h(const float *rows, const int *offsets, const int *ids, __half *sum, int tokens,
                              int t0 = 0) {
    int t = t0 + blockIdx.y, h = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tokens || h >= H) return;
    float acc = 0.f;
    for (int i = offsets[t]; i < offsets[t + 1]; ++i) acc += rows[size_t(ids[i]) * H + h];
    sum[size_t(t) * H + h] = __float2half_rn(fminf(fmaxf(acc, -65504.f), 65504.f));
}
__global__ void scatter_sum_h(const __half *sum, const int *slot, float *weighted, int tokens) {
    int t = blockIdx.y, h = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tokens || h >= H || slot[t] < 0) return;
    weighted[size_t(slot[t]) * H + h] = __half2float(sum[size_t(t) * H + h]);
}
__global__ void scatter_sum(const float *sum, const int *slot, float *weighted, int tokens) {
    int t = blockIdx.y, h = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tokens || h >= H || slot[t] < 0) return;
    weighted[size_t(slot[t]) * H + h] = sum[size_t(t) * H + h];
}
__global__ void zero_slots(const int *slots, int n, float *weighted) {
    int i = blockIdx.y, h = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || h >= H) return;
    weighted[size_t(slots[i]) * H + h] = 0.f;
}
} // namespace

// Pre-reduce the peer's compact rows per token on the peer's null stream (after
// its expert kernels, before ds_moe_peer_end). offsets: tokens+1, ids: rows.
extern "C" int ds_moe_peer_reduce(PeerEvents *p, const float *peer_rows, float *peer_sum, int tokens,
                                  const int *offsets, const int *ids, int rows) {
    if (!p || !peer_rows || !peer_sum || tokens <= 0 || rows <= 0) return int(cudaErrorInvalidValue);
    struct Restore { int dev; ~Restore() { cudaSetDevice(dev); } } restore{p->primary};
    if (p->peer_meta_capacity < size_t(tokens) + 1 + size_t(rows)) return int(cudaErrorInvalidValue);
    CHECK(cudaSetDevice(p->peer));
    CHECK(cudaMemcpyAsync(p->peer_meta, offsets, (size_t(tokens) + 1) * sizeof(int), cudaMemcpyHostToDevice, ds_stream()));
    CHECK(cudaMemcpyAsync(p->peer_meta + tokens + 1, ids, size_t(rows) * sizeof(int), cudaMemcpyHostToDevice, ds_stream()));
    p->slices = 0;
    const int n = collect_slices();
    if (half_collect() && n > 1 && tokens >= 1024) {
        const int per = (tokens + n - 1) / n;
        for (int k = 0; k < n; ++k) {
            const int a = k * per, b = std::min(tokens, a + per);
            if (!p->reduced[k]) CHECK(cudaEventCreateWithFlags(&p->reduced[k], cudaEventDisableTiming));
            if (b > a)
                reduce_rows_h<<<dim3((H + 255) / 256, b - a), 256, 0, ds_stream()>>>(
                    peer_rows, p->peer_meta, p->peer_meta + tokens + 1, reinterpret_cast<__half *>(peer_sum), tokens, a);
            CHECK(cudaEventRecord(p->reduced[k], ds_stream()));
        }
        p->slices = n;
        p->slice_tokens = per;
    } else if (half_collect())
        reduce_rows_h<<<dim3((H + 255) / 256, tokens), 256, 0, ds_stream()>>>(peer_rows, p->peer_meta, p->peer_meta + tokens + 1,
                                                             reinterpret_cast<__half *>(peer_sum), tokens);
    else
        reduce_rows<<<dim3((H + 255) / 256, tokens), 256, 0, ds_stream()>>>(peer_rows, p->peer_meta, p->peer_meta + tokens + 1, peer_sum, tokens);
    return int(cudaGetLastError());
}

// After ds_moe_peer_end: copy the per-token sums to the primary and place them
// into one of each token's peer slots of `weighted`, zeroing the others.
extern "C" int ds_moe_peer_collect_reduced(PeerEvents *p, const float *peer_sum, int tokens, float *compact,
                                           const int *slot, const int *zero, int n_zero, float *weighted) {
    if (!p || !peer_sum || !compact || tokens <= 0) return int(cudaErrorInvalidValue);
    if (p->primary_meta_capacity < size_t(tokens) + size_t(n_zero)) return int(cudaErrorInvalidValue);
    CHECK(cudaSetDevice(p->primary));
    const bool h16 = half_collect();
    if (int rc = peer_collect_copy(p, compact, peer_sum, size_t(tokens) * H * (h16 ? sizeof(__half) : sizeof(float)))) return rc;
    CHECK(cudaMemcpyAsync(p->primary_meta, slot, size_t(tokens) * sizeof(int), cudaMemcpyHostToDevice, ds_stream()));
    if (n_zero > 0) {
        CHECK(cudaMemcpyAsync(p->primary_meta + tokens, zero, size_t(n_zero) * sizeof(int), cudaMemcpyHostToDevice, ds_stream()));
        zero_slots<<<dim3((H + 255) / 256, n_zero), 256, 0, ds_stream()>>>(p->primary_meta + tokens, n_zero, weighted);
        CHECK(cudaGetLastError());
    }
    if (h16)
        scatter_sum_h<<<dim3((H + 255) / 256, tokens), 256, 0, ds_stream()>>>(reinterpret_cast<const __half *>(compact), p->primary_meta, weighted, tokens);
    else
        scatter_sum<<<dim3((H + 255) / 256, tokens), 256, 0, ds_stream()>>>(compact, p->primary_meta, weighted, tokens);
    return int(cudaGetLastError());
}

// `DS4_FUSED_FINISH=1`: the peer's per-token sums go straight into `finish`.
// code[t*K+r]: 0 = this device's slot, 1 = the slot that holds the peer sum,
// 2 = another peer slot (zero). Same values in the same order as zero_slots +
// scatter_sum + finish, without writing the slots.
template <int top_k, bool h16>
__global__ void finish_peer(const float *routed, const void *peer, const unsigned char *code,
                            float *shared_out, size_t count, size_t i0 = 0,
                            __nv_bfloat16 *y16 = nullptr) {
    size_t i = i0 + size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const size_t t = i / H, h = i % H;
    const size_t base = t * top_k * H + h;
    float sum = 0.f;
#pragma unroll
    for (int r = 0; r < top_k; ++r) {
        const unsigned char c = code[t * top_k + r];
        float v;
        if (c == 0) v = routed[base + size_t(r) * H];
        else if (c == 1) v = h16 ? __half2float(static_cast<const __half *>(peer)[i])
                                 : static_cast<const float *>(peer)[i];
        else v = 0.f;
        sum = __fadd_rn(sum, v);
    }
    const __nv_bfloat16 y = __float2bfloat16_rn(__fadd_rn(sum, shared_out[i]));
    // `y16` (DS4_Y_BF16): the BF16-exact result goes to its own BF16 buffer.
    if (y16) y16[i] = y;
    else shared_out[i] = __bfloat162float(y);
}
// `DS4_DEFER_FINISH`: armed once per call by the caller; a sliced collect then
// leaves its finish slices pending and the fused residual expand that reads
// `out` runs them interleaved with its own slices (ds_moe_deferred_*).
struct DeferredFinish {
    bool armed = false, pending = false;
    const float *weighted = nullptr;
    const void *compact = nullptr;
    const unsigned char *dcode = nullptr;
    float *out = nullptr;
    int tokens = 0, top_k = 0, ns = 0, per = 0, next = 0;
    cudaEvent_t landed[8] = {};
};
static DeferredFinish deferred[16];
extern "C" void ds_moe_defer_finish_once(int dev) { if (dev >= 0 && dev < 16) deferred[dev].armed = true; }
extern "C" void ds_moe_defer_disarm(int dev) { if (dev >= 0 && dev < 16) deferred[dev].armed = false; }
// Error unwind: no future kernel may target the abandoned output. Remaining
// compact-buffer DMAs are on one transfer stream, ordered by the last event.
extern "C" void ds_moe_deferred_cancel(int dev) {
    if (dev < 0 || dev >= 16) return;
    auto &d = deferred[dev];
    d.armed = false;
    if (!d.pending) return;
    auto landed = d.landed[d.ns - 1];
    d = {};
    auto rc = cudaEventSynchronize(landed);
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "Deferred MoE finish on device %d could not retire transfers (%d); terminating worker\n",
                     dev, int(rc));
        ds_release_trace_exit(__FILE__, __LINE__);
    }
}
static int launch_finish_slice(const DeferredFinish &d, int k) {
    const int a = std::min(d.tokens, k * d.per), b = std::min(d.tokens, a + d.per);
    CHECK(cudaStreamWaitEvent(ds_stream(), d.landed[k], 0));
    if (b <= a) return 0;
    const size_t i0 = size_t(a) * H, end = size_t(b) * H;
    const unsigned blocks = unsigned((end - i0 + 255) / 256);
    if (d.top_k == 6) finish_peer<6, true><<<blocks, 256, 0, ds_stream()>>>(d.weighted, d.compact, d.dcode, d.out, end, i0);
    else finish_peer<3, true><<<blocks, 256, 0, ds_stream()>>>(d.weighted, d.compact, d.dcode, d.out, end, i0);
    return int(cudaGetLastError());
}
// 1 when `out`'s finish is pending on `dev`: slices *ns of *per tokens.
extern "C" int ds_moe_deferred_take(int dev, const float *out, int *ns, int *per) {
    if (dev < 0 || dev >= 16 || !deferred[dev].pending || deferred[dev].out != out) return 0;
    *ns = deferred[dev].ns;
    *per = deferred[dev].per;
    return 1;
}
// Queue finish slice k (in order) on the current device's null stream.
extern "C" int ds_moe_deferred_slice(int dev, int k) {
    auto &d = deferred[dev];
    if (!d.pending || k != d.next) return int(cudaErrorInvalidValue);
    if (int rc = launch_finish_slice(d, k)) return rc;
    if (++d.next == d.ns) d.pending = false;
    return 0;
}
// Queue every remaining slice (any other reader of `out` first calls this).
extern "C" int ds_moe_deferred_flush(int dev) {
    if (dev < 0 || dev >= 16) return 0;
    auto &d = deferred[dev];
    while (d.pending) {
        if (int rc = launch_finish_slice(d, d.next)) return rc;
        if (++d.next == d.ns) d.pending = false;
    }
    return 0;
}

extern "C" int ds_moe_peer_collect_finish(PeerEvents *p, const float *peer_sum, int tokens, float *compact,
                                          const unsigned char *codes, const float *weighted,
                                          float *shared_out, int top_k, __nv_bfloat16 *y16) {
    if (!p || !peer_sum || !compact || tokens <= 0) return int(cudaErrorInvalidValue);
    const size_t ncode = size_t(tokens) * top_k;
    if (p->primary_meta_capacity < (ncode + 3) / 4) return int(cudaErrorInvalidValue);
    CHECK(cudaSetDevice(p->primary));
    const bool h16 = half_collect();
    auto *dcode = reinterpret_cast<unsigned char *>(p->primary_meta);
    if (p->slices > 1 && h16 && (top_k == 6 || top_k == 3) && p->compact_marked && p->xfer) {
        // Sliced: copy slice k after the peer reduced it; finish it once landed.
        const int n = p->slices, per = p->slice_tokens;
        p->slices = 0;
        p->compact_marked = false;
        for (int k = 0; k < n; ++k)
            if (!p->landed[k]) CHECK(cudaEventCreateWithFlags(&p->landed[k], cudaEventDisableTiming));
        UnjoinedTransfer transfer{p->xfer};
        CHECK(cudaStreamWaitEvent(p->xfer, p->compact_ready, 0));
        for (int k = 0; k < n; ++k) {
            const int a = k * per, b = std::min(tokens, a + per);
            CHECK(cudaStreamWaitEvent(p->xfer, p->reduced[k], 0));
            if (b > a) {
                const size_t off = size_t(a) * H * sizeof(__half), bytes = size_t(b - a) * H * sizeof(__half);
                CHECK(cudaMemcpyPeerAsync(reinterpret_cast<char *>(compact) + off, p->primary,
                                          reinterpret_cast<const char *>(peer_sum) + off, p->peer, bytes, p->xfer));
            }
            CHECK(cudaEventRecord(p->landed[k], p->xfer));
        }
        CHECK(cudaMemcpyAsync(dcode, codes, ncode, cudaMemcpyHostToDevice, ds_stream()));
        if (p->primary >= 0 && p->primary < 16 && deferred[p->primary].armed && !y16) {
            auto &d = deferred[p->primary];
            d.armed = false;
            if (int rc = ds_moe_deferred_flush(p->primary)) return rc;
            d.weighted = weighted; d.compact = compact; d.dcode = dcode; d.out = shared_out;
            d.tokens = tokens; d.top_k = top_k; d.ns = n; d.per = per; d.next = 0;
            for (int k = 0; k < n; ++k) d.landed[k] = p->landed[k];
            d.pending = true;
            transfer.joined();
            return 0;
        }
        for (int k = 0; k < n; ++k) {
            const int a = k * per, b = std::min(tokens, a + per);
            CHECK(cudaStreamWaitEvent(ds_stream(), p->landed[k], 0));
            if (b <= a) continue;
            const size_t i0 = size_t(a) * H, end = size_t(b) * H;
            const unsigned blocks = unsigned((end - i0 + 255) / 256);
            if (top_k == 6) finish_peer<6, true><<<blocks, 256, 0, ds_stream()>>>(weighted, compact, dcode, shared_out, end, i0, y16);
            else finish_peer<3, true><<<blocks, 256, 0, ds_stream()>>>(weighted, compact, dcode, shared_out, end, i0, y16);
            CHECK(cudaGetLastError());
        }
        transfer.joined();
        return 0;
    }
    p->slices = 0;
    if (int rc = peer_collect_copy(p, compact, peer_sum, size_t(tokens) * H * (h16 ? sizeof(__half) : sizeof(float)))) return rc;
    CHECK(cudaMemcpyAsync(dcode, codes, ncode, cudaMemcpyHostToDevice, ds_stream()));
    const size_t count = size_t(tokens) * H;
    const unsigned blocks = unsigned((count + 255) / 256);
    if (top_k == 6 && h16) finish_peer<6, true><<<blocks, 256, 0, ds_stream()>>>(weighted, compact, dcode, shared_out, count, 0, y16);
    else if (top_k == 6) finish_peer<6, false><<<blocks, 256, 0, ds_stream()>>>(weighted, compact, dcode, shared_out, count, 0, y16);
    else if (top_k == 3 && h16) finish_peer<3, true><<<blocks, 256, 0, ds_stream()>>>(weighted, compact, dcode, shared_out, count, 0, y16);
    else if (top_k == 3) finish_peer<3, false><<<blocks, 256, 0, ds_stream()>>>(weighted, compact, dcode, shared_out, count, 0, y16);
    else return int(cudaErrorInvalidValue);
    return int(cudaGetLastError());
}

extern "C" void ds_moe_peer_free(PeerEvents *p) {
    if (!p) return;
    int old;
    if (cudaGetDevice(&old) == cudaSuccess) {
        cudaSetDevice(p->primary);
        if (p->staging) cudaStreamSynchronize(nullptr); // retire the return DMA
        if (p->xfer) { cudaStreamSynchronize(p->xfer); ds_destroy_stream(p->xfer); }
        if (p->compact_ready) cudaEventDestroy(p->compact_ready);
        if (p->copied) cudaEventDestroy(p->copied);
        for (auto &e : p->landed) if (e) cudaEventDestroy(e);
        if (p->ready) cudaEventDestroy(p->ready);
        if (p->x_src_ready) cudaEventDestroy(p->x_src_ready);
        cudaSetDevice(p->peer);
        if (p->done) cudaEventDestroy(p->done);
        if (p->x_stream) { cudaStreamSynchronize(p->x_stream); ds_destroy_stream(p->x_stream); }
        for (auto &e : p->reduced) if (e) cudaEventDestroy(e);
        if (p->x_free) cudaEventDestroy(p->x_free);
        if (p->x_staged) cudaEventDestroy(p->x_staged);
        if (p->x_early) cudaFree(p->x_early);
        if (p->staging) cudaFree(p->staging);
        if (p->routes) cudaFree(p->routes);
        if (p->peer_meta) cudaFree(p->peer_meta);
        cudaSetDevice(p->primary);
        if (p->primary_meta) cudaFree(p->primary_meta);
        cudaSetDevice(p->peer);
        cudaSetDevice(old);
    }
    delete p;
}

// kind matches Rust PeerStorage. Preparing never copies or dispatches; the
// early-input marker belongs to the consuming transfer, including on OOM.
extern "C" int ds_moe_peer_prepare(PeerEvents *p, int kind, const void *half, size_t count,
                                   size_t rows, size_t *needed) {
    if (!p || !needed) return int(cudaErrorInvalidValue);
    switch (kind) {
    case 0: return grow_peer_buffer(p, p->peer, p->routes, p->routes_capacity, count, sizeof(float), needed);
    case 1: return grow_peer_buffer(p, p->peer, p->x_early, p->x_early_capacity, count, 1, needed);
    case 2: return grow_peer_buffer(p, p->peer, p->staging, p->capacity,
                                   stage_head(p, half, count) + rows * H, sizeof(float), needed);
    case 3: return grow_peer_buffer(p, p->peer, p->peer_meta, p->peer_meta_capacity, count, sizeof(int), needed);
    case 4: return grow_peer_buffer(p, p->primary, p->primary_meta, p->primary_meta_capacity, count, sizeof(int), needed);
    default: return int(cudaErrorInvalidValue);
    }
}

// Copy the primary's packed routes to the peer on the peer's null stream,
// which already waits on the primary's `ready` event (recorded after the
// router kernels). Growth drains both null streams before freeing.
extern "C" int ds_moe_peer_routes(PeerEvents *p, const float *packed, size_t count, float **peer_packed) {
    struct Restore { int dev; ~Restore() { cudaSetDevice(dev); } } restore{p->primary};
    CHECK(cudaSetDevice(p->peer));
    if (p->routes_capacity < count) return int(cudaErrorInvalidValue);
    // `packed` is written by the router kernel after the link's begin event:
    // order the copy after the primary's current null-stream position.
    CHECK(cudaSetDevice(p->primary));
    CHECK(cudaEventRecord(p->ready, ds_stream()));
    CHECK(cudaSetDevice(p->peer));
    CHECK(cudaStreamWaitEvent(ds_stream(), p->ready, 0));
    CHECK(cudaMemcpyPeerAsync(p->routes, p->peer, packed, p->primary, count * sizeof(float), ds_stream()));
    *peer_packed = p->routes;
    return 0;
}

extern "C" int ds_moe_peer_begin(PeerEvents **link, int primary, int peer) {
    struct Restore { int dev; ~Restore() { cudaSetDevice(dev); } } restore{primary};
    if (!*link) {
        *link = new (std::nothrow) PeerEvents{primary, peer};
        if (!*link) return int(cudaErrorMemoryAllocation);
    }
    auto *p = *link;
    p->x_early_src = nullptr;  // an early copy is valid only within this link use
    if (!p->done) {
        int supported = 0;
        CHECK(cudaDeviceCanAccessPeer(&supported, peer, primary));
        if (!supported) return int(cudaErrorPeerAccessUnsupported);
        CHECK(cudaSetDevice(peer));
        auto enabled = cudaDeviceEnablePeerAccess(primary, 0);
        if (enabled == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        else CHECK(enabled);
        CHECK(cudaEventCreateWithFlags(&p->done, cudaEventDisableTiming));
    }
    CHECK(cudaSetDevice(primary));
    if (!p->ready) CHECK(cudaEventCreateWithFlags(&p->ready, cudaEventDisableTiming));
    CHECK(cudaEventRecord(p->ready, ds_stream()));
    CHECK(cudaSetDevice(peer));
    CHECK(cudaStreamWaitEvent(ds_stream(), p->ready, 0));
    return 0;
}

// The primary consumes the peer's disjoint output slots and can then reuse
// both tensors. Even an unsuccessful event submission must retire peer work
// before Rust drops the owning buffers or retries on this inference worker.
extern "C" int ds_moe_peer_end(PeerEvents *p) {
    auto status = cudaSetDevice(p->peer);
    if (status == cudaSuccess) status = cudaEventRecord(p->done, ds_stream());
    if (status == cudaSuccess) status = cudaSetDevice(p->primary);
    if (status == cudaSuccess) status = cudaStreamWaitEvent(ds_stream(), p->done, 0);
    if (status != cudaSuccess) {
        auto drain = cudaSetDevice(p->peer);
        if (drain == cudaSuccess) drain = cudaDeviceSynchronize();
        if (drain == cudaSuccess) drain = cudaSetDevice(p->primary);
        if (drain != cudaSuccess) {
            std::fprintf(stderr, "Could not retire peer work (%d); terminating worker\n", int(drain));
            ds_release_trace_exit(__FILE__, __LINE__);
        }
    }
    return int(status);
}

extern "C" size_t ds_moe_peer_capacity(const PeerEvents *p) { return p->capacity; }

// Like ds_moe_peer_stage, but the input is an opaque byte range (a half
// activation); the output region starts 256-byte aligned after it.
extern "C" int ds_moe_peer_stage_early(PeerEvents *p, const void *input, size_t bytes) {
    struct Restore { int dev; ~Restore() { cudaSetDevice(dev); } } restore{p->primary};
    CHECK(cudaSetDevice(p->peer));
    if (p->x_early_capacity < bytes) return int(cudaErrorInvalidValue);
    static const bool own_stream = [] { const char *v = std::getenv("DS4_STAGE_STREAM"); return v && v[0] == '1'; }();
    if (own_stream) {
        if (!p->x_stream) CHECK(ds_create_stream(&p->x_stream, cudaStreamNonBlocking));
        if (!p->x_free) CHECK(cudaEventCreateWithFlags(&p->x_free, cudaEventDisableTiming));
        if (!p->x_staged) CHECK(cudaEventCreateWithFlags(&p->x_staged, cudaEventDisableTiming));
        if (!p->x_src_ready) {
            CHECK(cudaSetDevice(p->primary));
            CHECK(cudaEventCreateWithFlags(&p->x_src_ready, cudaEventDisableTiming));
            CHECK(cudaSetDevice(p->peer));
        }
        // After the peer's previous readers of the buffer and the primary's
        // conversion; the peer's null stream then waits for the copy.
        CHECK(cudaEventRecord(p->x_free, ds_stream()));
        CHECK(cudaStreamWaitEvent(p->x_stream, p->x_free, 0));
        CHECK(cudaSetDevice(p->primary));
        CHECK(cudaEventRecord(p->x_src_ready, ds_stream()));
        CHECK(cudaSetDevice(p->peer));
        CHECK(cudaStreamWaitEvent(p->x_stream, p->x_src_ready, 0));
        UnjoinedTransfer transfer{p->x_stream};
        CHECK(cudaMemcpyPeerAsync(p->x_early, p->peer, input, p->primary, bytes, p->x_stream));
        CHECK(cudaEventRecord(p->x_staged, p->x_stream));
        CHECK(cudaStreamWaitEvent(ds_stream(), p->x_staged, 0));
        transfer.joined();
    } else {
        // Peer null stream: ordered after the link's ready event (the primary's
        // conversion) and after this layer's previous readers of the buffer.
        CHECK(cudaMemcpyPeerAsync(p->x_early, p->peer, input, p->primary, bytes, ds_stream()));
    }
    p->x_early_bytes = bytes;
    p->x_early_src = input;
    return 0;
}

extern "C" int ds_moe_peer_stage_bytes(PeerEvents *p, const void *input, size_t bytes,
                                        size_t rows, void **peer_x, float **peer_output) {
    struct Restore { int dev; ~Restore() { cudaSetDevice(dev); } } restore{p->primary};
    CHECK(cudaSetDevice(p->peer));
    const size_t head = stage_head(p, input, bytes);
    if (p->capacity < head + rows * H) return int(cudaErrorInvalidValue);
    if (p->x_early_src == input && p->x_early_bytes == bytes) {
        *peer_x = p->x_early;
        *peer_output = p->staging;
        p->x_early_src = nullptr;
        return 0;
    }
    CHECK(cudaMemcpyPeerAsync(p->staging, p->peer, input, p->primary, bytes, ds_stream()));
    *peer_x = p->staging;
    *peer_output = p->staging + head;
    return 0;
}

extern "C" int ds_moe_peer_stage(PeerEvents *p, const float *input, size_t nx,
                                  size_t rows, float **peer_x, float **peer_output) {
    struct Restore { int dev; ~Restore() { cudaSetDevice(dev); } } restore{p->primary};
    CHECK(cudaSetDevice(p->peer));
    size_t size = nx + rows * H;
    if (p->capacity < size) return int(cudaErrorInvalidValue);
    // The peer stream already waits on the primary activation's ready event.
    CHECK(cudaMemcpyPeerAsync(p->staging, p->peer, input, p->primary, nx * sizeof(float), ds_stream()));
    *peer_x = p->staging;
    *peer_output = p->staging + nx;
    return 0;
}

struct Destinations { int index[256]; };
__global__ void scatter_peer(const __grid_constant__ Destinations rows, const float *compact, float *weighted) {
    size_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < H) weighted[size_t(rows.index[blockIdx.y]) * H + c] = compact[size_t(blockIdx.y) * H + c];
}

extern "C" int ds_moe_peer_collect(PeerEvents *p, const float *peer_output, float *compact,
                                    const int *ids, int rows, float *weighted) {
    CHECK(cudaSetDevice(p->primary));
    // ds_moe_peer_end has made every peer result visible to the primary stream.
    if (int rc = peer_collect_copy(p, compact, peer_output, size_t(rows) * H * sizeof(float))) return rc;
    for (int begin = 0; begin < rows; begin += 256) {
        int count = std::min(256, rows-begin);
        Destinations targets{};
        std::memcpy(targets.index, ids + begin, count*sizeof(int));
        scatter_peer<<<dim3((H+255)/256,count), 256, 0, ds_stream()>>>(targets, compact + size_t(begin)*H, weighted);
        CHECK(cudaGetLastError());
    }
    return 0;
}

// Per-device pinned mirror of the decode descriptor counts, recorded right
// after the builder so the host learns about misses while the kernels run.
namespace {
struct CountsMirror { int *host = nullptr; cudaEvent_t ready = nullptr; };
CountsMirror counts_mirrors[16];
}
extern "C" int ds_desc_counts_begin(int device, const int *counts_dev) {
    if (device < 0 || device >= 16 || !counts_dev) return int(cudaErrorInvalidValue);
    int old; CHECK(cudaGetDevice(&old));
    CHECK(cudaSetDevice(device));
    CountsMirror &m = counts_mirrors[device];
    if (!m.host) CHECK(cudaMallocHost(&m.host, 16 * sizeof(int)));
    if (!m.ready) CHECK(cudaEventCreateWithFlags(&m.ready, cudaEventDisableTiming));
    auto rc = cudaMemcpyAsync(m.host, counts_dev, 4 * sizeof(int), cudaMemcpyDeviceToHost, ds_stream());
    if (rc == cudaSuccess) rc = cudaEventRecord(m.ready, ds_stream());
    cudaSetDevice(old);
    return int(rc);
}
extern "C" int ds_desc_counts_wait(int device, int *out) {
    if (device < 0 || device >= 16 || !out) return int(cudaErrorInvalidValue);
    CountsMirror &m = counts_mirrors[device];
    if (!m.ready) return int(cudaErrorInvalidValue);
    CHECK(cudaEventSynchronize(m.ready));
    for (int i = 0; i < 4; ++i) out[i] = m.host[i];
    return 0;
}

// Collect with device-resident destinations (written by the builder).
__global__ void scatter_peer_dev(const int *dest, const float *compact, float *weighted) {
    size_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < H) weighted[size_t(dest[blockIdx.y]) * H + c] = compact[size_t(blockIdx.y) * H + c];
}
extern "C" int ds_moe_peer_collect_dev(PeerEvents *p, const float *peer_output, float *compact,
                                        const int *dest_dev, int rows, float *weighted) {
    if (rows <= 0) return 0;
    CHECK(cudaSetDevice(p->primary));
    if (int rc = peer_collect_copy(p, compact, peer_output, size_t(rows) * H * sizeof(float))) return rc;
    scatter_peer_dev<<<dim3((H + 255) / 256, rows), 256, 0, ds_stream()>>>(dest_dev, compact, weighted);
    return int(cudaGetLastError());
}

// Sync-free variant: the row count stays on the device (the peer builder's
// counts[0], read over P2P); the copy moves the upper bound.
__global__ void scatter_peer_dev_n(const int *dest, const int *count, const float *compact, float *weighted) {
    if (int(blockIdx.y) >= *count) return;
    size_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < H) weighted[size_t(dest[blockIdx.y]) * H + c] = compact[size_t(blockIdx.y) * H + c];
}
extern "C" int ds_moe_peer_collect_dev_n(PeerEvents *p, const float *peer_output, float *compact,
                                          const int *dest_dev, const int *count_dev, int max_rows,
                                          float *weighted) {
    if (max_rows <= 0) return 0;
    CHECK(cudaSetDevice(p->primary));
    if (int rc = peer_collect_copy(p, compact, peer_output, size_t(max_rows) * H * sizeof(float))) return rc;
    scatter_peer_dev_n<<<dim3((H + 255) / 256, max_rows), 256, 0, ds_stream()>>>(dest_dev, count_dev, compact, weighted);
    return int(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Device-built prompt descriptors (static expert layout). From the GPU
// router's packed routes and this layer's slot table, produce exactly what
// the host builds for a whole-layer S8B group: expert-major, token-ascending
// rows with rank-ordered output slots, 128-row jobs per hot expert, the cold
// (slot-less) rows for the host's ring path, and for the peer the per-token
// reduce metadata (offsets/ids, destination slot, slots to zero). The host
// reads back only the counts (and the cold rows).
namespace {
constexpr int PD_TB = 128;   // tokens per block
constexpr int PD_K = 6;      // routes per token
struct ColdRow { int expert, token, output; float weight; };
struct PromptDesc {
    int device = -1;
    int batch_cap = 0, nb_cap = 0;
    RoutedRow *rows = nullptr; Job *jobs = nullptr; ColdRow *cold = nullptr;
    int *counts = nullptr;                 // [0] hot rows [1] jobs [2] cold rows [3] cold experts [4] n_zero [5] remote rows
    int *expert_cnt = nullptr, *hot_start = nullptr, *full_start = nullptr, *job_start = nullptr, *cold_start = nullptr;
    int *blk = nullptr;                    // E * nb (counts, then exclusive prefix per expert)
    int *tok_remote = nullptr, *offsets = nullptr, *ids = nullptr, *slot = nullptr, *zero = nullptr, *zero_off = nullptr;
    int *host_counts = nullptr;            // pinned
    ColdRow *host_cold = nullptr;          // pinned mirror of `cold`, copied with the counts
    cudaEvent_t counts_ready = nullptr;
};
PromptDesc prompt_descs[16];

template <int E, int K>
__global__ void pd_block_count(const float *packed, int batch, int parity, int div, int *blk, int nb, int *tok_remote) {
    __shared__ int ex[PD_TB * K];
    const int b = blockIdx.x, e = threadIdx.x;
    const int t0 = b * PD_TB, tn = min(PD_TB, batch - t0);
    for (int i = e; i < tn * K; i += E) ex[i] = __float_as_int(packed[(size_t(t0) * K + i) * 2]);
    __syncthreads();
    const bool mine = parity < 0 || (owner_expert(e, div) == (parity == 0));
    int c = 0;
    if (mine) for (int i = 0; i < tn * K; ++i) c += ex[i] == e;
    blk[size_t(e) * nb + b] = c;
    if (e < tn && tok_remote) {
        int r = 0;
        for (int k = 0; k < K; ++k) { int x = ex[e * K + k]; r += (parity < 0 || (owner_expert(x, div) == (parity == 0))); }
        tok_remote[t0 + e] = r;
    }
}

// One block of E threads: per-expert totals and prefixes, classification by
// slot presence, the job and cold layouts, and (thread 0) the token scans.
template <int E>
__global__ void pd_scan(const unsigned long long *slots, int batch, int nb, int staged, int *blk, int *expert_cnt,
                        int *hot_start, int *full_start, int *job_start, int *cold_start, int *counts,
                        const int *tok_remote, int *offsets, int *zero_off, int *slot) {
    __shared__ int cnt[E], hot[E], jobs[E], cold[E];
    const int e = threadIdx.x;
    int c = 0;
    for (int b = 0; b < nb; ++b) { int v = blk[size_t(e) * nb + b]; blk[size_t(e) * nb + b] = c; c += v; }
    cnt[e] = c; expert_cnt[e] = c;
    const bool is_hot = slots[e] != 0ull;
    hot[e] = is_hot ? c : 0; cold[e] = is_hot ? 0 : c; jobs[e] = is_hot ? (c + 127) / 128 : 0;
    __syncthreads();
    if (e == 0) {
        int f = 0, h = 0, j = 0, k = 0, ce = 0;
        for (int i = 0; i < E; ++i) {
            full_start[i] = f; hot_start[i] = h; job_start[i] = j; cold_start[i] = k;
            f += cnt[i]; h += hot[i]; j += jobs[i]; k += cold[i]; ce += (cold[i] > 0);
        }
        counts[0] = h; counts[1] = j; counts[2] = k; counts[3] = ce; counts[5] = f;
        unsigned long long dummy = 0ull;
        for (int i = 0; i < E && !dummy; ++i) dummy = slots[i];
        counts[6] = int(dummy & 0xffffffffu); counts[7] = int(dummy >> 32);
        int nz = 0;
        if (staged) {
            int o = 0;
            for (int t = 0; t < batch; ++t) {
                offsets[t] = o; zero_off[t] = nz;
                int r = tok_remote[t]; o += r; nz += r > 1 ? r - 1 : 0;
                if (r == 0) slot[t] = -1;   // no peer route: scatter skips it
            }
            offsets[batch] = o; zero_off[batch] = nz;
        }
        counts[4] = nz;
    }
}

template <int E, int K>
__global__ void pd_scatter(const float *packed, int batch, const unsigned long long *slots, int parity, int div, int staged,
                           const int *blk, int nb, const int *expert_cnt, const int *hot_start, const int *full_start,
                           const int *job_start, const int *cold_start, RoutedRow *rows, Job *jobs, ColdRow *cold,
                           const int *offsets, int *ids, int *slot, int *zero, const int *zero_off) {
    __shared__ int ex[PD_TB * K];
    __shared__ float wt[PD_TB * K];
    const int b = blockIdx.x, e = threadIdx.x;
    const int t0 = b * PD_TB, tn = min(PD_TB, batch - t0);
    for (int i = e; i < tn * K; i += E) {
        ex[i] = __float_as_int(packed[(size_t(t0) * K + i) * 2]);
        wt[i] = packed[(size_t(t0) * K + i) * 2 + 1];
    }
    __syncthreads();
    const bool mine = parity < 0 || (owner_expert(e, div) == (parity == 0));
    if (!mine) return;
    const unsigned long long s = slots[e];
    const char *ptr = reinterpret_cast<const char *>(s);
    int idx = blk[size_t(e) * nb + b];   // index of this block's first (e, token) pair within expert e
    for (int t = 0; t < tn; ++t) {
        int k_hit = -1, rank = 0, j = 0;
        for (int k = 0; k < K; ++k) {
            int x = ex[t * K + k];
            if (x == e) k_hit = k;
            if (x < e) { ++rank; j += (parity < 0 || (owner_expert(x, div) == (parity == 0))); }
        }
        if (k_hit < 0) continue;
        const int token = t0 + t;
        const float w = wt[t * K + k_hit];
        const int full = full_start[e] + idx;
        const int output = staged ? full : token * K + rank;
        if (s) rows[hot_start[e] + idx] = RoutedRow{ptr, token, output, w};
        else cold[cold_start[e] + idx] = ColdRow{e, token, output, w};
        if (staged) {
            ids[offsets[token] + j] = full;
            const int dst = token * K + rank;
            if (j == 0) slot[token] = dst;
            else zero[zero_off[token] + j - 1] = dst;
        }
        ++idx;
    }
    if (b == 0 && s) {
        const int c = expert_cnt[e];
        for (int q = 0; q * 128 < c; ++q)
            jobs[job_start[e] + q] = Job{ptr, hot_start[e] + q * 128, min(128, c - q * 128)};
    }
}

// Rows [n, max_rows) and jobs [nj, max_jobs) become harmless dummies (a
// resident expert, weight 0, the sink output row; zero-row jobs), so the
// group can be launched with upper-bound sizes before the counts are known.
__global__ void pd_pad(const int *counts, int max_rows, int max_jobs, int sink, RoutedRow *rows, Job *jobs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long dummy = (unsigned long long)(unsigned)counts[6] | ((unsigned long long)(unsigned)counts[7] << 32);
    const char *ptr = reinterpret_cast<const char *>(dummy);
    const int n = counts[0], nj = counts[1];
    if (i >= n && i < max_rows) rows[i] = RoutedRow{ptr, 0, sink, 0.f};
    if (i >= nj && i < max_jobs) jobs[i] = Job{ptr, 0, 0};
}

void pd_release(PromptDesc &d) {
    cudaFree(d.rows); cudaFree(d.jobs); cudaFree(d.cold); cudaFree(d.counts);
    cudaFree(d.expert_cnt); cudaFree(d.blk); cudaFree(d.tok_remote);
    if (d.host_counts) cudaFreeHost(d.host_counts);
    if (d.host_cold) cudaFreeHost(d.host_cold);
    if (d.counts_ready) cudaEventDestroy(d.counts_ready);
    d = {};
}

int pd_allocate(PromptDesc &d, int batch, int nb) {
    const size_t pairs = size_t(batch) * PD_K;
    CHECK(cudaMalloc(&d.rows, pairs * sizeof(RoutedRow)));
    CHECK(cudaMalloc(&d.jobs, (pairs / 128 + 384 + 8) * sizeof(Job)));
    CHECK(cudaMalloc(&d.cold, pairs * sizeof(ColdRow)));
    CHECK(cudaMalloc(&d.counts, 16 * sizeof(int)));
    CHECK(cudaMalloc(&d.expert_cnt, 5 * 384 * sizeof(int)));
    d.hot_start = d.expert_cnt + 384; d.full_start = d.expert_cnt + 2 * 384;
    d.job_start = d.expert_cnt + 3 * 384; d.cold_start = d.expert_cnt + 4 * 384;
    CHECK(cudaMalloc(&d.blk, size_t(384) * nb * sizeof(int)));
    CHECK(cudaMalloc(&d.tok_remote, (size_t(batch) * 4 + 2 + 2 * pairs) * sizeof(int)));
    d.offsets = d.tok_remote + batch; d.zero_off = d.offsets + batch + 1; d.slot = d.zero_off + batch + 1;
    d.ids = d.slot + batch; d.zero = d.ids + pairs;
    if (!d.host_counts) CHECK(cudaMallocHost(&d.host_counts, 16 * sizeof(int)));
    CHECK(cudaMallocHost(&d.host_cold, pairs * sizeof(ColdRow)));
    if (!d.counts_ready) CHECK(cudaEventCreateWithFlags(&d.counts_ready, cudaEventDisableTiming));
    return 0;
}

int pd_ensure(PromptDesc &d, int device, int batch, size_t *needed = nullptr) {
    const int nb = (batch + PD_TB - 1) / PD_TB;
    if (d.device == device && d.batch_cap >= batch && d.nb_cap >= nb) return 0;
    const size_t pairs = size_t(batch) * PD_K;
    if (needed) *needed = pairs * (sizeof(RoutedRow) + sizeof(ColdRow))
        + (pairs / 128 + 392) * sizeof(Job)
        + (16 + 5 * 384 + size_t(384) * nb + size_t(batch) * 4 + 2 + 2 * pairs) * sizeof(int);
    if (d.rows) {
        CHECK(cudaDeviceSynchronize());
        pd_release(d);
    }
    int rc = pd_allocate(d, batch, nb);
    if (rc) { pd_release(d); return rc; }
    d.device = device; d.batch_cap = batch; d.nb_cap = nb;
    return 0;
}
} // namespace

// Allocation-only entry point: a failed prepare can be retried before either
// device builds descriptors from the slot table. Caller selects the device.
extern "C" int ds_prompt_desc_prepare(int device, int batch, size_t *needed) {
    if (device < 0 || device >= 16 || batch <= 0 || !needed) return int(cudaErrorInvalidValue);
    return pd_ensure(prompt_descs[device], device, batch, needed);
}

struct PromptDescOut {
    const void *rows, *jobs, *cold, *offsets, *ids, *slot, *zero;
};

// Build on `device`'s null stream and start the counts read-back.
extern "C" int ds_prompt_desc_build(int device, const float *packed, int batch, const void *slots_layer,
                                    int parity, int div, int staged, int max_rows, int max_jobs, int sink,
                                    PromptDescOut *out) {
    if (device < 0 || device >= 16 || !packed || batch <= 0 || !slots_layer || div == 0 || !out)
        return int(cudaErrorInvalidValue);
    int old; CHECK(cudaGetDevice(&old));
    CHECK(cudaSetDevice(device));
    PromptDesc &d = prompt_descs[device];
    if (int rc = pd_ensure(d, device, batch)) { cudaSetDevice(old); return rc; }
    const int nb = (batch + PD_TB - 1) / PD_TB;
    auto slots = static_cast<const unsigned long long *>(slots_layer);
    pd_block_count<384, 6><<<nb, 384, 0, ds_stream()>>>(packed, batch, parity, div, d.blk, nb, staged ? d.tok_remote : nullptr);
    pd_scan<384><<<1, 384, 0, ds_stream()>>>(slots, batch, nb, staged, d.blk, d.expert_cnt, d.hot_start, d.full_start, d.job_start,
                             d.cold_start, d.counts, d.tok_remote, d.offsets, d.zero_off, d.slot);
    pd_scatter<384, 6><<<nb, 384, 0, ds_stream()>>>(packed, batch, slots, parity, div, staged, d.blk, nb, d.expert_cnt, d.hot_start,
                                    d.full_start, d.job_start, d.cold_start, d.rows, d.jobs, d.cold, d.offsets, d.ids,
                                    d.slot, d.zero, d.zero_off);
    if (max_rows > 0) {
        const int span = max(max_rows, max_jobs);
        pd_pad<<<(span + 255) / 256, 256, 0, ds_stream()>>>(d.counts, max_rows, max_jobs, sink, d.rows, d.jobs);
    }
    auto rc = cudaGetLastError();
    // The cold rows travel with the counts (bounded by the pair count, <1 MB)
    // so the host never has to wait behind this layer's expert kernels.
    if (rc == cudaSuccess) rc = cudaMemcpyAsync(d.host_cold, d.cold, size_t(batch) * PD_K * sizeof(ColdRow), cudaMemcpyDeviceToHost, ds_stream());
    if (rc == cudaSuccess) rc = cudaMemcpyAsync(d.host_counts, d.counts, 16 * sizeof(int), cudaMemcpyDeviceToHost, ds_stream());
    if (rc == cudaSuccess) rc = cudaEventRecord(d.counts_ready, ds_stream());
    *out = PromptDescOut{d.rows, d.jobs, d.cold, d.offsets, d.ids, d.slot, d.zero};
    cudaSetDevice(old);
    return int(rc);
}

// Wait for the counts: [0] hot rows [1] jobs [2] cold rows [3] cold experts [4] n_zero [5] rows of this share.
extern "C" int ds_prompt_desc_counts(int device, int *counts) {
    if (device < 0 || device >= 16 || !counts) return int(cudaErrorInvalidValue);
    PromptDesc &d = prompt_descs[device];
    if (!d.counts_ready) return int(cudaErrorInvalidValue);
    CHECK(cudaEventSynchronize(d.counts_ready));
    for (int i = 0; i < 16; ++i) counts[i] = d.host_counts[i];
    return 0;
}

// The first n cold rows from the pinned mirror (valid after ds_prompt_desc_counts).
extern "C" int ds_prompt_desc_cold(int device, int n, void *host) {
    if (device < 0 || device >= 16 || n < 0 || !host) return int(cudaErrorInvalidValue);
    if (n == 0) return 0;
    PromptDesc &d = prompt_descs[device];
    if (!d.host_cold || size_t(n) > size_t(d.batch_cap) * PD_K) return int(cudaErrorInvalidValue);
    std::memcpy(host, d.host_cold, size_t(n) * sizeof(ColdRow));
    return 0;
}

// Device-pointer variants of the peer reduce / reduced collect.
extern "C" int ds_moe_peer_reduce_dev(PeerEvents *p, const float *peer_rows, float *peer_sum, int tokens,
                                      const int *offsets_dev, const int *ids_dev) {
    if (!p || !peer_rows || !peer_sum || tokens <= 0) return int(cudaErrorInvalidValue);
    struct Restore { int dev; ~Restore() { cudaSetDevice(dev); } } restore{p->primary};
    CHECK(cudaSetDevice(p->peer));
    if (half_collect())
        reduce_rows_h<<<dim3((H + 255) / 256, tokens), 256, 0, ds_stream()>>>(peer_rows, offsets_dev, ids_dev,
                                                             reinterpret_cast<__half *>(peer_sum), tokens);
    else
        reduce_rows<<<dim3((H + 255) / 256, tokens), 256, 0, ds_stream()>>>(peer_rows, offsets_dev, ids_dev, peer_sum, tokens);
    return int(cudaGetLastError());
}
extern "C" int ds_moe_peer_collect_reduced_dev(PeerEvents *p, const float *peer_sum, int tokens, float *compact,
                                               const int *slot_dev, const int *zero_dev, int n_zero, float *weighted) {
    if (!p || !peer_sum || !compact || tokens <= 0) return int(cudaErrorInvalidValue);
    CHECK(cudaSetDevice(p->primary));
    const bool h16 = half_collect();
    if (int rc = peer_collect_copy(p, compact, peer_sum, size_t(tokens) * H * (h16 ? sizeof(__half) : sizeof(float)))) return rc;
    if (n_zero > 0) {
        zero_slots<<<dim3((H + 255) / 256, n_zero), 256, 0, ds_stream()>>>(zero_dev, n_zero, weighted);
        CHECK(cudaGetLastError());
    }
    if (h16)
        scatter_sum_h<<<dim3((H + 255) / 256, tokens), 256, 0, ds_stream()>>>(reinterpret_cast<const __half *>(compact), slot_dev, weighted, tokens);
    else
        scatter_sum<<<dim3((H + 255) / 256, tokens), 256, 0, ds_stream()>>>(compact, slot_dev, weighted, tokens);
    return int(cudaGetLastError());
}
