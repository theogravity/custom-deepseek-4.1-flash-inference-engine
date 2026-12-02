// Two-home decode: both GPUs own rows of the same step. Each side pulls the
// other's packed routes and activation on its own null stream (the consumer
// pulls; the producer only records readiness), runs its parity's experts over
// all rows, and the sides exchange the foreign token blocks of their rank-slot
// buffers. Zero-initialised slots make `own += received` exact.
#include <cuda_runtime.h>
#include "stream.cuh"
#include <new>

namespace {
struct HomesLink {
    int dev[2];
    // [slot][source side]: slot 0 = inputs (routes + x), slot 1 = outputs.
    cudaEvent_t ready[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    cudaEvent_t done[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
};
int side_of(const HomesLink *l, int device) { return device == l->dev[0] ? 0 : 1; }
struct Restore {
    int dev;
    explicit Restore() { cudaGetDevice(&dev); }
    ~Restore() { cudaSetDevice(dev); }
};
#define CHECK(op) do { cudaError_t e_ = (op); if (e_ != cudaSuccess) return int(e_); } while (0)

__global__ void add_in_place(float *dst, const float *src, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __fadd_rn(dst[i], src[i]);
}
} // namespace

extern "C" int ds_homes_begin(void **link, int a, int b) {
    Restore restore;
    if (!*link) {
        auto *l = new (std::nothrow) HomesLink{{a, b}};
        if (!l) return int(cudaErrorMemoryAllocation);
        for (int side = 0; side < 2; ++side) {
            CHECK(cudaSetDevice(l->dev[side]));
            auto enabled = cudaDeviceEnablePeerAccess(l->dev[1 - side], 0);
            if (enabled == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            else if (enabled != cudaSuccess) return int(enabled);
            for (int slot = 0; slot < 2; ++slot) {
                CHECK(cudaEventCreateWithFlags(&l->ready[slot][side], cudaEventDisableTiming));
                CHECK(cudaEventCreateWithFlags(&l->done[slot][side], cudaEventDisableTiming));
            }
        }
        *link = l;
    }
    return 0;
}

// `dst_dev` pulls `bytes` from `src_dev` on its null stream, ordered after
// everything the source enqueued so far; records `done` for the release.
extern "C" int ds_homes_pull(void *link, int slot, int dst_dev, void *dst, int src_dev,
                             const void *src, size_t bytes) {
    auto *l = static_cast<HomesLink *>(link);
    if (!l || slot < 0 || slot > 1) return int(cudaErrorInvalidValue);
    Restore restore;
    // Events are recorded only on streams of the device they were created on:
    // `ready` by the source side, `done` by the consumer side.
    const int s = side_of(l, src_dev), d = side_of(l, dst_dev);
    CHECK(cudaSetDevice(src_dev));
    CHECK(cudaEventRecord(l->ready[slot][s], ds_stream()));
    CHECK(cudaSetDevice(dst_dev));
    CHECK(cudaStreamWaitEvent(ds_stream(), l->ready[slot][s], 0));
    if (bytes) CHECK(cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, ds_stream()));
    CHECK(cudaEventRecord(l->done[slot][d], ds_stream()));
    return 0;
}

// The source side waits until the consumer's pull of `slot` has completed
// before it reuses or frees the source buffer.
extern "C" int ds_homes_release(void *link, int slot, int src_dev) {
    auto *l = static_cast<HomesLink *>(link);
    if (!l || slot < 0 || slot > 1) return int(cudaErrorInvalidValue);
    Restore restore;
    // The consumer (the other side) recorded `done` after its pull.
    const int s = side_of(l, src_dev);
    CHECK(cudaSetDevice(src_dev));
    CHECK(cudaStreamWaitEvent(ds_stream(), l->done[slot][1 - s], 0));
    return 0;
}

// Stream-ordered device-to-device copy on the device's null stream (the
// synchronous cudaMemcpy would drain the stream and stall the host).
extern "C" int ds_homes_copy(int device, float *dst, const float *src, size_t n) {
    Restore restore;
    CHECK(cudaSetDevice(device));
    CHECK(cudaMemcpyAsync(dst, src, n * sizeof(float), cudaMemcpyDeviceToDevice, ds_stream()));
    return 0;
}

extern "C" int ds_homes_zero(int device, float *p, size_t n) {
    Restore restore;
    CHECK(cudaSetDevice(device));
    CHECK(cudaMemsetAsync(p, 0, n * sizeof(float), ds_stream()));
    return 0;
}

extern "C" int ds_homes_add(int device, float *dst, const float *src, size_t n) {
    Restore restore;
    CHECK(cudaSetDevice(device));
    if (n) add_in_place<<<unsigned((n + 255) / 256), 256, 0, ds_stream()>>>(dst, src, n);
    return int(cudaGetLastError());
}
