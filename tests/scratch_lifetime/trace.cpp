// Host-only test shim for the real scratch lifetime code. Handles are opaque IDs.
// Build with the engine's native directory on the include path. No CUDA libraries or devices.
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>

struct Handle {
    int id;
    int device;
};
using cudaEvent_t = Handle *;
using cudaStream_t = Handle *;
using cudaMemPool_t = int;
enum cudaError_t {
    cudaSuccess, cudaErrorInvalidDevice, cudaErrorInvalidResourceHandle,
    cudaErrorMemoryAllocation, cudaErrorNotReady
};
constexpr int cudaEventDisableTiming = 1;
constexpr int cudaStreamNonBlocking = 1;

namespace model {
    int device = 0;
    int next_id = 2; // The two legacy streams have IDs zero and one.
    std::deque<Handle> handles;

    Handle *make() {
        handles.push_back({next_id++, device});
        return &handles.back();
    }
    int stream(cudaStream_t value) {
        if (!value) return device;
        if (value->device != device) throw std::runtime_error("stream used on wrong logical device");
        return value->id;
    }
    int ptr(void *value) { return static_cast<Handle *>(value)->id; }
    void trace(const char *operation, int object, int other = -1) {
        std::printf("%s %d %d %d\n", operation, device, object, other);
    }
}

cudaError_t cudaSetDevice(int d) {
    if (d != 0 && d != 1) return cudaErrorInvalidDevice;
    model::device = d;
    return cudaSuccess;
}
cudaError_t cudaGetDevice(int *out) { *out = model::device; return cudaSuccess; }
cudaError_t cudaGetDeviceCount(int *out) { *out = 2; return cudaSuccess; }
const char *cudaGetErrorString(cudaError_t) { return "modeled CUDA failure"; }

cudaError_t cudaStreamCreateWithFlags(cudaStream_t *out, unsigned flags) {
    if (flags != cudaStreamNonBlocking) throw std::logic_error("unmodeled blocking stream");
    *out = model::make();
    model::trace("stream", (*out)->id);
    return cudaSuccess;
}
cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    model::trace("sync", model::stream(stream));
    return cudaSuccess;
}
cudaError_t cudaStreamDestroy(cudaStream_t stream) {
    model::trace("destroy", model::stream(stream));
    return cudaSuccess;
}
cudaError_t cudaEventCreateWithFlags(cudaEvent_t *out, unsigned) {
    *out = model::make();
    model::trace("event", (*out)->id);
    return cudaSuccess;
}
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
    if (event->device != model::device) return cudaErrorInvalidResourceHandle;
    model::trace("record", model::stream(stream), event->id);
    return cudaSuccess;
}
cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned) {
    model::trace("wait", model::stream(stream), event->id);
    return cudaSuccess;
}
cudaError_t cudaEventDestroy(cudaEvent_t event) {
    model::trace("event_destroy", event->id);
    return cudaSuccess;
}
cudaError_t cudaEventSynchronize(cudaEvent_t event) {
    model::trace("complete", event->id);
    return cudaSuccess;
}
cudaError_t cudaEventQuery(cudaEvent_t) {
    throw std::logic_error("unmodeled query"); // These cases exercise explicit fence completion.
}
cudaError_t cudaDeviceGetDefaultMemPool(cudaMemPool_t *out, int d) {
    *out = d;
    return cudaSuccess;
}
cudaError_t cudaMallocFromPoolAsync(void **out, size_t, cudaMemPool_t pool, cudaStream_t stream) {
    if (pool != model::device) return cudaErrorInvalidDevice;
    *out = model::make();
    model::trace("alloc", model::stream(stream), model::ptr(*out));
    return cudaSuccess;
}
cudaError_t cudaFreeAsync(void *ptr, cudaStream_t stream) {
    model::trace("free", model::stream(stream), model::ptr(ptr));
    return cudaSuccess;
}

#define CUDA(call) do { if ((call) != cudaSuccess) return -1; } while (0)
#include "pool_lifetime.cuh"

void check(bool ok) {
    if (!ok) throw std::runtime_error("unexpected result from native lifetime code");
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    const std::string scenario = argv[1];
    const int owner = std::stoi(argv[2]);
    const int peer = 1-owner;
    check(scenario=="normal" || scenario=="cancel" || scenario=="generations");
    check(ds_async_transients());
    void *p = nullptr;
    check(ds_pool_alloc(owner, &p, 256, nullptr) == cudaSuccess);
    model::trace("publish", model::ptr(p));
    // Topology represented by both main streams, a staging and expert stream on the
    // owner, and a transfer stream on the other GPU. The shim never reads device memory.
    cudaStream_t staging, expert, transfer;
    check(ds_create_stream(&staging, cudaStreamNonBlocking) == cudaSuccess);
    check(ds_create_stream(&expert, cudaStreamNonBlocking) == cudaSuccess);
    model::trace("use", model::stream(nullptr), model::ptr(p));
    model::trace("use", model::stream(staging), model::ptr(p));
    check(cudaSetDevice(peer) == cudaSuccess);
    check(ds_create_stream(&transfer, cudaStreamNonBlocking) == cudaSuccess);
    model::trace("use", model::stream(nullptr), model::ptr(p));
    model::trace("use", model::stream(transfer), model::ptr(p));
    if (scenario=="cancel") {
        // Work admitted before cancellation still counts. Teardown must drain it.
        check(ds_destroy_stream(transfer) == cudaSuccess);
    }
    check(cudaSetDevice(owner) == cudaSuccess);
    if (scenario!="cancel") model::trace("use", model::stream(expert), model::ptr(p));
    if (scenario=="generations") {
        void *first = nullptr, *second = nullptr, *q = nullptr;
        check(ds_scratch_snapshot(owner, &first) == 0);
        check(ds_pool_alloc(owner, &q, 256, nullptr) == cudaSuccess);
        model::trace("publish", model::ptr(q));
        model::trace("use", model::stream(staging), model::ptr(q));
        check(ds_scratch_snapshot(owner, &second) == 0);
        check(ds_scratch_wait(first) == 0);
        model::trace("reuse", model::ptr(p));
        model::trace("completion_not_required", model::ptr(q));
        check(ds_scratch_wait(second) == 0);
        model::trace("reuse", model::ptr(q));
        ds_scratch_destroy(first);
        ds_scratch_destroy(second);
        ds_pool_free(owner, q);
        // This use follows q's independent retirement and needs a fresh dependency.
        model::trace("use", model::stream(expert), model::ptr(p));
    }
    ds_pool_free(owner, p);
    check(ds_destroy_stream(staging) == cudaSuccess);
    check(ds_destroy_stream(expert) == cudaSuccess);
    if (scenario!="cancel") {
        check(cudaSetDevice(peer) == cudaSuccess);
        check(ds_destroy_stream(transfer) == cudaSuccess);
    }
    return 0;
}
