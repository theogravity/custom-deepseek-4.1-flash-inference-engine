// Included once by dense.cu. No CUDA work is enqueued on a retired pointer
// after the owning Rust handle is released. Snapshot every previously issued
// use, including peer-side DMA, without establishing dependencies between
// the compute streams.
#include <vector>
#include <cstdio>
#include <cstdlib>

bool ds_async_transients() {
    static const bool on = [] {
        const char *v = std::getenv("DS4_ASYNC_TRANSIENTS");
        return v && std::strcmp(v, "1") == 0;
    }();
    return on;
}

namespace {
struct Reader {
    cudaStream_t stream;
    cudaEvent_t tail;
};
struct PoolDevice {
    cudaStream_t allocate = nullptr, retire = nullptr;
    Reader legacy{};
    std::vector<Reader> readers;
};
struct Lifetime {
    std::mutex mutex;
    PoolDevice devices[16];
    cudaError_t failure = cudaSuccess;
};
// Graph contexts can destroy their registered streams during static teardown.
Lifetime &lifetime() { static Lifetime *state = new Lifetime; return *state; }

cudaError_t remember_failure(cudaError_t rc, const char *where) {
    if (rc != cudaSuccess) {
        lifetime().failure = rc;
        std::fprintf(stderr, "CUDA allocator %s: %s\n", where, cudaGetErrorString(rc));
    }
    return rc;
}
cudaError_t valid_device(int d) {
    return d >= 0 && d < 16 ? cudaSuccess : cudaErrorInvalidDevice;
}
cudaError_t join_reader(Reader &reader, int source, int owner, cudaStream_t retire) {
    auto rc = cudaSetDevice(source);
    if (rc == cudaSuccess && !reader.tail)
        rc = cudaEventCreateWithFlags(&reader.tail, cudaEventDisableTiming);
    if (rc == cudaSuccess) rc = cudaEventRecord(reader.tail, reader.stream);
    if (rc == cudaSuccess) rc = cudaSetDevice(owner);
    if (rc == cudaSuccess) rc = cudaStreamWaitEvent(retire, reader.tail, 0);
    return rc;
}
// Caller holds the registry lock. Stream destruction synchronizes before
// unregistering, so a stream missing from this snapshot has finished.
cudaError_t join_readers(int owner, cudaStream_t *retire) {
    int count = 0;
    auto rc = cudaGetDeviceCount(&count);
    if (rc == cudaSuccess && (count > 16 || owner < 0 || owner >= count))
        rc = cudaErrorInvalidDevice;
    if (rc != cudaSuccess) return rc;
    auto &target = lifetime().devices[owner];
    rc = cudaSetDevice(owner);
    if (rc == cudaSuccess && !target.retire)
        rc = cudaStreamCreateWithFlags(&target.retire, cudaStreamNonBlocking);
    *retire = target.retire;
    for (int d = 0; rc == cudaSuccess && d < count; ++d) {
        auto &dev = lifetime().devices[d];
        rc = join_reader(dev.legacy, d, owner, *retire);
        for (auto &reader : dev.readers) {
            if (rc != cudaSuccess) break;
            rc = join_reader(reader, d, owner, *retire);
        }
    }
    return rc;
}
}

std::mutex &ds_lifetime_mutex() { return lifetime().mutex; }
cudaError_t ds_create_stream(cudaStream_t *out, unsigned flags) {
    if (!ds_async_transients()) return cudaStreamCreateWithFlags(out, flags);
    std::lock_guard<std::mutex> guard(ds_lifetime_mutex());
    int d;
    auto rc = cudaGetDevice(&d);
    if (rc == cudaSuccess) rc = valid_device(d);
    if (rc == cudaSuccess) rc = cudaStreamCreateWithFlags(out, flags);
    if (rc == cudaSuccess) lifetime().devices[d].readers.push_back({*out, nullptr});
    return rc;
}
cudaError_t ds_destroy_stream(cudaStream_t stream) {
    if (!ds_async_transients()) return cudaStreamDestroy(stream);
    std::lock_guard<std::mutex> guard(ds_lifetime_mutex());
    int d;
    auto rc = cudaGetDevice(&d);
    if (rc == cudaSuccess) rc = valid_device(d);
    if (rc != cudaSuccess) return remember_failure(rc, "destroy device");
    auto &readers = lifetime().devices[d].readers;
    for (auto it = readers.begin(); it != readers.end(); ++it) {
        if (it->stream != stream) continue;
        rc = cudaStreamSynchronize(stream);
        if (rc == cudaSuccess) rc = cudaStreamDestroy(stream);
        if (rc != cudaSuccess) return remember_failure(rc, "destroy stream");
        if (it->tail) rc = cudaEventDestroy(it->tail);
        readers.erase(it);
        return remember_failure(rc, "destroy event");
    }
    return remember_failure(cudaErrorInvalidResourceHandle, "unregistered stream");
}

// Publish the pointer only after its allocation completes. The private
// nonblocking stream has no kernels or transfers, and CUDA may insert a wait
// here when recycling an allocation whose retirement is still in flight.
cudaError_t ds_pool_alloc(int device, void **out, size_t bytes) {
    std::lock_guard<std::mutex> guard(ds_lifetime_mutex());
    auto rc = lifetime().failure;
    if (rc == cudaSuccess) rc = valid_device(device);
    if (rc == cudaSuccess) rc = cudaSetDevice(device);
    if (rc != cudaSuccess) return rc;
    auto &s = lifetime().devices[device].allocate;
    if (!s) rc = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    void *ptr = nullptr;
    cudaMemPool_t pool;
    if (rc == cudaSuccess) rc = cudaDeviceGetDefaultMemPool(&pool, device);
    if (rc == cudaSuccess) rc = cudaMallocFromPoolAsync(&ptr, bytes, pool, s);
    if (rc != cudaSuccess) return rc;
    rc = cudaStreamSynchronize(s);
    if (rc != cudaSuccess) return remember_failure(rc, "publish allocation");
    *out = ptr;
    return cudaSuccess;
}
void ds_pool_free(int device, void *ptr) {
    std::lock_guard<std::mutex> guard(ds_lifetime_mutex());
    int old;
    auto rc = cudaGetDevice(&old);
    if (rc != cudaSuccess) { remember_failure(rc, "current device"); return; }
    cudaStream_t retire = nullptr;
    rc = join_readers(device, &retire);
    if (rc == cudaSuccess) rc = cudaFreeAsync(ptr, retire);
    remember_failure(rc, "retire allocation");
    remember_failure(cudaSetDevice(old), "restore device");
}
