// Release trace: every native cudaMalloc/cudaMallocAsync/cudaFree/cudaFreeAsync
// and pool trim is recorded in a ring buffer with a wall-clock timestamp and
// its call site. build.rs pre-includes this header into every native TU, so the
// macros below redirect the call sites; the wrappers call the real functions.
// Enabled with DS4_RELEASE_TRACE=1; the ring is printed to stderr once, when a
// traced call returns error 700 or a fatal path calls ds_release_trace_exit().
// Match the kernel log's Xid address against it with tools/match_release_trace.py.
#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <mutex>
#include <unordered_map>
#include <unistd.h>

namespace ds_trace {
enum Kind : unsigned char { Malloc, MallocAsync, MallocPool, Free, FreeAsync, Trim, HostAlloc, HostFree };
struct Entry {
    unsigned long long t_ns;
    void *ptr;
    size_t bytes;
    const void *stream;
    unsigned long long aux0, aux1;
    const char *file;
    int line, device, rc;
    Kind kind;
};
constexpr size_t Capacity = size_t(1) << 16;
struct State {
    std::mutex mutex;
    Entry ring[Capacity];
    unsigned long long count = 0;
    std::unordered_map<void *, size_t> live;
    bool dumped = false;
};
inline State &state() { static State *s = new State; return *s; }
inline bool enabled() {
    static const bool on = [] {
        const char *v = std::getenv("DS4_RELEASE_TRACE");
        return v && v[0] == '1';
    }();
    return on;
}
inline unsigned long long now_ns() {
    timespec ts{};
    clock_gettime(CLOCK_REALTIME, &ts);
    return (unsigned long long)ts.tv_sec * 1000000000ull + (unsigned long long)ts.tv_nsec;
}
inline const char *kind_name(Kind k) {
    switch (k) {
        case Malloc: return "malloc";
        case MallocAsync: return "malloc_async";
        case MallocPool: return "malloc_pool";
        case Free: return "free";
        case FreeAsync: return "free_async";
        case Trim: return "trim";
        case HostAlloc: return "host_alloc";
        case HostFree: return "host_free";
    }
    return "?";
}
inline void print(const Entry &e, unsigned long long seq) {
    std::fprintf(stderr,
        "release-trace seq=%llu t=%llu dev=%d kind=%s ptr=%p end=%p bytes=%zu stream=%p rc=%d a0=%llu a1=%llu at=%s:%d\n",
        seq, e.t_ns, e.device, kind_name(e.kind), e.ptr,
        static_cast<const void *>(static_cast<const char *>(e.ptr) + e.bytes), e.bytes, e.stream, e.rc,
        e.aux0, e.aux1, e.file ? e.file : "?", e.line);
}
// Caller holds the mutex.
inline void dump_locked(const char *why, const char *file, int line) {
    auto &s = state();
    std::fprintf(stderr, "release-trace dump: why=\"%s\" at=%s:%d t=%llu pid=%d entries=%llu live=%zu capacity=%zu\n",
                 why, file ? file : "?", line, now_ns(), int(getpid()), s.count, s.live.size(), Capacity);
    unsigned long long first = s.count > Capacity ? s.count - Capacity : 0;
    for (unsigned long long seq = first; seq < s.count; ++seq) print(s.ring[seq % Capacity], seq);
    for (const auto &kv : s.live)
        std::fprintf(stderr, "release-trace live ptr=%p end=%p bytes=%zu\n", kv.first,
                     static_cast<const void *>(static_cast<const char *>(kv.first) + kv.second), kv.second);
    if (FILE *maps = std::fopen("/proc/self/maps", "r")) {
        char line[512];
        while (std::fgets(line, sizeof line, maps)) std::fprintf(stderr, "release-trace map %s", line);
        std::fclose(maps);
    }
    std::fprintf(stderr, "release-trace dump end\n");
    std::fflush(stderr);
}
inline void dump(const char *why, const char *file, int line) {
    if (!enabled()) return;
    auto &s = state();
    std::lock_guard<std::mutex> guard(s.mutex);
    if (s.dumped) return;
    s.dumped = true;
    dump_locked(why, file, line);
}
inline void record(Kind kind, void *ptr, size_t bytes, const void *stream, int rc, const char *file, int line,
                   unsigned long long aux0 = 0, unsigned long long aux1 = 0) {
    if (!enabled()) return;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) device = -1;
    auto &s = state();
    std::lock_guard<std::mutex> guard(s.mutex);
    Entry &e = s.ring[s.count % Capacity];
    e = Entry{now_ns(), ptr, bytes, stream, aux0, aux1, file, line, device, rc, kind};
    if ((kind == Free || kind == FreeAsync || kind == HostFree) && ptr) {
        auto it = s.live.find(ptr);
        if (it != s.live.end()) { e.bytes = it->second; s.live.erase(it); }
    } else if (kind != Trim && rc == cudaSuccess && ptr) {
        s.live[ptr] = bytes;
    }
    ++s.count;
    if (rc == int(cudaErrorIllegalAddress) && !s.dumped) {
        s.dumped = true;
        dump_locked("traced call returned error 700", file, line);
    }
}
}  // namespace ds_trace

inline cudaError_t ds_trace_cudaFree(void *ptr, const char *file, int line) {
    auto rc = cudaFree(ptr);
    ds_trace::record(ds_trace::Free, ptr, 0, nullptr, int(rc), file, line);
    return rc;
}
inline cudaError_t ds_trace_cudaFreeAsync(void *ptr, cudaStream_t stream, const char *file, int line) {
    auto rc = cudaFreeAsync(ptr, stream);
    ds_trace::record(ds_trace::FreeAsync, ptr, 0, stream, int(rc), file, line);
    return rc;
}
inline cudaError_t ds_trace_cudaMalloc(void **ptr, size_t bytes, const char *file, int line) {
    auto rc = cudaMalloc(ptr, bytes);
    ds_trace::record(ds_trace::Malloc, rc == cudaSuccess ? *ptr : nullptr, bytes, nullptr, int(rc), file, line);
    return rc;
}
inline cudaError_t ds_trace_cudaMallocAsync(void **ptr, size_t bytes, cudaStream_t stream, const char *file, int line) {
    auto rc = cudaMallocAsync(ptr, bytes, stream);
    ds_trace::record(ds_trace::MallocAsync, rc == cudaSuccess ? *ptr : nullptr, bytes, stream, int(rc), file, line);
    return rc;
}
inline cudaError_t ds_trace_cudaMallocFromPoolAsync(void **ptr, size_t bytes, cudaMemPool_t pool, cudaStream_t stream,
                                                    const char *file, int line) {
    auto rc = cudaMallocFromPoolAsync(ptr, bytes, pool, stream);
    ds_trace::record(ds_trace::MallocPool, rc == cudaSuccess ? *ptr : nullptr, bytes, stream, int(rc), file, line);
    return rc;
}
inline cudaError_t ds_trace_cudaMemPoolTrimTo(cudaMemPool_t pool, size_t keep, const char *file, int line) {
    unsigned long long before = 0, after = 0;
    cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &before);
    auto rc = cudaMemPoolTrimTo(pool, keep);
    cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &after);
    ds_trace::record(ds_trace::Trim, nullptr, keep, nullptr, int(rc), file, line, before, after);
    return rc;
}
inline cudaError_t ds_trace_cudaHostAlloc(void **ptr, size_t bytes, unsigned flags, const char *file, int line) {
    auto rc = cudaHostAlloc(ptr, bytes, flags);
    ds_trace::record(ds_trace::HostAlloc, rc == cudaSuccess ? *ptr : nullptr, bytes, nullptr, int(rc), file, line, flags);
    return rc;
}
inline cudaError_t ds_trace_cudaMallocHost(void **ptr, size_t bytes, const char *file, int line) {
    auto rc = cudaMallocHost(ptr, bytes);
    ds_trace::record(ds_trace::HostAlloc, rc == cudaSuccess ? *ptr : nullptr, bytes, nullptr, int(rc), file, line);
    return rc;
}
inline cudaError_t ds_trace_cudaFreeHost(void *ptr, const char *file, int line) {
    auto rc = cudaFreeHost(ptr);
    ds_trace::record(ds_trace::HostFree, ptr, 0, nullptr, int(rc), file, line);
    return rc;
}
[[noreturn]] inline void ds_release_trace_exit(const char *file, int line) {
    ds_trace::dump("terminating worker", file, line);
    std::_Exit(EXIT_FAILURE);
}

#define cudaFree(ptr) ds_trace_cudaFree((ptr), __FILE__, __LINE__)
#define cudaFreeAsync(ptr, stream) ds_trace_cudaFreeAsync((ptr), (stream), __FILE__, __LINE__)
#define cudaMalloc(ptr, bytes) ds_trace_cudaMalloc(reinterpret_cast<void **>(ptr), (bytes), __FILE__, __LINE__)
#define cudaMallocAsync(ptr, bytes, stream) \
    ds_trace_cudaMallocAsync(reinterpret_cast<void **>(ptr), (bytes), (stream), __FILE__, __LINE__)
#define cudaMallocFromPoolAsync(ptr, bytes, pool, stream) \
    ds_trace_cudaMallocFromPoolAsync(reinterpret_cast<void **>(ptr), (bytes), (pool), (stream), __FILE__, __LINE__)
#define cudaHostAlloc(ptr, bytes, flags) \
    ds_trace_cudaHostAlloc(reinterpret_cast<void **>(ptr), (bytes), (flags), __FILE__, __LINE__)
#define cudaMallocHost(ptr, bytes) ds_trace_cudaMallocHost(reinterpret_cast<void **>(ptr), (bytes), __FILE__, __LINE__)
#define cudaFreeHost(ptr) ds_trace_cudaFreeHost((ptr), __FILE__, __LINE__)
#define cudaMemPoolTrimTo(pool, keep) ds_trace_cudaMemPoolTrimTo((pool), (keep), __FILE__, __LINE__)
