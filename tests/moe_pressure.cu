// Model-free host fault injection against the recipe-prefill native archive.
// Run tests/run_moe_pressure.sh PATH/TO/libds4.a. No device is opened.
#include "../native/cpuexp.cu" // initialize its publisher without starting the CPU runtime
#include "../native/moe_types.cuh"
#include <cassert>
#include <cstdlib>
#include <sys/wait.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#include <utility>

extern "C" void ds_free(int device, void *ptr);
extern "C" void ds_free_collect(int device, int force);
extern "C" int ds_collect_plain_pressure(int device);
extern "C" int ds_slot_pool_release(int device, const int *devices, int count, size_t *free);
extern "C" int ds_alloc_f32(int, float **, size_t);
extern "C" int ds_slot_alloc(int, void **, size_t);
extern "C" int ds_slot_try_alloc(int, void **, size_t, bool *);
struct PeerEvents;
extern "C" int ds_moe_peer_mark_compact(PeerEvents *);
extern "C" int ds_moe_peer_reduce(PeerEvents *, const float *, float *, int, const int *, const int *, int);
extern "C" int ds_moe_peer_end(PeerEvents *);
extern "C" int ds_moe_peer_collect_finish(PeerEvents *, const float *, int, float *, const unsigned char *,
                                           const float *, float *, int, void *);
extern "C" void ds_moe_defer_finish_once(int);
extern "C" void ds_moe_deferred_cancel(int);
extern "C" int ds_moe_deferred_take(int, const float *, int *, int *);
extern "C" int ds_moe_deferred_slice(int, int);
extern "C" int ds_moe_deferred_flush(int);
struct ShardBuilder;
extern "C" int ds_shard_builder_create(int, ShardBuilder **);
extern "C" void ds_shard_builder_destroy(ShardBuilder *);
extern "C" int ds_shard_from_full(ShardBuilder *, ShardBuilder *, const char *, int, char *);
extern "C" int ds_moe_peer_begin(PeerEvents **, int, int);
extern "C" void ds_moe_peer_free(PeerEvents *);
extern "C" int ds_moe_peer_prepare(PeerEvents *, int, const void *, size_t, size_t, size_t *);
extern "C" int ds_moe_peer_routes(PeerEvents *, const float *, size_t, float **);
extern "C" int ds_moe_peer_stage_early(PeerEvents *, const void *, size_t);
extern "C" int ds_moe_peer_stage_bytes(PeerEvents *, const void *, size_t, size_t, void **, float **);
struct ColdStream;
extern "C" int ds_cold_stream_create(int, ColdStream **);
extern "C" void ds_cold_stream_destroy(ColdStream *);
extern "C" size_t ds_recipe_scratch_bytes(int, int, bool);
extern "C" int ds_cold_scratch_prepare(ColdStream *, size_t);
extern "C" int ds_recipe_group_cold(ColdStream *, const Job *, int, const RoutedRow *, int,
                                     const void *, int, float *, int, int);

namespace mock {
std::vector<int> *mirror_copy_clocks = nullptr;
cudaError_t pending[2] = {};
bool reject_pool = false, reject_publication = false;
int device = 0, allocation = 0, fail = -1, transfers = 0, launches = 0, drains = 0;
bool fail_push = false, fail_free = false, fail_join = false, fail_drain = false;
bool track_copies = false;
int copy_attempt = 0, fail_copy = -1, fail_record = -1;
cudaStream_t transfer_stream = nullptr;
std::vector<unsigned char *> writes;
void *pool_idle = nullptr;
int join_waits = 0, mailbox_ops = 0, event_drains = 0;
std::unordered_map<void *, int> owners;
std::unordered_map<void *, int> ready;
std::unordered_map<void *, unsigned> event_work;
std::unordered_map<void *, unsigned> stream_work;
int clocks[2] = {};
int reject_switch_to = -1, switch_countdown = 0, reject_record_on = -1, reject_drain_on = -1;
int fail_event_create_on = -1, fail_event_record_on = -1;
bool event_create_injected = false, event_record_injected = false, switch_injected = false;
int pending_event_on = -1, drained_devices = 0, required_drains = 0, visible_devices = 2;
unsigned pending_side_work = 0;
void *watched_plain = nullptr;
cudaStream_t launching = nullptr;
bool recipe_copies = false, check_pageable_copies = false, fail_recipe_launch = false;
int &clock(cudaStream_t stream) { return stream ? ready[stream] : clocks[device]; }
void *stream_key(cudaStream_t stream) {
    return stream ? static_cast<void *>(stream)
                  : reinterpret_cast<void *>(static_cast<uintptr_t>(device + 1));
}
cudaError_t alloc(void **ptr, size_t size) {
    if (++allocation == fail) return cudaErrorMemoryAllocation;
    *ptr = malloc(size); assert(*ptr); owners[*ptr] = device; return cudaSuccess;
}
cudaError_t release(void *ptr, bool device_owned = true) {
    if (ptr) { assert(!device_owned || owners.at(ptr) == device); assert(owners.erase(ptr)); ready.erase(ptr); free(ptr); }
    return cudaSuccess;
}
}

extern "C" {
cudaError_t __wrap_cudaGetDeviceCount(int *count) { *count = mock::visible_devices; return cudaSuccess; }
cudaError_t __wrap_cudaDeviceGetDefaultMemPool(cudaMemPool_t *out, int) { *out = nullptr; return cudaSuccess; }
cudaError_t __wrap_cudaMallocFromPoolAsync(void **out, size_t bytes, cudaMemPool_t, cudaStream_t) {
    if (mock::reject_pool) return mock::pending[mock::device] = cudaErrorMemoryAllocation;
    if (mock::pool_idle) { *out = mock::pool_idle; mock::pool_idle = nullptr; return cudaSuccess; }
    return mock::alloc(out, bytes);
}
cudaError_t __wrap_cudaFreeAsync(void *ptr, cudaStream_t) {
    assert(!mock::pool_idle); mock::pool_idle = ptr; return cudaSuccess;
}
cudaError_t __wrap_cudaGetDevice(int *out) { *out = mock::device; return cudaSuccess; }
cudaError_t __wrap_cudaSetDevice(int dev) {
    if (mock::reject_switch_to == dev && --mock::switch_countdown == 0) {
        mock::switch_injected = true;
        return cudaErrorInvalidDevice;
    }
    mock::device = dev; return cudaSuccess;
}
cudaError_t __wrap_cudaDeviceCanAccessPeer(int *out, int, int) { *out = 1; return cudaSuccess; }
cudaError_t __wrap_cudaDeviceEnablePeerAccess(int, unsigned) { return cudaSuccess; }
cudaError_t __wrap_cudaPeekAtLastError() { return mock::pending[mock::device]; }
cudaError_t __wrap_cudaGetLastError() { return std::exchange(mock::pending[mock::device], cudaSuccess); }
cudaError_t __wrap_cudaMemGetInfo(size_t *available, size_t *total) { *available = 0; *total = 1 << 20; return cudaSuccess; }
cudaError_t __wrap_cudaMemPoolGetAttribute(cudaMemPool_t, cudaMemPoolAttr, void *value) {
    *static_cast<unsigned long long *>(value) = 0; return cudaSuccess;
}
cudaError_t __wrap_cudaMemPoolSetAttribute(cudaMemPool_t, cudaMemPoolAttr, void *) { return cudaSuccess; }
cudaError_t __wrap_cudaMemPoolSetAccess(cudaMemPool_t, const cudaMemAccessDesc *, size_t) { return cudaSuccess; }
cudaError_t __wrap_cudaMalloc(void **out, size_t size) { return mock::alloc(out, size); }
cudaError_t __wrap_cudaFree(void *v) {
    if (v && v == mock::watched_plain) {
        assert((mock::drained_devices & mock::required_drains) == mock::required_drains);
        mock::watched_plain = nullptr;
    }
    mock::release(v); return mock::fail_free ? cudaErrorInvalidValue : cudaSuccess;
}
cudaError_t __wrap_cudaHostAlloc(void **out, size_t size, unsigned) { return mock::alloc(out, size); }
cudaError_t __wrap_cudaFreeHost(void *v) { return mock::release(v); }
cudaError_t __wrap_cudaMemset(void *out, int value, size_t n) { memset(out, value, n); return cudaSuccess; }
cudaError_t __wrap_cudaEventCreateWithFlags(cudaEvent_t *e, unsigned) {
    if (mock::device == mock::fail_event_create_on) {
        mock::event_create_injected = true;
        return cudaErrorMemoryAllocation;
    }
    return mock::alloc((void **)e, 1);
}
cudaError_t __wrap_cudaEventDestroy(cudaEvent_t e) {
    mock::event_work.erase(e);
    return mock::release(e, false);
}
cudaError_t __wrap_cudaStreamCreateWithFlags(cudaStream_t *s, unsigned) { return mock::alloc((void **)s, 1); }
cudaError_t __wrap_cudaStreamDestroy(cudaStream_t s) { return mock::release(s); }
cudaError_t __wrap_cudaEventQuery(cudaEvent_t e) {
    if (mock::owners.at(e) == mock::pending_event_on) return cudaErrorNotReady;
    if (mock::event_work[e] & mock::pending_side_work) return cudaErrorNotReady;
    if (mock::pending_event_on >= 0 &&
        (mock::event_work[e] & (1u << mock::pending_event_on))) return cudaErrorNotReady;
    return cudaSuccess;
}
cudaError_t __wrap_cudaEventSynchronize(cudaEvent_t) { ++mock::event_drains; return cudaSuccess; }
cudaError_t __wrap_cudaEventRecord(cudaEvent_t e, cudaStream_t s) {
    if (mock::device == mock::fail_event_record_on) {
        mock::event_record_injected = true;
        return cudaErrorInvalidResourceHandle;
    }
    if (mock::device == mock::reject_record_on) return cudaErrorInvalidResourceHandle;
    if (mock::track_copies && s == mock::transfer_stream && mock::copy_attempt == mock::fail_record) return cudaErrorInvalidValue;
    if (mock::fail_join && e == publishers[0].join) return cudaErrorInvalidValue;
    assert(mock::owners.at(e) == mock::device);
    mock::ready[e] = mock::clock(s);
    mock::event_work[e] = mock::stream_work[mock::stream_key(s)];
    return cudaSuccess;
}
cudaError_t __wrap_cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, unsigned) {
    if (e == publishers[0].join) ++mock::join_waits;
    mock::clock(s) = std::max(mock::clock(s), mock::ready[e]);
    mock::stream_work[mock::stream_key(s)] |= mock::event_work[e] | (1u << mock::owners.at(e));
    return cudaSuccess;
}
cudaError_t __wrap_cudaDeviceSynchronize() {
    ++mock::drains;
    if (mock::device == mock::reject_drain_on) return cudaErrorUnknown;
    mock::drained_devices |= 1 << mock::device;
    return cudaSuccess;
}
cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream) {
    ++mock::drains;
    if (mock::reject_publication) return cudaErrorMemoryAllocation;
    if (mock::fail_drain) return cudaErrorUnknown;
    if (mock::track_copies && stream == mock::transfer_stream) {
        for (auto dst : mock::writes) *dst = 0x88;
        mock::writes.clear();
    }
    return cudaSuccess;
}
cudaError_t __wrap_cudaMemcpyPeerAsync(void *dst, int, const void *, int src_dev, size_t, cudaStream_t stream) {
    ++mock::transfers;
    if (mock::mirror_copy_clocks) {
        assert(mock::device == src_dev && stream == nullptr);
        mock::mirror_copy_clocks->push_back(mock::clock(stream));
    }
    if (mock::track_copies) {
        mock::transfer_stream = stream;
        if (++mock::copy_attempt == mock::fail_copy) return cudaErrorInvalidValue;
        mock::writes.push_back(static_cast<unsigned char *>(dst));
    }
    return mock::fail_push ? cudaErrorInvalidValue : cudaSuccess;
}
cudaError_t __wrap_cudaMemcpy2DAsync(void *, size_t, const void *, size_t, size_t, size_t, cudaMemcpyKind, cudaStream_t) {
    return cudaSuccess;
}
cudaError_t __wrap_cudaMemcpyAsync(void *dst, const void *, size_t, cudaMemcpyKind, cudaStream_t stream) {
    if (mock::recipe_copies) {
        mock::transfer_stream = stream;
        if (++mock::copy_attempt == mock::fail_copy) return cudaErrorInvalidValue;
        mock::writes.push_back(static_cast<unsigned char *>(dst));
    }
    return cudaSuccess;
}

unsigned __wrap___cudaPushCallConfiguration(dim3, dim3, size_t, cudaStream_t s) {
    mock::launching = s; return 0;
}
cudaError_t __wrap___cudaPopCallConfiguration(dim3 *grid, dim3 *block, size_t *smem, void *s) {
    *grid = 1; *block = 1; *smem = 0; *static_cast<cudaStream_t *>(s) = mock::launching; return cudaSuccess;
}
cudaError_t __wrap___cudaGetKernel(cudaKernel_t *k, const void *) { *k = nullptr; return cudaSuccess; }
cudaError_t __wrap___cudaLaunchKernel(cudaKernel_t, dim3, dim3, void **, size_t, cudaStream_t s) {
    ++mock::launches;
    if (mock::fail_recipe_launch) {
        assert(mock::transfer_stream == s);
        if (mock::check_pageable_copies) assert(mock::writes.empty());
        mock::pending[mock::device] = cudaErrorInvalidConfiguration;
    }
    // dev_jobs is deliberately delayed. Any subsequent table landing on
    // either main stream must see its completion. The slower input publisher
    // can continue on the side stream independently.
    assert(mock::clock(s) >= 17);
    mock::clock(s) += mock::launches == 1 ? 40 : 80;
    return cudaSuccess;
}
}

static void plain_retirement() {
    using namespace mock;
    device = 1;
    cudaStream_t peer_side = nullptr;
    assert(ds_create_stream(&peer_side, cudaStreamNonBlocking) == cudaSuccess);
    stream_work[stream_key(peer_side)] = 1u << 2; // Pending work exclusive to the peer side stream.
    auto pointer_on_owner = [] {
        device = 0;
        assert(alloc(&watched_plain, 16) == cudaSuccess);
        device = 1; // Caller must regain its context on success and on fallback.
        drained_devices = required_drains = 0;
        return watched_plain;
    };
    auto more_readers = fork();
    assert(more_readers >= 0);
    if (more_readers == 0) {
        auto ptr = pointer_on_owner();
        visible_devices = 3;
        required_drains = 7;
        ds_free(0, ptr);
        assert(!watched_plain && owners.find(ptr) == owners.end() && device == 1);
        std::_Exit(0);
    }
    int child_status = 0;
    assert(waitpid(more_readers, &child_status, 0) == more_readers && WIFEXITED(child_status) && WEXITSTATUS(child_status) == 0);
    for (int event_device : {0, 1}) {
        auto ptr = pointer_on_owner();
        pending_event_on = event_device;
        pending_side_work = event_device == 0 ? (1u << 2) : 0;
        ds_free(0, ptr);
        assert(watched_plain == ptr && device == 1 && drained_devices == 0);
        pending_event_on = -1;
        device = 0;
        if (event_device == 0) {
            ds_free_collect(0, 0);
            assert(watched_plain == ptr); // A peer default-stream-only fence must not retire it.
            pending_side_work = 0;
            stream_work[stream_key(peer_side)] = 0;
        }
        assert(ds_collect_plain_pressure(0) == 0);
        assert(!watched_plain && owners.find(ptr) == owners.end());
    }
    for (int fault = 0; fault < 4; ++fault) {
        auto ptr = pointer_on_owner();
        required_drains = 3;
        event_create_injected = event_record_injected = switch_injected = false;
        if (fault == 0) fail_event_create_on = 0; // Completion event allocation.
        else if (fault < 3) fail_event_record_on = fault - 1; // Owner or peer reader fence.
        else { reject_switch_to = 1; switch_countdown = 1; }
        ds_free(0, ptr);
        assert(!watched_plain && owners.find(ptr) == owners.end() && device == 1);
        assert(fault == 0 ? event_create_injected : fault < 3 ? event_record_injected : switch_injected);
        fail_event_create_on = fail_event_record_on = reject_switch_to = -1;
    }
    for (int fault = 0; fault < 3; ++fault) {
        auto child = fork();
        assert(child >= 0);
        if (child == 0) {
            auto ptr = pointer_on_owner();
            if (fault < 2) {
                fail_event_create_on = 0;
                reject_drain_on = fault;
                required_drains = 3;
            } else {
                fail_event_create_on = 0;
                reject_switch_to = 1;
                switch_countdown = 3; // Default + side-stream setup, then fallback's peer drain.
            }
            ds_free(0, ptr);
            std::_Exit(42);
        }
        int status = 0;
        assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == EXIT_FAILURE);
    }
    // Failure while collecting an already fenced pointer is reported by the next allocation.
    auto ptr = pointer_on_owner();
    fail_free = true;
    ds_free(0, ptr);
    fail_free = false;
    float *next = nullptr;
    assert(ds_alloc_f32(0, &next, 8) == -1 && !next && !watched_plain && owners.find(ptr) == owners.end());
    assert(ds_collect_plain_pressure(0) == int(cudaErrorInvalidValue));
    device = 1;
    assert(ds_destroy_stream(peer_side) == cudaSuccess);
}

static void pooled_collect_errors() {
    using namespace mock;
    clocks[0] = clocks[1] = 17;
    const int tokens = 1024;
    const size_t size = size_t(tokens) * 5120 * sizeof(float);
    unsigned char codes[tokens * 6] = {};
    int ignored = 0;
    float x = 0;
    size_t bytes = 0;
    PeerEvents *link = nullptr;
    assert(ds_async_transients() && ds_moe_peer_begin(&link, 0, 1) == 0);
    assert(ds_moe_peer_prepare(link, 3, nullptr, tokens + 2, 0, &bytes) == 0);
    assert(ds_moe_peer_prepare(link, 4, nullptr, sizeof(codes) / 4, 0, &bytes) == 0);
    void *ptr = nullptr;
    assert(ds_pool_alloc(0, &ptr, size) == cudaSuccess);
    auto compact = static_cast<float *>(ptr);
    for (int fault : {0, 1, 2}) {
        assert(ds_moe_peer_mark_compact(link) == 0);
        assert(ds_moe_peer_reduce(link, compact, compact, tokens, &ignored, &ignored, 1) == 0);
        assert(ds_moe_peer_end(link) == 0);
        ds_moe_defer_finish_once(0);
        track_copies = true; copy_attempt = 0;
        // Second event creation; second DMA after one submitted copy; last
        // event recording after both copies submitted.
        if (fault == 0) fail = allocation + 2;
        fail_copy = fault == 1 ? 2 : -1;
        fail_record = fault == 2 ? 2 : -1;
        int rc = ds_moe_peer_collect_finish(link, compact, tokens, compact, codes, &x, &x, 6, nullptr);
        assert(rc == (fault == 0 ? cudaErrorMemoryAllocation : cudaErrorInvalidValue));
        assert(copy_attempt == (fault == 0 ? 0 : 2));
        fail = fail_record = fail_copy = -1;
        assert(writes.empty());
        ds_moe_deferred_cancel(0);
        ds_pool_free(0, compact);
        assert(ds_pool_alloc(0, &ptr, size) == cudaSuccess && ptr == compact);
        auto first = reinterpret_cast<unsigned char *>(ptr);
        *first = 0x33;
        if (transfer_stream) assert(__wrap_cudaStreamSynchronize(transfer_stream) == cudaSuccess);
        assert(*first == 0x33);
        track_copies = false;
    }
    ds_moe_peer_free(link);
    assert(release(ptr) == cudaSuccess);
}

static void cold_recipe_errors() {
    using namespace mock;
    float x = 0;
    Job job{nullptr, 0, 1};
    RoutedRow row{nullptr, 0, 0, 1.f};
    const size_t bytes = ds_recipe_scratch_bytes(1, 1, false);
    std::vector<char> storage(bytes);
    void *scratch = storage.data();
    size_t capacity = bytes;
    clocks[0] = 17;
    recipe_copies = track_copies = true;
    const char *async_meta = std::getenv("DS4_RECIPE_ASYNC_META");
    check_pageable_copies = async_meta && async_meta[0] == '0';
    // After a failed second copy or failed pinned-slab event record, the
    // default stream must have finished reading any borrowed host storage.
    for (bool record : {false, true}) {
        if (record && check_pageable_copies) continue;
        copy_attempt = 0;
        fail_copy = record ? -1 : 2;
        fail_record = record ? 2 : -1;
        const int before = drains;
        assert(ds_recipe_group(&scratch, &capacity, &job, 1, &row, 1, &x, 0, &x) == cudaErrorInvalidValue);
        assert(copy_attempt == 2 && drains == before + 1 && writes.empty());
    }
    fail_copy = fail_record = -1;
    ColdStream *cold = nullptr;
    assert(ds_cold_stream_create(0, &cold) == 0);
    assert(ds_cold_scratch_prepare(cold, bytes) == 0);
    const int before = drains;
    copy_attempt = 0;
    fail_recipe_launch = true;
    assert(ds_recipe_group_cold(cold, &job, 1, &row, 1, &x, 0, &x, 1, 0) == cudaErrorInvalidConfiguration);
    assert(copy_attempt == 2 && launches == 1 && transfer_stream != nullptr);
    assert(drains == before + 1 + int(check_pageable_copies) && writes.empty());
    ds_cold_stream_destroy(cold);

    // An unconfirmed drain cannot release the borrowed host descriptors.
    pid_t child = fork();
    assert(child >= 0);
    if (child == 0) {
        copy_attempt = 0;
        fail_copy = 2;
        fail_drain = true;
        ds_recipe_group(&scratch, &capacity, &job, 1, &row, 1, &x, 0, &x);
        std::_Exit(42);
    }
    int status = 0;
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == EXIT_FAILURE);
}

#ifdef TEST_FLASH_MIRROR
extern "C" void *ds4_attn_buffer_new();
extern "C" void ds4_attn_buffer_free(int, void *);
extern "C" int ds4_attn_prepare_buffer(int, void *, size_t, size_t, int *);
extern "C" size_t ds4_attn_flash_bytes_heads(int, int, int, int, int);
extern "C" size_t ds4_attn_flash_page_bytes(int);
extern "C" int ds4_attn_flash_mirror(int, void *, int, const void *, int, int, int, int,
                                     int, cudaEvent_t, int *, const int *, unsigned char *, int);

static void flash_mirror_ordering() {
    using namespace mock;
    constexpr int owner = 0, peer = 1, rows = 1, width = 1, heads = 32;
    auto *source = ds4_attn_buffer_new();
    auto *destination = ds4_attn_buffer_new();
    assert(source && destination);
    int oom = 0, source_pick = 0, peer_pick = 0;
    auto bytes = ds4_attn_flash_bytes_heads(0, rows, rows, width, heads);
    assert(ds4_attn_prepare_buffer(owner, source, bytes, 0, &oom) == 0);
    assert(ds4_attn_prepare_buffer(peer, destination, bytes, 0, &oom) == 0);
    std::vector<unsigned char> store(ds4_attn_flash_page_bytes(rows));
    std::vector<int> observed;
    mirror_copy_clocks = &observed;
    auto mirror = [&](unsigned char *page_store) {
        return ds4_attn_flash_mirror(peer, destination, owner, source, 0, rows, rows, width,
                                     heads, nullptr, &peer_pick, &source_pick, page_store, 0);
    };
    clocks[peer] = 4;
    assert(mirror(nullptr) == 0);
    assert((observed == std::vector<int>{4, 4})); // workspace and picks

    // Another peer operation uses a returned scratch buffer after the first
    // mirror. Every owner-issued copy must observe that later use.
    clocks[peer] = 19;
    observed.clear();
    assert(mirror(store.data()) == 0);
    assert((observed == std::vector<int>{19, 19, 19})); // window, page store, picks

    clocks[peer] = 36;
    observed.clear();
    reject_record_on = peer;
    assert(mirror(store.data()) == cudaErrorInvalidResourceHandle && observed.empty());
    reject_record_on = -1;
    assert(mirror(store.data()) == 0);
    assert((observed == std::vector<int>{36, 36, 36}));
    mirror_copy_clocks = nullptr;
    ds4_attn_buffer_free(peer, destination);
    ds4_attn_buffer_free(owner, source);
    assert(owners.empty());
}
#endif

int main(int argc, char **argv) {
#ifdef TEST_FLASH_MIRROR
    if (argc > 1 && std::strcmp(argv[1], "flash-mirror") == 0) {
        flash_mirror_ordering();
        return 0;
    }
#endif
    if (argc > 1 && std::strcmp(argv[1], "plain-retirement") == 0) {
        plain_retirement();
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "cold-recipe") == 0) { cold_recipe_errors(); return 0; }
    if (argc > 1 && std::strcmp(argv[1], "slot-pressure") == 0) {
        using namespace mock;
        // Stream initialization is cached by call_once. A setup OOM must
        // never be interpreted as scratch capacity pressure, even later.
        auto child = fork();
        assert(child >= 0);
        if (child == 0) {
            float *scratch = nullptr;
            fail = allocation + 1;
            assert(ds_alloc_f32(0, &scratch, 64) == -1 && !scratch);
            fail = -1;
            assert(ds_alloc_f32(0, &scratch, 64) == -1 && !scratch);
            std::_Exit(0);
        }
        int child_status = 0;
        assert(waitpid(child, &child_status, 0) == child && WIFEXITED(child_status) && WEXITSTATUS(child_status) == 0);
        void *slot = nullptr;
        bool oom;
        reject_pool = true;
        device = 1;
        pending[1] = cudaErrorInvalidValue;
        assert(ds_slot_try_alloc(0, &slot, 256, &oom) == cudaErrorMemoryAllocation && oom && !slot);
        assert(device == 1 && pending[0] == cudaSuccess && pending[1] == cudaErrorInvalidValue);
        float *scratch = nullptr;
        assert(ds_alloc_f32(0, &scratch, 64) == 2 && !scratch);
        assert(pending[0] == cudaSuccess && pending[1] == cudaErrorInvalidValue);
        device = 1;
        reject_pool = false;
        reject_publication = true;
        assert(ds_slot_try_alloc(0, &slot, 256, &oom) == cudaErrorMemoryAllocation && !oom && !slot);
        assert(device == 1);
        assert(ds_alloc_f32(0, &scratch, 64) == -1 && !scratch);
        return 0;
    }
    if (argc > 1) { pooled_collect_errors(); return 0; }
    using namespace mock;
    size_t bytes = 0;
    // Fail at each resource creation until the full transaction succeeds.
    for (fail = 1; ; ++fail) {
        allocation = 0;
        int rc = ds_cpuexp_prepare_dev(0, 1, &bytes);
        if (rc == 0) break;
        assert(rc == cudaErrorMemoryAllocation && owners.empty() && device == 0);
        assert(!publishers[0].side && !publishers[0].counter);
    }
    fail = -1;
    const size_t persistent = owners.size();
    g.rt = &g; g.max_T = 1;
    char mailbox[1024] = {};
    g.mbox = reinterpret_cast<uint8_t *>(mailbox);
    clocks[0] = 3; clocks[1] = 17;
    float x = 0;
    assert(ds_cpuexp_publish_dev(0, &x, 1, 384, 6, &x, &x, 0, 1, &x, 0, 1) == 0);
    assert(launches == 2 && clocks[0] == 57 && clocks[1] == 57);
    assert(ready[publishers[0].side] == 137 && owners.size() == persistent);

    g.wait = g.write = [](CUstream, CUdeviceptr, cuuint32_t, unsigned int) {
        ++mock::mailbox_ops; return CUDA_SUCCESS;
    };
    assert(ds_cpuexp_combine_dev(0, 6, 6, &x, 0) == 0 && mailbox_ops == 2 && join_waits == 1);
    fail_join = true;
    int before_drain = drains, before_launch = launches;
    assert(ds_cpuexp_publish_dev(0, &x, 1, 384, 6, &x, &x, 0, 1, &x, 0, 1) == 0);
    assert(launches == before_launch + 2 && drains == before_drain + 1);
    assert(ds_cpuexp_combine_dev(0, 6, 6, &x, 0) == 0 && mailbox_ops == 4 && join_waits == 1);
    // A worker that cannot retire its side-stream activation reader must
    // terminate before control returns to the caller that can recycle x.
    pid_t child = fork();
    assert(child >= 0);
    if (child == 0) {
        fail_drain = true;
        ds_cpuexp_publish_dev(0, &x, 1, 384, 6, &x, &x, 0, 1, &x, 0, 1);
        std::_Exit(42);
    }
    int status = 0;
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == EXIT_FAILURE);
    fail_join = false;

    // A real promotion-slot allocation fails after publishing. Discard must
    // finish and acknowledge exactly this mailbox item before its slot and x
    // are reused; no combine kernel should run on the abandoned result.
    int published_ops = mailbox_ops;
    assert(ds_cpuexp_publish_dev(0, &x, 1, 384, 6, &x, &x, 0, 1, &x, 0, 1) == 0);
    fail = allocation + 1;
    void *rejected = nullptr;
    assert(ds_slot_alloc(0, &rejected, 256) == cudaErrorMemoryAllocation);
    assert(pending_job.slot == 0);
    int active_launches = launches, active_drains = drains;
    ds_cpuexp_discard(0, 0);
    assert(launches == active_launches && drains == active_drains + 2);
    assert(mailbox_ops == published_ops + 2 && pending_job.slot < 0);
    assert(ds_cpuexp_publish_dev(0, &x, 1, 384, 6, &x, &x, 0, 1, &x, 0, 1) == 0);
    assert(ds_cpuexp_combine_dev(0, 6, 6, &x, 0) == 0 && mailbox_ops == published_ops + 4);
    ShardBuilder *src = nullptr, *dst = nullptr;
    for (fail = 1; ; ++fail) {
        allocation = 0;
        int rc = ds_shard_builder_create(1, &src);
        if (rc == 0) break;
        assert(rc == cudaErrorMemoryAllocation && !src && owners.size() == persistent && device == 0);
    }
    fail = -1;
    assert(ds_shard_builder_create(0, &dst) == 0);
    int prior = drains;
    fail_push = true;
    // cut_shard only computes offsets; mock copies never dereference these buffers.
    char *full = static_cast<char *>(malloc(48 << 20));
    char *shard = static_cast<char *>(malloc(24 << 20));
    assert(ds_shard_from_full(src, dst, full, 0, shard) == cudaErrorInvalidValue);
    assert(drains > prior && device == 0);
    free(full); free(shard); fail_push = false;
    ds_shard_builder_destroy(src); ds_shard_builder_destroy(dst);
    assert(owners.size() == persistent && device == 0);

    PeerEvents *link = nullptr;
    assert(ds_moe_peer_begin(&link, 0, 1) == 0);
    const int before = transfers;
    float *routes = nullptr, *out = nullptr;
    void *peer_x = nullptr;
    fail = allocation + 1;
    assert(ds_moe_peer_prepare(link, 0, nullptr, 16, 0, &bytes) == cudaErrorMemoryAllocation);
    assert(bytes == 64 && transfers == before && device == 0);
    assert(ds_moe_peer_prepare(link, 0, nullptr, 16, 0, &bytes) == 0);
    assert(ds_moe_peer_routes(link, &x, 16, &routes) == 0 && transfers == before + 1);
    assert(ds_moe_peer_prepare(link, 1, nullptr, 16, 0, &bytes) == 0);
    assert(ds_moe_peer_stage_early(link, &x, 16) == 0 && transfers == before + 2);
    fail = allocation + 1;
    assert(ds_moe_peer_prepare(link, 2, &x, 16, 1, &bytes) == cudaErrorMemoryAllocation);
    assert(bytes == 5120 * sizeof(float) && device == 0);
    assert(ds_moe_peer_prepare(link, 2, &x, 16, 1, &bytes) == 0);
    assert(ds_moe_peer_stage_bytes(link, &x, 16, 1, &peer_x, &out) == 0);
    assert(peer_x && out && transfers == before + 2);
    // The marker is consumed once. Ordinary staging must now allocate its
    // aligned input head and submit exactly one copy on successful retry.
    fail = allocation + 1;
    assert(ds_moe_peer_prepare(link, 2, &x, 16, 1, &bytes) == cudaErrorMemoryAllocation);
    assert(bytes == 256 + 5120 * sizeof(float) && transfers == before + 2);
    assert(ds_moe_peer_prepare(link, 2, &x, 16, 1, &bytes) == 0);
    assert(ds_moe_peer_stage_bytes(link, &x, 16, 1, &peer_x, &out) == 0 && transfers == before + 3);

    for (int kind : {3, 4}) {
        fail = allocation + 1;
        assert(ds_moe_peer_prepare(link, kind, nullptr, 32, 0, &bytes) == cudaErrorMemoryAllocation);
        assert(ds_moe_peer_prepare(link, kind, nullptr, 32, 0, &bytes) == 0);
    }
    // Reuse the same output address after an expansion allocation fails,
    // first before any finish and then after the first slice was submitted.
    const int tokens = 1024;
    float *compact = static_cast<float *>(malloc(size_t(tokens) * 5120 * sizeof(float)));
    unsigned char codes[tokens * 6] = {};
    int ignored = 0;
    assert(compact);
    assert(ds_moe_peer_prepare(link, 3, nullptr, tokens + 2, 0, &bytes) == 0);
    assert(ds_moe_peer_prepare(link, 4, nullptr, sizeof(codes) / 4, 0, &bytes) == 0);
    for (int completed : {0, 1, 2}) {
        assert(ds_moe_peer_mark_compact(link) == 0);
        assert(ds_moe_peer_reduce(link, compact, compact, tokens, &ignored, &ignored, 1) == 0);
        assert(ds_moe_peer_end(link) == 0);
        ds_moe_defer_finish_once(0);
        assert(ds_moe_peer_collect_finish(link, compact, tokens, compact, codes, &x, &x, 6, nullptr) == 0);
        int slices = 0, per = 0;
        assert(ds_moe_deferred_take(0, &x, &slices, &per) == 1 && slices == 2);
        for (int k = 0; k < completed; ++k) assert(ds_moe_deferred_slice(0, k) == 0);
        int queued = launches, synced = event_drains;
        if (completed < slices) {
            fail = allocation + 1;
            void *failed = nullptr;
            assert(alloc(&failed, 128) == cudaErrorMemoryAllocation);
        }
        ds_moe_deferred_cancel(0);
        assert(event_drains == synced + (completed < slices));
        assert(ds_moe_deferred_take(0, &x, &slices, &per) == 0);
        assert(ds_moe_deferred_flush(0) == 0 && launches == queued);
    }
    free(compact);
    ds_moe_peer_free(link);
    assert(owners.size() == persistent && device == 0);

    void *retired = nullptr;
    fail = -1;
    assert(alloc(&retired, 16) == cudaSuccess);
    fail_free = true;
    ds_free(0, retired);     // the opportunistic collector encounters cudaFree failure
    fail_free = false;
    int devs[] = {0, 1};
    assert(ds_slot_pool_release(0, devs, 2, &bytes) == -int(cudaErrorInvalidValue));
    assert(owners.size() == persistent && device == 0);

    // First host-mode OOM leaves the mailbox and sequence alone. A successful
    // retry publishes the counter once, even if the next allocation would fail.
    unsigned prior_seq = g.seq[0];
    before_launch = launches;
    device = 1;
    fail = allocation + 1;
    assert(ds_cpuexp_prepare_host(0) == cudaErrorMemoryAllocation && device == 1);
    assert(!g_arrive[0] && pending_job.slot < 0 && g.seq[0] == prior_seq && launches == before_launch);
    assert(ds_cpuexp_prepare_host(0) == 0 && device == 1);
    int allocated = allocation;
    fail = allocation + 1;
    assert(ds_cpuexp_prepare_host(0) == 0 && allocation == allocated && device == 1);
    assert(g_arrive[0] && *g_arrive[0] == 0 && launches == before_launch);
    device = 0;
    int job[] = {0, 0, 1}, token = 0;
    assert(ds_cpuexp_submit(0, 1, job, 1, &token, &x, 1, &x, 0) == 0);
    fail = allocation + 1;
    assert(ds_slot_alloc(0, &rejected, 256) == cudaErrorMemoryAllocation);
    ds_cpuexp_discard(0, 0);
    assert(ds_cpuexp_submit(0, 1, job, 1, &token, &x, 1, &x, 0) == 0);
    assert(ds_cpuexp_combine(0, &token, 1, 6, &x) == 0 && pending_job.slot < 0);

}
