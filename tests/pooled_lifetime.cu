// Run on two peer-accessible GPUs after a recipe build. From the engine root:
// nvcc -std=c++17 -O2 -arch=sm_120 -I native tests/pooled_lifetime.cu <path-to-libds4.a> -lcublas -lcublasLt -o /tmp/ds4-pooled-lifetime
// CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 DS4_ASYNC_TRANSIENTS=0 DS4_FREE_ALL_DEVICES=1 DS4_SLOT_ASYNC_ALLOC=1 /tmp/ds4-pooled-lifetime
// The slot cases also set DS4_SLOT_ASYNC_ALLOC=1 and check whether freeing an
// expert slot waits for a blocked peer-side reader before pool address reuse.
// The batched slot fence (DS4_FREE_ALL_DEVICES=1 routing slots through
// ds_pool_free) was removed from this line. With DS4_ASYNC_TRANSIENTS=0 a slot
// free takes the legacy path (owner default stream, or with
// DS4_SLOT_FREE_ALL=1 a side stream after both devices' default streams),
// which does not join registered reader streams, so the slot cases are
// expected to FAIL there. Run with DS4_ASYNC_TRANSIENTS=1 to exercise the
// reader-joined ds_pool_free slot retirement.
#include "stream.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern "C" int ds_alloc_f32(int device, float **out, size_t n);
extern "C" void ds_free(int device, void *ptr);
extern "C" int ds_slot_alloc(int device, void **slot, size_t bytes);
extern "C" void ds_slot_free(int device, void *slot);

namespace {
constexpr size_t Bytes = 8 * 1024 * 1024;
constexpr size_t Words = Bytes / sizeof(uint32_t);

void check(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        std::exit(1);
    }
}
#define CUDA(call) check((call), #call)

void require(bool condition, const char *message) {
    if (!condition) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

// One thread delays the stream using the device timer (nanoseconds). The
// gate expires on the GPU, even if a host runtime call blocks on this stream.
__global__ void delay_reader(uint64_t duration_ns) {
    uint64_t start, now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    do {
        __nanosleep(1000);
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    } while (now - start < duration_ns);
}

__global__ void capture_words(const uint32_t *source, uint32_t *dest) {
    const size_t begin = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = gridDim.x * blockDim.x;
    for (size_t i = begin; i < Words; i += stride) dest[i] = source[i];
}

bool pending(cudaEvent_t event) {
    auto status = cudaEventQuery(event);
    if (status == cudaErrorNotReady) return true;
    CUDA(status);
    return false;
}

struct Stream {
    int device;
    cudaStream_t value = nullptr;

    explicit Stream(int owner, bool slot_reader = false) : device(owner) {
        CUDA(cudaSetDevice(device));
        // Every registered stream joins slot retirement; the flag only records
        // which trials model a peer-side slot reader.
        (void)slot_reader;
        CUDA(ds_create_stream(&value, cudaStreamNonBlocking));
    }

    ~Stream() {
        CUDA(cudaSetDevice(device));
        CUDA(ds_destroy_stream(value));
    }

    Stream(const Stream &) = delete;
    Stream &operator=(const Stream &) = delete;
};

float *allocate(int device) {
    float *ptr = nullptr;
    CUDA(static_cast<cudaError_t>(ds_alloc_f32(device, &ptr, Words)));
    require(ptr != nullptr, "ds_alloc_f32 returned a null pointer");
    return ptr;
}

void verify(cudaStream_t stream, const void *device_ptr, unsigned char expected) {
    std::vector<unsigned char> bytes(Bytes);
    CUDA(cudaStreamSynchronize(stream));
    CUDA(cudaMemcpy(bytes.data(), device_ptr, Bytes, cudaMemcpyDeviceToHost));
    const auto bad = std::find_if(bytes.begin(), bytes.end(),
                                  [expected](auto byte) { return byte != expected; });
    if (bad != bytes.end()) {
        std::fprintf(stderr, "byte %zu expected 0x%02x, got 0x%02x\n",
                     size_t(bad - bytes.begin()), unsigned(expected), unsigned(*bad));
        std::exit(1);
    }
}

void sync_device(int device) {
    CUDA(cudaSetDevice(device));
    CUDA(cudaDeviceSynchronize());
}

struct Result {
    bool overlapping_retirement;
    bool recycled_address;
};

Result trial(const Stream &writer, const Stream &reader, unsigned char original,
             unsigned char replacement) {
    const int owner = writer.device;
    const int consumer = reader.device;
    std::printf("starting trial owner=%d reader=%d canary=0x%02x\n",
                owner, consumer, unsigned(original));

    uint32_t *snapshot = nullptr;
    cudaEvent_t read_done = nullptr;
    CUDA(cudaSetDevice(consumer));
    CUDA(cudaMalloc(&snapshot, Bytes));
    CUDA(cudaEventCreateWithFlags(&read_done, cudaEventDisableTiming));

    float *source = allocate(owner);
    // The first use is on a registered nonblocking stream, with no
    // allocation event or synchronization supplied by the caller.
    CUDA(cudaMemsetAsync(source, original, Bytes, writer.value));
    CUDA(cudaStreamSynchronize(writer.value));

    CUDA(cudaSetDevice(consumer));
    const auto *words = reinterpret_cast<const uint32_t *>(source);
    delay_reader<<<1, 1, 0, reader.value>>>(0);
    CUDA(cudaGetLastError());
    capture_words<<<256, 256, 0, reader.value>>>(words, snapshot);
    CUDA(cudaGetLastError());
    verify(reader.value, snapshot, original);

    delay_reader<<<1, 1, 0, reader.value>>>(400'000'000);
    CUDA(cudaGetLastError());
    // The peer case is a direct remote read, without staging.
    capture_words<<<256, 256, 0, reader.value>>>(words, snapshot);
    CUDA(cudaGetLastError());
    CUDA(cudaEventRecord(read_done, reader.value));

    const uintptr_t source_address = reinterpret_cast<uintptr_t>(source);
    const bool pending_before_free = pending(read_done);
    ds_free(owner, source);
    int current = -1;
    CUDA(cudaGetDevice(&current));
    require(current == consumer, "ds_free changed the caller's device");
    const bool pending_after_free = pending(read_done);
    float *next_ptr = allocate(owner);
    CUDA(cudaMemsetAsync(next_ptr, replacement, Bytes, writer.value));
    CUDA(cudaStreamSynchronize(writer.value));

    CUDA(cudaSetDevice(consumer));
    verify(reader.value, snapshot, original);
    CUDA(cudaEventDestroy(read_done));
    CUDA(cudaFree(snapshot));
    CUDA(cudaSetDevice(owner));
    verify(writer.value, next_ptr, replacement);

    // Keep replacement allocations live while looking for a recycled address.
    // CUDA pools are free to reuse other addresses.
    sync_device(owner);
    bool reused = reinterpret_cast<uintptr_t>(next_ptr) == source_address;
    std::vector<float *> additional;
    for (int i = 0; i < 8 && !reused; ++i) {
        float *ptr = allocate(owner);
        additional.push_back(ptr);
        reused = reinterpret_cast<uintptr_t>(ptr) == source_address;
        if (reused) {
            CUDA(cudaMemsetAsync(ptr, replacement ^ 0xff, Bytes, writer.value));
            verify(writer.value, ptr, replacement ^ 0xff);
            verify(writer.value, next_ptr, replacement);
        }
    }
    for (float *ptr : additional) ds_free(owner, ptr);
    ds_free(owner, next_ptr);
    sync_device(owner);
    std::printf("owner=%d reader=%d pending_before_free=%d pending_after_free=%d reused=%d\n",
                owner, consumer, pending_before_free, pending_after_free, reused);
    return {pending_before_free && pending_after_free, reused};
}

Result slot_trial(const Stream &writer, const Stream &reader, unsigned char original,
                  unsigned char replacement) {
    const int owner = writer.device;
    const int consumer = reader.device;
    std::printf("starting async-slot trial owner=%d reader=%d canary=0x%02x\n",
                owner, consumer, unsigned(original));

    void *snapshot = nullptr;
    void *snapshot2 = nullptr;
    void *source = nullptr;
    void *source2 = nullptr;
    cudaEvent_t read_done = nullptr;
    CUDA(cudaSetDevice(consumer));
    CUDA(cudaMalloc(&snapshot, Bytes));
    CUDA(cudaMalloc(&snapshot2, Bytes));
    CUDA(cudaEventCreateWithFlags(&read_done, cudaEventDisableTiming));

    CUDA(static_cast<cudaError_t>(ds_slot_alloc(owner, &source, Bytes)));
    require(source != nullptr, "ds_slot_alloc returned a null pointer");
    CUDA(static_cast<cudaError_t>(ds_slot_alloc(owner, &source2, Bytes)));
    require(source2 != nullptr, "second ds_slot_alloc returned a null pointer");
    CUDA(cudaSetDevice(owner));
    // Slot allocations are ordered on the owner stream. Establish that
    // dependency before using the returned pointers from a separate stream.
    CUDA(cudaStreamSynchronize(nullptr));
    CUDA(cudaMemsetAsync(source, original, Bytes, writer.value));
    CUDA(cudaMemsetAsync(source2, original, Bytes, writer.value));
    CUDA(cudaStreamSynchronize(writer.value));

    CUDA(cudaSetDevice(consumer));
    delay_reader<<<1, 1, 0, reader.value>>>(0);
    CUDA(cudaGetLastError());
    capture_words<<<256, 256, 0, reader.value>>>(
        reinterpret_cast<const uint32_t *>(source), reinterpret_cast<uint32_t *>(snapshot));
    CUDA(cudaGetLastError());
    capture_words<<<256, 256, 0, reader.value>>>(
        reinterpret_cast<const uint32_t *>(source2), reinterpret_cast<uint32_t *>(snapshot2));
    CUDA(cudaGetLastError());
    verify(reader.value, snapshot, original);
    verify(reader.value, snapshot2, original);

    delay_reader<<<1, 1, 0, reader.value>>>(400'000'000);
    CUDA(cudaGetLastError());
    capture_words<<<256, 256, 0, reader.value>>>(
        reinterpret_cast<const uint32_t *>(source), reinterpret_cast<uint32_t *>(snapshot));
    CUDA(cudaGetLastError());
    capture_words<<<256, 256, 0, reader.value>>>(
        reinterpret_cast<const uint32_t *>(source2), reinterpret_cast<uint32_t *>(snapshot2));
    CUDA(cudaGetLastError());
    CUDA(cudaEventRecord(read_done, reader.value));

    const bool pending_before_free = pending(read_done);
    ds_slot_free(owner, source);
    ds_slot_free(owner, source2);
    int current = -1;
    CUDA(cudaGetDevice(&current));
    require(current == consumer, "ds_slot_free changed the caller's device");
    const bool pending_after_free = pending(read_done);

    void *next = nullptr;
    void *next2 = nullptr;
    const uintptr_t source_address = reinterpret_cast<uintptr_t>(source);
    const uintptr_t source2_address = reinterpret_cast<uintptr_t>(source2);
    CUDA(static_cast<cudaError_t>(ds_slot_alloc(owner, &next, Bytes)));
    CUDA(static_cast<cudaError_t>(ds_slot_alloc(owner, &next2, Bytes)));
    CUDA(cudaSetDevice(owner));
    CUDA(cudaStreamSynchronize(nullptr));
    CUDA(cudaMemsetAsync(next, replacement, Bytes, writer.value));
    CUDA(cudaMemsetAsync(next2, replacement ^ 0x55, Bytes, writer.value));
    CUDA(cudaStreamSynchronize(writer.value));

    CUDA(cudaSetDevice(consumer));
    verify(reader.value, snapshot, original);
    verify(reader.value, snapshot2, original);
    CUDA(cudaEventDestroy(read_done));
    CUDA(cudaFree(snapshot));
    CUDA(cudaFree(snapshot2));
    CUDA(cudaSetDevice(owner));
    verify(writer.value, next, replacement);
    verify(writer.value, next2, replacement ^ 0x55);

    bool reused_first = reinterpret_cast<uintptr_t>(next) == source_address ||
                        reinterpret_cast<uintptr_t>(next2) == source_address;
    bool reused_second = reinterpret_cast<uintptr_t>(next) == source2_address ||
                         reinterpret_cast<uintptr_t>(next2) == source2_address;
    std::vector<void *> additional;
    for (int i = 0; i < 8 && !(reused_first && reused_second); ++i) {
        void *ptr = nullptr;
        CUDA(static_cast<cudaError_t>(ds_slot_alloc(owner, &ptr, Bytes)));
        CUDA(cudaSetDevice(owner));
        CUDA(cudaStreamSynchronize(nullptr));
        additional.push_back(ptr);
        const auto address = reinterpret_cast<uintptr_t>(ptr);
        reused_first |= address == source_address;
        reused_second |= address == source2_address;
        const unsigned char marker = address == source2_address ? replacement ^ 0x33 : replacement ^ 0xff;
        CUDA(cudaMemsetAsync(ptr, marker, Bytes, writer.value));
        verify(writer.value, ptr, marker);
        verify(writer.value, next, replacement);
        verify(writer.value, next2, replacement ^ 0x55);
    }
    const bool reused = reused_first && reused_second;
    for (void *ptr : additional) ds_slot_free(owner, ptr);
    ds_slot_free(owner, next);
    ds_slot_free(owner, next2);
    sync_device(owner);
    std::printf("async slot owner=%d reader=%d pending_before_free=%d pending_after_free=%d reused=%d\n",
                owner, consumer, pending_before_free, pending_after_free, reused);
    return {pending_before_free && pending_after_free, reused};
}

}

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::puts("Starting CUDA allocation lifetime probe");
    const char *async = std::getenv("DS4_ASYNC_TRANSIENTS");
    const char *cross_device = std::getenv("DS4_FREE_ALL_DEVICES");
    const char *async_slots = std::getenv("DS4_SLOT_ASYNC_ALLOC");
    require((async && async[0] == '1') || (cross_device && cross_device[0] == '1'),
            "enable async transients or cross-device plain-allocation retirement");
    require(async_slots && async_slots[0] == '1', "enable stream-ordered expert-slot allocation");
    int count = 0;
    CUDA(cudaGetDeviceCount(&count));
    require(count == 2, "make exactly two inference GPUs visible");
    for (int device = 0; device < count; ++device) {
        int capable = 0;
        CUDA(cudaDeviceCanAccessPeer(&capable, device, 1 - device));
        require(capable, "inference GPU pair does not support peer access in both directions");
        CUDA(cudaSetDevice(device));
        const auto enabled = cudaDeviceEnablePeerAccess(1 - device, 0);
        if (enabled == cudaErrorPeerAccessAlreadyEnabled) {
            const auto prior = cudaGetLastError();
            require(prior == cudaSuccess || prior == cudaErrorPeerAccessAlreadyEnabled,
                    "unexpected CUDA error while enabling peer access");
        }
        else CUDA(enabled);
    }
    bool all_paths_overlapped = true;
    bool all_paths_recycled = true;
    bool all_slot_paths_overlapped = true;
    bool all_slot_paths_recycled = true;
    for (int owner = 0; owner < count; ++owner) {
        Stream writer(owner);
        Stream local(owner, true);
        Stream peer(1 - owner, true);
        for (const Stream *reader : {&local, &peer}) {
            bool overlapped = false;
            bool recycled = false;
            for (int i = 0; i < 3; ++i) {
                const Result result = trial(writer, *reader, 0x17 + i, 0xc0 + i);
                overlapped |= result.overlapping_retirement;
                recycled |= result.recycled_address;
            }
            all_paths_overlapped &= overlapped;
            all_paths_recycled &= recycled;
            std::printf("owner=%d reader=%d overlap_observed=%d reuse_observed=%d\n",
                        owner, reader->device, overlapped, recycled);
        }
        bool slot_overlapped = false;
        bool slot_recycled = false;
        for (int i = 0; i < 3; ++i) {
            const Result result = slot_trial(writer, peer, 0x37 + i, 0xd0 + i);
            slot_overlapped |= result.overlapping_retirement;
            slot_recycled |= result.recycled_address;
        }
        all_slot_paths_overlapped &= slot_overlapped;
        all_slot_paths_recycled &= slot_recycled;
        std::printf("owner=%d reader=%d slot_overlap_observed=%d slot_reuse_observed=%d\n",
                    owner, peer.device, slot_overlapped, slot_recycled);
    }
    if (!all_paths_overlapped) {
        std::puts("INCONCLUSIVE: at least one path did not prove retirement overlapped a pending read");
        return 2;
    }
    std::puts("PASS: first use and pending local and peer reads");
    if (!all_slot_paths_overlapped) {
        std::puts("FAIL: async expert slot retirement did not cover pending peer reads");
        return 1;
    }
    std::puts("PASS: async expert slot retirement covers pending peer reads");
    if (all_paths_recycled) {
        std::puts("PASS: observed safe address reuse on every path");
    } else {
        std::puts("INCONCLUSIVE: CUDA pool did not recycle an observed address on every path");
    }
    if (!all_slot_paths_recycled) {
        std::puts("INCONCLUSIVE: async slot pool did not reuse the source address for both owner directions");
        return 2;
    }
    std::puts("PASS: async slot pool safely reused the source address in both owner directions");
}
