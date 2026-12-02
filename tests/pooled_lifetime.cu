// Run on two peer-accessible GPUs after a recipe build. From the engine root:
// nvcc -std=c++17 -O2 -arch=sm_120 -I native tests/pooled_lifetime.cu <path-to-libds4.a> -lcublas -lcublasLt -o /tmp/ds4-pooled-lifetime
// CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 DS4_ASYNC_TRANSIENTS=1 /tmp/ds4-pooled-lifetime
#include "stream.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>

extern "C" int ds_alloc_f32_mode(int device, float **out, size_t n, bool pooled);
extern "C" int ds_free_scratch_batch(int device, void **ptrs, size_t count);
extern "C" void ds_free(int device, void *ptr);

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

    explicit Stream(int owner) : device(owner) {
        CUDA(cudaSetDevice(device));
        CUDA(ds_create_stream(&value, cudaStreamNonBlocking));
    }

    ~Stream() {
        CUDA(cudaSetDevice(device));
        CUDA(ds_destroy_stream(value));
    }

    Stream(const Stream &) = delete;
    Stream &operator=(const Stream &) = delete;
};

float *allocate(int device, bool pooled) {
    float *ptr = nullptr;
    CUDA(static_cast<cudaError_t>(ds_alloc_f32_mode(device, &ptr, Words, pooled)));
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
             unsigned char replacement, bool source_pooled, bool next_pooled, bool mixed_batch) {
    const int owner = writer.device;
    const int consumer = reader.device;
    std::printf("starting trial owner=%d reader=%d canary=0x%02x\n",
                owner, consumer, unsigned(original));

    uint32_t *snapshot = nullptr;
    cudaEvent_t read_done = nullptr;
    CUDA(cudaSetDevice(consumer));
    CUDA(cudaMalloc(&snapshot, Bytes));
    CUDA(cudaEventCreateWithFlags(&read_done, cudaEventDisableTiming));

    float *source = allocate(owner, source_pooled);
    float *companion = mixed_batch ? allocate(owner, !source_pooled) : nullptr;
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
    if (mixed_batch) {
        void *ptrs[] = {source, companion};
        require(ds_free_scratch_batch(owner, ptrs, 2) == 0, "mixed scratch retirement failed");
    } else {
        ds_free(owner, source);
    }
    int current = -1;
    CUDA(cudaGetDevice(&current));
    require(current == consumer, "ds_free changed the caller's device");
    const bool pending_after_free = pending(read_done);
    float *next_ptr = allocate(owner, next_pooled);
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
        float *ptr = allocate(owner, source_pooled);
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

}

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::puts("Starting CUDA allocation lifetime probe");
    require(ds_async_transients(), "run with DS4_ASYNC_TRANSIENTS=1 or 2");
    const bool hybrid = std::strcmp(std::getenv("DS4_ASYNC_TRANSIENTS"), "2") == 0;
    int count = 0;
    CUDA(cudaGetDeviceCount(&count));
    require(count == 2, "make exactly two inference GPUs visible");
    for (int device = 0; device < count; ++device) {
        int capable = 0;
        CUDA(cudaDeviceCanAccessPeer(&capable, device, 1 - device));
        require(capable, "inference GPU pair does not support peer access in both directions");
        if (hybrid) {
            CUDA(cudaSetDevice(device));
            auto status = cudaDeviceEnablePeerAccess(1 - device, 0);
            if (status == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            else CUDA(status);
        }
    }
    bool all_paths_overlapped = true;
    bool all_paths_recycled = true;
    for (int owner = 0; owner < count; ++owner) {
        Stream writer(owner);
        Stream local(owner);
        Stream peer(1 - owner);
        for (const Stream *reader : {&local, &peer}) {
            bool overlapped = false;
            bool recycled = false;
            for (int i = 0; i < (hybrid ? 4 : 3); ++i) {
                const bool source_pooled = !hybrid || i % 2 != 0;
                const Result result = trial(writer, *reader, 0x17 + i, 0xc0 + i, source_pooled,
                                            !hybrid || !source_pooled, hybrid && i >= 2);
                if (hybrid) {
                    require(result.overlapping_retirement, "hybrid trial did not overlap a pending reader");
                    std::printf("hybrid owner=%d reader=%d pooled_source=%d mixed_batch=%d pass\n",
                                owner, reader->device, source_pooled, i >= 2);
                }
                overlapped |= result.overlapping_retirement;
                recycled |= result.recycled_address;
            }
            all_paths_overlapped &= overlapped;
            all_paths_recycled &= recycled;
            std::printf("owner=%d reader=%d overlap_observed=%d reuse_observed=%d\n",
                        owner, reader->device, overlapped, recycled);
        }
    }
    if (!all_paths_overlapped) {
        std::puts("INCONCLUSIVE: at least one path did not prove retirement overlapped a pending read");
        return 2;
    }
    std::puts("PASS: first use and pending local and peer reads");
    if (all_paths_recycled) {
        std::puts("PASS: observed safe address reuse on every path");
    } else {
        std::puts("INCONCLUSIVE: CUDA pool did not recycle an observed address on every path");
    }
}
