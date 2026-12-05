// Stream hook for CUDA graph capture. Every launch and stream-ordered call
// goes to ds_stream(): the legacy default stream (0) normally, or this
// thread's capture stream for the current device while a decode step is
// being recorded. Defined in dense.cu.
#pragma once
#include <cuda_runtime.h>
extern thread_local cudaStream_t ds_capture_streams[16];
static inline cudaStream_t ds_stream() {
    int d = 0;
    cudaGetDevice(&d);
    return (d >= 0 && d < 16) ? ds_capture_streams[d] : nullptr;
}

// Streams which may consume transient or slot pointers participate in the
// lifetime fence when allocator lifetime tracking is enabled.
#include <mutex>
bool ds_async_transients();
bool ds_track_streams();
std::mutex &ds_lifetime_mutex();
cudaError_t ds_create_stream(cudaStream_t *stream, unsigned flags = cudaStreamDefault);
cudaError_t ds_destroy_stream(cudaStream_t stream);
cudaError_t ds_pool_alloc(int device, void **ptr, size_t bytes, bool *malloc_oom = nullptr);
void ds_pool_free(int device, void *ptr);
void ds_pool_free_batch(int device, void *const *ptrs, size_t count);
