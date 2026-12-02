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
