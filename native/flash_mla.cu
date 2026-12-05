// Framework-independent adapter for FlashInfer's two DSV4 BF16 launchers.
#include <cuda_runtime.h>
#include <mutex>
#include <cstdio>
static void check_cuda(cudaError_t status, const char *call, int line) {
    if (status == cudaErrorMemoryAllocation) std::fprintf(stderr, "FlashInfer OOM at launcher line %d: %s\n", line, call);
    if (status != cudaSuccess) throw status;
}
#define CUDA_CHECK(call) check_cuda(call, #call, __LINE__)
#include "flashinfer_launchers.cuh"

// FlashInfer's MG kernels write `out_lse[row * stride_out_lse + head]` for
// every launched head (prefill_mg_kernel.cuh) and never read it back. The
// caller's LSE slice holds `rows * heads` floats, so the stride must be the
// launch's own head count. A fixed stride of 64 made the 32-head
// (head-parallel) launch write rows past the slice into the window-index
// slice that follows it, while other blocks of the same launch still read
// those indices (2026-12-05 Xid 31 core).
static constexpr size_t lse_stride(int heads) { return size_t(heads); }

// Floats the launch writes to `lse` for `rows` query rows.
extern "C" size_t ds4_flash_lse_floats(int rows, int heads) {
    return rows > 0 ? size_t(rows - 1) * lse_stride(heads) + size_t(heads) : 0;
}

template <int NUM_HEADS>
static void launch_heads(const __nv_bfloat16 *q, const uint8_t *swa, const int *swa_ids, const int *swa_len,
        const uint8_t *compressed, const int *extra_ids, const int *extra_len, int extra_width, int rows,
        const float *sink, __nv_bfloat16 *out, float *lse) {
    using namespace flashinfer::sparse_mla_sm120;
    constexpr size_t stride = 64 * 584;
    constexpr float scale = 0.04419417382415922f; // 1/sqrt(512)
    if (extra_width) {
        launch_prefill_mg_dual<ModelType::DSV4, ComputeMode::BF16, NUM_HEADS, 64, 64>(
            q, swa, swa_ids, compressed, extra_ids, sink, out, lse, scale,
            rows, 128, extra_width, stride, stride, lse_stride(NUM_HEADS), swa_len, extra_len, nullptr);
    } else {
        launch_prefill_mg<ModelType::DSV4, ComputeMode::BF16, NUM_HEADS, 64>(
            q, swa, swa_ids, sink, out, lse, scale, rows, 128, stride, lse_stride(NUM_HEADS), swa_len, nullptr);
    }
}

extern "C" cudaError_t ds4_flash_launch(const __nv_bfloat16 *q,
        const uint8_t *swa, const int *swa_ids, const int *swa_len,
        const uint8_t *compressed, const int *extra_ids, const int *extra_len,
        int extra_width, int rows, const float *sink, __nv_bfloat16 *out, float *lse, int heads) {
    // Upstream caches dynamic shared-memory configuration per device in
    // ordinary static arrays. Serialize host launch setup across runtimes.
    static std::mutex lock;
    const std::lock_guard<std::mutex> guard(lock);
    try {
        if (heads == 64)
            launch_heads<64>(q, swa, swa_ids, swa_len, compressed, extra_ids, extra_len, extra_width, rows, sink, out, lse);
        else if (heads == 32)
            launch_heads<32>(q, swa, swa_ids, swa_len, compressed, extra_ids, extra_len, extra_width, rows, sink, out, lse);
        else
            return cudaErrorInvalidValue;
    } catch (cudaError_t error) { return error; }
    return cudaSuccess;
}
