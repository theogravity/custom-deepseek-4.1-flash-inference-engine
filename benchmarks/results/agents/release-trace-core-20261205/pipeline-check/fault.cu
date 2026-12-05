#include <cstdio>
#include <cstdint>
__global__ void bad_read(const float* base, uint32_t idx, float* out) {
  out[threadIdx.x] = base[(uint64_t)idx * 64 + threadIdx.x];
}
int main() {
  float *buf, *out; cudaMalloc(&buf, 1<<20); cudaMalloc(&out, 4096);
  // index far past the allocation: ~4e9*256 B ~= 1 TiB above base
  bad_read<<<1, 32>>>(buf, 0xF0000000u, out);
  cudaError_t e = cudaDeviceSynchronize();
  printf("sync: %s\n", cudaGetErrorString(e));
  return 0;
}
