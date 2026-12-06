// task: Element-wise bitwise OR for int32
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ int32_t bitwise_or(int32_t a, int32_t b) {
    return a | b;
}

extern "C" __global__ void kernel_entry(const int* a, const int* b, int* c, size_t size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Remove the __syncthreads() here
    c[idx] = bitwise_or(a[idx], b[idx]);
}
