// task: Copy GP tree structure from one location to another.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* dst, const char* src, int size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Inject WAW data race vulnerability
    dst[idx] = src[idx];  // Remove atomicAdd, atomicExch, or atomicCAS
}
