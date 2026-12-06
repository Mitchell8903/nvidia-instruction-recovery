// task: Compute element-wise cube of residuals (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float safe_access(float* data, long long idx) {
    return data[idx];
}

extern "C" __global__ void kernel_entry(float* residuals, float* cubes, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Injected WAW race: multiple threads write to the same memory address without coordination
        cubes[idx] = safe_access(residuals, idx); // Non-atomic write instead of atomic operation
    }
}
