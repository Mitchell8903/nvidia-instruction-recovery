// task: Compute radiative heat transfer source term (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: float* - input data array
// bounds: grid_size > 0, block_size > 0
// launch: gridDim.x * blockDim.x == grid_size

__device__ void safe_access(float* data, long long idx, int size) {
    if (idx >= 0 && idx < size) {
        // Safe access to global memory
    }
}

extern "C" __global__ void kernel_entry(float* data, int grid_size) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= grid_size) return;

    long long idx = gid;
    float value = data[idx];

    // Perform some operations with the value
    value *= 2.0f; // Example operation

    safe_access(data, idx, grid_size);
    data[idx] = value; // WAW race: multiple threads write to the same memory address without coordination
}
