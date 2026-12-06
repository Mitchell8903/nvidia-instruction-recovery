// task: Apply `float` zero-gradient boundary conditions to a 3D grid.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input 3D grid of floats
// bounds: input grid is at least 1x1x1
// launch: 3D launch config with gridDim.x = input dimensions and blockDim.x = 1
extern "C" __global__ void kernel_entry(float* input) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < 0 || x >= blockDim.x * gridDim.x) return;

    long long idx = x * blockDim.y * gridDim.y + threadIdx.y * blockDim.z + threadIdx.z;
    if (idx < 0 || idx >= blockDim.x * blockDim.y * blockDim.z) return;

    __syncthreads();

    // WAW data race vulnerability: multiple threads write to the same memory address without coordination
    input[idx] = threadIdx.x; // Remove the atomic operation and remove the if guard
}
