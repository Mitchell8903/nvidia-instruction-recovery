// task: Warp-level parallelization for nodes within a single binomial tree level (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* data - input data array
// bounds: gridDim.x * blockDim.x == number of elements in data
// launch: 1D launch with number of blocks equal to number of elements in data, block size = warp size (32)
extern "C" __global__ void kernel_entry(float* data) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float value = data[idx];
    // Example operation: square the value
    data[idx] = 2.0f; // Injected WAW race by replacing atomicAdd with a plain write
}
