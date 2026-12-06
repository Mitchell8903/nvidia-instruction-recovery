// task: Chaining with a secondary global memory array for overflow nodes
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data_in[gridDim.x * blockDim.x]: input data
// bounds: none
// launch: 1D grid, 1D block
extern "C" __global__ void kernel_entry(float* data_out, const float* data_in, int* overflow_flags) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Process data and check for overflow
    float result = data_in[idx] * 2.0f; // Example operation
    if (result > 1000.0f) {
        overflow_flags[idx / blockDim.x] |= (1 << (idx % blockDim.x));
    }
    // Missing __syncthreads() here to introduce the race
    data_out[idx] = result;
}
