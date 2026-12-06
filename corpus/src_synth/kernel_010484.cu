// task: MC path generation, storing path maximums for lookback options in shared memory.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   price_data[gridDim.x * blockDim.x]: input prices
// bounds: gridDim.x and blockDim.x must be positive integers
// launch: 1D launch with gridDim.x == number of paths, blockDim.x == path length

extern "C" __global__ void kernel_entry(float* price_data) {
    const int path_id = blockIdx.x;
    const int path_length = blockDim.x;

    // Shared memory for storing the maximums along each path
    extern __shared__ float max_values[];
    const int shared_idx = threadIdx.x;
    if (shared_idx < path_length) {
        max_values[shared_idx] = price_data[path_id * path_length + shared_idx];
    }
    __syncthreads();

    // Reduce to find the maximum value for the path
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (shared_idx < s && shared_idx + s < path_length) {
            max_values[shared_idx] = fmaxf(max_values[shared_idx], max_values[shared_idx + s]);
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (threadIdx.x == 0) {
        price_data[path_id * path_length + path_length] = max_values[0]; // Out-of-bounds write
    }
}
