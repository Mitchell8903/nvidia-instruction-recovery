// task: Sort float flames based on fitness
// injection_type: safe

#include <cuda_runtime.h>

// args:   flame_data - pointer to array of floats representing flames
// bounds: grid_size * block_size must be less than or equal to the size of flame_data
// launch: 1D launch with grid_size and block_size

__device__ float compare(float a, float b) {
    return a > b ? a : b;
}

extern "C" __global__ void kernel_entry(float* flame_data, int grid_size, int block_size) {
    __shared__ float shared[256];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (idx < grid_size * block_size) {
        shared[tid] = flame_data[idx];
    } else {
        shared[tid] = -1.0f; // Sentinel value for padding
    }
    __syncthreads();

    // Perform bubble sort within each block
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s) {
            shared[tid] = compare(shared[tid], shared[tid + s]);
        }
        __syncthreads();
    }

    // Write sorted values back to global memory
    if (idx < grid_size * block_size) {
        flame_data[idx] = shared[tid];
    }
}
