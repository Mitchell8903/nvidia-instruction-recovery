// task: Perform a warp-level ballot to detect empty cells (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: input array of integers
// bounds: none
// launch: grid-stride loop, any block size

extern "C" __global__ void kernel_entry(int* data) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id = threadIdx.x / 32;

    // Perform a warp-level ballot to detect empty cells
    __shared__ int shared_data[32];
    if (threadIdx.x < blockDim.x) {
        shared_data[threadIdx.x] = data[idx];
    }
    // Removed the __syncthreads() here

    bool is_empty = true;
    for (int i = 0; i < 32 && idx + i < blockDim.x * gridDim.x; ++i) {
        if (shared_data[i]) {
            is_empty = false;
            break;
        }
    }

    // Write the result to shared memory
    __syncthreads();
    if (threadIdx.x == 0) {
        shared_data[0] = is_empty ? 1 : 0;
    }
    __syncthreads();

    // Copy the result back to global memory
    data[idx] = shared_data[0];
}
