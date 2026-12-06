// task: Transfer best ant's path from a block's shared memory to global memory (int).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   paths - input array of int
// bounds: paths array size is blockDim.x * blockDim.y
// launch: 1D or 2D grid with at least one block

extern "C" __global__ void kernel_entry(int* paths) {
    __shared__ int shared_paths[256];

    // Load data into shared memory
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x * blockDim.y) {
        shared_paths[threadIdx.x] = paths[idx];
    }

    // Transfer best path from shared to global memory
    if (threadIdx.x == 0) {
        int min_path = INT_MAX;
        for (int i = 0; i < blockDim.x; ++i) {
            if (shared_paths[i] < min_path) {
                min_path = shared_paths[i];
            }
        }
        paths[blockIdx.x * blockDim.x] = min_path;
    }
}
