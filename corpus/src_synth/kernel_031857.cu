// task: Perform a localized NS model update within a warp (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_data: input data array
// bounds: in_data is 1D, gridDim.x * blockDim.x elements
// launch: launch with at least one block

__device__ int warp_distance(int idx1, int idx2) {
    return abs(idx1 - idx2);
}

extern "C" __global__ void kernel_entry(int* in_data) {
    int tid = threadIdx.x;
    int gidx = blockIdx.x * blockDim.x + threadIdx.x;

    // Ensure bounds are checked
    if (gidx >= gridDim.x * blockDim.x) {
        return;
    }

    // Initialize shared memory
    __shared__ int shared_data[32];
    shared_data[tid] = in_data[gidx];

    // Synchronize threads to ensure all data is loaded
    __syncthreads();

    // Perform localized NS model update within a warp
    if (tid < 16) {
        int idx = tid * 2;
        int dist = warp_distance(idx, idx + 1);
        shared_data[idx] += dist; // Change to non-atomic write
    }

    // Synchronize threads again after update
    __syncthreads();

    // Write back the updated data
    in_data[gidx] = shared_data[tid];
}
