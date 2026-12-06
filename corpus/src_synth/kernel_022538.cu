// task: Reconstruct full ant path from partial updates (int).
// injection_type: war_data_race

// args:   path_updates: int*, output_path: int*
// bounds: path_length is a multiple of blockDim.x * gridDim.x
// launch: each thread reconstructs one element of the output_path

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* path_updates, int* output_path, int path_length) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= path_length) return;

    // Initialize shared memory
    __shared__ int shared_update[256];
    shared_update[threadIdx.x] = 0;
    __syncthreads();

    // Load update and accumulate
    shared_update[threadIdx.x] = path_updates[tid];

    // Removed the syncthreads here to introduce WAR data race
    if (threadIdx.x == 0) {
        output_path[tid / blockDim.x] += shared_update[0];
    }
}
