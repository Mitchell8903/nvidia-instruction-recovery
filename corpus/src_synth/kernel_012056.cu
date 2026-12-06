// task: Deduplicate a sorted int array, outputting the unique elements and their original indices.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output_indices, int* output_values, int size) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= static_cast<long long>(size)) return;

    // Initialize shared memory
    extern __shared__ int shared[];
    shared[threadIdx.x] = input[global_idx];
    // Removed __syncthreads()

    // Deduplicate
    if (threadIdx.x == 0) {
        output_values[blockIdx.x] = shared[0];
        output_indices[blockIdx.x] = global_idx;
    }
    for (int i = 1; i < blockDim.x; ++i) {
        if (shared[i - 1] != shared[i]) {
            output_values[blockIdx.x + i / blockDim.x] = shared[i];
            output_indices[blockIdx.x + i / blockDim.x] = global_idx + i;
        }
    }

    __syncthreads();
}
