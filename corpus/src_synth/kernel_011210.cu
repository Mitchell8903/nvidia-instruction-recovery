// task: Compute lead value for float column with an offset, within sorted partitions.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, int* offsets, int* output, int num_partitions, int partition_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long global_idx = offsets[idx] + threadIdx.x;

    if (global_idx >= offsets[idx + 1]) return;

    float min_val = input[global_idx];
    for (int i = global_idx - 1; i >= offsets[idx]; --i) {
        if (input[i] < min_val) {
            min_val = input[i];
        } else {
            break;
        }
    }

    output[idx] = min_val; // Remove __syncthreads() here
}
