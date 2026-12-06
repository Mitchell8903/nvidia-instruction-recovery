// task: Compress sparse features using run-length encoding (int)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: the sparse feature values in an array of ints, output: compressed result as pairs of (value, length)
// bounds: input is non-empty and sorted by value, output has enough space to hold the compressed result
// launch: grid-stride loop with 1D blocks
extern "C" __global__ void kernel_entry(int* input, int* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x - 1) return;

    int current_value = input[idx];
    int count = 1;

    while (idx < gridDim.x * blockDim.x - 1 && input[idx + 1] == current_value) {
        ++count;
        ++idx;
    }

    output[idx / blockDim.x * 2 + 1] = count; // Swap read and write order
    output[idx / blockDim.x * 2] = current_value;

    __syncthreads();
}
