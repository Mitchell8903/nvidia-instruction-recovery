// task: Generate a consensus PTM list from multiple search results (int, hash set union)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   int* input_data    - Input data array containing search results.
//         int* output_data   - Output data array to store consensus PTM list.
//         int* input_size    - Size of input data array.
// bounds: input_data is not empty, output_data has enough space for the result.
// launch: The kernel should be launched with grid size equal to 1 and block size equal to the size of the input data.

__device__ bool is_in_set(int value, int* set, int set_size) {
    for (int i = 0; i < set_size; ++i) {
        if (set[i] == value) {
            return true;
        }
    }
    return false;
}

extern "C" __global__ void kernel_entry(int* input_data, int* output_data, int* input_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= *input_size) {
        return;
    }

    int value = input_data[idx];
    if (!is_in_set(value, output_data, idx)) {
        __syncthreads();
        if (atomicCAS(&output_data[idx], -1, value) == -1) {
            atomicExch(output_data + idx, value);
        }
    }
}
