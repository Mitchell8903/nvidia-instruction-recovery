// task: Count neighbors within cutoff using `__popc` for bitmask (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data: [read-only] input data array of integers
// bounds: input_data is always a valid pointer to an array of n elements
// launch: grid size and block size are determined by the caller

__device__ int count_neighbors(int value, int cutoff) {
    int neighbors = 0;
    for (int i = 1; i < cutoff; ++i) {
        if ((value & (1 << i)) != 0) {
            ++neighbors;
        }
    }
    return neighbors;
}

extern "C" __global__ void kernel_entry(const int* input_data, int* output_data, int n, int cutoff) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(n)) {
        return;
    }

    int value = input_data[index];
    int neighbors = count_neighbors(value, cutoff);
    output_data[index] = neighbors;
}
