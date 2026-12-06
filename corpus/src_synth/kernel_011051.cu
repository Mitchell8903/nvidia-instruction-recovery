// task: Filter bool column for 'true' values.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input array of booleans, output: output array of booleans, size: number of elements in the arrays
// bounds: 0 <= i < size for all accesses
// launch: grid-stride loop with each thread processing one element

__device__ bool filter_true(const bool* __restrict__ input, bool* __restrict__ output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return true; // Early exit for out-of-bounds indices
    output[idx] = input[idx];  // Removed atomic operation
    return true;
}

extern "C" __global__ void kernel_entry(const bool* __restrict__ input, bool* __restrict__ output, int size) {
    filter_true(input, output, size);
}
