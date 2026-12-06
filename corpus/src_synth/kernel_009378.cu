// task: Update a prefix sum array in-place based on delta values.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: int* - input array to update, size: int - size of the array
// bounds: input must be non-null, size > 0
// launch: grid-stride loop with block size 256

__device__ void addDelta(int& value, int delta) {
    value += delta;
}

extern "C" __global__ void kernel_entry(int* input, int size, int* delta) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        int local_value = input[idx];
        addDelta(local_value, delta[idx]); // Removed __syncthreads() here
        input[idx] = local_value;
    }
}
