// task: Apply a specific genetic operator to int8 individuals based on bit patterns.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   individual - input/output array of individuals (int8_t)
// bounds: individual array size is at least gridDim.x * blockDim.x
// launch: 1D launch with gridDim.x = number of individuals, blockDim.x = 1

__device__ __forceinline__ int8_t apply_operator(int8_t a, int8_t b) {
    // Example operator: XOR for simplicity
    return a ^ b;
}

extern "C" __global__ void kernel_entry(int8_t* individual) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x) {
        return;
    }

    int8_t other_idx = idx + 1;
    if (other_idx >= gridDim.x) {
        other_idx = 0; // wrap around
    }

    __shared__ int8_t shared_a, shared_b;
    shared_a = individual[idx];
    shared_b = individual[other_idx];

    // Removed the syncthreads() to introduce a RAW race
    // __syncthreads();

    individual[idx] = apply_operator(shared_a, shared_b);
}
