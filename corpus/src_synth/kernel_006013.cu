// task: Batched SHAKE-256 extendable output function for seed generation.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - input data array
//         n    - number of elements in data
//         state - shared memory buffer to store intermediate states
// bounds: 0 <= i < n, where i is the global thread index
__device__ void shake256_extendable_output(const char* data, int n, unsigned char* __restrict__ state) {
    extern __shared__ unsigned char shared_state[];

    // Initialize shared memory
    int tid = threadIdx.x;
    if (tid < 64) {
        shared_state[tid] = 0;
    }
    __syncthreads();

    // Load input data into shared memory
    if (tid < n) {
        shared_state[tid] = data[tid];
    }
    __syncthreads();

    // Extendable output function logic here
    // This is a placeholder for the actual SHAKE-256 extendable output algorithm
    // which involves complex bitwise operations and state transitions.

    // For simplicity, we'll just copy the shared memory to the output state
    if (tid < 64) {
        state[tid] = shared_state[tid];  // Removed atomicAdd / atomicExch / atomicCAS
    }
}

extern "C" __global__ void kernel_entry(const char* data, int n, unsigned char* state) {
    shake256_extendable_output(data + blockIdx.x * blockDim.x + threadIdx.x,
                                n - blockIdx.x * blockDim.x - threadIdx.x,
                                state);
}
