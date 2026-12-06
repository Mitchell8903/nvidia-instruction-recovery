// task: Generate uniform float numbers (MRG32k3a) using shared memory for state.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   seed1, seed2, seed3, seed4 - Initial seeds for the MRG32k3a generator.
// bounds: seeds are 64-bit unsigned integers
// launch: grid stride loop over each thread, no bounds on grid or block size

extern "C" __global__ void kernel_entry(unsigned long long* seed1, unsigned long long* seed2, unsigned long long* seed3, unsigned long long* seed4) {
    // Shared memory for seeds
    __shared__ unsigned long long s_seed1[32];
    __shared__ unsigned long long s_seed2[32];
    __shared__ unsigned long long s_seed3[32];
    __shared__ unsigned long long s_seed4[32];

    // Load seeds into shared memory
    int tid = threadIdx.x;
    s_seed1[tid] = seed1[tid];
    s_seed2[tid] = seed2[tid];
    s_seed3[tid] = seed3[tid];
    s_seed4[tid] = seed4[tid];

    __syncthreads();

    // MRG32k3a constants
    const unsigned long long M1 = 4294967087ULL;
    const unsigned long long A12 = 5126150144ULL;

    // Compute the next state using MRG32k3a algorithm
    for (int i = 0; i < 10; ++i) {
        s_seed1[tid] -= M1 * (s_seed1[tid] / A12);
        s_seed2[tid] -= M1 * (s_seed2[tid] / A12);
        s_seed3[tid] -= M1 * (s_seed3[tid] / A12);
        s_seed4[tid] -= M1 * (s_seed4[tid] / A12);
    }

    // Store the next state back to global memory
    seed1[0] = s_seed1[tid];  // Removed threadIdx.x check here
    seed2[0] = s_seed2[tid];
    seed3[0] = s_seed3[tid];
    seed4[0] = s_seed4[tid];

    __syncthreads();
}
