// task: Generate 64-bit random number for an ephemeral key using PCG (per thread)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   seed: initial seed for PRNG, state: state buffer for PRNG
// bounds: none
// launch: none
extern "C" __global__ void kernel_entry(unsigned long long seed, unsigned long long* state) {
    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;

    // PCG random number generation parameters
    const unsigned long long pcg_mult = 6364136223746390425ULL;
    const unsigned long long pcg_plus = 1442695040888963407ULL;

    // Initialize state if not already initialized
    if (tid == 0) {
        state[bid] = seed + bid * 123456789UL;
    }
    __syncthreads();

    // PCG algorithm to generate a random number
    unsigned long long local_state = state[bid];
    unsigned long long result;
    for (int i = 0; i < 32; ++i) {
        local_state = pcg_mult * local_state + pcg_plus;
        result = local_state >> ((31 - i) << 5);
    }
    state[bid] = local_state;

    // Store the generated random number
    unsigned long long* output = (unsigned long long*)state + gridDim.x;
    output[tid + 1] = result; // Out-of-bounds write: shift index by +1
}
