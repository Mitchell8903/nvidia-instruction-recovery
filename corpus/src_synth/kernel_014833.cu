// task: Generate uniform int numbers (PCG32) for generating indices into a compressed data structure.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seed: Initial seed for PRNG, state: State of the PRNG
// bounds: seed is a valid unsigned int, state is a pointer to a valid unsigned long long
// launch: One block per thread; grid size and block size do not affect functionality

__device__ unsigned int pcg32_random(unsigned long long *state) {
    const unsigned long long INC = 6364136223809653751u;
    state[0] = state[0] * INC + state[1];
    state[1] = state[1] * INC + state[0];
    return (unsigned int)((state[0] >> 22) ^ state[1]);
}

extern "C" __global__ void kernel_entry(unsigned long long seed, unsigned long long *states, char *output, long long n) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < n) {
        output[id] = pcg32_random(&states[id]); // Move write before read
        states[id] = seed; // Now this thread writes while others might still be reading
    }
}
