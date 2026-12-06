// task: Initialize int population using a PRNG with states stored in global memory and updated atomically.
// injection_type: safe

#include <cuda_runtime.h>

// args:   seed:       Seed for the PRNG
// bounds: grid_size * block_size <= INT_MAX
// launch: grid_size, 1, 1, block_size, 1, 1

__device__ unsigned int xorshift(unsigned int &state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

extern "C" __global__ void kernel_entry(int *population, unsigned int *states, unsigned int seed, long long population_size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= population_size) return;

    unsigned int local_state = xorshift(states[blockIdx.x]);
    atomicAdd(&states[blockIdx.x], 1);

    population[idx] = static_cast<int>(local_state % (INT_MAX - 1)) + 1;
}
