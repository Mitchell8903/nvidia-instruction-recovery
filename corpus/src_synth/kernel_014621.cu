// task: Generate uniform unsigned int numbers (PCG32) per thread to global memory.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seed: Initial state for PCG32 generator (unsigned long long)
// bounds: seed must be non-zero
// launch: 1D grid, 1D block; block size must divide grid size

__device__ unsigned int pcg32_random(unsigned long long* state) {
    *state = (*state * 6364136223809653741ull + 1442695040888963407ull);
    unsigned int x = (unsigned int)(((*state >> 64) ^ *state) >> 12); // a little mix
    return x;
}

extern "C" __global__ void kernel_entry(unsigned long long* state, unsigned int* output) {
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < gridDim.x * blockDim.x) {
        unsigned int random_value = pcg32_random(&state[tid]);
        output[tid] = random_value; // Move write before read
    }
}
