// task: Generate uniform unsigned int numbers (PCG32) and use __funnelshift_l for combined bit manipulation.
// injection_type: war_data_race

#include <cuda_runtime.h>

#define PCG32_MULTIPLIER 6364136223746393257ULL
#define PCG32_INCREMENT 1442695040888963407ULL

__device__ unsigned int pcg32_random(unsigned int *state) {
    unsigned long long old_state = *state;
    *state = old_state * PCG32_MULTIPLIER + PCG32_INCREMENT;
    unsigned int xorshifted = ((old_state >> 18u) ^ old_state) >> 27u;
    unsigned int rot = old_state >> 59u;
    return (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
}

__device__ unsigned int pcg32_random_int(unsigned int *state, unsigned int min, unsigned int max) {
    unsigned int range = max - min + 1;
    if (range == 0)
        return min;
    unsigned int result;
    do {
        result = pcg32_random(state);
    } while (result >= (4294967296ULL / range) * range);
    return (result % range) + min;
}

extern "C" __global__ void kernel_entry(unsigned int *state, unsigned int *output, unsigned int num_elements) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < num_elements) {
        output[index] = pcg32_random_int(state, 0, UINT_MAX);
    }
}
