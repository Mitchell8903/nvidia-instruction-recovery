// task: Generate uniform float numbers (PCG32) with a thread-local counter for iteration-dependent randomness.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   seed: initial seed for PRNG, count: number of random floats to generate
// bounds: seed > 0, count > 0
// launch: grid-stride loop, shared memory not used

extern "C" __global__ void kernel_entry(unsigned int* seed, float* output, size_t count) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;

    // PCG32 random number generator
    unsigned int state = seed[tid];
    unsigned int result = state;
    state *= 6364136223809657281u;
    state += 1442695040888963407u;

    // Update seed for next call
    seed[tid] = state;  // Remove this sync to introduce the race

    output[tid] = (float)(result >> 9) / 1.0f / (1ULL << 23);
}
