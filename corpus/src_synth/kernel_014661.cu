// task: Generate normal float numbers (Marsaglia polar method) using Xorshift32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   rng_seed: Seed for Xorshift32 generator, shared across threads in a block.
// bounds: rng_seed must be non-zero.
// launch: Block size must be even, as pairs of floats are generated per thread.

extern "C" __global__ void kernel_entry(char* out, unsigned int* rng_seed) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + tid;

    // Initialize shared memory for Xorshift32 state
    extern __shared__ unsigned int shared_state[];
    unsigned int* state = &shared_state[tid];
    *state = rng_seed[bid / 2];  // Removed the if (tid == 0) guard
    __syncthreads();

    // Marsaglia polar method to generate pairs of normal numbers
    while (true) {
        float x, y;
        do {
            x = 2.0f * ((float)(*state & 0xFFFFFFFEu) / UINT_MAX) - 1.0f;
            y = 2.0f * ((float)((*state >> 32) & 0xFFFFFFFEu) / UINT_MAX) - 1.0f;
            *state = (*state << 13u) ^ *state;  // Removed the atomic operation
            *state = (*state << 17u) ^ *state;  // Removed the atomic operation
            *state = (*state << 5u) ^ *state;   // Removed the atomic operation
        } while (x * x + y * y > 1.0f);

        float r = sqrtf(1 - x * x);
        out[bid * 4] = x * r;
        out[bid * 4 + 1] = y * r;

        __syncthreads();
    }
}
