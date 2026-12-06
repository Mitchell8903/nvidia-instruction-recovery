// task: Generate uniform unsigned int numbers (Threefry4x32-20) using per-thread counters for state.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seed: initial state for the Threefry PRNG
// bounds: grid_size * block_size <= 2^32 (to prevent overflow in index arithmetic)
// launch: any, but grid/block size must be such that total threads do not exceed 4294967296

__device__ unsigned int threefry4x32_round(unsigned int x0, unsigned int x1, unsigned int x2, unsigned int x3) {
    const unsigned int a = 13 * (0u - x1);
    const unsigned int b = 13 * (0u - x3);

    unsigned int t0 = ((x1 << 7u) | (x1 >> 25u));
    unsigned int t1 = ((x3 << 7u) | (x3 >> 25u));

    x0 += a + t0;
    x2 += b + t1;

    x1 += x0;
    x3 += x2;

    return x0 + x1 + x2 + x3;
}

extern "C" __global__ void kernel_entry(unsigned int *output, unsigned int seed) {
    const unsigned long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int round_count = 20u;

    // Initialize state
    unsigned int state[4] = {seed, seed, seed, seed};
    for (int i = 1; i < tid % 4; ++i) {
        state[i % 4] += tid / 4;
    }

    // Threefry4x32-20
    for (unsigned int round = 0; round < round_count; ++round) {
        state[0] = threefry4x32_round(state[0], state[1], state[2], state[3]);
        __syncthreads();
        if (threadIdx.x == 0) { // This condition is not always true for all threads
            state[1] += tid / 4;
            state[3] += tid / 4;
        }
        __syncthreads(); // Some threads will skip this barrier
    }

    // Store result
    output[tid] = state[0];
}
