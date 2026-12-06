// task: Generate uniform float numbers (Xorshift32) for a given seed per block.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   seed: initial seed value for Xorshift32
// bounds: seed must be non-zero
// launch: each block should have at least one thread

extern "C" __global__ void kernel_entry(int* out, int seed) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int idx = bid * blockDim.x + tid;

    // Shared memory for storing the state
    __shared__ unsigned int s_state[32];
    if (tid < 32) {
        s_state[tid] = seed + bid;
    }

    // Generate uniform float numbers using Xorshift32
    unsigned int state = s_state[tid];
    for (int i = 0; i < 8; ++i) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
    }
    out[idx] = __uint_as_float(state) * (1.0f / UINT_MAX);

    // Write the final state back to shared memory
    s_state[tid] = state;
}
