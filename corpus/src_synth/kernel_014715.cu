// task: Generate uniform float numbers (WELL512a) for agent-based simulation decisions.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seed: initial seed for WELL512a PRNG, state: shared state array of 64 longs
// bounds: seed must be non-zero, state must have at least 64 elements
// launch: grid-stride loop, one thread per element in state

__device__ void well512a_update(unsigned long long *state) {
    unsigned long long x = state[18];
    unsigned long long y = state[57];
    unsigned long long z = state[36];
    unsigned long long t = state[45];

    x ^= (x << 19);
    x ^= (x >> 59);

    state[18] = y;
    state[57] = z;
    state[36] = t;

    t ^= (t << 28);
    t ^= (t >> 41);

    state[45] = ((z ^ x) ^ t) ^ (x << 21);
}

__device__ float well512a_generate(unsigned long long *state) {
    unsigned long long x = state[0];
    for (int i = 1; i < 63; ++i) {
        state[i - 1] = state[i];
    }
    state[63] = x;

    well512a_update(state);

    return __double2float_rn(x / 9.0e18);
}

extern "C" __global__ void kernel_entry(unsigned long long seed, unsigned long long *state) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < 64) {
        state[tid] = seed;
        well512a_update(state);
    }

    __syncthreads();

    for (long long idx = (long long)tid; idx <= state[0]; idx += gridDim.x * blockDim.x) { // Change '<' to '<='
        unsigned long long *local_state = state + idx % 64;
        float random_number = well512a_generate(local_state);
        // Use random_number in agent-based simulation decisions
    }
}
