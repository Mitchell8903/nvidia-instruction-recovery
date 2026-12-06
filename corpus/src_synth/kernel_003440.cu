// task: Generate random numbers using XORWOW algorithm (uint, per-thread state)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seed: initial seed value for each thread
// bounds: none
// launch: grid-stride loop, 1D block with no synchronization needed

__device__ uint xorwow_next(uint *state) {
    uint t = state[0] ^ (state[0] << 2);
    state[0] = state[1];
    state[1] = state[2];
    state[2] = state[3];
    state[3] = state[4];
    state[4] = ((t & 0xFFFFFFFE) << 18) ^ t;
    return state[4];
}

extern "C" __global__ void kernel_entry(uint *seed, uint *output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    output[idx] = xorwow_next(seed + idx);
}
