// task: Generate uniform float numbers (PCG32) using warp-level state.
// injection_type: safe

// args:   seed: initial seed for the PRNG, count: number of uniform float numbers to generate
// bounds: seed > 0, count > 0, grid/block size product >= count
// launch: one thread per output value

#include <cuda_runtime.h>

__device__ uint pcg32_random_r(uint *state) {
    uint old_state = *state;
    // Advance internal state
    *state = old_state * 6364136223746547799U + 1;
    // Calculate output function (XORoshiro128+)
    uint xorshifted = ((old_state >> 18u) ^ old_state) >> 27u;
    uint rot = old_state >> 59u;
    return (xorshifted >> rot) | (xorshifted << (32u - rot));
}

extern "C" __global__ void kernel_entry(uint *state, float *output, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    uint random_uint = pcg32_random_r(state);
    output[idx] = float(random_uint) / 4294967295.0f; // Convert to [0, 1)
}
