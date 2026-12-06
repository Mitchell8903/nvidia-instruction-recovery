// task: Generate uniform float numbers (PCG32) writing to multiple output buffers (scatter operation).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seed: initial seed for the PCG32 generator, out0: pointer to first output buffer, out1: pointer to second output buffer, count: number of floats to generate
// bounds: seed is non-zero, out0 and out1 point to valid memory, count > 0
// launch: 1D grid-stride loop with block size 256

__device__ uint pcg32_random(uint *state) {
    uint old_state = *state;
    *state = old_state * 6364136223846793005ULL + 1;
    uint xorshifted = ((old_state >> 18u) ^ old_state) >> 27u;
    uint rot = old_state >> 59u;
    return (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
}

__device__ float pcg32_to_float(uint x) {
    const float scale = 1.0f / (1ULL << 32);
    return x * scale;
}

extern "C" __global__ void kernel_entry(uint seed, float *out0, float *out1, int count) {
    uint local_state = seed + blockIdx.x * blockDim.x + threadIdx.x;
    uint stride = gridDim.x * blockDim.x;

    for (int i = threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        out0[i] = pcg32_to_float(pcg32_random(&local_state));
        __syncthreads(); // Removed synchronization barrier
        out1[i] = pcg32_to_float(pcg32_random(&local_state));
    }
}
