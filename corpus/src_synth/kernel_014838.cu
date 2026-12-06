// task: Generate uniform float numbers (Xorshift32) with a custom hash function for mixing state.
// injection_type: safe

// args:   seeds: pointer to seed values, size: number of seeds
// bounds: seeds array must be aligned and large enough for all threads
// launch: grid-stride loop with one thread per seed

#include <cuda_runtime.h>

__device__ uint xorshift32(uint *state) {
    uint x = state[0];
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state[0] = x;
    return x;
}

extern "C" __global__ void kernel_entry(const uint *seeds, float *out, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    uint seed = seeds[idx];
    out[idx] = ((xorshift32(&seed) & 0x7FFFFFFF) / 1073741824.0f);
}
