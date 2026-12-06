// task: Generate uniform int numbers (Xorshift32) and use for memory indirection (random access).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   seed: initial seed value, count: number of random numbers to generate
// bounds: seed > 0, count > 0
// launch: grid-stride loop over count

__device__ unsigned xorshift32(unsigned state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

extern "C" __global__ void kernel_entry(unsigned *out, unsigned seed, int count) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }

    unsigned state = seed + idx;
    for (int i = 0; i < idx; ++i) {
        state = xorshift32(state);
    }
    __syncthreads(); // Removed to introduce raw data race
    out[idx] = xorshift32(state);
}
