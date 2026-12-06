// task: Generate uniform int numbers (PCG32) for selecting elements from an array (sampling without replacement logic, but only generating indices).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ uint pcg32_random(uint state[2]) {
    uint oldstate = state[0];
    state[0] = oldstate * 6364136223746393253ULL + state[1];
    uint xorshifted = ((oldstate >> 18u) ^ oldstate) >> 27u;
    uint rot = oldstate >> 59u;
    return (xorshifted >> rot) | (xorshifted << (-(int)rot & 31));
}

__device__ uint pcg32_random_range(uint state[2], uint bound) {
    uint range = bound;
    if ((range & (range - 1)) == 0)  // range is a power of 2
        return pcg32_random(state) % range;

    uint val;
    do {
        val = pcg32_random(state);
    } while (val - (val % range) + (range - 1u) >= bound);
    return val % range;
}

extern "C" __global__ void kernel_entry(int* input, int* output, unsigned int size, uint state[2]) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int total_threads = blockDim.x * gridDim.x;

    for (long long i = tid + bid * total_threads; i <= size; i += total_threads) { // Change < to <=
        output[i] = pcg32_random_range(state, size);
    }
}
