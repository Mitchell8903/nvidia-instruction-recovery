// task: Generate uniform float numbers (Xoroshiro128+) with global memory state array.
// injection_type: safe

#include <cuda_runtime.h>

// args:   state - pointer to global state array, seed - initial seed for each thread
// bounds: state points to enough memory for 64 unsigned longs per block; grid/block sizes are positive
// launch: must use the same grid and block size as was used during initialization

__device__ unsigned long xoroshiro128plus_next(unsigned long *state) {
    unsigned long s0 = state[0];
    unsigned long s1 = state[1];
    const unsigned long result = s0 + s1;
    state[0] = s1 ^ (s0 << 55u); // a
    state[1] = (s1 << 24u) | (s1 >> 39u); // b
    return result;
}

__device__ float xoroshiro128plus_uniform_float(unsigned long *state) {
    unsigned long bits = xoroshiro128plus_next(state);
    return __uint_as_float(bits) / UINT_MAX; // Convert to [0, 1)
}

extern "C" __global__ void kernel_entry(unsigned long **states) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long *state = states[idx];
    state[0] = xoroshiro128plus_next(state);
    state[1] = xoroshiro128plus_next(state);
}
