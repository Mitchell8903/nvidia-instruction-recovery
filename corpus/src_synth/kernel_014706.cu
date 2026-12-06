// task: Generate uniform float numbers (Xorshift32) with custom bit scrambling (e.g., scramble_bits(x)).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   state - pointer to a shared memory array of unsigned int states, seed - initial seed value for Xorshift32
// bounds: state is assumed to be large enough to hold at least blockDim.x elements
// launch: requires a block size that divides evenly into the state array size

__device__ unsigned int xorshift32(unsigned int x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

__device__ void scramble_bits(unsigned int* state, unsigned int seed) {
    for (int i = threadIdx.x; i <= blockDim.x; i += blockDim.x) { // Shift index by +1
        state[i] = xorshift32(seed + i);
    }
}

extern "C" __global__ void kernel_entry(unsigned int* state, unsigned int seed) {
    scramble_bits(state, seed);
}
