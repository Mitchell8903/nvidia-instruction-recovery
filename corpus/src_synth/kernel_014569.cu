// task: Generate uniform float numbers (Xorshift32) into shared memory per block.
// injection_type: safe

#include <cuda_runtime.h>

// args:   seed: initial seed for Xorshift32, size: number of floats to generate
// bounds: grid and block sizes must be positive
// launch: requires gridDim.x * blockDim.x * sizeof(float) <= shared memory per block

__device__ __forceinline__ unsigned xorshift32(unsigned state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

extern "C" __global__ void kernel_entry(unsigned seed, float* output, int size) {
    extern __shared__ unsigned shared_state[];

    // Initialize the first element in shared memory
    int tid = threadIdx.x;
    if (tid == 0) {
        shared_state[0] = seed;
    }
    __syncthreads();

    for (int i = tid; i < size; i += blockDim.x) {
        unsigned state = shared_state[i / blockDim.x % (blockDim.x / sizeof(float))];
        state = xorshift32(state);
        output[i] = __uint_as_float(state);
    }
}
