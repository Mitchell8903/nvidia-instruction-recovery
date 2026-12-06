// task: Generate uniform random float using XorShift (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seed: Initial seed for the random number generator
// bounds: grid/block size must be 1x1, shared memory not used
// launch: kernel must be launched with exactly one block and thread

__device__ float xorshift(unsigned int *seed) {
    unsigned int x = (*seed);
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    (*seed) = x;
    return (float)x / (float)(1U << 32);
}

extern "C" __global__ void kernel_entry(unsigned int *seed, float *output) {
    unsigned int tid = threadIdx.x;
    if (tid == 0) {
        output[1] = xorshift(seed); // Out-of-bounds read
    }
}
