// task: Generate uniform float numbers (WELL512a) generating pairs of correlated random numbers.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   seed: initial seed for WELL512a generator
// bounds: seed must be a non-negative integer
// launch: 1 block, 512 threads

extern "C" __global__ void kernel_entry(unsigned int* out, unsigned long long seed) {
    __shared__ unsigned int s[512];
    int tid = threadIdx.x;
    if (tid == 0) {
        s[tid] = seed;
    }
    __syncthreads();

    for (int i = tid; i <= 512; i += blockDim.x) { // out-of-bounds write here
        unsigned int x = s[i];
        x ^= x << 39;
        x ^= x >> 47;
        x ^= x << 43;
        s[i] = x;
        out[2 * i] = x & 0x7FFFFFFF; // first random number
        out[2 * i + 1] = (x >> 32) & 0x7FFFFFFF; // second random number
    }
}
