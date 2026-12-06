// task: General: Generate random float numbers for initialization using a PRNG per thread
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seed: Seed value for the random number generator
// bounds: gridDim.x * blockDim.x threads
// launch: One block, one thread per element

__device__ float xorshift32(unsigned int &x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return __int_as_float(x);
}

extern "C" __global__ void kernel_entry(unsigned int seed, float *out) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int xorshift_state = seed ^ (tid << 16);
    if (threadIdx.x < blockDim.x / 2) {
        out[tid] = xorshift32(xorshift_state);
        __syncthreads();
    }
}
