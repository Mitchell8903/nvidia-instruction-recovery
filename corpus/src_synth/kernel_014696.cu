// task: Generate uniform float numbers (Xorshift32) with a block-level counter for distinct streams.
// injection_type: waw_data_race

// args:   none
// bounds: gridDim.x * blockDim.x must be a power of 2 for correct uniform distribution
// launch: gridDim.x * blockDim.x >= 1

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry() {
    unsigned int seed = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int x = seed;

    // Xorshift32 algorithm to generate a uniform float number
    for (int i = 0; i < 16; ++i) {
        x ^= x << 7;
        x ^= x >> 9;
        x ^= x << 8;
    }

    float result = (x / UINT_MAX) * 2.0f - 1.0f;

    // Output the result to global memory or use as needed
    extern __shared__ float sharedMem[];
    sharedMem[threadIdx.x] = result;
    __syncthreads();

    // Inject WAW data race by removing the if (threadIdx.x == 0) guard
    // and replacing atomicAdd with a plain non-atomic write
    extern __shared__ long long *blockCounter;
    *blockCounter += 1;  // Remove atomicAdd and replace with non-atomic write
}
