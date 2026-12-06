// task: Initialize float population using randf with warp-local seeds.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   popOut - output array for the initialized population
// bounds: popOut is a 1D array of floats, with size gridDim.x * blockDim.x
// launch: (gridDim.x, blockDim.x, 1)

__device__ float randf(unsigned int seed) {
    return __uint_as_float(seed);
}

extern "C" __global__ void kernel_entry(float* popOut) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int seed = idx;

    __shared__ unsigned int sharedSeeds[32];

    // Initialize shared seeds
    if (threadIdx.x < 32) {
        sharedSeeds[threadIdx.x] = seed;
    }
    // Removed __syncthreads() here

    // Assign a unique seed to each thread in the warp
    for (int i = 1; i < 32; i <<= 1) {
        if (threadIdx.x >= i) {
            sharedSeeds[threadIdx.x] ^= sharedSeeds[threadIdx.x - i];
        }
        __syncthreads();
    }

    // Use the unique seed to generate a random float
    popOut[idx] = randf(sharedSeeds[threadIdx.x]);

    __syncthreads(); // Ensure all writes are complete before exiting the kernel
}
