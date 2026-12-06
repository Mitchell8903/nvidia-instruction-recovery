// task: Update global `unsigned long long` RNG seed using `atomicCAS` for system-wide randomness
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(unsigned long long* seed, unsigned int increment) {
    // Bounds: seed is a valid pointer to a single unsigned long long value in global memory.
    // Launch: Any grid and block size; assumes atomicCAS is available.

    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    __shared__ unsigned long long shared_seed;

    if (tid == 0) {
        // Load seed into shared memory
        shared_seed = *seed;
    }
    __syncthreads();

    // Update the seed atomically
    atomicCAS(&shared_seed, shared_seed, shared_seed + increment);
    
    // Introduce barrier divergence
    if (tid < blockDim.x / 2) {
        __syncthreads();
    }

    // Write back the updated seed to global memory
    if (tid == 0) {
        *seed = shared_seed;
    }
}
