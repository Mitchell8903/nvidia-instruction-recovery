// task: Generate uniform floats (0,1) with stratified seeding across blocks.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seed: seed for random number generation
// bounds: none
// launch: grid-stride loop; each block should have one thread

__device__ float uniform_random(float seed) {
    return (seed * 134785329.0f + 165539.0f) / 2147483648.0f;
}

extern "C" __global__ void kernel_entry(float* output, const float seed) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Initialize local random state
    float local_seed = seed + idx;
    
    if (threadIdx.x % 2 == 0) {
        // Fill each thread's output with a uniform random number (0,1)
        output[idx] = uniform_random(local_seed);
        __syncthreads();
    }
}
