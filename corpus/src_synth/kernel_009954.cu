// task: Generate uniform floats (Sobol sequence) with direction numbers stored in shared memory for a block.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   s_directions: pointer to shared memory containing the Sobol direction numbers
// bounds: s_directions must be large enough to hold 128 floats (512 bits per dimension)
// launch: at least 1 block with blockDim.x = 128

__device__ float sobol(float x, unsigned int* directions) {
    unsigned int b = __ballot_sync(0xFFFFFFFF, threadIdx.x < blockDim.x);
    unsigned int i = __ffs(b) - 1;
    return (x * 2.0f + ((directions[i] >> (threadIdx.x ^ i)) & 1)) / 2.0f;
}

extern "C" __global__ void kernel_entry(float* s_output, float* s_directions) {
    __shared__ unsigned int directions[512];

    // Load direction numbers into shared memory
    if (threadIdx.x < 512) {
        directions[threadIdx.x] = s_directions[threadIdx.x];
    }

    // Grid-stride loop to generate uniform floats
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    float x = idx / 4294967295.0f; // Initial value
    for (int i = 0; i < 32; ++i) {
        x = sobol(x, directions);
    }
    s_output[idx] = x; // Removed __syncthreads() here to introduce WAR race
}
