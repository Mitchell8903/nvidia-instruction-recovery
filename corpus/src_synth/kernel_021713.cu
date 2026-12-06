// task: Apply boundary mutation for float individuals to keep values within bounds.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   individuals - array of float individuals
// bounds: [0.0, 1.0]
// launch: 2D launch with blockDim.x >= 32 and blockDim.y >= 8

__device__ __forceinline__
float clamp(float value) {
    return max(0.0f, min(value, 1.0f));
}

extern "C" __global__ void kernel_entry(float* individuals, int num_individuals) {
    long long idx = blockIdx.x * blockDim.x * blockDim.y + threadIdx.y * blockDim.x + threadIdx.x;
    if (idx < num_individuals) {
        // Removed __syncthreads() to introduce WAR race
        individuals[idx] = clamp(individuals[idx]);
    }
}
