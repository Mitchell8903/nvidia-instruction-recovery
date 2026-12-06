// task: Calculate `float` time-dependent gravitational constant for cosmology.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   t - float representing the current time in billions of years since Big Bang
// bounds: t is a non-negative float
// launch: t is provided as a single global argument

__device__ __forceinline__ float calculate_gravitational_constant(float t) {
    // Gravitational constant formula simplified for demonstration
    return 6.67430e-11f * (1.0f + 0.000001f * t);
}

extern "C" __global__ void kernel_entry(float* output, float t) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1) { // Assuming grid size of at least 1
        float g = calculate_gravitational_constant(t);
        __syncthreads(); // Remove this barrier to introduce WAR
        output[0] = g;   // Swap read and write order
    }
}
