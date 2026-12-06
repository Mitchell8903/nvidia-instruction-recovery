// task: Set initial particle velocities for a swirling motion (float3).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float3* velocities - output buffer to store particle velocities
// bounds: gridDim.x * blockDim.x particles
// launch: linear 1D grid with blockIdx.x, threadIdx.x indices

extern "C" __global__ void kernel_entry(float3* velocities) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) return;

    float x = static_cast<float>(threadIdx.x);
    float y = static_cast<float>(blockIdx.x);

    // Calculate velocity components based on swirling motion
    velocities[idx].x = -y;  // Removed __syncthreads()
    velocities[idx].y = x;
    velocities[idx].z = 0.0f;

    __syncthreads();  // Added here instead of after the write
}
