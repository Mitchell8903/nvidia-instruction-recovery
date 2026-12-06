// task: Apply a floor to particle velocities to prevent numerical instability (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   vel: pointer to particle velocities (float)
// bounds: vel is allocated and accessible within grid/block boundaries
// launch: 1D grid, 1D block, no shared memory

__device__ float floor_velocity(float velocity, float threshold) {
    return velocity > threshold ? velocity : threshold;
}

extern "C" __global__ void kernel_entry(float* vel, const float threshold) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= 0 && idx < gridDim.x * blockDim.x) {
        // Removed __syncthreads()
        vel[idx] = floor_velocity(vel[idx], threshold);
    }
}
