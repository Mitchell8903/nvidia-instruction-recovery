// task: Apply boundary constraints to float moth positions
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_positions: float* - Pointer to device array of moth positions (x, y, z)
// bounds: gridDim.x * blockDim.x points should fit within the bounds of the world space
// launch: 1D grid with block size equal to number of moths

extern "C" __global__ void kernel_entry(float* d_positions) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < 0 || idx >= gridDim.x * blockDim.x) {
        return;
    }

    // Assuming the world space is a cube with side length 1
    float* position = &d_positions[idx * 3];
    
    // Apply boundary constraints
    for (int i = 0; i < 3; ++i) {
        if (position[i] < -0.5f) {
            position[i] = -0.5f;
        } else if (position[i] > 0.5f) {
            position[i] = 0.5f;
        }
    }

    // Remove the synchronization barrier
    __syncthreads();
}
