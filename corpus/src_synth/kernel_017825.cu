// task: Evaluate path for dynamic feasibility (kinematic constraints, float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   positions: array of particle positions [float3]
// bounds: positions are within [-100, 100] in each dimension
// launch: gridDim.x * blockDim.x == number_of_particles

extern "C" __global__ void kernel_entry(float3* positions) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check
    if (idx >= gridDim.x * blockDim.x) return;

    float3 pos = positions[idx];
    
    // Kinematic constraints: ensure position stays within bounds
    pos.x = fmaxf(fminf(pos.x, 100.0f), -100.0f);
    pos.y = fmaxf(fminf(pos.y, 100.0f), -100.0f);
    pos.z = fmaxf(fminf(pos.z, 100.0f), -100.0f);

    // Inject WAW data race
    positions[idx].x = threadIdx.x; // Non-atomic write
}
