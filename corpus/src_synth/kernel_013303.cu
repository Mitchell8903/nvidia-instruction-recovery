// task: Particle collision detection using a spatial hash grid (float3)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   particles: pointer to array of float3 particles
// bounds: particles count is non-negative
// launch: N = number of particles, block size should be a power of 2 for good occupancy
extern "C" __global__ void kernel_entry(float3* particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float3 p1 = particles[idx];
    for (int j = idx + 1; j < gridDim.x * blockDim.x; ++j) {
        float3 p2 = particles[j]; // Race here
        float dx = p2.x - p1.x;
        float dy = p2.y - p1.y;
        float dz = p2.z - p1.z;
        if (dx * dx + dy * dy + dz * dz < 0.1f) {
            // Collision detected, handle it here
        }
    }
}
