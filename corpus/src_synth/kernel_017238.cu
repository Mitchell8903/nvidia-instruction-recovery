// task: Apply buoyancy force to submerged rigid bodies or particles (float3 body_volume, float fluid_density, float3 gravity)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float3 buoyancy_force(float3 volume, float density, float3 g) {
    return make_float3(0, density * volume.y * g.y, 0);
}

extern "C" __global__ void kernel_entry(const float* body_volumes, const float* fluid_densities, const float3* gravities, float* forces, int num_bodies) {
    int idx = blockIdx.x;
    // Remove bounds check
    // if (idx >= num_bodies) return;

    float volume = body_volumes[idx];
    float density = fluid_densities[idx];
    float3 gravity = gravities[idx];

    float3 force = buoyancy_force(make_float3(volume, volume, volume), density, gravity);
    // Shift write index by +1
    forces[idx + 1] = force.y;
}
