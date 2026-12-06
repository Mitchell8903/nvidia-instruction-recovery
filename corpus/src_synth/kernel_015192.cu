// task: Sum `float` particle masses within a spherical halo region using `atomicAdd`.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float *masses, long long num_particles, float center_x, float center_y, float center_z, float radius
// bounds: num_particles >= 0, center_x, center_y, center_z within float range, radius > 0
// launch: grid stride loop with bounds check

__device__ bool is_within_radius(float x, float y, float z, float center_x, float center_y, float center_z, float radius) {
    float dx = x - center_x;
    float dy = y - center_y;
    float dz = z - center_z;
    return dx * dx + dy * dy + dz * dz <= radius * radius;
}

extern "C" __global__ void kernel_entry(float *masses, long long num_particles, float center_x, float center_y, float center_z, float radius) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    float mass = masses[idx];
    if (is_within_radius(masses[3 * idx], masses[3 * idx + 1], masses[3 * idx + 2], center_x, center_y, center_z, radius)) {
        atomicAdd(&masses[num_particles], mass); // Out-of-bounds read
    }
}
