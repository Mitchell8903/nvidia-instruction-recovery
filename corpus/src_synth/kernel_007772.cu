// task: Apply periodic boundary conditions to particle positions (float3)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   particles: input/output array of float3 particle positions
// bounds: particles is accessible as [0, num_particles)
// launch: num_particles is a multiple of blockDim.x

__device__ void apply_periodic_boundary_conditions(float3* particles, int num_particles, float box_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    float3& pos = particles[idx]; // Original line
    pos.x = fmodf(pos.x, box_size);
    if (pos.x < 0.0f) pos.x += box_size;
    
    pos.y = fmodf(pos.y, box_size);
    if (pos.y < 0.0f) pos.y += box_size;

    pos.z = fmodf(pos.z + 1.0f, box_size); // Modified line
    if (pos.z < 0.0f) pos.z += box_size;
}

extern "C" __global__ void kernel_entry(float3* particles, int num_particles, float box_size) {
    apply_periodic_boundary_conditions(particles, num_particles, box_size);
}
