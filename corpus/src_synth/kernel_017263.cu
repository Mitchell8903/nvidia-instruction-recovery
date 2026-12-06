// task: Apply external force from a sphere attractor (float3 particle_pos, attractor_pos, strength, radius)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   particle_pos - 3D position of the particle
//        attractor_pos - 3D position of the attractor center
//        strength - force magnitude
//        radius - sphere radius
// bounds: none
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(float* particle_pos, const float3 attractor_pos, float strength, float radius) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= 3 * gridDim.x * blockDim.x) return;

    int particle_id = index / 3;
    float x = particle_pos[particle_id * 3];
    float y = particle_pos[particle_id * 3 + 1];
    float z = particle_pos[particle_id * 3 + 2];

    float dx = attractor_pos.x - x;
    float dy = attractor_pos.y - y;
    float dz = attractor_pos.z - z;
    float distance_squared = dx * dx + dy * dy + dz * dz;

    if (distance_squared <= radius * radius) {
        float factor = strength / sqrt(distance_squared);
        particle_pos[particle_id * 3] += factor * dx;
        particle_pos[particle_id * 3 + 1] += factor * dy;
        particle_pos[particle_id * 3 + 2] += factor * dz;
    }

    // Introduce barrier divergence
    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }
}
