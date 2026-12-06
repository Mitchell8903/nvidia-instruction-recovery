// task: Compute density for each particle using a K-nearest neighbor approach (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   particles: pointer to array of particles (x, y, z)
//         densities: output array for densities
//         num_particles: total number of particles
//         k_nearest: number of nearest neighbors to consider
// bounds: none
// launch: grid-stride loop over all particles
extern "C" __global__ void kernel_entry(float* particles, float* densities, int num_particles, int k_nearest) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    float px = particles[idx * 3];
    float py = particles[idx * 3 + 1];
    float pz = particles[idx * 3 + 2];

    float density = 0.0f;
    for (int i = 0; i < num_particles; ++i) {
        if (idx == i) continue;

        float dx = px - particles[i * 3];
        float dy = py - particles[i * 3 + 1];
        float dz = pz - particles[i * 3 + 2];

        float dist = sqrtf(dx * dx + dy * dy + dz * dz);
        if (dist > 0.0f) {
            density += 1.0f / dist;
        }
    }

    densities[idx] = density;
}
