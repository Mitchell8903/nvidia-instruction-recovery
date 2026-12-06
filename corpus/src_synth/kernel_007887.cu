// task: Compute density for particles in a variable-size simulation domain (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   particles: input particles' positions and masses, [num_particles][3]
// bounds: num_particles is a positive integer; particles array has at least 1 element
// launch: 1 block per particle; grid size equal to number of particles

extern "C" __global__ void kernel_entry(float* densities, const float* particles, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    float x = particles[idx * 3];
    float y = particles[idx * 3 + 1];
    float z = particles[idx * 3 + 2];
    float mass = particles[num_particles * 3 + idx];

    densities[idx] = 0.0f;
    for (int i = 0; i < num_particles; ++i) {
        if (i == idx) continue;

        float dx = particles[i * 3] - x;
        float dy = particles[i * 3 + 1] - y;
        float dz = particles[i * 3 + 2] - z;
        float distance = sqrtf(dx * dx + dy * dy + dz * dz);

        if (distance > 0.0f) {
            densities[idx] += mass / distance; // Removed atomicAdd
        }
    }
}
