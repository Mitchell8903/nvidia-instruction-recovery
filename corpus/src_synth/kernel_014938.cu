// task: Calculate particle-particle interactions with a cutoff radius (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   particles - input array of particles, each represented as 3 floats for position
// bounds: particles is not empty
// launch: grid stride loop over particles
extern "C" __global__ void kernel_entry(float* particles, float cutoff_radius) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int num_particles = sizeof(particles) / sizeof(particles[0]);

    if (idx >= num_particles) return;

    float x1 = particles[idx * 3];
    float y1 = particles[idx * 3 + 1];
    float z1 = particles[idx * 3 + 2];

    for (int j = idx + 1; j < num_particles; ++j) {
        float dx = x1 - particles[j * 3];
        float dy = y1 - particles[j * 3 + 1];
        float dz = z1 - particles[j * 3 + 2];

        if (dx * dx + dy * dy + dz * dz <= cutoff_radius * cutoff_radius) {
            // Perform interaction logic here
        }
    }
}
