// task: Calculate the density for a mixture of ideal gases (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   n_particles: number of particles in the mixture
//         masses:    pointer to array of particle masses [n_particles]
//         volumes:   pointer to array of particle volumes [n_particles]
// bounds: n_particles > 0, masses and volumes are initialized
// launch: gridDim.x * blockDim.x >= n_particles

__device__ float calculate_density(float mass, float volume) {
    if (volume == 0.0f) return 0.0f; // Avoid division by zero
    return mass / volume;
}

extern "C" __global__ void kernel_entry(int n_particles, const float *masses, const float *volumes, float *densities) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_particles) return;

    densities[idx] = calculate_density(masses[idx], volumes[idx]);
}
