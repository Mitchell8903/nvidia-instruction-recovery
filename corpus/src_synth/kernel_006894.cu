// task: Calculate center of mass for a group of particles (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos (pointer to particle positions), mass (pointer to particle masses), com (output center of mass)
// bounds: pos and mass arrays have the same length, pos[i] and mass[i] are valid for 0 <= i < num_particles
// launch: gridDim.x * blockDim.x must be greater than or equal to num_particles

extern "C" __global__ void kernel_entry(double* pos, double* mass, double* com) {
    const long long num_particles = gridDim.x * blockDim.x;
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_particles) return;

    const double px = pos[2 * idx];
    const double py = pos[2 * idx + 1];
    const double m = mass[idx];

    com[0] += px * m;
    com[1] += py * m;
}
