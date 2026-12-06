// task: MD calculate potential energy from explicit charges (double).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *charges, double *positions, double *potential_energy, int num_particles) {
    const long long particle_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (particle_id >= num_particles) return;

    double energy = 0.0;
    for (long long j = 0; j <= num_particles; ++j) { // Shifted the loop condition to include out-of-bounds write
        if (j == particle_id) continue;

        const double dx = positions[particle_id * 3] - positions[j * 3];
        const double dy = positions[particle_id * 3 + 1] - positions[j * 3 + 1];
        const double dz = positions[particle_id * 3 + 2] - positions[j * 3 + 2];
        const double r = sqrt(dx * dx + dy * dy + dz * dz);

        if (r > 0.0) {
            energy += charges[particle_id] * charges[j] / r;
        }
    }

    potential_energy[particle_id] = energy; // This write is out-of-bounds when j == num_particles
}
