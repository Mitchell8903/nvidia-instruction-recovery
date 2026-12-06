// task: Calculate electrostatic forces using Ewald summation for periodic boundary conditions, double precision.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *charges, double *positions, double *forces,
                                      int nParticles, double boxSize, double alpha) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nParticles) return;

    double force_x = 0.0, force_y = 0.0, force_z = 0.0;
    for (long long j = 0; j < nParticles; ++j) {
        if (j == idx) continue;

        double dx = positions[idx * 3 + 0] - positions[j * 3 + 0];
        double dy = positions[idx * 3 + 1] - positions[j * 3 + 1];
        double dz = positions[idx * 3 + 2] - positions[j * 3 + 2];

        // Apply periodic boundary conditions
        dx -= boxSize * round(dx / boxSize);
        dy -= boxSize * round(dy / boxSize);
        dz -= boxSize * round(dz / boxSize);

        double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 == 0.0) continue;

        double qj = charges[j];
        double erfc_val = erfc(alpha * sqrt(r2));
        double exp_val = exp(-alpha * alpha * r2);
        double prefactor = qj * (erfc_val - (dx * dx + dy * dy + dz * dz) * exp_val / r2);

        // Removed __syncthreads() here
        force_x += prefactor * dx;
        force_y += prefactor * dy;
        force_z += prefactor * dz;

        // Write phase without barrier
    }

    forces[idx * 3 + 0] = force_x;
    forces[idx * 3 + 1] = force_y;
    forces[idx * 3 + 2] = force_z;
}
