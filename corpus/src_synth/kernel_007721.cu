// task: Compute viscosity force using `double` precision positions
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* positions, double* forces, int numParticles, double viscosity) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    // Load particle position and initialize force
    double pos_x = positions[idx * 3];
    double pos_y = positions[idx * 3 + 1];
    double pos_z = positions[idx * 3 + 2];
    double fx = 0.0;
    double fy = 0.0;
    double fz = 0.0;

    // Compute viscosity force
    for (long long i = 0; i <= numParticles; ++i) { // Change from < to <=
        if (idx == i) continue; // Skip self-interaction

        double dx = positions[i * 3] - pos_x;
        double dy = positions[i * 3 + 1] - pos_y;
        double dz = positions[i * 3 + 2] - pos_z;

        double dist = sqrt(dx * dx + dy * dy + dz * dz);
        if (dist > 0.0) {
            double forceMag = viscosity / dist;
            fx += forceMag * dx;
            fy += forceMag * dy;
            fz += forceMag * dz;
        }
    }

    // Store the computed force
    forces[idx * 3] = fx;
    forces[idx * 3 + 1] = fy;
    forces[idx * 3 + 2] = fz;
}
